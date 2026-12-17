from __future__ import annotations

import importlib.util
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Set, Tuple

from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.schemas import NLIRelation

NLILabel = Literal["contradicts_novelty", "partially_entails", "supports_novelty", "neutral"]


@dataclass(frozen=True)
class NLIThresholdConfig:
    """Explicit, reproducible operating thresholds for conservative semantic NLI.

    NOTE: Raw model/heuristic scores are NOT calibrated probabilities.
    Thresholds are conservative operating points to prevent unsupported claims
    from being labelled entailed on generic lexical overlap alone.
    """

    entailment_min_score: float = 0.62
    entailment_max_contradiction: float = 0.25
    contradiction_min_score: float = 0.55
    gap_contradicts_novelty_sim: float = 0.42
    gap_partial_sim: float = 0.24
    gap_supports_novelty_sim: float = 0.28


DEFAULT_NLI_THRESHOLDS = NLIThresholdConfig()


class NLIScoreResult(BaseModel):
    label: NLIRelation
    entailment_score: float = 0.0
    contradiction_score: float = 0.0
    neutral_score: float = 1.0
    model_name: str = "egrav-semantic-nli-v2"
    backend: str = "deterministic_semantic_nli"
    available: bool = True
    error_reason: Optional[str] = None
    evidence_reason: str = ""
    raw_scores_uncalibrated: bool = True


SOLUTION_CUES = {
    "propose",
    "proposed",
    "present",
    "introduce",
    "develop",
    "demonstrate",
    "achieve",
    "outperform",
    "address",
    "overcome",
    "mitigate",
    "solve",
    "evaluate",
    "benchmark",
    "validate",
    "experiment",
}

GAP_CUES = {
    "remains unexplored",
    "not yet",
    "little attention",
    "lack of",
    "future work",
    "limitation",
    "scarce",
    "challenging",
    "rarely",
    "underexplored",
    "unexplored",
    "open problem",
}

_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "under", "into",
    "using", "based", "their", "have", "been", "were", "was", "are", "is",
    "which", "such", "more", "than", "between", "through", "across", "existing",
    "studies", "study", "research", "paper", "model", "models", "approach",
    "method", "methods", "system", "systems", "also", "only",
    "when", "where", "while", "although", "whereas", "both", "each", "over", "without", "however",
    "these", "those", "there", "they", "them", "could", "would", "should",
    "very", "much", "many", "most", "some", "other", "another", "different",
    "various", "several", "used", "uses", "use", "show", "shows", "showed",
    "shown", "report", "reports", "reported", "work", "works", "task", "tasks",
    "dataset", "datasets", "data", "results", "result", "evaluation", "evaluated",
    "performance", "proposed", "present", "presents", "presented",
    "occur", "occurs", "occurred", "occurring", "overall", "down",
    "respectively", "furthermore", "moreover", "notably", "specifically",
    "additionally", "generally", "current", "currently",
}

_GENERIC_DOMAIN_TOKENS = {
    "sign", "language", "training", "trained", "learning", "network", "networks",
    "neural", "deep", "image", "images", "video", "videos", "text", "feature",
    "features", "detection", "recognition", "classification", "translation",
    "disease", "crop", "accuracy", "error", "benchmark", "benchmarks", "testing",
    "clinical", "patient", "patients", "medical",
}

_POS_CUES = (
    "outperform", "outperforms", "outperformed", "superior", "improve", "improves",
    "improved", "improving", "better than", "higher than", "exceed", "exceeds", "exceeded",
    "surpass", "surpasses", "surpassed", "gain", "gains", "gained", "boost", "boosts",
    "boosted", "enhance", "enhances", "enhanced", "robust to", "invariant to", "resolve",
    "resolves", "resolved", "mitigate", "mitigates", "mitigated", "achieve", "achieves",
    "achieved", "obtain", "obtains", "obtained", "state-of-the-art",
)

_NEG_CUES = (
    "inferior", "degrade", "degrades", "degraded", "degradation", "worse than",
    "lower than", "fails to", "fail to", "failed to", "cannot", "unable to",
    "lack of", "lacks", "struggle", "struggles", "drop", "drops", "dropped",
    "underperform", "underperforms", "underperformed", "does not", "do not",
    "did not", "not improve", "not outperform", "not surpass", "no improvement",
    "insufficient", "hurt", "hurts", "never",
)

_MITIGATION_WITH_PROBLEM_RE = re.compile(
    r"\b(?:reduces?|mitigates?|alleviates?|decreases?|lessens?|lowers?|prevents?|resolves?|solves?|overcomes?|eliminates?|removes?|cuts?)\s+(?:[a-z0-9\-]+\s+){0,3}?(?:degradation|degrade|error|errors|loss|drift|drops?|failures?|inferiority|latency|overhead|cost|hallucinations?)\b"
)

_INTRANSITIVE_PROBLEM_MITIGATION_RE = re.compile(
    r"\b(?:degradation|degrade|error|errors|loss|drift|failures?|latency|overhead|cost|hallucinations?)\s+(?:decreases?|drops?|falls?|declines?|diminishes?|lessens?|subsides?|is\s+(?:reduced|mitigated|alleviated|lessened|resolved))\b"
)

_NEGATIVE_METRIC_OUTCOME_RE = re.compile(
    r"\b(?:accuracy|accuracies|precision|recall|f1|bleu[\-\d]*|performance|sensitivity|specificity|score|scores|iou|dice)\b[^.]{0,55}?\b(?:was|were|is|are|got|became)?\s*(?:reduced|decreased|lowered|degraded|diminished|worse|lower|dropped|hurt|impaired)\b"
    r"|\b(?:reduces?|decreases?|lowers?|degrades?|hurts?|impairs?)\s+(?:[a-z]+\s+){0,2}?(?:accuracy|accuracies|precision|recall|f1|bleu[\-\d]*|performance|sensitivity|specificity)\b"
)

_ANTONYM_PAIRS: Tuple[Tuple[Set[str], Set[str]], ...] = (
    ({"outperform", "outperforms", "outperformed", "surpass", "surpasses", "surpassed", "superior", "exceed", "exceeds", "exceeded"}, {"underperform", "underperforms", "underperformed", "inferior", "worse"}),
    ({"increase", "increases", "increased", "increasing", "higher", "grew", "growing", "rise", "rising", "boost", "boosts", "boosted", "elevated", "improve", "improves", "improved", "improving"}, {"decrease", "decreases", "decreased", "decreasing", "lower", "lowering", "drop", "drops", "dropped", "degrade", "degrades", "degraded", "degrading", "degradation", "decline", "declines", "declined", "worsen", "worsened"}),
    ({"with", "includes", "including", "enabled", "uses", "retains", "require", "requires", "required"}, {"without", "lacks", "lacking", "excludes", "omits", "disabled", "no"}),
    ({"supervised", "annotated", "labeled"}, {"unsupervised", "unlabeled", "self-supervised", "annotation-free"}),
    ({"balanced", "uniform", "iid"}, {"imbalanced", "skewed", "non-iid", "heterogeneous"}),
    ({"offline", "edge", "on-device", "quantized"}, {"cloud-only", "server-only"}),
)

# Synonym groups used to avoid false rejection of genuine scientific paraphrases
_PARAPHRASE_CONCEPT_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("improve", "improves", "improved", "improving", "enhance", "enhances", "enhanced", "boost", "boosts", "boosted", "gain", "gains"),
    ("reduce", "reduces", "reduced", "reducing", "decrease", "decreases", "decreased", "lowering", "lower", "lowers", "lowered", "cut", "cuts", "cutting", "mitigate", "mitigates", "mitigated", "alleviate", "alleviates", "diminish", "diminishes"),
    ("degrade", "degrades", "degraded", "degradation", "drop", "drops", "dropped", "decline", "declines", "declined", "deteriorate", "deteriorates", "loss", "hurt", "hurts", "hurting", "impair", "impairs", "impaired"),
    ("achieve", "achieves", "achieved", "reach", "reaches", "reached", "obtain", "obtains", "obtained", "attain", "attains", "attained"),
    ("add", "adds", "adding", "added", "incorporate", "incorporates", "incorporating", "incorporated", "apply", "applies", "applying", "applied", "introduce", "introduces", "introducing", "introduced"),
    ("outperform", "outperforms", "outperformed", "outperforming", "surpass", "surpasses", "surpassed", "beat", "beats", "exceed", "exceeds"),
    ("accuracy", "correctness", "precision"),
    ("latency", "runtime", "inference", "speed"),
    ("cost", "budget", "compute", "computational", "complexity", "flops", "memory", "footprint", "overhead"),
    ("federated", "decentralized", "collaborative", "distributed"),
    ("hospital", "hospitals", "clinical", "medical", "healthcare"),
    ("drift", "shift", "divergence", "heterogeneity"),
    ("robust", "robustness", "invariant", "invariance", "resilient", "stable", "stability"),
    ("occlusion", "occluded", "obstruction", "obstructed"),
    ("noise", "noisy", "noises"),
    ("quantized", "quantization", "int8", "compressed"),
    ("hallucination", "hallucinations", "ungrounded", "fabrication"),
    ("validate", "validated", "validates", "verify", "verified", "verifies", "verification"),
    ("prevent", "prevents", "prevented", "block", "blocks", "blocked", "eliminate", "eliminates", "eliminated", "remove", "removes", "removed", "removing"),
    ("malformed", "invalid", "corrupted"),
    ("multilingual", "cross-lingual"),
    ("domain", "environment", "setting", "cohort", "site", "sites"),
    ("lighting", "illumination", "illuminated", "illuminations", "sunlight", "brightness", "lit"),
    ("benchmark", "benchmarks", "test", "tests", "testing", "trial", "trials"),
    ("require", "requires", "required", "requiring", "need", "needs", "needed"),
    ("annotation", "annotations", "label", "labels", "information"),
    ("lack", "lacks", "lacking", "none", "absent", "insufficient", "necessary", "sufficient"),
    ("ability", "abilities", "capability", "capabilities", "potential", "capacity"),
    ("classify", "classifies", "classified", "classifying", "classification", "distinguish", "distinguishes", "distinguished", "distinguishing", "categorize", "categorizes"),
    ("bind", "binds", "binding", "bound", "link", "links", "linking", "combine", "combines", "combined", "combining", "combination"),
    ("overfit", "overfits", "overfitted", "overfitting"),
    ("significantly", "substantially", "markedly", "dramatically", "sharply", "greatly"),
)

_CONCEPT_NORM_MAP: Dict[str, str] = {}
for _idx, _grp in enumerate(_PARAPHRASE_CONCEPT_GROUPS):
    _cname = f"__c{_idx}"
    for _w in _grp:
        _CONCEPT_NORM_MAP[_w] = _cname

_REMEDY_VERBS = {
    "remove", "removes", "removed", "removing",
    "eliminate", "eliminates", "eliminated", "eliminating",
    "solve", "solves", "solved", "solving",
    "overcome", "overcomes", "overcame",
    "prevent", "prevents", "prevented", "preventing",
    "resolve", "resolves", "resolved",
    "reduce", "reduces", "reduced", "reducing",
    "lower", "lowers", "lowered", "lowering",
    "cut", "cuts", "cutting",
    "decrease", "decreases", "decreased",
    "lessen", "lessens", "lessened",
    "mitigate", "mitigates", "mitigated",
    "fix", "fixes", "fixed", "cure", "cures",
}

_COMPLETE_ELIMINATION_CUES = (
    "completely", "totally", "entirely", "fully", "eliminates", "eliminate",
    "eliminated", "eliminating", "eradicates", "eradicate", "zero ", "100%",
)

_PARTIAL_MITIGATION_CUES = (
    "reduce", "reduces", "reduced", "mitigate", "mitigates", "mitigated",
    "alleviate", "alleviates", "decrease", "decreases", "improve", "improves",
    "improved", "partially", "modestly",
)

_UNTESTED_HEDGE_CUES = (
    "remains open", "remains untested", "untested", "not evaluated", "not tested",
    "not measured", "without testing", "without evaluating", "future work",
    "could ", "might ", "may ", "potentially ",
)


def _content_tokens(text: str) -> Set[str]:
    tokens = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {t for t in tokens if t not in _STOP_WORDS}


def _select_device() -> str:
    """Safely select compute device without failing when torch is absent."""
    if importlib.util.find_spec("torch") is None:
        return "cpu"
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def _local_hf_model_cached(model_name: str) -> bool:
    """Inspect HuggingFace local cache or filesystem path strictly offline (no downloads)."""
    p = Path(model_name)
    if p.exists():
        return True
    cache_root = Path(os.getenv("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
    if not cache_root.is_dir():
        return False
    slug = f"models--{model_name.replace('/', '--')}"
    return (cache_root / slug).is_dir()


def normalize_scientific_text(text: str) -> str:
    """Normalize PDF Unicode ligatures and line-wrap hyphenation splits without mutating composite identifiers."""
    if not text:
        return ""
    s = (
        text.replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
        .replace("\xad", "")
    )
    # Rejoin PDF line-wrap splits like "over- fit" or "clas- sification"
    s = re.sub(r"\b([A-Za-z]{2,})-\s+([a-z]{2,})\b", r"\1\2", s)
    # Collapse excess whitespace
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_lemma(tok: str) -> str:
    tl = tok.lower()
    if tl in _CONCEPT_NORM_MAP:
        return _CONCEPT_NORM_MAP[tl]
    if tl.endswith("ies") and len(tl) >= 5:
        base = tl[:-3] + "y"
        if base in _CONCEPT_NORM_MAP:
            return _CONCEPT_NORM_MAP[base]
        tl = base
    elif tl.endswith("ing") and len(tl) >= 6:
        base = tl[:-3]
        if base in _CONCEPT_NORM_MAP:
            return _CONCEPT_NORM_MAP[base]
        if (base + "e") in _CONCEPT_NORM_MAP:
            return _CONCEPT_NORM_MAP[base + "e"]
    if len(tl) >= 6:
        return tl[:5]
    return tl


def _is_composite_identifier(raw_tok: str) -> bool:
    t = raw_tok.strip(".,;:!?\"'")
    while len(t) >= 2 and t.startswith("(") and t.endswith(")"):
        t = t[1:-1]
    if not t:
        return False
    if any(ch in t for ch in ("+", "/", "(", ")", "=", "[", "]")):
        return True
    if re.search(r"[A-Za-z]\d|\d[A-Za-z]", t) and len(t) >= 3:
        return True
    return False


def _extract_prose_terms(text: str) -> Set[str]:
    terms: Set[str] = set()
    for raw in re.split(r"\s+", normalize_scientific_text(text)):
        cleaned = raw.strip(".,;:!?\"'")
        while len(cleaned) >= 2 and cleaned.startswith("(") and cleaned.endswith(")"):
            cleaned = cleaned[1:-1]
        if not cleaned or _is_composite_identifier(cleaned):
            continue
        for w in re.findall(r"[a-z]{3,}", cleaned.lower()):
            if w not in _STOP_WORDS:
                terms.add(_normalize_lemma(w))
        if len(cleaned) == 2 and cleaned.isalpha() and cleaned.isupper() and cleaned not in {"IN", "ON", "OF", "TO", "IS", "IT", "AT", "BY", "OR", "AS", "WE", "AN", "NO", "SO", "IF", "VS"}:
            terms.add(cleaned.lower())
        elif len(cleaned) == 2 and any(c.isalpha() for c in cleaned) and any(c.isdigit() for c in cleaned):
            terms.add(cleaned.lower())
    return terms


def _extract_identifiers(text: str) -> Set[str]:
    ids: Set[str] = set()
    for raw in re.split(r"\s+", text or ""):
        cleaned = raw.strip(".,;:!?\"'")
        while len(cleaned) >= 2 and cleaned.startswith("(") and cleaned.endswith(")"):
            cleaned = cleaned[1:-1]
        if _is_composite_identifier(cleaned):
            ids.add(cleaned.lower())
    return ids


_UNIT_CANON_MAP = {
    "meter": "m", "meters": "m", "metre": "m", "metres": "m",
    "millisecond": "ms", "milliseconds": "ms",
    "second": "s", "seconds": "s",
    "gigabyte": "gb", "gigabytes": "gb",
    "megabyte": "mb", "megabytes": "mb",
    "kilobyte": "kb", "kilobytes": "kb",
}


def _extract_numbers_and_units(text: str) -> Tuple[Set[str], List[Tuple[str, str]]]:
    cleaned = normalize_scientific_text(text)
    nums = {n.rstrip("%") for n in re.findall(r"(?<![A-Za-z0-9_.\-])\d+(?:\.\d+)?%?(?![A-Za-z0-9_])", cleaned)}
    units = re.findall(
        r"(?<![A-Za-z0-9_.\-])(\d+(?:\.\d+)?)\s*(milliseconds?|seconds?|meters?|metres?|gigabytes?|megabytes?|kilobytes?|ms|s|hz|khz|mhz|ghz|gb|mb|kb|tb|fps|px|mm|cm|km|m|kg|g|mg|epochs?|layers?|heads?|gpus?|cpus?|samples?|classes?|patients?|subjects?|frames?|tokens?|parameters?|params?)\b",
        cleaned.lower(),
    )
    norm_units: List[Tuple[str, str]] = []
    for v, u in units:
        if u in _UNIT_CANON_MAP:
            stem = _UNIT_CANON_MAP[u]
        else:
            stem = u[:-1] if len(u) > 2 and u.endswith("s") else u
        norm_units.append((v, stem))
    return nums, norm_units


def _polarity_flags(text: str) -> Tuple[bool, bool, bool]:
    low = normalize_scientific_text(text).lower()
    low = re.sub(r"\b(?:removes?|eliminates?)\s+the\s+need\s+for\b", "does not require", low)
    # Neutralize requirement-exemption phrases ("does not require") so they are not treated as negative degradation
    low = re.sub(r"\b(?:does|do|did)\s+not\s+(?:require|need)(?:\s+any)?\b", " ", low)
    has_metric_drop = bool(_NEGATIVE_METRIC_OUTCOME_RE.search(low))
    # Remove negative metric phrases before checking positive mitigation so "accuracy was reduced" is NEVER positive
    scrubbed_mit = _NEGATIVE_METRIC_OUTCOME_RE.sub(" ", low)
    scrubbed_neg = _MITIGATION_WITH_PROBLEM_RE.sub(" ", low)
    scrubbed_neg = _INTRANSITIVE_PROBLEM_MITIGATION_RE.sub(" ", scrubbed_neg)
    mitigated = scrubbed_neg != low and _MITIGATION_WITH_PROBLEM_RE.sub(" ", scrubbed_mit) != scrubbed_mit
    neg = has_metric_drop or any(re.search(rf"\b{re.escape(w)}\b", scrubbed_neg) for w in _NEG_CUES)
    scrubbed_pos = _NEGATIVE_METRIC_OUTCOME_RE.sub(" ", low)
    scrubbed_pos = re.sub(
        r"\b(?:not|never|cannot|unable\s+to|did\s+not|does\s+not|do\s+not|fails?\s+to|failed\s+to|no)\s+(?:[a-z]+\s+){0,2}?(?:outperform|improve|surpass|exceed|achieve|gain|boost|enhance|resolve|mitigate|require)[a-z]*\b",
        " ",
        scrubbed_pos,
    )
    pos = mitigated or any(re.search(rf"\b{re.escape(w)}\b", scrubbed_pos) for w in _POS_CUES)
    return pos, neg, mitigated


_COMP_SUPERIOR_PAT = (
    r"(?:(?:is|are|was|were|appears(?:\s+to\s+be)?|proves?(?:\s+to\s+be)?)\s+)?"
    r"(?:superior\s+to|better\s+than|higher\s+than|faster\s+than|more\s+(?:accurate|effective|robust)\s+than|outperforms?|surpasses?|exceeds?)"
)
_COMP_INFERIOR_PAT = (
    r"(?:(?:is|are|was|were|appears(?:\s+to\s+be)?|proves?(?:\s+to\s+be)?)\s+)?"
    r"(?:inferior\s+to|worse\s+than|lower\s+than|slower\s+than|less\s+(?:accurate|effective|robust)\s+than|underperforms?)"
)


def _extract_comparative_relations(text: str) -> List[Tuple[str, Set[str], Set[str]]]:
    """Extract ordered (direction, subject_terms, object_terms) comparative relations from sentences."""
    rels: List[Tuple[str, Set[str], Set[str]]] = []
    norm = normalize_scientific_text(text)
    for sent in re.split(r"[.!?;]+", norm):
        sent = sent.strip()
        if not sent:
            continue
        for direction, pat in (("sup", _COMP_SUPERIOR_PAT), ("inf", _COMP_INFERIOR_PAT)):
            m = re.search(rf"(.{{3,220}}?)\s+{pat}\s+(.{{3,220}})$", sent, flags=re.IGNORECASE)
            if not m:
                continue
            subj_txt, obj_txt = m.group(1), m.group(2)
            # Strip clause lead-in before semicolon or complementizer (keeping commas inside subject np intact)
            subj_txt = re.split(r"\b(?:that|whether|which|where|while|although|because|since)\b|;", subj_txt, flags=re.IGNORECASE)[-1].strip()
            s_terms = _extract_prose_terms(subj_txt) | _extract_identifiers(subj_txt)
            o_terms = _extract_prose_terms(obj_txt) | _extract_identifiers(obj_txt)
            if s_terms and o_terms:
                rels.append((direction, s_terms, o_terms))
    return rels


def _detect_comparative_role_reversal(premise: str, hypothesis: str) -> Optional[str]:
    """Detect subject-object swaps like 'A superior to B' vs 'B superior to A'."""
    p_rels = _extract_comparative_relations(premise)
    h_rels = _extract_comparative_relations(hypothesis)
    if not p_rels or not h_rels:
        return None
    for p_dir, sp, op in p_rels:
        for h_dir, sh, oh in h_rels:
            # Same comparative direction with swapped subject and object => contradiction
            if p_dir == h_dir:
                sp_sh = len(sp & sh)
                sp_oh = len(sp & oh)
                op_sh = len(op & sh)
                # Exclude shared trailing setting/task terms absent from either subject (e.g. 'on <benchmark>')
                op_oh = len((op & oh) & (sp | sh))
                if sp_oh > sp_sh and op_sh > op_oh:
                    return "Comparative subject-object relationship is reversed relative to premise."
    return None


def _is_ablation_contrast(text_low: str, obj: str) -> bool:
    """Return True if 'without <obj>' is paired with 'with/adding/using <obj>' as an ablation condition."""
    return bool(
        re.search(
            rf"\b(?:with|adding|using|including|incorporating|plus)\s+[a-z0-9\-\s]{{0,15}}\b{re.escape(obj)}\b",
            text_low,
        )
    )


def _metric_context_num_conflict(premise: str, hypothesis: str, p_units: List[Tuple[str, str]], h_units: List[Tuple[str, str]]) -> Optional[str]:
    """Check whether missing hypothesis numbers conflict on a shared metric/unit/percent rather than unstated fields."""
    p_norm = normalize_scientific_text(premise)
    h_norm = normalize_scientific_text(hypothesis)

    p_pcts = set(re.findall(r"(?<![A-Za-z0-9_.\-])\d+(?:\.\d+)?%", p_norm))
    h_pcts = set(re.findall(r"(?<![A-Za-z0-9_.\-])\d+(?:\.\d+)?%", h_norm))
    if p_pcts and h_pcts and (h_pcts - p_pcts):
        return f"Claim percentage(s) {sorted(h_pcts - p_pcts)} contradict premise percentage(s) {sorted(p_pcts)}."

    # Named numerical context anchors (both sides have numbers adjacent to same anchor keyword)
    num_pat = r"(?<![A-Za-z0-9_.\-])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])"
    anchor_words = (
        "bleu", "bleu-4", "wer", "rouge", "f1", "accuracy", "precision", "recall",
        "epoch", "epochs", "layer", "layers", "head", "heads", "batch",
        "patient", "patients", "hospital", "hospitals", "plot", "plots",
        "dataset", "crop", "crops", "fold", "folds", "fps", "altitude",
        "learning rate", "rate", "size", "ram", "memory", "gpu",
    )

    def _anchored_nums(txt: str, unit_map_pairs: List[Tuple[str, str]]) -> Dict[str, Dict[str, Set[str]]]:
        """Collect numbers near metric anchors tagged by unit, skipping structural labels like 'step 1' or 'Table 1'."""
        unit_lookup: Dict[str, str] = {}
        for v, u in unit_map_pairs:
            unit_lookup[v] = u
        out: Dict[str, Dict[str, Set[str]]] = {}
        # Mask structural ordinal identifiers so step/table/figure indices never act as metric counts
        low = re.sub(r"\b(?:step|table|fig\.?|figure|section|chapter|eq\.?|equation)\s+\d+[a-z0-9]*\b", " ", txt.lower())
        for anc in anchor_words:
            for am in re.finditer(rf"\b{re.escape(anc)}\b", low):
                win_start = max(0, am.start() - 32)
                win_end = min(len(low), am.end() + 32)
                win = low[win_start:win_end]
                stem = anc.rstrip("s") if len(anc) > 3 and anc.endswith("s") else anc
                for nv in re.findall(num_pat, win):
                    u_tag = unit_lookup.get(nv, "bare")
                    out.setdefault(stem, {}).setdefault(u_tag, set()).add(nv)
        return out

    p_anc = _anchored_nums(p_norm, p_units)
    h_anc = _anchored_nums(h_norm, h_units)
    for stem, h_by_unit in h_anc.items():
        if stem not in p_anc:
            continue
        for u_tag, h_vals in h_by_unit.items():
            # Compare only within matching unit kind (never mix e.g. '4 GB' with '4000 MB')
            p_vals = p_anc[stem].get(u_tag)
            if p_vals and (h_vals - p_vals):
                return f"Claim numerical figure(s) {sorted(h_vals - p_vals)} for '{stem}' conflict with premise value(s) {sorted(p_vals)}."
    return None


def _detect_antonym_conflict(premise: str, hypothesis: str) -> Optional[str]:
    p_low = normalize_scientific_text(premise).lower()
    h_low = normalize_scientific_text(hypothesis).lower()

    comp_rev = _detect_comparative_role_reversal(premise, hypothesis)
    if comp_rev:
        return comp_rev

    p_words = set(re.findall(r"[a-z\-]{2,}", p_low))
    h_words = set(re.findall(r"[a-z\-]{2,}", h_low))
    # Treat mitigation ONLY when it mitigates a problem (and NOT when metric performance drops)
    p_mitigated = (
        (_MITIGATION_WITH_PROBLEM_RE.sub(" ", p_low) != p_low or _INTRANSITIVE_PROBLEM_MITIGATION_RE.sub(" ", p_low) != p_low)
        and not _NEGATIVE_METRIC_OUTCOME_RE.search(p_low)
    )
    h_mitigated = (
        (_MITIGATION_WITH_PROBLEM_RE.sub(" ", h_low) != h_low or _INTRANSITIVE_PROBLEM_MITIGATION_RE.sub(" ", h_low) != h_low)
        and not _NEGATIVE_METRIC_OUTCOME_RE.search(h_low)
    )

    for left_set, right_set in _ANTONYM_PAIRS:
        p_has_l = bool(p_words & left_set)
        p_has_r = bool(p_words & right_set)
        h_has_l = bool(h_words & left_set)
        h_has_r = bool(h_words & right_set)
        if (left_set & {"improve", "increase"} and right_set & {"decrease", "drop"}) and (p_mitigated or h_mitigated):
            continue
        if (p_has_l and not p_has_r and h_has_r and not h_has_l) or (
            p_has_r and not p_has_l and h_has_l and not h_has_r
        ):
            if "without" in right_set or "no" in right_set:
                abs_match = False
                for text_a, text_b in ((p_low, h_low), (h_low, p_low)):
                    for m in re.finditer(r"\b(?:without|lacks|lack of|no)\s+([a-z0-9\-]{2,})\b", text_a):
                        obj = m.group(1)
                        if obj in _STOP_WORDS or _is_ablation_contrast(text_a, obj):
                            continue
                        if re.search(rf"\b{re.escape(obj)}\b", text_b) and not re.search(rf"\b(?:without|lacks|lack of|no|not)\s+[a-z0-9\-\s]{{0,12}}\b{re.escape(obj)}\b", text_b):
                            abs_match = True
                if not abs_match:
                    continue
            return "Antonym or negation direction conflict detected between premise and hypothesis."
    return None


def _best_focus_sentence(premise: str, hypothesis: str) -> Optional[str]:
    """Return the premise sentence most aligned to hypothesis, preferring polarity-bearing result sentences on close ties."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", normalize_scientific_text(premise)) if len(s.strip()) >= 20]
    if len(sents) <= 1:
        return None
    h_terms = _extract_prose_terms(hypothesis) | _extract_identifiers(hypothesis)
    if not h_terms:
        return None
    scored: List[Tuple[int, int, str]] = []
    for s in sents:
        s_terms = _extract_prose_terms(s) | _extract_identifiers(s)
        hits = len(h_terms & s_terms)
        if hits >= 2:
            s_pos, s_neg, _ = _polarity_flags(s)
            has_pol = 1 if (s_pos or s_neg) else 0
            scored.append((hits, has_pol, s))
    if not scored:
        return None
    # Prefer an outcome/polarity-bearing sentence when within 1 overlapping token of a neutral setup sentence
    scored.sort(key=lambda x: (x[0] + x[1] * 1, x[1]), reverse=True)
    return scored[0][2]


def _score_semantic_structural_pair(
    premise: str,
    hypothesis: str,
    thresholds: NLIThresholdConfig = DEFAULT_NLI_THRESHOLDS,
) -> NLIScoreResult:
    """Offline deterministic semantic-structural NLI scorer returning 3-way scores."""
    p_clean = normalize_scientific_text(premise)
    h_clean = normalize_scientific_text(hypothesis)
    if not p_clean or not h_clean:
        return NLIScoreResult(
            label="neutral",
            entailment_score=0.0,
            contradiction_score=0.0,
            neutral_score=1.0,
            evidence_reason="Empty premise or hypothesis cannot establish entailment.",
        )

    p_low = re.sub(r"\b(?:removes?|eliminates?)\s+the\s+need\s+for\b", "does not require", p_clean.lower())
    h_low = re.sub(r"\b(?:removes?|eliminates?)\s+the\s+need\s+for\b", "does not require", h_clean.lower())

    # 1. Composite technical identifier check (keep opaque so substring like 'Gloss' inside 'Sign2(Gloss+Text)' never leaks)
    p_ids = _extract_identifiers(p_clean)
    h_ids = _extract_identifiers(h_clean)
    if h_ids:
        missing_ids = [hid for hid in h_ids if hid not in p_ids and any(ch in hid for ch in ("+", "(", ")", "/", "="))]
        if missing_ids:
            return NLIScoreResult(
                label="neutral",
                entailment_score=0.12,
                contradiction_score=0.08,
                neutral_score=0.80,
                evidence_reason=f"Technical identifier(s) {sorted(missing_ids)} not present in premise.",
            )

    # 2. Numerical & measurement check (context-scoped so unstated fields are neutral, conflicting metrics contradict)
    p_nums, p_units = _extract_numbers_and_units(p_clean)
    h_nums, h_units = _extract_numbers_and_units(h_clean)

    # Same unit reported with conflicting numerical magnitude => contradiction
    if h_units and p_units:
        p_unit_map: Dict[str, Set[str]] = {}
        for v, u in p_units:
            p_unit_map.setdefault(u, set()).add(v)
        for v, u in h_units:
            if u in p_unit_map and v not in p_unit_map[u]:
                return NLIScoreResult(
                    label="contradiction",
                    entailment_score=0.06,
                    contradiction_score=0.88,
                    neutral_score=0.06,
                    evidence_reason=f"Measurement unit '{u}' value '{v}' conflicts with premise value(s) {sorted(p_unit_map[u])}.",
                )

    if h_nums:
        missing_h_nums = h_nums - p_nums
        if missing_h_nums:
            num_conflict = _metric_context_num_conflict(p_clean, h_clean, p_units, h_units)
            if num_conflict:
                return NLIScoreResult(
                    label="contradiction",
                    entailment_score=0.08,
                    contradiction_score=0.84,
                    neutral_score=0.08,
                    evidence_reason=num_conflict,
                )
            return NLIScoreResult(
                label="neutral",
                entailment_score=0.15,
                contradiction_score=0.12,
                neutral_score=0.73,
                evidence_reason=f"Claim number(s) {sorted(missing_h_nums)} are not verified in premise.",
            )

    # 3. Check hedged/untested premise, partial-elimination overclaim, or problem-only without remedy
    p_untested = any(c in p_low for c in _UNTESTED_HEDGE_CUES)
    h_untested = any(c in h_low for c in _UNTESTED_HEDGE_CUES)
    if p_untested and not h_untested:
        return NLIScoreResult(
            label="neutral",
            entailment_score=0.18,
            contradiction_score=0.15,
            neutral_score=0.67,
            evidence_reason="Premise expresses untested/hedged statement rather than demonstrated factual support.",
        )

    h_elim = any(c in h_low for c in _COMPLETE_ELIMINATION_CUES)
    p_elim = any(c in p_low for c in _COMPLETE_ELIMINATION_CUES)
    p_partial = any(re.search(rf"\b{re.escape(c)}\b", p_low) for c in _PARTIAL_MITIGATION_CUES)
    if h_elim and not p_elim and p_partial:
        return NLIScoreResult(
            label="neutral",
            entailment_score=0.22,
            contradiction_score=0.20,
            neutral_score=0.58,
            evidence_reason="Premise reports partial reduction/improvement rather than complete elimination.",
        )

    # Evaluate comparative swaps & polarity on both whole premise and best-aligned focus sentence
    focus_sent = _best_focus_sentence(p_clean, h_clean)
    p_eval_for_pol = focus_sent or p_clean

    p_pos, p_neg, _ = _polarity_flags(p_eval_for_pol)
    h_pos, h_neg, _ = _polarity_flags(h_clean)

    ant_reason = _detect_antonym_conflict(p_clean, h_clean)
    if ant_reason:
        return NLIScoreResult(
            label="contradiction",
            entailment_score=0.07,
            contradiction_score=0.81,
            neutral_score=0.12,
            evidence_reason=ant_reason,
        )

    # Problem mentioned in premise without remedy demonstrated when hypothesis asserts a remedy
    h_words = set(re.findall(r"[a-z]+", h_low))
    p_words = set(re.findall(r"[a-z]+", p_low))
    if (h_words & _REMEDY_VERBS) and not (p_words & _REMEDY_VERBS) and (p_neg or not p_pos):
        # Exception: "without need" mapped to "does not require" handles negated-requirement paraphrases cleanly
        if "does not require" not in h_low:
            return NLIScoreResult(
                label="neutral",
                entailment_score=0.14,
                contradiction_score=0.18,
                neutral_score=0.68,
                evidence_reason="Premise states a problem without demonstrating the hypothesized remedy.",
            )

    # 4. Polarity conflict check (using focus sentence so earlier positive sentences don't mask localized drops)
    if (h_pos and p_neg and not p_pos) or (h_neg and p_pos and not p_neg):
        return NLIScoreResult(
            label="contradiction",
            entailment_score=0.06,
            contradiction_score=0.86,
            neutral_score=0.08,
            evidence_reason="Polarity conflict between premise and hypothesis.",
        )

    # 5. Propositional concept recall + TF-IDF semantic similarity
    p_terms = _extract_prose_terms(p_clean) | p_ids
    h_terms = _extract_prose_terms(h_clean) | h_ids
    generic_norm = {_normalize_lemma(g) for g in _GENERIC_DOMAIN_TOKENS}
    p_non_generic = {t for t in p_terms if t not in generic_norm}
    h_non_generic = {t for t in h_terms if t not in generic_norm}

    if not h_terms:
        return NLIScoreResult(
            label="neutral",
            entailment_score=0.10,
            contradiction_score=0.05,
            neutral_score=0.85,
            evidence_reason="Hypothesis lacks verifiable content propositions.",
        )

    matched_terms = h_terms & p_terms
    recall = len(matched_terms) / max(1, len(h_terms))
    matched_specific = h_non_generic & p_terms
    spec_recall = (
        len(matched_specific) / len(h_non_generic)
        if h_non_generic
        else recall
    )

    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([p_clean, h_clean])
        tfidf_sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
    except Exception:
        tfidf_sim = 0.0

    # Require strong specific concept coverage so added unsubstantiated clauses are not marked entailed
    missing_specific = h_non_generic - p_terms
    if (len(h_non_generic) >= 2 and spec_recall < 0.60) or (
        len(h_non_generic) >= 4 and len(missing_specific) >= 2 and spec_recall < 0.72
    ):
        ent = round(min(0.45, 0.35 * spec_recall + 0.25 * tfidf_sim), 3)
        neu = round(max(0.45, 1.0 - ent - 0.08), 3)
        return NLIScoreResult(
            label="neutral",
            entailment_score=ent,
            contradiction_score=0.08,
            neutral_score=neu,
            evidence_reason="Hypothesis introduces specific propositions not established by the premise.",
        )

    # Weighted semantic entailment estimate (uncalibrated)
    raw_ent = max(
        0.0,
        min(
            0.96,
            0.50 * spec_recall + 0.30 * recall + 0.20 * min(1.0, tfidf_sim * 1.25),
        ),
    )
    if p_pos and h_pos:
        raw_ent = min(0.96, raw_ent + 0.08)

    contradiction = round(0.05 if p_pos == h_pos else 0.14, 3)
    entailment = round(raw_ent, 3)
    neutral = round(max(0.0, 1.0 - entailment - contradiction), 3)

    if (
        entailment >= thresholds.entailment_min_score
        and contradiction <= thresholds.entailment_max_contradiction
    ):
        return NLIScoreResult(
            label="entailment",
            entailment_score=entailment,
            contradiction_score=contradiction,
            neutral_score=neutral,
            evidence_reason="Premise propositions, polarity, entities, and numbers align with hypothesis.",
        )

    return NLIScoreResult(
        label="neutral",
        entailment_score=entailment,
        contradiction_score=contradiction,
        neutral_score=max(neutral, 0.45),
        evidence_reason="Insufficient propositional coverage in premise to confirm entailment.",
    )


class NLIVerifier:
    """Thread-safe, cacheable semantic NLI verifier with optional local cross-encoder support."""

    def __init__(
        self,
        mode: Optional[str] = None,
        model_name: Optional[str] = None,
        thresholds: NLIThresholdConfig = DEFAULT_NLI_THRESHOLDS,
        timeout_seconds: Optional[float] = None,
    ) -> None:
        self.requested_mode = (mode or os.getenv("EGRAV_NLI_MODE", "auto")).strip().lower()
        self.model_name = (model_name or os.getenv("EGRAV_NLI_MODEL", "cross-encoder/nli-deberta-v3-small")).strip()
        self.thresholds = thresholds
        self.timeout_seconds = timeout_seconds or float(os.getenv("EGRAV_NLI_TIMEOUT_SECONDS", "5.0"))
        self.device = _select_device()
        self.available: bool = True
        self.backend: str = "deterministic_semantic_nli"
        self.error_reason: Optional[str] = None
        self._cross_encoder = None
        self._label_map: Dict[int, NLIRelation] = {}
        self._init_backend()

    def _init_backend(self) -> None:
        if self.requested_mode == "unavailable":
            self.available = False
            self.backend = "unavailable"
            self.error_reason = "NLI verifier explicitly marked unavailable via configuration."
            return

        if self.requested_mode == "deterministic":
            self.available = True
            self.backend = "deterministic_semantic_nli"
            return

        # Strict offline safety: only attempt cross-encoder if libraries are installed AND checkpoint exists locally
        has_st = importlib.util.find_spec("sentence_transformers") is not None
        has_tf = importlib.util.find_spec("transformers") is not None
        has_torch = importlib.util.find_spec("torch") is not None
        local_cached = _local_hf_model_cached(self.model_name)

        if self.requested_mode == "cross_encoder" and not (has_st and has_torch):
            self.available = False
            self.backend = "unavailable"
            self.error_reason = (
                "Neural cross-encoder requested but required packages (sentence_transformers / torch) are not installed."
            )
            return

        if self.requested_mode == "cross_encoder" and not local_cached:
            self.available = False
            self.backend = "unavailable"
            self.error_reason = (
                f"Neural cross-encoder model '{self.model_name}' is not present in local cache; offline policy blocks silent download."
            )
            return

        if has_st and has_tf and has_torch and local_cached:
            try:
                from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

                ce = CrossEncoder(
                    self.model_name,
                    device=self.device,
                    automodel_args={"local_files_only": True},
                    tokenizer_args={"local_files_only": True},
                )
                self._cross_encoder = ce
                self.backend = "local_cross_encoder"
                self.available = True
                return
            except Exception as exc:
                if self.requested_mode == "cross_encoder":
                    self.available = False
                    self.backend = "unavailable"
                    self.error_reason = f"Failed to load local cross-encoder '{self.model_name}': {exc}"
                    return

        # Default offline deterministic fallback (no missing-model failure when neural is optional)
        self.available = True
        self.backend = "deterministic_semantic_nli"

    def predict_pair(self, premise: str, hypothesis: str) -> NLIScoreResult:
        if not self.available:
            return NLIScoreResult(
                label="unavailable",
                entailment_score=0.0,
                contradiction_score=0.0,
                neutral_score=1.0,
                model_name=self.model_name,
                backend=self.backend,
                available=False,
                error_reason=self.error_reason or "NLI model unavailable.",
                evidence_reason=self.error_reason or "NLI model unavailable; cannot verify support.",
            )

        if self._cross_encoder is not None:
            def _run_ce() -> NLIScoreResult:
                import numpy as np

                logits = self._cross_encoder.predict([(premise, hypothesis)], apply_softmax=True)
                probs = np.asarray(logits[0], dtype=float)
                id2label = getattr(getattr(self._cross_encoder, "model", None), "config", None)
                label_map = getattr(id2label, "id2label", None) or {0: "contradiction", 1: "entailment", 2: "neutral"}
                scores: Dict[str, float] = {"entailment": 0.0, "contradiction": 0.0, "neutral": 1.0}
                for idx, val in enumerate(probs):
                    raw_lbl = str(label_map.get(idx, idx)).lower()
                    if "contrad" in raw_lbl:
                        scores["contradiction"] = float(val)
                    elif "entail" in raw_lbl:
                        scores["entailment"] = float(val)
                    else:
                        scores["neutral"] = float(val)
                if scores["contradiction"] >= self.thresholds.contradiction_min_score:
                    lbl: NLIRelation = "contradiction"
                elif (
                    scores["entailment"] >= self.thresholds.entailment_min_score
                    and scores["contradiction"] <= self.thresholds.entailment_max_contradiction
                ):
                    lbl = "entailment"
                else:
                    lbl = "neutral"
                return NLIScoreResult(
                    label=lbl,
                    entailment_score=round(scores["entailment"], 3),
                    contradiction_score=round(scores["contradiction"], 3),
                    neutral_score=round(scores["neutral"], 3),
                    model_name=self.model_name,
                    backend=self.backend,
                    available=True,
                )

            with ThreadPoolExecutor(max_workers=1) as pool:
                fut = pool.submit(_run_ce)
                try:
                    return fut.result(timeout=self.timeout_seconds)
                except FutureTimeoutError:
                    return NLIScoreResult(
                        label="error",
                        entailment_score=0.0,
                        contradiction_score=0.0,
                        neutral_score=1.0,
                        model_name=self.model_name,
                        backend=self.backend,
                        available=False,
                        error_reason=f"NLI inference exceeded timeout ({self.timeout_seconds}s).",
                        evidence_reason="NLI inference timed out; treating claim as unverified.",
                    )
                except Exception as exc:
                    return NLIScoreResult(
                        label="error",
                        entailment_score=0.0,
                        contradiction_score=0.0,
                        neutral_score=1.0,
                        model_name=self.model_name,
                        backend=self.backend,
                        available=False,
                        error_reason=f"NLI inference failure: {exc}",
                        evidence_reason="NLI inference error; treating claim as unverified.",
                    )

        try:
            res = _score_semantic_structural_pair(premise, hypothesis, thresholds=self.thresholds)
            res.model_name = "egrav-semantic-nli-v2"
            res.backend = self.backend
            return res
        except Exception as exc:
            return NLIScoreResult(
                label="error",
                entailment_score=0.0,
                contradiction_score=0.0,
                neutral_score=1.0,
                model_name=self.model_name,
                backend=self.backend,
                available=False,
                error_reason=f"NLI scoring failure: {exc}",
                evidence_reason="NLI scoring error; treating claim as unverified.",
            )


_CACHE_LOCK = threading.Lock()
_VERIFIER_CACHE: Dict[Tuple[str, str], NLIVerifier] = {}


def get_nli_verifier(mode: Optional[str] = None, model_name: Optional[str] = None) -> NLIVerifier:
    resolved_mode = (mode or os.getenv("EGRAV_NLI_MODE", "auto")).strip().lower()
    resolved_model = (model_name or os.getenv("EGRAV_NLI_MODEL", "cross-encoder/nli-deberta-v3-small")).strip()
    key = (resolved_mode, resolved_model)
    with _CACHE_LOCK:
        cached = _VERIFIER_CACHE.get(key)
        if cached is None:
            cached = NLIVerifier(mode=resolved_mode, model_name=resolved_model)
            _VERIFIER_CACHE[key] = cached
        return cached


def clear_nli_cache() -> None:
    with _CACHE_LOCK:
        _VERIFIER_CACHE.clear()


def score_claim_passage(
    premise: str,
    hypothesis: str,
    verifier: Optional[NLIVerifier] = None,
) -> NLIScoreResult:
    """Evaluate semantic relation between an evidence passage (premise) and claim/clause (hypothesis)."""
    v = verifier or get_nli_verifier()
    return v.predict_pair(premise=premise, hypothesis=hypothesis)


def score_passage_entailment(
    gap_text: str,
    passage_text: str,
    semantic_sim: float,
    verifier: Optional[NLIVerifier] = None,
) -> Tuple[NLILabel, float]:
    """Compute NLI / entailment signal between a gap hypothesis and an evidence passage.

    Backwards-compatible with Step 1 gap validator tests while incorporating Step 2 NLI checks.
    """
    p_lower = passage_text.lower()
    gap_tokens = _content_tokens(gap_text)
    psg_tokens = _content_tokens(passage_text)

    lexical_overlap = (
        len(gap_tokens & psg_tokens) / max(1, len(gap_tokens))
        if gap_tokens
        else 0.0
    )

    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([gap_text, passage_text])
        tfidf_sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
    except Exception:
        tfidf_sim = 0.0

    combined_sim = max(0.0, min(1.0, 0.45 * semantic_sim + 0.35 * tfidf_sim + 0.20 * lexical_overlap))

    has_gap_cue = any(cue in p_lower for cue in GAP_CUES)
    solution_hits = sum(1 for tok in SOLUTION_CUES if tok in p_lower)

    if combined_sim >= DEFAULT_NLI_THRESHOLDS.gap_supports_novelty_sim and has_gap_cue and solution_hits <= 1:
        return "supports_novelty", round(min(0.95, combined_sim + 0.15), 3)
    if combined_sim >= DEFAULT_NLI_THRESHOLDS.gap_contradicts_novelty_sim and solution_hits >= 2:
        # Guard against claiming novelty-contradiction if semantic similarity has zero non-generic overlap
        v = verifier or get_nli_verifier()
        if v.available and v.backend == "local_cross_encoder":
            nli_res = v.predict_pair(passage_text, gap_text)
            if nli_res.label == "neutral" and nli_res.entailment_score < 0.25:
                return "neutral", round(combined_sim, 3)
        return "contradicts_novelty", round(min(0.96, combined_sim + 0.18), 3)
    if combined_sim >= DEFAULT_NLI_THRESHOLDS.gap_partial_sim and solution_hits >= 1:
        return "partially_entails", round(min(0.90, combined_sim + 0.10), 3)
    return "neutral", round(combined_sim, 3)
