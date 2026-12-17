from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

from app.agents.state import EGRAVState
from app.config import settings
from app.llm.client import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMProviderError,
    llm_log_context,
    mask_sensitive_text,
)
from app.nlp.nli import (
    _NEGATIVE_METRIC_OUTCOME_RE,
    _best_focus_sentence,
    _extract_numbers_and_units,
    _is_ablation_contrast,
    _metric_context_num_conflict,
    NLIScoreResult,
    NLIVerifier,
    get_nli_verifier,
    normalize_scientific_text,
)
from app.retrieval.pdf_parser import verify_quote_against_passages
from app.schemas import (
    AttributedItem,
    AttributionType,
    ClaimNLISummary,
    ClaimSupportStatus,
    ClauseAssessment,
    EvidenceClaim,
    FailedPaperAnalysis,
    MissingInfoStatus,
    NLIRelation,
    PaperExtraction,
    PaperRecord,
    Passage,
    PassageEvidenceAssessment,
    ProvenanceRef,
    QuoteVerification,
    SemanticClaimOutcome,
)

logger = logging.getLogger("egrav.analysis")
NOT_REPORTED = "Not reported in available text"

MAX_BATCH_CHARS = 16_000

SECTION_PRIORITY: Dict[str, int] = {
    "Experimental Results": 0,
    "Results": 0,
    "Experiments": 0,
    "Experimental Setup": 0,
    "Datasets": 0,
    "Limitations": 1,
    "Future Work": 1,
    "Conclusion": 1,
    "Discussion": 1,
    "Methodology": 2,
    "Abstract": 2,
    "Introduction": 4,
    "Related Work": 5,
    "Background": 5,
    "Acknowledgements": 7,
}


def _passage_num(passage_id: str) -> int:
    m = re.search(r"_S(\d+)$", passage_id or "")
    return int(m.group(1)) if m else 10**9


def _passage_sort_key(psg: Passage) -> Tuple[int, int, str]:
    # Tables and Experimental Results/Limitations stay prioritized while maintaining natural numeric order
    sec_prio = 0 if psg.block_type == "table" else SECTION_PRIORITY.get(psg.section, 3)
    return (sec_prio, _passage_num(psg.passage_id), psg.passage_id)


def _scope_label_for_paper(paper: PaperRecord) -> str:
    if paper.access_type == "full_text_pdf":
        if paper.extraction_complete is False and paper.truncation_reason:
            return f"Partial-text PDF analysis ({paper.truncation_reason})"
        return "Full-text PDF analysis"
    if paper.access_type == "partial_text":
        if paper.truncation_reason:
            return f"Partial-text PDF analysis ({paper.truncation_reason})"
        return "Partial-text PDF analysis"
    return "Abstract-only analysis (full text unavailable)"


def _format_passage_line(psg: Passage) -> str:
    page_tag = ""
    if psg.page_number:
        page_tag = (
            f" | p.{psg.page_number}-{psg.page_end}"
            if psg.page_end and psg.page_end != psg.page_number
            else f" | p.{psg.page_number}"
        )
    type_tag = f" | {psg.block_type}" if psg.block_type != "narrative" else ""
    src_tag = " | OCR" if psg.extraction_source == "ocr" else ""
    return f"[{psg.passage_id} | {psg.section}{page_tag}{type_tag}{src_tag}] {psg.text}"


def _build_paper_batches(
    paper: PaperRecord,
    max_batch_chars: int = MAX_BATCH_CHARS,
) -> List[str]:
    """Build section-aware, natural-ordered passage batches covering the complete accessible document."""
    usable = [p for p in paper.passages if p.block_type != "diagram_ocr"]
    if not usable:
        usable = list(paper.passages)

    usable_natural = sorted(usable, key=lambda p: (_passage_num(p.passage_id), p.passage_id))
    scope_label = _scope_label_for_paper(paper)
    header_lines = [
        f"Title: {paper.title}",
        f"Year: {paper.year or 'Unknown'} | Venue: {paper.venue or 'Unknown'} | Scope: {scope_label}",
        "Passages:",
    ]
    header = "\n".join(header_lines) + "\n"

    all_lines = [_format_passage_line(p) for p in usable_natural]
    if len(header) + sum(len(ln) + 1 for ln in all_lines) <= max_batch_chars:
        return [header + "\n".join(all_lines)]

    # For long documents, group into priority-ordered sections while preserving natural numeric order inside each group
    early_sections = {"Abstract", "Introduction", "Related Work", "Background", "Methodology", "Datasets"}
    late_sections = {
        "Experimental Setup", "Experiments", "Experimental Results", "Results",
        "Discussion", "Limitations", "Future Work", "Conclusion",
    }

    batch_groups: List[List[Passage]] = [
        [p for p in usable_natural if p.block_type != "table" and p.section in early_sections],
        [
            p
            for p in usable_natural
            if p.block_type == "table" or p.section in late_sections or (p.section not in early_sections)
        ],
    ]
    # Keep non-empty groups and split any oversized group cleanly into <= max_batch_chars chunks
    contexts: List[str] = []
    for grp in batch_groups:
        if not grp:
            continue
        cur_lines: List[str] = []
        cur_chars = len(header)
        for p in grp:
            ln = _format_passage_line(p)
            if cur_lines and cur_chars + len(ln) + 1 > max_batch_chars:
                contexts.append(header + "\n".join(cur_lines))
                cur_lines = [ln]
                cur_chars = len(header) + len(ln) + 1
            else:
                cur_lines.append(ln)
                cur_chars += len(ln) + 1
        if cur_lines:
            contexts.append(header + "\n".join(cur_lines))

    return contexts or [header]


def _format_paper_passages(paper: PaperRecord, max_passages: int | None = None) -> str:
    """Format paper passages in section-aware priority & natural numeric order without truncating results."""
    usable = [p for p in paper.passages if p.block_type != "diagram_ocr"]
    if not usable:
        usable = list(paper.passages)
    ordered = sorted(usable, key=_passage_sort_key)
    if max_passages is not None:
        ordered = ordered[:max_passages]

    lines = [
        f"Title: {paper.title}",
        f"Year: {paper.year or 'Unknown'} | Venue: {paper.venue or 'Unknown'} | Scope: {_scope_label_for_paper(paper)}",
        "Passages:",
    ]
    for psg in ordered:
        lines.append(_format_passage_line(psg))
    return "\n".join(lines)


def _normalize_list(raw: object) -> List[str]:
    if not isinstance(raw, list):
        return [NOT_REPORTED]
    cleaned = [str(x).strip() for x in raw if str(x).strip()]
    return cleaned if cleaned else [NOT_REPORTED]


_QUOTED_RESULT_CUES = (
    "studies show",
    "studies showed",
    "previous studies",
    "prior studies",
    "prior work",
    "existing systems",
    "literature",
    "et al.",
    "ranging from",
    "reported accuracies",
    "other researchers",
    "surveyed",
    "according to",
    "camgoz et al.",
    "koller et al.",
)

_OWN_EXPERIMENT_CUES = (
    "our model",
    "our proposed",
    "our approach",
    "our method",
    "our framework",
    "our implementation",
    "our results",
    "our sign",
    "our network",
    "our networks",
    "we achieved",
    "we obtained",
    "we trained",
    "we evaluated",
    "we tested",
    "we report",
    "we introduce",
    "we propose",
    "in our experiments",
    "this study achieves",
    "the proposed",
)

_COMPARATIVE_BASELINE_CUES = (
    "et al.",
    "outperform",
    "outperforms",
    "surpass",
    "baseline",
    "previous",
    "prior",
    "original work",
    "state-of-the-art",
    "compared to",
    "over [",
)

_CITED_SECTIONS = {"Introduction", "Related Work", "Background"}
_OWN_RESULT_SECTIONS = {"Experimental Results", "Experiments", "Results", "Experimental Setup", "Conclusion", "Discussion"}


def _has_comparative_citation_cue(text: str) -> bool:
    low = (text or "").lower()
    return any(cue in low for cue in _COMPARATIVE_BASELINE_CUES) or bool(re.search(r"\[\d+\]", text or ""))


def _infer_result_attribution(
    text: str,
    paper_type: str,
    source_section: Optional[str] = None,
    explicit_attr: Optional[str] = None,
) -> AttributionType:
    if explicit_attr in {"own_finding", "cited_literature", "comparative_benchmark"}:
        return explicit_attr  # type: ignore[return-value]
    low = (text or "").lower()
    has_own = any(cue in low for cue in _OWN_EXPERIMENT_CUES)
    has_quote = any(cue in low for cue in _QUOTED_RESULT_CUES)

    if source_section in _CITED_SECTIONS and not has_own:
        return "cited_literature"
    if has_own:
        return "comparative_benchmark" if _has_comparative_citation_cue(text) else "own_finding"
    if has_quote:
        return "cited_literature"
    if source_section in _OWN_RESULT_SECTIONS:
        return "comparative_benchmark" if _has_comparative_citation_cue(text) else "own_finding"
    if paper_type == "survey_or_review":
        return "cited_literature"
    if paper_type == "empirical_study":
        return "own_finding"
    return "unclear"


def classify_own_vs_quoted_results(
    paper_type: str,
    raw_own: object,
    raw_quoted: object,
    paper_text_hint: str = "",
    source_sections: Optional[Dict[str, str]] = None,
) -> tuple[str, List[str], List[str]]:
    """Separate experimental results produced by the paper from figures quoted from other studies."""
    valid_types = {"empirical_study", "survey_or_review", "theoretical_or_framework", "unclear"}
    ptype = paper_type if paper_type in valid_types else "unclear"
    hint_low = paper_text_hint.lower()
    has_empirical_hint = any(
        k in hint_low for k in ("we evaluate", "we propose", "we introduce", "our implementation", "our experiments", "our model")
    )
    if ptype == "unclear" and any(
        k in hint_low for k in ("comprehensive review", "survey", "literature review", "this paper studies the role")
    ) and not has_empirical_hint:
        ptype = "survey_or_review"
    elif ptype == "survey_or_review" and has_empirical_hint and isinstance(raw_own, list) and any(
        any(cue in str(it).lower() for cue in _OWN_EXPERIMENT_CUES) for it in raw_own
    ):
        # Hybrid empirical + comparative benchmark papers (e.g. P2) must not lose own benchmark runs
        ptype = "empirical_study"

    own_list: List[str] = []
    quoted_list: List[str] = []
    sec_map = source_sections or {}

    if isinstance(raw_quoted, list):
        for item in raw_quoted:
            s = str(item.get("text") if isinstance(item, dict) else item).strip()
            if s and s != NOT_REPORTED and s not in quoted_list:
                quoted_list.append(s)

    if isinstance(raw_own, list):
        for item in raw_own:
            s = str(item.get("text") if isinstance(item, dict) else item).strip()
            if not s or s == NOT_REPORTED:
                continue
            src_sec = sec_map.get(s) or (item.get("section") if isinstance(item, dict) else None)
            attr = _infer_result_attribution(s, ptype, source_section=src_sec)
            if attr == "cited_literature":
                if s not in quoted_list:
                    quoted_list.append(s)
            else:
                if s not in own_list:
                    own_list.append(s)

    return ptype, own_list, quoted_list


def _build_provenance_refs(
    paper_id: str,
    raw_pids: List[str],
    passage_map: Dict[str, Passage],
    invalid_ids: Optional[List[str]] = None,
) -> List[ProvenanceRef]:
    refs: List[ProvenanceRef] = []
    seen: Set[str] = set()
    for pid in raw_pids:
        if pid in seen:
            continue
        seen.add(pid)
        psg = passage_map.get(pid)
        if psg is not None:
            refs.append(
                ProvenanceRef(
                    paper_id=paper_id,
                    passage_id=psg.passage_id,
                    page_number=psg.page_number,
                    section=psg.section,
                    block_type=psg.block_type,
                    valid=True,
                )
            )
    for bad_pid in invalid_ids or []:
        if bad_pid and bad_pid not in seen:
            seen.add(bad_pid)
            refs.append(
                ProvenanceRef(
                    paper_id=paper_id,
                    passage_id=bad_pid,
                    valid=False,
                )
            )
    return refs


_POS_POLARITY_CUES = (
    "outperform",
    "outperforms",
    "outperformed",
    "outperforming",
    "superior",
    "improves",
    "improve",
    "improved",
    "improving",
    "better than",
    "higher than",
    "exceeds",
    "surpasses",
    "surpass",
    "gains",
    "boost",
    "boosts",
    "boosted",
    "boosting",
    "enhance",
    "enhances",
    "enhanced",
    "robust to",
    "invariant to",
    "resolves",
    "mitigates",
    "achieve",
    "achieves",
    "achieved",
)

_NEG_POLARITY_CUES = (
    "inferior",
    "degrades",
    "degrade",
    "degraded",
    "degradation",
    "worse than",
    "lower than",
    "fails to",
    "fail to",
    "failed to",
    "cannot",
    "unable to",
    "lack of",
    "lacks",
    "struggles",
    "drops",
    "underperform",
    "underperforms",
    "does not",
    "do not",
    "did not",
    "not improve",
    "not outperform",
    "no improvement",
    "insufficient",
    "hurt",
    "hurts",
)

_POS_RESULT_BENCHMARK_CUES = (
    "achieves",
    "achieved",
    "reaches",
    "reached",
    "obtains",
    "obtained",
    "state-of-the-art",
    "best recognition",
    "best performance",
)

_CLAIM_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "using", "based",
    "their", "have", "been", "were", "which", "more", "than", "model", "models",
    "paper", "study", "studies", "approach", "approaches", "method", "methods",
    "results", "result", "data", "dataset", "datasets", "only", "also", "such",
    "when", "where", "while", "both", "each", "over", "under", "between", "through",
    "without", "however", "these", "those", "there", "they", "them", "what", "would",
    "could", "should", "very", "much", "many", "most", "some", "other", "another",
    "different", "various", "several", "used", "uses", "show", "shows", "showed",
    "shown", "report", "reports", "reported", "achieve", "achieves", "achieved",
    "obtain", "obtains", "obtained", "propose", "proposes", "proposed", "present",
    "presents", "presented", "work", "works", "across", "tasks", "task", "system",
    "systems", "performance", "evaluation", "evaluated", "research", "all", "high",
    "low", "large", "small", "well", "provide", "provides", "provided",
}

_GENERIC_DOMAIN_TOKENS = {
    "sign", "language", "training", "trained", "learning", "network", "networks",
    "neural", "deep", "image", "images", "video", "videos", "text", "feature",
    "features", "detection", "recognition", "classification", "translation",
    "disease", "crop", "accuracy", "error", "benchmark", "benchmarks", "testing",
}

_SHORT_UPPER_TECH_STOP = {
    "IN", "ON", "OF", "TO", "IS", "IT", "AT", "BY", "OR", "AS", "WE", "AN",
    "NO", "SO", "IF", "DO", "UP", "GO", "BE", "HE", "ME", "MY", "OK", "VS",
    "ID", "ET", "AL", "II", "IV", "VI", "IX", "XI",
}


_REMEDY_ACTION_CUES = (
    "removes", "remove", "removing", "removed",
    "eliminates", "eliminate", "eliminating", "eliminated",
    "solves", "solve", "solving", "solved",
    "overcomes", "overcome", "overcoming",
    "prevents", "prevent", "preventing", "prevented",
    "resolves", "resolve", "resolving", "resolved",
    "reduces", "reduce", "reducing", "reduced",
    "lowers", "lower", "lowering", "lowered",
    "cuts", "cut", "cutting",
    "decreases", "decrease", "decreasing", "decreased",
    "lessens", "lessen", "lessening", "lessened",
    "mitigates", "mitigate", "mitigating", "mitigated",
    "alleviates", "alleviate", "alleviating", "alleviated",
    "cures", "cure", "fixes", "fix", "restores", "restore",
    "suppresses", "suppress", "avoids", "avoid",
)

_PARTIAL_MITIGATION_CUES = (
    "reduces", "reduce", "reducing", "reduced",
    "lowers", "lower", "lowering", "lowered",
    "cuts", "cut", "cutting",
    "decreases", "decrease", "decreasing", "decreased",
    "lessens", "lessen", "lessening", "lessened",
    "mitigates", "mitigate", "mitigating", "mitigated",
    "alleviates", "alleviate", "alleviating", "alleviated",
    "lessens", "lessen", "decreases", "decrease", "decreasing",
    "improves", "improve", "improving", "improved",
    "helps", "partially", "modestly",
)

_COMPLETE_ELIMINATION_CUES = (
    "completely", "totally", "entirely", "fully",
    "eliminates", "eliminate", "eliminated", "eliminating",
    "eradicating", "eradicates", "eradicate",
    "zero ", "100%",
)

_UNTESTED_OR_OPEN_CUES = (
    "remains open", "remains an open", "remains unaddressed", "remains unexplored",
    "not tested", "not evaluated", "not measured", "without testing", "without evaluating",
    "untested", "unverified", "future work", "left for future",
)


def _is_composite_tech_identifier(raw_tok: str) -> bool:
    """Detect composite model/identifier tokens like 'Sign2(Gloss+Text)', 'CNN+CTC', 'F14', 'ResNet50'."""
    t = raw_tok.strip(".,;:!?\"'")
    if not t:
        return False
    # Strip balanced outer parens like "(PHOENIX14T)" before checking internal structure
    while len(t) >= 2 and t.startswith("(") and t.endswith(")"):
        t = t[1:-1]
    if any(ch in t for ch in ("+", "/", "(", ")", "=", "[", "]")):
        return True
    # Letter+digit fusion (e.g. 'Sign2', 'F14', 'ResNet50') except allowed short 2-char tokens like 'F1', '2D', '3D'
    if re.search(r"[A-Za-z]\d|\d[A-Za-z]", t) and len(t) >= 3:
        return True
    return False


def _extract_prose_words(text: str, min_len: int = 4) -> Set[str]:
    """Extract lowercase prose words while keeping composite technical identifiers opaque."""
    words: Set[str] = set()
    for raw in re.split(r"\s+", text or ""):
        cleaned = raw.strip(".,;:!?\"'")
        while len(cleaned) >= 2 and cleaned.startswith("(") and cleaned.endswith(")"):
            cleaned = cleaned[1:-1]
        if not cleaned or _is_composite_tech_identifier(cleaned):
            continue
        for w in re.findall(rf"[a-z]{{{min_len},}}", cleaned.lower()):
            words.add(w)
    return words


def _extract_identifier_tokens(text: str) -> Set[str]:
    """Extract normalized composite identifiers (e.g., 'sign2(gloss+text)', 'f14') for exact matching."""
    ids: Set[str] = set()
    for raw in re.split(r"\s+", text or ""):
        cleaned = raw.strip(".,;:!?\"'")
        while len(cleaned) >= 2 and cleaned.startswith("(") and cleaned.endswith(")"):
            cleaned = cleaned[1:-1]
        if _is_composite_tech_identifier(cleaned):
            ids.add(cleaned.lower())
    return ids


_MITIGATION_WITH_PROBLEM_RE = re.compile(
    r"\b(?:reduces?|mitigates?|alleviates?|decreases?|lessens?|prevents?|resolves?|solves?|overcomes?|eliminates?|removes?)\s+(?:[a-z0-9\-]+\s+){0,3}?(?:degradation|degrade|error|errors|loss|drift|drops?|failures?|inferiority)\b"
)

_INTRANSITIVE_PROBLEM_MITIGATION_RE = re.compile(
    r"\b(?:degradation|degrade|error|errors|loss|drift|failures?)\s+(?:decreases?|drops?|falls?|declines?|diminishes?|lessens?|subsides?|is\s+(?:reduced|mitigated|alleviated|lessened|resolved))\b"
)


def _extract_polarity(text_low: str) -> Tuple[bool, bool]:
    """Return (has_positive, has_negative) polarity cues while preserving negative metric drops and mixed polarity."""
    norm_low = normalize_scientific_text(text_low).lower()
    norm_low = re.sub(r"\b(?:removes?|eliminates?)\s+the\s+need\s+for\b", "does not require", norm_low)
    norm_low = re.sub(r"\b(?:does|do|did)\s+not\s+(?:require|need)(?:\s+any)?\b", " ", norm_low)
    has_metric_drop = bool(_NEGATIVE_METRIC_OUTCOME_RE.search(norm_low))
    scrubbed_mit = _NEGATIVE_METRIC_OUTCOME_RE.sub(" ", norm_low)
    scrubbed_neg = _MITIGATION_WITH_PROBLEM_RE.sub(" ", norm_low)
    scrubbed_neg = _INTRANSITIVE_PROBLEM_MITIGATION_RE.sub(" ", scrubbed_neg)
    has_mitigated_problem = (
        scrubbed_neg != norm_low
        and _MITIGATION_WITH_PROBLEM_RE.sub(" ", scrubbed_mit) != scrubbed_mit
    )
    neg = has_metric_drop or any(re.search(rf"\b{re.escape(w)}\b", scrubbed_neg) for w in _NEG_POLARITY_CUES)
    scrubbed_pos = _NEGATIVE_METRIC_OUTCOME_RE.sub(" ", norm_low)
    scrubbed_pos = re.sub(
        r"\b(?:not|never|cannot|unable\s+to|did\s+not|does\s+not|do\s+not|fails?\s+to|failed\s+to|no)\s+(?:[a-z]+\s+){0,2}?(?:outperform|improve|surpass|exceed|achieve|gain|boost|enhance|resolve|mitigate|require)[a-z]*\b",
        " ",
        scrubbed_pos,
    )
    pos = has_mitigated_problem or any(
        re.search(rf"\b{re.escape(w)}\b", scrubbed_pos) for w in _POS_POLARITY_CUES
    )
    return pos, neg


def _stem_token_matches(tok: str, psg_toks: Set[str]) -> bool:
    if tok in psg_toks:
        return True
    if len(tok) >= 6:
        pref = tok[:5]
        return any(len(pt) >= 6 and pt[:5] == pref for pt in psg_toks)
    return False


_CLAUSE_PREDICATE_RE = re.compile(
    r"\b(?:"
    r"improv(?:e|es|ed|ing)|increas(?:e|es|ed|ing)|reduc(?:e|es|ed|ing)|decreas(?:e|es|ed|ing)|"
    r"achiev(?:e|es|ed|ing)|outperform(?:s|ed|ing)?|eliminat(?:e|es|ed|ing)|remov(?:e|es|ed|ing)|"
    r"solv(?:e|es|ed|ing)|prevent(?:s|ed|ing)?|enabl(?:e|es|ed|ing)|requir(?:e|es|ed|ing)|"
    r"degrad(?:e|es|ed|ing)|drop(?:s|ped)?|show(?:s|ed|n|ing)?|report(?:s|ed|ing)?|"
    r"obtain(?:s|ed|ing)?|exceed(?:s|ed|ing)?|surpass(?:es|ed|ing)?|mitigat(?:e|es|ed|ing)|"
    r"enhanc(?:e|es|ed|ing)|boost(?:s|ed|ing)?|avoid(?:s|ed|ing)?|lack(?:s|ed)?|fail(?:s|ed|ing)?|"
    r"cut(?:s|ting)?|lower(?:s|ed|ing)?|gain(?:s|ed)?|introduc(?:e|es|ed|ing)|provid(?:e|es|ed|ing)|"
    r"maintain(?:s|ed|ing)?|preserv(?:e|es|ed|ing)|guarante(?:e|es|ed|ing)|stabiliz(?:e|es|ed|ing)|"
    r"doubl(?:e|es|ed|ing)|tripl(?:e|es|ed|ing)|halv(?:e|es|ed|ing)|generaliz(?:e|es|ed|ing)|"
    r"converg(?:e|es|ed|ing)|acceler(?:ate|ates|ated|ating)|operat(?:e|es|ed|ing)|caus(?:e|es|ed|ing)|"
    r"yield(?:s|ed|ing)?|execut(?:e|es|ed|ing)|run(?:s|ning)?|is|are|was|were|has|have|had|can|cannot|does|did|do"
    r")\b",
    re.IGNORECASE,
)


def split_scientific_clauses(claim_txt: str) -> List[str]:
    """Split a compound scientific claim into factual clauses without breaking entities like 'Precision and Recall'."""
    text = (claim_txt or "").strip()
    if not text:
        return []

    # First split on strong structural boundaries (handling leading concessive "Although C1, C2" and "While C1, C2")
    raw_primary = [
        p.strip(" ,;")
        for p in re.split(r";\s+|\s+,\s*(?=\b(?:while|whereas|although)\b)|\s+\b(?:while|whereas)\b\s+", text, flags=re.IGNORECASE)
        if p.strip(" ,;")
    ]
    primary_parts: List[str] = []
    for rp in raw_primary:
        conc_m = re.match(r"^(?:although|while|whereas)\s+(.+?),\s+(.+)$", rp, flags=re.IGNORECASE)
        if conc_m:
            c1, c2 = conc_m.group(1).strip(), conc_m.group(2).strip()
            if (_CLAUSE_PREDICATE_RE.search(c1) and _CLAUSE_PREDICATE_RE.search(c2)) and len(c2.split()) >= 3:
                primary_parts.extend([c1, c2])
                continue
        primary_parts.append(rp)

    clauses: List[str] = []
    for part in primary_parts:
        # Protect inside parentheses e.g. Sign2(Gloss+Text) or (A and B) by checking balanced parens around separator
        and_matches = list(re.finditer(r",?\s+\band\b\s+", part, flags=re.IGNORECASE))
        cut_points: List[Tuple[int, int]] = []
        for m in and_matches:
            # Ignore 'and' inside parentheses
            prefix = part[: m.start()]
            if prefix.count("(") > prefix.count(")"):
                continue
            left = prefix.strip()
            right = part[m.end() :].strip()
            left_has_pred = bool(_CLAUSE_PREDICATE_RE.search(left)) or bool(re.search(r"\d+(?:\.\d+)?%?", left))
            right_has_pred = bool(_CLAUSE_PREDICATE_RE.search(right)) or bool(re.search(r"\d+(?:\.\d+)?%?", right))
            if left_has_pred and right_has_pred and len(right.split()) >= 2:
                cut_points.append((m.start(), m.end()))

        if not cut_points:
            clauses.append(part)
        else:
            last = 0
            for s, e in cut_points:
                seg = part[last:s].strip(" ,;")
                if seg:
                    clauses.append(seg)
                last = e
            tail = part[last:].strip(" ,;")
            if tail:
                clauses.append(tail)

    return clauses or [text]


def _deduplicate_passages(passages: List[Passage]) -> Tuple[List[Passage], int]:
    """Return unique passages by (paper_id, normalized_text) so duplicate copies cannot multiply support."""
    unique: List[Passage] = []
    seen_keys: Set[Tuple[str, str]] = set()
    for p in passages:
        norm_txt = re.sub(r"\s+", " ", (p.text or "").strip().lower())
        key = (p.paper_id, norm_txt)
        if key not in seen_keys:
            seen_keys.add(key)
            unique.append(p)
    return unique, len(seen_keys)


@dataclass
class ClaimSupportEvaluation:
    claim_support_status: ClaimSupportStatus
    semantic_outcome: SemanticClaimOutcome
    support_reason: str
    clause_assessments: List[ClauseAssessment]
    passage_assessments: List[PassageEvidenceAssessment]
    nli_summary: ClaimNLISummary


def _assess_clause_against_single_passage(
    clause_txt: str,
    passage: Passage,
    quote_verified: bool,
    nli_verifier: NLIVerifier,
) -> Tuple[SemanticClaimOutcome, NLIScoreResult, str]:
    """Evaluate one atomic claim clause against one evidence passage using deterministic checks + NLI."""
    combined_source = normalize_scientific_text(passage.text or "")
    combined_low = re.sub(r"\b(?:removes?|eliminates?)\s+the\s+need\s+for\b", "does not require", combined_source.lower())
    clause_clean = normalize_scientific_text(clause_txt)
    clause_low = re.sub(r"\b(?:removes?|eliminates?)\s+the\s+need\s+for\b", "does not require", clause_clean.lower())

    # 1. Numbers and number+unit checks (deterministic ground truth cannot be overridden by NLI)
    claim_nums, unit_pairs = _extract_numbers_and_units(clause_clean)
    psg_nums, psg_unit_pairs = _extract_numbers_and_units(combined_source)
    p_unit_map: Dict[str, Set[str]] = {}
    for v, u_stem in psg_unit_pairs:
        p_unit_map.setdefault(u_stem, set()).add(v)

    # Explicit same-unit conflicting value -> contradiction
    for num_val, u_stem in unit_pairs:
        if u_stem in p_unit_map and num_val not in p_unit_map[u_stem]:
            nli_probe = nli_verifier.predict_pair(combined_source, clause_clean)
            if not nli_probe.available:
                return (
                    "unverified_insufficient_evidence",
                    nli_probe,
                    nli_probe.error_reason or "NLI unavailable and numerical measurement not verified.",
                )
            return (
                "contradicted",
                NLIScoreResult(
                    label="contradiction",
                    entailment_score=min(0.1, nli_probe.entailment_score),
                    contradiction_score=max(0.88, nli_probe.contradiction_score),
                    neutral_score=0.06,
                    model_name=nli_probe.model_name,
                    backend=nli_probe.backend,
                    available=True,
                ),
                f"Measurement '{num_val} {u_stem}' contradicts premise value(s) {sorted(p_unit_map[u_stem])} {u_stem}.",
            )

    missing_nums: List[str] = []
    for n in sorted(claim_nums):
        if not re.search(rf"(?<![A-Za-z0-9_.]){re.escape(n)}(?![A-Za-z0-9_])", combined_source):
            missing_nums.append(n)
    if missing_nums:
        nli_probe = nli_verifier.predict_pair(combined_source, clause_clean)
        if not nli_probe.available:
            return (
                "unverified_insufficient_evidence",
                nli_probe,
                nli_probe.error_reason or "NLI unavailable and numerical figure not verified.",
            )
        num_conflict = _metric_context_num_conflict(combined_source, clause_clean, psg_unit_pairs, unit_pairs)
        if num_conflict or nli_probe.label == "contradiction":
            return (
                "contradicted",
                NLIScoreResult(
                    label="contradiction",
                    entailment_score=min(0.1, nli_probe.entailment_score),
                    contradiction_score=max(0.84, nli_probe.contradiction_score),
                    neutral_score=0.06,
                    model_name=nli_probe.model_name,
                    backend=nli_probe.backend,
                    available=True,
                ),
                num_conflict or f"Quotation exists, but claim numerical figure(s) {missing_nums} conflict with matched passage(s).",
            )
        return (
            "unverified_insufficient_evidence",
            NLIScoreResult(
                label="neutral",
                entailment_score=min(0.25, nli_probe.entailment_score),
                contradiction_score=nli_probe.contradiction_score,
                neutral_score=max(0.65, nli_probe.neutral_score),
                model_name=nli_probe.model_name,
                backend=nli_probe.backend,
                available=True,
            ),
            f"Quotation exists, but claim numerical figure(s) {missing_nums} were not found in matched passage(s).",
        )

    missing_units: List[str] = []
    for num_val, u_stem in unit_pairs:
        if u_stem not in p_unit_map or num_val not in p_unit_map[u_stem]:
            missing_units.append(f"{num_val} {u_stem}")
    if missing_units:
        nli_probe = nli_verifier.predict_pair(combined_source, clause_txt)
        return (
            "unverified_insufficient_evidence",
            nli_probe,
            f"Quotation exists, but claim measurement(s) {missing_units} were not found in matched passage(s).",
        )

    # 2. Named entity/dataset acronyms (len >= 4)
    stop_caps = {
        "Sign", "Language", "Model", "Models", "Transformer", "Transformers", "Table", "Figure",
        "Method", "Dataset", "Results", "However", "Future", "Work", "Therefore", "Moreover",
        "Although", "Because", "Despite", "Overall", "Notably", "Additionally", "Specifically",
        "Furthermore", "These", "This", "Their", "While", "When", "Since", "Both", "Many",
        "Most", "Some", "Such", "With", "From", "Under", "Over", "Across", "During", "After",
        "Before", "Without", "Through", "Accuracy", "Performance", "Precision", "Recall",
        "Latency", "Memory", "Generalization", "Robustness", "Classification", "Recognition",
        "Translation", "Detection", "Evaluation", "Training", "Testing",
    }
    claim_acronyms: Set[str] = set()
    for m in re.finditer(r"\b[A-Z][A-Za-z0-9\-]{3,}\b", clause_txt):
        tok = m.group(0)
        if m.start() == 0 and tok.istitle() and tok.isalpha():
            continue
        claim_acronyms.add(tok)
    missing_entities = [
        tok for tok in sorted(claim_acronyms)
        if tok not in stop_caps and tok.lower() not in combined_low
    ]
    if missing_entities:
        nli_probe = nli_verifier.predict_pair(combined_source, clause_txt)
        return (
            "unverified_insufficient_evidence",
            NLIScoreResult(
                label="neutral" if nli_probe.available else nli_probe.label,
                entailment_score=min(0.25, nli_probe.entailment_score),
                contradiction_score=nli_probe.contradiction_score,
                neutral_score=max(0.65, nli_probe.neutral_score),
                model_name=nli_probe.model_name,
                backend=nli_probe.backend,
                available=nli_probe.available,
                error_reason=nli_probe.error_reason,
            ),
            f"Quotation exists, but claim entity/dataset token(s) {missing_entities} were not found in matched passage(s).",
        )

    # 3. Direct NLI contradiction check first so antonym/direction conflicts (e.g. increased vs decreased latency)
    # are caught as contradicted before problem-vs-remedy heuristics run.
    nli_early = nli_verifier.predict_pair(premise=combined_source, hypothesis=clause_txt)
    if not nli_early.available or nli_early.label in {"unavailable", "error"}:
        return (
            "unverified_insufficient_evidence",
            nli_early,
            nli_early.error_reason or "NLI verifier unavailable; cannot establish semantic support.",
        )

    pos_claim, neg_claim = _extract_polarity(clause_low)
    focus_psg = _best_focus_sentence(combined_source, clause_clean) or combined_source
    pos_psg, neg_psg = _extract_polarity(focus_psg.lower())
    has_pos_benchmark = any(re.search(rf"\b{re.escape(c)}\b", focus_psg.lower()) for c in _POS_RESULT_BENCHMARK_CUES)
    claim_remedy = (
        any(re.search(rf"\b{re.escape(c)}\b", clause_low) for c in _REMEDY_ACTION_CUES)
        and "does not require" not in clause_low
    )
    is_problem_only_remedy = False
    if claim_remedy:
        psg_has_remedy = any(re.search(rf"\b{re.escape(c)}\b", combined_low) for c in _REMEDY_ACTION_CUES)
        psg_has_untested = any(c in combined_low for c in _UNTESTED_OR_OPEN_CUES)
        psg_has_hedged_remedy = bool(
            re.search(
                r"\b(?:could|might|may|potentially|hypothetically)\s+(?:reduce|mitigate|alleviate|improve|solve|resolve|fix|eliminate|prevent)\b",
                combined_low,
            )
        )
        if not psg_has_remedy and (neg_psg or not (pos_psg or has_pos_benchmark)):
            # Only treat as unverified problem-without-remedy if NLI did NOT detect a direct antonym contradiction
            if nli_early.label != "contradiction":
                return (
                    "unverified_insufficient_evidence",
                    nli_early,
                    "Quotation describes a problem or context without demonstrating the claimed remedy or causal resolution.",
                )
            is_problem_only_remedy = True
        if psg_has_untested and (psg_has_hedged_remedy or not has_pos_benchmark):
            return (
                "unverified_insufficient_evidence",
                nli_early,
                "Quotation notes the issue remains open or untested rather than demonstrating the claimed remedy outcome.",
            )
        claim_elim = any(c in clause_low for c in _COMPLETE_ELIMINATION_CUES)
        psg_elim = any(c in combined_low for c in _COMPLETE_ELIMINATION_CUES)
        psg_partial = any(re.search(rf"\b{re.escape(c)}\b", combined_low) for c in _PARTIAL_MITIGATION_CUES)
        if claim_elim and not psg_elim and psg_partial:
            return (
                "unverified_insufficient_evidence",
                nli_early,
                "Quotation supports reduction or improvement, not complete elimination.",
            )

    if nli_early.label == "contradiction":
        return (
            "contradicted",
            nli_early,
            nli_early.evidence_reason or "NLI detected semantic contradiction between passage and claim clause.",
        )

    if (not is_problem_only_remedy) and (
        (pos_claim and neg_psg and not pos_psg)
        or (neg_claim and (pos_psg or has_pos_benchmark) and not neg_psg)
    ):
        reason_pol = (
            "Quotation exists, but matched passage polarity conflicts with positive claim assertion."
            if (pos_claim and neg_psg and not pos_psg)
            else "Quotation exists, but matched passage reports positive outcomes conflicting with negative claim assertion."
        )
        return (
            "contradicted",
            NLIScoreResult(
                label="contradiction",
                entailment_score=0.05,
                contradiction_score=max(0.86, nli_early.contradiction_score),
                neutral_score=0.09,
                model_name=nli_early.model_name,
                backend=nli_early.backend,
                available=True,
            ),
            reason_pol,
        )

    # 4b. Opaque composite technical identifiers + specific non-generic token alignment
    claim_toks = {t for t in _extract_prose_words(clause_txt, min_len=4) if t not in _CLAIM_STOP_WORDS}
    psg_toks = {t for t in _extract_prose_words(combined_source, min_len=4) if t not in _CLAIM_STOP_WORDS}
    psg_identifiers = _extract_identifier_tokens(combined_source)
    claim_identifiers = _extract_identifier_tokens(clause_txt)

    def _matches_psg(tok: str) -> bool:
        return _stem_token_matches(tok, psg_toks) or (tok in psg_identifiers)

    if claim_identifiers and not claim_identifiers.issubset(psg_identifiers):
        missing_ids = sorted(claim_identifiers - psg_identifiers)
        unresolved_ids = [
            cid for cid in missing_ids
            if any(ch in cid for ch in ("+", "(", ")", "/", "="))
            or not all(_matches_psg(part) for part in re.findall(r"[a-z]{4,}", cid))
        ]
        if unresolved_ids:
            return (
                "unverified_insufficient_evidence",
                nli_early,
                f"Quotation exists, but claim technical identifier(s) {unresolved_ids} were not found in matched passage(s).",
            )

    if claim_toks:
        overlap = sum(1 for t in claim_toks if _matches_psg(t))
        if (len(claim_toks) >= 2 and overlap == 0) or (
            len(claim_toks) >= 3 and (overlap / len(claim_toks)) < 0.25
        ):
            return (
                "unverified_insufficient_evidence",
                nli_early,
                "Quotation exists, but claim content lacks sufficient alignment with matched passage.",
            )

        specific_claim_toks = {t for t in claim_toks if t not in _GENERIC_DOMAIN_TOKENS}
        if len(specific_claim_toks) >= 2:
            spec_overlap = sum(1 for t in specific_claim_toks if _matches_psg(t))
            if spec_overlap == 0 or (
                len(specific_claim_toks) >= 4 and (spec_overlap / len(specific_claim_toks)) < 0.25
            ):
                return (
                    "unverified_insufficient_evidence",
                    nli_early,
                    "Quotation exists, but claim shares only generic domain terms without specific alignment to matched passage.",
                )

    if claim_remedy:
        remedy_clause_m = re.search(
            r"(?:adding|incorporating|applying|introducing|using|via|by)\s+([a-z0-9\-\s]{3,45}?)(?=\s+(?:removes?|eliminates?|solves?|overcomes?|reduces?|mitigates?|prevents?|improves?|alleviates?)\b)",
            clause_low,
        )
        if remedy_clause_m:
            interv_toks = {
                t for t in re.findall(r"[a-z]{4,}", remedy_clause_m.group(1))
                if t not in _CLAIM_STOP_WORDS and t not in _GENERIC_DOMAIN_TOKENS
            }
            if interv_toks and sum(1 for t in interv_toks if _matches_psg(t)) == 0:
                return (
                    "unverified_insufficient_evidence",
                    nli_early,
                    "Quotation does not mention the claimed corrective intervention or mechanism.",
                )

    # 5. Negated-absence guard (skip ablation comparisons like "without X ... with X")
    for abs_m in re.finditer(r"\b(?:without|lacks|lack of|no)\s+([a-z0-9\-]{2,})\b", combined_low):
        absent_tok = abs_m.group(1)
        if absent_tok in _CLAIM_STOP_WORDS or _is_ablation_contrast(combined_low, absent_tok):
            continue
        if re.search(rf"\b{re.escape(absent_tok)}\b", clause_low) and not re.search(
            rf"\b(?:without|lacks|lack of|no|not)\s+[a-z0-9\-\s]{{0,15}}\b{re.escape(absent_tok)}\b",
            clause_low,
        ):
            return (
                "contradicted",
                NLIScoreResult(
                    label="contradiction",
                    entailment_score=0.05,
                    contradiction_score=max(0.84, nli_early.contradiction_score),
                    neutral_score=0.11,
                    model_name=nli_early.model_name,
                    backend=nli_early.backend,
                    available=True,
                ),
                f"Quotation exists, but matched passage negates/excludes '{absent_tok}'.",
            )

    # 6. Final NLI entailment gate
    nli_res = nli_early
    if nli_res.label != "entailment":
        return (
            "unverified_insufficient_evidence",
            nli_res,
            nli_res.evidence_reason or "NLI marked passage as neutral / insufficient semantic evidence for clause.",
        )

    if not quote_verified:
        return (
            "unverified_insufficient_evidence",
            nli_res,
            "Passage was not backed by a verified quotation from the source text.",
        )

    return "supported", nli_res, "Quotation verified and NLI + deterministic checks support this clause."


def _assess_claim_support_detailed(
    claim_txt: str,
    matched_psgs: List[Passage],
    verifications: List[QuoteVerification],
    had_passages: bool,
    nli_verifier: Optional[NLIVerifier] = None,
) -> ClaimSupportEvaluation:
    """Clause-level claim verification with NLI integration and conservative per-passage aggregation."""
    verifier = nli_verifier or get_nli_verifier()
    verified_qvs = [
        qv for qv in verifications if qv.verification_status in {"verified_exact", "verified_normalized"}
    ]
    nli_status_default: Literal["available", "unavailable", "error"] = (
        "available" if verifier.available else "unavailable"
    )
    if not had_passages:
        return ClaimSupportEvaluation(
            claim_support_status="unverified_rejected",
            semantic_outcome="unverified_insufficient_evidence",
            support_reason="No source passages available to verify claim.",
            clause_assessments=[],
            passage_assessments=[],
            nli_summary=ClaimNLISummary(
                status=nli_status_default,
                backend=verifier.backend,
                model_name=verifier.model_name,
                error_reason=verifier.error_reason,
            ),
        )
    if not verified_qvs:
        return ClaimSupportEvaluation(
            claim_support_status="unverified_rejected",
            semantic_outcome="unverified_insufficient_evidence",
            support_reason="No verbatim or normalized supporting quotation matched in extracted passages.",
            clause_assessments=[],
            passage_assessments=[
                PassageEvidenceAssessment(
                    paper_id=p.paper_id,
                    passage_id=p.passage_id,
                    section=p.section,
                    page_number=p.page_number,
                    block_type=p.block_type,
                    provenance_valid=True,
                    quote_verified=False,
                    evidence_role="rejected_unverified",
                    reason="No verified quotation anchored to this passage.",
                )
                for p in matched_psgs
            ],
            nli_summary=ClaimNLISummary(
                status=nli_status_default,
                backend=verifier.backend,
                model_name=verifier.model_name,
                error_reason=verifier.error_reason,
            ),
        )

    verified_pids = {qv.matched_passage_id for qv in verified_qvs if qv.matched_passage_id}
    if not matched_psgs:
        return ClaimSupportEvaluation(
            claim_support_status="unverified_rejected",
            semantic_outcome="unverified_insufficient_evidence",
            support_reason="No valid passage objects available to verify claim provenance.",
            clause_assessments=[],
            passage_assessments=[],
            nli_summary=ClaimNLISummary(
                status=nli_status_default,
                backend=verifier.backend,
                model_name=verifier.model_name,
                error_reason=verifier.error_reason,
            ),
        )

    dedup_psgs, dedup_count = _deduplicate_passages(matched_psgs)
    # Put quote-verified passages first so preferred evidence is checked clearly
    eval_psgs = sorted(dedup_psgs, key=lambda p: (0 if p.passage_id in verified_pids else 1))
    clauses = split_scientific_clauses(claim_txt)

    clause_assessments: List[ClauseAssessment] = []
    passage_best: Dict[str, PassageEvidenceAssessment] = {}
    max_ent = 0.0
    max_contra = 0.0
    any_unavailable = False
    any_error = False
    first_err_reason: Optional[str] = verifier.error_reason
    any_conflict_across_passages = False

    for cl in clauses:
        cl_supporting_pids: List[str] = []
        cl_contradicting_pids: List[str] = []
        cl_best_ent = 0.0
        cl_best_contra = 0.0
        cl_best_neu = 0.0
        cl_reasons: List[str] = []
        cl_unavailable = False
        cl_error = False

        for p in eval_psgs:
            is_q_verified = (p.passage_id in verified_pids) if verified_pids else False
            p_outcome, nli_res, p_reason = _assess_clause_against_single_passage(
                clause_txt=cl,
                passage=p,
                quote_verified=is_q_verified,
                nli_verifier=verifier,
            )
            max_ent = max(max_ent, nli_res.entailment_score)
            max_contra = max(max_contra, nli_res.contradiction_score)
            cl_best_ent = max(cl_best_ent, nli_res.entailment_score)
            cl_best_contra = max(cl_best_contra, nli_res.contradiction_score)
            cl_best_neu = max(cl_best_neu, nli_res.neutral_score)

            if nli_res.label == "unavailable" or not verifier.available:
                cl_unavailable = True
                any_unavailable = True
                first_err_reason = first_err_reason or nli_res.error_reason
            elif nli_res.label == "error":
                cl_error = True
                any_error = True
                first_err_reason = first_err_reason or nli_res.error_reason

            if p_outcome == "supported" and is_q_verified:
                cl_supporting_pids.append(p.passage_id)
                role: Literal["direct_support", "contradicting", "contextual", "rejected_unverified"] = "direct_support"
            elif p_outcome == "contradicted":
                cl_contradicting_pids.append(p.passage_id)
                role = "contradicting"
            else:
                role = "contextual" if is_q_verified else "rejected_unverified"
                if p_reason and p_reason not in cl_reasons:
                    cl_reasons.append(p_reason)

            prev = passage_best.get(p.passage_id)
            candidate_pa = PassageEvidenceAssessment(
                paper_id=p.paper_id,
                passage_id=p.passage_id,
                section=p.section,
                page_number=p.page_number,
                block_type=p.block_type,
                provenance_valid=True,
                quote_verified=is_q_verified,
                relation=nli_res.label,
                entailment_score=nli_res.entailment_score,
                contradiction_score=nli_res.contradiction_score,
                neutral_score=nli_res.neutral_score,
                evidence_role=role,
                reason=p_reason,
            )
            if prev is None:
                passage_best[p.passage_id] = candidate_pa
            else:
                # Never hide a contradiction when aggregating across clauses!
                if candidate_pa.evidence_role == "contradicting":
                    passage_best[p.passage_id] = candidate_pa
                elif prev.evidence_role == "rejected_unverified" and candidate_pa.evidence_role != "rejected_unverified":
                    passage_best[p.passage_id] = candidate_pa

        if cl_supporting_pids and cl_contradicting_pids:
            any_conflict_across_passages = True

        if cl_contradicting_pids:
            cl_outcome: SemanticClaimOutcome = "contradicted"
            cl_nli_lbl: NLIRelation = "contradiction"
            cl_reason = (
                "Conflicting evidence across passages: "
                + (cl_reasons[0] if cl_reasons else "contradiction detected.")
                if cl_supporting_pids
                else (
                    passage_best[cl_contradicting_pids[0]].reason
                    or "Matched passage contradicts claim clause."
                )
            )
        elif cl_unavailable:
            cl_outcome = "unverified_insufficient_evidence"
            cl_nli_lbl = "unavailable"
            cl_reason = first_err_reason or "NLI unavailable; clause remains unverified."
        elif cl_error:
            cl_outcome = "unverified_insufficient_evidence"
            cl_nli_lbl = "error"
            cl_reason = first_err_reason or "NLI inference error; clause remains unverified."
        elif cl_supporting_pids:
            cl_outcome = "supported"
            cl_nli_lbl = "entailment"
            cl_reason = "Verified quotation and NLI entailment support this clause."
        else:
            cl_outcome = "unverified_insufficient_evidence"
            cl_nli_lbl = "neutral"
            cl_reason = cl_reasons[0] if cl_reasons else "Insufficient evidence for clause."

        clause_assessments.append(
            ClauseAssessment(
                clause_text=cl,
                outcome=cl_outcome,
                nli_label=cl_nli_lbl,
                entailment_score=round(cl_best_ent, 3),
                contradiction_score=round(cl_best_contra, 3),
                neutral_score=round(cl_best_neu, 3),
                supporting_passage_ids=cl_supporting_pids,
                contradicting_passage_ids=cl_contradicting_pids,
                reason=cl_reason,
            )
        )

    # Also mark any non-deduplicated duplicate passages as rejected/contextual for audit completeness
    dedup_pids = {p.passage_id for p in eval_psgs}
    for p in matched_psgs:
        if p.passage_id not in dedup_pids and p.passage_id not in passage_best:
            passage_best[p.passage_id] = PassageEvidenceAssessment(
                paper_id=p.paper_id,
                passage_id=p.passage_id,
                section=p.section,
                page_number=p.page_number,
                block_type=p.block_type,
                provenance_valid=True,
                quote_verified=p.passage_id in verified_pids,
                relation="neutral",
                evidence_role="contextual",
                reason="Duplicate passage text deduplicated during independent evidence aggregation.",
            )

    passage_assessments = list(passage_best.values())
    if any(pa.evidence_role == "direct_support" for pa in passage_assessments) and any(
        pa.evidence_role == "contradicting" for pa in passage_assessments
    ):
        any_conflict_across_passages = True

    # Conservative multi-clause & multi-passage reconciliation
    outcomes = [ca.outcome for ca in clause_assessments]
    if "contradicted" in outcomes:
        overall_semantic: SemanticClaimOutcome = "contradicted"
        compat_status: ClaimSupportStatus = "quote_verified_claim_unverified"
        first_contra = next(ca for ca in clause_assessments if ca.outcome == "contradicted")
        reason_out = (
            f"Conflicting passages detected (supporting and contradicting evidence): {first_contra.reason}"
            if any_conflict_across_passages
            else first_contra.reason
        )
    elif any_unavailable or any_error:
        overall_semantic = "unverified_insufficient_evidence"
        compat_status = "quote_verified_claim_unverified"
        reason_out = first_err_reason or "NLI verifier failed or is unavailable; claim marked unverified."
    elif all(o == "supported" for o in outcomes):
        overall_semantic = "supported"
        compat_status = "supported"
        reason_out = "Quotation verified and NLI + deterministic checks support all claim clauses."
    elif any(o == "supported" for o in outcomes) and len(clause_assessments) >= 2:
        overall_semantic = "partially_supported"
        compat_status = "quote_verified_claim_unverified"
        unverified_cls = [ca for ca in clause_assessments if ca.outcome != "supported"]
        reason_out = (
            f"Partially supported ({sum(o == 'supported' for o in outcomes)}/{len(outcomes)} clauses): "
            f"{unverified_cls[0].reason}"
        )
    else:
        overall_semantic = "unverified_insufficient_evidence"
        compat_status = "quote_verified_claim_unverified"
        reason_out = clause_assessments[0].reason if clause_assessments else "Insufficient semantic support."

    nli_sum_status: Literal["available", "unavailable", "error"] = (
        "unavailable" if any_unavailable else ("error" if any_error else "available")
    )
    return ClaimSupportEvaluation(
        claim_support_status=compat_status,
        semantic_outcome=overall_semantic,
        support_reason=reason_out,
        clause_assessments=clause_assessments,
        passage_assessments=passage_assessments,
        nli_summary=ClaimNLISummary(
            status=nli_sum_status,
            backend=verifier.backend,
            model_name=verifier.model_name,
            scores_calibrated=False,
            error_reason=first_err_reason,
            max_entailment_score=round(max_ent, 3),
            max_contradiction_score=round(max_contra, 3),
            conflicting_evidence=any_conflict_across_passages,
            deduplicated_source_count=dedup_count,
        ),
    )


def _assess_claim_support(
    claim_txt: str,
    matched_psgs: List[Passage],
    verifications: List[QuoteVerification],
    had_passages: bool,
    nli_verifier: Optional[NLIVerifier] = None,
) -> Tuple[ClaimSupportStatus, str]:
    """Verify claim grounding deterministically without treating quote presence as full semantic proof."""
    res = _assess_claim_support_detailed(
        claim_txt=claim_txt,
        matched_psgs=matched_psgs,
        verifications=verifications,
        had_passages=had_passages,
        nli_verifier=nli_verifier,
    )
    return res.claim_support_status, res.support_reason


def _match_best_passages_for_text(
    item_text: str,
    passages: List[Passage],
    preferred_sections: Optional[Set[str]] = None,
) -> List[Passage]:
    """Deterministically find matching source passage(s) for a string extraction item without blind default fallback."""
    if not passages or not item_text or item_text == NOT_REPORTED:
        return []
    nums = set(re.findall(r"(?<![A-Za-z0-9_.\-])\d+(?:\.\d+)?%?(?![A-Za-z0-9_])", item_text))
    toks = {
        t
        for t in _extract_prose_words(item_text, min_len=3)
        if t not in {"the", "and", "for", "with", "using", "from", "that", "this", "model", "method", "dataset"}
    }
    item_identifiers = _extract_identifier_tokens(item_text)

    short_alpha_tech: Set[str] = set()
    short_alnum_tech: Set[str] = set()
    for raw in re.split(r"\s+", item_text):
        cleaned = raw.strip(".,;:!?\"'()")
        if len(cleaned) != 2:
            continue
        if cleaned.isalpha():
            if cleaned.isupper() and cleaned not in _SHORT_UPPER_TECH_STOP:
                short_alpha_tech.add(cleaned)
        elif any(c.isalpha() for c in cleaned) and any(c.isdigit() for c in cleaned):
            short_alnum_tech.add(cleaned.lower())

    total_token_budget = len(toks) + len(item_identifiers) + len(short_alpha_tech) + len(short_alnum_tech)
    scored: List[Tuple[float, int, Passage]] = []
    for p in passages:
        if p.block_type == "diagram_ocr":
            continue
        p_prose_3 = _extract_prose_words(p.text, min_len=3)
        p_prose_4 = _extract_prose_words(p.text, min_len=4)
        p_identifiers = _extract_identifier_tokens(p.text)
        p_low = p.text.lower()

        num_hits = sum(
            1
            for n in nums
            if re.search(rf"(?<![A-Za-z0-9_.]){re.escape(n.rstrip('%'))}(?![A-Za-z0-9_])", p.text)
        )
        tok_hits = 0
        for t in toks:
            if len(t) == 3:
                if t in p_prose_3:
                    tok_hits += 1
            elif _stem_token_matches(t, p_prose_4) or (t in p_prose_3):
                tok_hits += 1
        id_hits = 0
        for iid in item_identifiers:
            if iid in p_identifiers or re.search(rf"(?<!\w){re.escape(iid)}(?!\w)", p_low):
                id_hits += 1
                tok_hits += 1
        for sat in short_alpha_tech:
            if re.search(rf"(?<![A-Za-z0-9_\-+/]){re.escape(sat)}(?![A-Za-z0-9_\-+/])", p.text):
                tok_hits += 1
        for sal in short_alnum_tech:
            if re.search(rf"(?<![A-Za-z0-9_\-+/]){re.escape(sal)}(?![A-Za-z0-9_\-+/])", p_low):
                tok_hits += 1

        if num_hits == 0 and id_hits == 0 and tok_hits < min(2, max(1, total_token_budget)):
            continue
        sec_bonus = 1.5 if (preferred_sections and p.section in preferred_sections) else 0.0
        tab_bonus = 0.8 if p.block_type == "table" and nums else 0.0
        score = num_hits * 3.0 + id_hits * 2.5 + (tok_hits / max(1, total_token_budget)) * 2.0 + sec_bonus + tab_bonus
        scored.append((score, -_passage_num(p.passage_id), p))
    if not scored:
        return []
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [scored[0][2]]


def _build_attributed_items(
    raw_items: object,
    paper: PaperRecord,
    paper_type: str,
    preferred_sections: Optional[Set[str]] = None,
    is_result_field: bool = False,
) -> List[AttributedItem]:
    passage_map = {p.passage_id: p for p in paper.passages}
    out: List[AttributedItem] = []
    if not isinstance(raw_items, list):
        return out
    for it in raw_items:
        if isinstance(it, dict):
            txt = str(it.get("text") or it.get("claim") or "").strip()
            raw_pids = [str(x).strip() for x in (it.get("passage_ids") or []) if str(x).strip()]
            raw_quotes = [str(q).strip() for q in (it.get("evidence_quotes") or []) if str(q).strip()]
            explicit_attr = str(it.get("attribution") or "").strip() or None
        else:
            txt = str(it).strip()
            raw_pids = []
            raw_quotes = []
            explicit_attr = None

        if not txt or txt == NOT_REPORTED:
            continue

        valid_pids = [pid for pid in raw_pids if pid in passage_map]
        invalid_pids = [pid for pid in raw_pids if pid not in passage_map]

        verifications: List[QuoteVerification] = []
        verified_quotes: List[str] = []
        if paper.passages and raw_quotes:
            for q in raw_quotes[:2]:
                qv = verify_quote_against_passages(q, paper.passages, preferred_passage_ids=valid_pids or None)
                verifications.append(qv)
                if qv.verification_status in {"verified_exact", "verified_normalized"}:
                    verified_quotes.append(qv.original_quote)
                    if qv.matched_passage_id and qv.matched_passage_id not in valid_pids:
                        valid_pids.append(qv.matched_passage_id)

        if not valid_pids:
            matched = _match_best_passages_for_text(txt, paper.passages, preferred_sections=preferred_sections)
            valid_pids = [m.passage_id for m in matched]

        matched_psgs = [passage_map[pid] for pid in valid_pids if pid in passage_map]
        src_sec = matched_psgs[0].section if matched_psgs else None
        if is_result_field:
            attr = _infer_result_attribution(txt, paper_type, source_section=src_sec, explicit_attr=explicit_attr)
        else:
            attr = "cited_literature" if src_sec in _CITED_SECTIONS and not any(
                c in txt.lower() for c in _OWN_EXPERIMENT_CUES
            ) else ("own_finding" if matched_psgs else "unclear")

        refs = _build_provenance_refs(paper.paper_id, valid_pids, passage_map, invalid_ids=invalid_pids)
        sup_status: Optional[ClaimSupportStatus] = None
        sem_outcome: Optional[SemanticClaimOutcome] = None
        if verifications:
            eval_res = _assess_claim_support_detailed(txt, matched_psgs, verifications, bool(paper.passages))
            sup_status = eval_res.claim_support_status
            sem_outcome = eval_res.semantic_outcome
        elif not matched_psgs:
            sup_status = "unverified_rejected"
            sem_outcome = "unverified_insufficient_evidence"

        out.append(
            AttributedItem(
                text=txt,
                attribution=attr,
                passage_ids=valid_pids,
                evidence_quotes=verified_quotes,
                quote_verifications=verifications,
                provenance_refs=refs,
                support_status=sup_status,
                semantic_outcome=sem_outcome,
            )
        )
    return out


def _parse_claims(
    items: object,
    valid_ids: Set[str],
    default_pid: str | None,
    passages: Optional[List[Passage]] = None,
    paper_id: str = "",
) -> List[EvidenceClaim]:
    out: List[EvidenceClaim] = []
    if not isinstance(items, list):
        return out
    all_psgs = passages or []
    passage_map = {p.passage_id: p for p in all_psgs}
    inferred_paper_id = paper_id or (all_psgs[0].paper_id if all_psgs else "")

    for it in items:
        if isinstance(it, str) and it.strip():
            claim_txt = it.strip()
            if claim_txt == NOT_REPORTED:
                continue
            matched = _match_best_passages_for_text(claim_txt, all_psgs)
            pids = [m.passage_id for m in matched]
            refs = _build_provenance_refs(inferred_paper_id, pids, passage_map)
            src_sec = matched[0].section if matched else None
            attr = "cited_literature" if src_sec in _CITED_SECTIONS else ("own_finding" if matched else "unclear")
            out.append(
                EvidenceClaim(
                    claim=claim_txt,
                    passage_ids=pids,
                    attribution=attr,
                    claim_support_status="unverified_rejected" if all_psgs else None,
                    support_reason="No verbatim quotation provided for string-only claim." if all_psgs else None,
                    provenance_refs=refs,
                )
            )
        elif isinstance(it, dict) and str(it.get("claim", "")).strip():
            claim_txt = str(it["claim"]).strip()
            if claim_txt == NOT_REPORTED:
                continue
            raw_pid_inputs = [str(pid).strip() for pid in (it.get("passage_ids") or []) if str(pid).strip()]
            pids = [pid for pid in raw_pid_inputs if pid in valid_ids]
            invalid_pids = [pid for pid in raw_pid_inputs if pid not in valid_ids]
            raw_quotes = [
                str(q).strip()
                for q in (it.get("evidence_quotes") or [])
                if str(q).strip() and str(q).strip() != NOT_REPORTED
            ]

            verifications: List[QuoteVerification] = []
            verified_quotes: List[str] = []
            rejected_quotes: List[str] = []
            if all_psgs and raw_quotes:
                for q in raw_quotes[:3]:
                    qv = verify_quote_against_passages(
                        q,
                        all_psgs,
                        preferred_passage_ids=pids or None,
                    )
                    verifications.append(qv)
                    if qv.verification_status in {"verified_exact", "verified_normalized"}:
                        verified_quotes.append(qv.original_quote)
                        if qv.matched_passage_id and qv.matched_passage_id not in pids:
                            pids.append(qv.matched_passage_id)
                    else:
                        rejected_quotes.append(qv.original_quote)
            else:
                verified_quotes = raw_quotes[:2]

            matched_psgs = [passage_map[pid] for pid in pids if pid in passage_map]
            eval_res = _assess_claim_support_detailed(
                claim_txt=claim_txt,
                matched_psgs=matched_psgs,
                verifications=verifications,
                had_passages=bool(all_psgs),
            )
            # Never blindly attach default_pid (e.g., P1_S1) to an unverified claim!
            refs = _build_provenance_refs(inferred_paper_id, pids, passage_map, invalid_ids=invalid_pids)
            src_sec = matched_psgs[0].section if matched_psgs else None
            explicit_attr = str(it.get("attribution") or "").strip()
            attr: AttributionType = (
                explicit_attr  # type: ignore[assignment]
                if explicit_attr in {"own_finding", "cited_literature", "comparative_benchmark", "unclear"}
                else ("cited_literature" if src_sec in _CITED_SECTIONS and not any(c in claim_txt.lower() for c in _OWN_EXPERIMENT_CUES) else ("own_finding" if matched_psgs else "unclear"))
            )

            out.append(
                EvidenceClaim(
                    claim=claim_txt,
                    passage_ids=pids,
                    evidence_quotes=verified_quotes[:2],
                    quote_verifications=verifications,
                    attribution=attr,
                    claim_support_status=eval_res.claim_support_status,
                    semantic_outcome=eval_res.semantic_outcome,
                    support_reason=eval_res.support_reason,
                    provenance_refs=refs,
                    rejected_quotes=rejected_quotes,
                    clause_assessments=eval_res.clause_assessments,
                    passage_assessments=eval_res.passage_assessments,
                    nli_summary=eval_res.nli_summary,
                )
            )
    return out


def _merge_batch_dicts(batch_dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge multi-batch extraction JSON dicts cleanly without dropping results or duplicating placeholders."""
    if len(batch_dicts) == 1:
        return batch_dicts[0]

    merged: Dict[str, Any] = {
        "paper_type": "unclear",
        "problem_addressed": "",
        "research_objectives": [],
        "methodologies": [],
        "models_and_algorithms": [],
        "datasets_used": [],
        "evaluation_metrics": [],
        "own_experimental_results": [],
        "quoted_literature_results": [],
        "limitations": [],
        "future_directions": [],
        "key_findings": [],
    }
    type_priority = {"empirical_study": 3, "theoretical_or_framework": 2, "survey_or_review": 1, "unclear": 0}
    best_type_rank = -1

    for d in batch_dicts:
        pt = str(d.get("paper_type") or "unclear").strip()
        rank = type_priority.get(pt, 0)
        if rank > best_type_rank:
            best_type_rank = rank
            merged["paper_type"] = pt if pt in type_priority else "unclear"

        prob = str(d.get("problem_addressed") or "").strip()
        if prob and prob != NOT_REPORTED and len(prob) > len(merged["problem_addressed"]):
            merged["problem_addressed"] = prob

        for field in (
            "research_objectives",
            "methodologies",
            "models_and_algorithms",
            "datasets_used",
            "evaluation_metrics",
            "quoted_literature_results",
        ):
            vals = d.get(field) or []
            if isinstance(vals, list):
                for v in vals:
                    sv = str(v).strip()
                    if sv and sv != NOT_REPORTED and sv not in merged[field]:
                        merged[field].append(sv)

        own_raw = d.get("own_experimental_results")
        if own_raw is None and "experimental_results" in d:
            own_raw = d.get("experimental_results")
        if isinstance(own_raw, list):
            for v in own_raw:
                sv = str(v).strip()
                if sv and sv != NOT_REPORTED and sv not in merged["own_experimental_results"]:
                    merged["own_experimental_results"].append(sv)

        for cfield in ("limitations", "future_directions", "key_findings"):
            cvals = d.get(cfield) or []
            if isinstance(cvals, list):
                seen_claims = {
                    (it.get("claim", "").strip().lower() if isinstance(it, dict) else str(it).strip().lower())
                    for it in merged[cfield]
                }
                for it in cvals:
                    ct = it.get("claim", "").strip() if isinstance(it, dict) else str(it).strip()
                    if ct and ct != NOT_REPORTED and ct.lower() not in seen_claims:
                        merged[cfield].append(it)
                        seen_claims.add(ct.lower())

    return merged


async def _analyze_single_paper(
    paper: PaperRecord,
    idx: int,
    total: int,
    state: EGRAVState,
    sem: asyncio.Semaphore,
    pace_delay: float,
) -> PaperExtraction:
    llm = state["llm_client"]
    emit = state["emit"]
    valid_ids = {p.passage_id for p in paper.passages}
    default_pid = paper.passages[0].passage_id if paper.passages else None
    batches = _build_paper_batches(paper)
    analysis_scope = _scope_label_for_paper(paper)

    system_prompt = (
        "You are an expert scientific literature extraction agent. "
        "Extract structured facts ONLY from the provided paper passages. "
        "Prefer evidence from Experimental Results, Results, Tables, Methodology, Datasets, Limitations, and Future Work "
        "over generic introductory background statements. Preserve exact numerical figures and dataset/metric context accurately. "
        "Never invent missing details, datasets, metrics, or results. "
        f"If any field is not explicitly present in the provided text, return ['{NOT_REPORTED}'] "
        f"(or '{NOT_REPORTED}' for string fields). "
        "CRITICAL DISTINCTION: Separate experimental results actually produced by THIS paper's own "
        "experiments ('own_experimental_results') from performance numbers quoted from prior studies, "
        "surveys, or illustrative examples ('quoted_literature_results'). Survey/review papers must "
        "put cited benchmarks in 'quoted_literature_results', NOT 'own_experimental_results'. "
        "Every limitation, future direction, and key finding MUST reference valid passage_ids "
        "from the input and include short verbatim evidence_quotes copied character-for-character from the passage."
    )

    batch_dicts: List[Dict[str, Any]] = []
    last_exc: Exception | None = None
    t_paper = time.perf_counter()
    with llm_log_context(
        run_id=state.get("run_id", ""),
        agent="analysis",
        paper_id=paper.paper_id,
    ):
        async with sem:
            if idx > 0 and pace_delay > 0:
                await asyncio.sleep(pace_delay)
            await emit(
                "paper_analysis_started",
                {
                    "agent": "analysis",
                    "run_id": state.get("run_id"),
                    "paper_id": paper.paper_id,
                    "index": idx + 1,
                    "total": total,
                    "batches": len(batches),
                    "provider": llm.provider,
                    "model": llm.model,
                    "message": f"Analyzing paper {paper.paper_id} ({idx + 1}/{total}, {paper.access_type}, {len(batches)} batch(es))...",
                },
            )
            for b_idx, context in enumerate(batches, start=1):
                batch_hdr = (
                    f"Analyze paper {paper.paper_id} (batch {b_idx}/{len(batches)}):"
                    if len(batches) > 1
                    else f"Analyze paper {paper.paper_id}:"
                )
                user_prompt = f"""{batch_hdr}

{context}

Return JSON with this exact schema:
{{
  "paper_type": "empirical_study | survey_or_review | theoretical_or_framework | unclear",
  "problem_addressed": "string",
  "research_objectives": ["string"],
  "methodologies": ["string"],
  "models_and_algorithms": ["string"],
  "datasets_used": ["string"],
  "evaluation_metrics": ["string"],
  "own_experimental_results": ["results directly produced by THIS paper's own experiments, or empty []"],
  "quoted_literature_results": ["results quoted from other studies or survey summaries, or empty []"],
  "limitations": [{{"claim": "string", "passage_ids": ["{default_pid or paper.paper_id + '_S1'}"], "evidence_quotes": ["short verbatim quote"]}}],
  "future_directions": [{{"claim": "string", "passage_ids": ["{default_pid or paper.paper_id + '_S1'}"], "evidence_quotes": ["short verbatim quote"]}}],
  "key_findings": [{{"claim": "string", "passage_ids": ["{default_pid or paper.paper_id + '_S1'}"], "evidence_quotes": ["short verbatim quote"]}}]
}}"""
                batch_data = None
                for attempt in range(2):
                    try:
                        resp = await llm.complete_json(system_prompt, user_prompt, max_tokens=2000)
                        if isinstance(resp, dict):
                            batch_data = resp
                            break
                        last_exc = ValueError("LLM returned non-object JSON for paper extraction.")
                    except (LLMConfigurationError, LLMAuthenticationError, LLMProviderError):
                        raise
                    except (ValueError, json.JSONDecodeError) as exc:
                        last_exc = exc
                        if attempt == 0:
                            logger.warning(
                                "Malformed JSON for paper=%s batch=%s provider=%s model=%s (%s); retrying JSON format.",
                                paper.paper_id,
                                b_idx,
                                llm.last_used_provider,
                                llm.last_used_model,
                                str(exc)[:120],
                            )
                            await emit(
                                "agent_progress",
                                {
                                    "agent": "analysis",
                                    "paper_id": paper.paper_id,
                                    "message": f"Malformed JSON for {paper.paper_id} (batch {b_idx}); requesting reformatted JSON...",
                                },
                            )
                if batch_data is None:
                    raise ValueError(
                        f"Paper {paper.paper_id} batch {b_idx} returned malformed JSON after retries: {last_exc}"
                    )
                batch_dicts.append(batch_data)

    data = _merge_batch_dicts(batch_dicts)

    limitations = _parse_claims(data.get("limitations"), valid_ids, default_pid, passages=paper.passages, paper_id=paper.paper_id)
    has_limitations = bool(limitations)
    if not limitations:
        limitations = [
            EvidenceClaim(
                claim=NOT_REPORTED,
                passage_ids=[],
            )
        ]

    future_dirs = _parse_claims(data.get("future_directions"), valid_ids, default_pid, passages=paper.passages, paper_id=paper.paper_id)
    has_future_dirs = bool(future_dirs)
    if not future_dirs:
        future_dirs = [
            EvidenceClaim(
                claim=NOT_REPORTED,
                passage_ids=[],
            )
        ]

    key_findings = _parse_claims(data.get("key_findings"), valid_ids, default_pid, passages=paper.passages, paper_id=paper.paper_id)
    rejected_claims = [
        c
        for c in (limitations + future_dirs + key_findings)
        if c.claim != NOT_REPORTED and c.claim_support_status in {"quote_verified_claim_unverified", "unverified_rejected"}
    ]

    problem_str = str(data.get("problem_addressed") or "").strip()
    if not problem_str:
        problem_str = paper.abstract[:260].strip() if paper.abstract else NOT_REPORTED

    raw_own = data.get("own_experimental_results")
    if raw_own is None and "experimental_results" in data:
        raw_own = data.get("experimental_results")
    pre_ptype = str(data.get("paper_type") or "unclear")
    attributed_own = _build_attributed_items(
        raw_own,
        paper,
        paper_type=pre_ptype,
        preferred_sections=_OWN_RESULT_SECTIONS,
        is_result_field=True,
    )
    attributed_quoted = _build_attributed_items(
        data.get("quoted_literature_results"),
        paper,
        paper_type=pre_ptype,
        preferred_sections=_CITED_SECTIONS,
        is_result_field=True,
    )
    source_sections = {
        it.text: it.provenance_refs[0].section
        for it in (attributed_own + attributed_quoted)
        if it.provenance_refs and it.provenance_refs[0].section
    }
    ptype, own_results, quoted_results = classify_own_vs_quoted_results(
        pre_ptype,
        raw_own,
        data.get("quoted_literature_results"),
        paper_text_hint=f"{paper.title}. {paper.abstract}",
        source_sections=source_sections,
    )
    attributed_results: List[AttributedItem] = []
    seen_attr_texts: Set[str] = set()
    for it in attributed_own + attributed_quoted:
        if it.text not in seen_attr_texts:
            seen_attr_texts.add(it.text)
            if it.text in quoted_results and it.attribution == "unclear":
                it.attribution = "cited_literature"
            elif it.text in own_results and it.attribution == "cited_literature":
                it.attribution = "comparative_benchmark" if _has_comparative_citation_cue(it.text) else "own_finding"
            attributed_results.append(it)

    attributed_methodologies = _build_attributed_items(
        data.get("methodologies"), paper, paper_type=ptype, preferred_sections={"Methodology", "Abstract"}
    )
    attributed_datasets = _build_attributed_items(
        data.get("datasets_used"), paper, paper_type=ptype, preferred_sections={"Datasets", "Experimental Setup", "Experiments"}
    )
    attributed_metrics = _build_attributed_items(
        data.get("evaluation_metrics"), paper, paper_type=ptype, preferred_sections={"Experimental Results", "Experiments", "Experimental Setup"}
    )

    if own_results:
        combined_results = own_results
    elif quoted_results:
        combined_results = ["Not reported in available text (no own experiments; quoted literature figures listed separately)"]
    else:
        combined_results = [NOT_REPORTED]

    incomplete_cov = paper.access_type in {"abstract_only", "partial_text"} or (paper.extraction_complete is False)
    missing_default: MissingInfoStatus = "incomplete_paper_coverage" if incomplete_cov else "not_reported_in_paper"
    missing_reason_default = (
        f"Incomplete paper coverage ({paper.truncation_reason or paper.access_type})"
        if incomplete_cov
        else "Full accessible text inspected; item not reported in the paper."
    )

    norm_objectives = _normalize_list(data.get("research_objectives"))
    norm_methods = _normalize_list(data.get("methodologies"))
    norm_models = _normalize_list(data.get("models_and_algorithms"))
    norm_datasets = _normalize_list(data.get("datasets_used"))
    norm_metrics = _normalize_list(data.get("evaluation_metrics"))

    field_statuses: Dict[str, MissingInfoStatus] = {
        "research_objectives": "reported" if norm_objectives != [NOT_REPORTED] else missing_default,
        "methodologies": "reported" if norm_methods != [NOT_REPORTED] else missing_default,
        "models_and_algorithms": "reported" if norm_models != [NOT_REPORTED] else missing_default,
        "datasets_used": "reported" if norm_datasets != [NOT_REPORTED] else missing_default,
        "evaluation_metrics": "reported" if norm_metrics != [NOT_REPORTED] else missing_default,
        "own_experimental_results": "reported" if own_results else missing_default,
        "limitations": "reported" if has_limitations else missing_default,
        "future_directions": "reported" if has_future_dirs else missing_default,
    }
    missing_info_reasons: Dict[str, str] = {
        k: (missing_reason_default if v != "reported" else "")
        for k, v in field_statuses.items()
        if v != "reported"
    }

    used_provider = llm.last_used_provider
    used_model = llm.last_used_model
    used_fallback = llm.last_fallback_used
    dur_s = round(time.perf_counter() - t_paper, 2)
    await emit(
        "paper_analysis_completed",
        {
            "agent": "analysis",
            "run_id": state.get("run_id"),
            "paper_id": paper.paper_id,
            "provider": used_provider,
            "model": used_model,
            "fallback_used": used_fallback,
            "duration_s": dur_s,
            "message": (
                f"Completed {paper.paper_id} via {used_provider}/{used_model}"
                f"{' (fallback)' if used_fallback else ''} in {dur_s}s."
            ),
        },
    )

    return PaperExtraction(
        paper_id=paper.paper_id,
        title=paper.title,
        year=paper.year,
        url=paper.url,
        access_type=paper.access_type,
        analysis_scope=analysis_scope,
        paper_type=ptype,  # type: ignore[arg-type]
        research_objectives=norm_objectives,
        problem_addressed=problem_str,
        methodologies=norm_methods,
        models_and_algorithms=norm_models,
        datasets_used=norm_datasets,
        evaluation_metrics=norm_metrics,
        experimental_results=combined_results,
        own_experimental_results=own_results if own_results else [NOT_REPORTED],
        quoted_literature_results=quoted_results,
        attributed_results=attributed_results,
        attributed_methodologies=attributed_methodologies,
        attributed_datasets=attributed_datasets,
        attributed_metrics=attributed_metrics,
        limitations=limitations,
        future_directions=future_dirs,
        key_findings=key_findings,
        rejected_claims=rejected_claims,
        field_statuses=field_statuses,
        missing_info_reasons=missing_info_reasons,
        llm_provider_used=used_provider,
        llm_model_used=used_model,
        fallback_used=used_fallback,
    )


async def run_analysis_agent(state: EGRAVState) -> EGRAVState:
    t0 = time.perf_counter()
    emit = state["emit"]
    papers = state["papers"]
    run_id = state.get("run_id", "")

    await emit(
        "agent_started",
        {
            "agent": "analysis",
            "run_id": run_id,
            "label": "Agent 2: Individual Paper Analysis",
            "message": f"Extracting structured problem, objectives, methods, models, datasets, metrics, results & limitations from {len(papers)} papers...",
        },
    )

    llm = state["llm_client"]
    if settings.analysis_concurrency > 0:
        concurrency = settings.analysis_concurrency
    else:
        concurrency = 1 if llm.provider == "gemini" else 2
    pace_delay = (
        settings.gemini_analysis_delay_seconds if llm.provider == "gemini" else 0.15
    )
    sem = asyncio.Semaphore(concurrency)

    async def _run_guarded(p: PaperRecord, idx: int) -> Any:
        try:
            return await _analyze_single_paper(p, idx, len(papers), state, sem, pace_delay)
        except (LLMConfigurationError, LLMAuthenticationError):
            raise
        except Exception as exc:
            return exc

    raw_outcomes = await asyncio.gather(
        *[_run_guarded(p, idx) for idx, p in enumerate(papers)]
    )

    extractions: List[PaperExtraction] = []
    failed_papers: List[FailedPaperAnalysis] = []
    last_provider_error: Exception | None = None

    for paper, outcome in zip(papers, raw_outcomes):
        if isinstance(outcome, PaperExtraction):
            extractions.append(outcome)
        else:
            last_provider_error = outcome
            safe_reason = mask_sensitive_text(str(outcome), [llm.api_key])
            err_type = type(outcome).__name__
            logger.error(
                "Paper analysis failed | run_id=%s agent=analysis paper_id=%s provider=%s model=%s error_type=%s reason=%s",
                run_id,
                paper.paper_id,
                llm.provider,
                llm.model,
                err_type,
                safe_reason[:240],
            )
            failed_papers.append(
                FailedPaperAnalysis(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    error_type=err_type,
                    reason=safe_reason[:400],
                    provider=llm.provider,
                    model=llm.model,
                    passage_ids=[psg.passage_id for psg in paper.passages],
                )
            )
            await emit(
                "paper_analysis_failed",
                {
                    "agent": "analysis",
                    "run_id": run_id,
                    "paper_id": paper.paper_id,
                    "error_type": err_type,
                    "reason": safe_reason[:240],
                    "message": f"Paper {paper.paper_id} failed analysis ({err_type}): {safe_reason[:180]}",
                },
            )

    if not extractions:
        if isinstance(last_provider_error, LLMProviderError):
            raise last_provider_error
        raise LLMProviderError(
            f"All {len(papers)} paper analyses failed: {last_provider_error}"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    timings = dict(state.get("agent_timings", {}))
    timings["analysis"] = elapsed

    status_msg = (
        f"Completed evidence-linked extraction for {len(extractions)}/{len(papers)} papers "
        f"({len(failed_papers)} failed: {', '.join(fp.paper_id for fp in failed_papers)})."
        if failed_papers
        else f"Completed evidence-linked structured extraction for {len(extractions)} papers."
    )
    await emit(
        "agent_completed",
        {
            "agent": "analysis",
            "run_id": run_id,
            "duration_s": elapsed,
            "partial": bool(failed_papers),
            "completed_papers": len(extractions),
            "failed_paper_ids": [fp.paper_id for fp in failed_papers],
            "message": status_msg,
        },
    )

    return {
        "extractions": extractions,
        "failed_papers": failed_papers,
        "agent_timings": timings,
    }
