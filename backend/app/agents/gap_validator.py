from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, Dict, List, Literal, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.agents.state import EGRAVState
from app.config import settings
from app.llm.client import LLMConfigurationError, LLMProviderError
from app.nlp.nli import get_nli_verifier, score_passage_entailment
from app.nlp.vector_store import PassageVectorStore
from app.retrieval.pdf_parser import chunk_text_into_passages, enrich_paper_passages
from app.retrieval.scholarly import discover_papers, verify_paper_metadata
from app.schemas import (
    GapComponentAssessment,
    GapEvolution,
    MatchedPassage,
    PaperRecord,
    ProposedGap,
    ValidatedGap,
    ValidationEvidencePaper,
    ValidationStatus,
)

DomainRelevanceTier = Literal["direct_evidence", "related_domain", "irrelevant"]
EvidenceRelation = Literal[
    "directly_addresses",
    "partially_addresses",
    "contextual_only",
    "irrelevant",
]
ImplementationStatus = Literal["implemented_solution", "discusses_only", "contextual"]
EvidenceStrengthLevel = Literal[
    "Strong evidence",
    "Partial evidence",
    "Contextual evidence",
    "Insufficient evidence",
]

VALID_STATUSES = {
    "Already Addressed",
    "Partially Addressed",
    "Potentially Unexplored",
    "Insufficient Evidence",
}

_GENERIC_METHOD_WORDS = {
    "ai", "based", "using", "via", "for", "with", "under", "and", "the", "from",
    "deep", "learning", "machine", "neural", "network", "networks", "model", "models",
    "framework", "system", "approach", "method", "methods", "detection", "classification",
    "recognition", "prediction", "analysis", "evaluation", "study", "studies", "survey",
    "review", "lightweight", "robust", "scalable", "novel", "automated", "intelligent",
    "challenging", "complex", "conditions", "environments", "uncontrolled", "real", "time",
}


def _normalize_title_key(title: str) -> str:
    return "".join(ch for ch in title.lower() if ch.isalnum())


def _is_in_initial_corpus(
    paper: PaperRecord,
    initial_titles: set[str],
    initial_dois: set[str],
    initial_arxiv: set[str],
) -> bool:
    if _normalize_title_key(paper.title) in initial_titles:
        return True
    if paper.doi and paper.doi.lower() in initial_dois:
        return True
    if paper.arxiv_id and paper.arxiv_id.lower() in initial_arxiv:
        return True
    return False


def _domain_anchor_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z]{3,}", text.lower())
    return {t for t in tokens if t not in _GENERIC_METHOD_WORDS}


def _split_gap_components_fallback(gap: ProposedGap) -> List[Dict[str, str]]:
    """Deterministic fallback to decompose a multi-part gap into components."""
    raw = gap.title.strip()
    parts = [p.strip(" .;,") for p in re.split(r"\s+(?:and|with|under|into)\s+|,\s+", raw, flags=re.IGNORECASE) if len(p.strip()) > 6]
    if len(parts) >= 2:
        comps = [{"component_id": f"C{i}", "statement": p} for i, p in enumerate(parts[:3], start=1)]
        comps.append({"component_id": f"C{len(comps) + 1}", "statement": f"Unified integration: {raw}"})
        return comps[:4]
    return [{"component_id": "C1", "statement": raw}]


def detect_gap_profiles(gap_text: str) -> set[str]:
    """Identify specialized validation criteria implied by the gap statement."""
    t = gap_text.lower()
    profiles: set[str] = set()
    if (
        ("leaf" in t or "granularity" in t)
        and any(k in t for k in ("lesion-crop", "lesion crop", "lesion-cropped", "entire leaf", "whole leaf", "granularity", "cropping"))
    ):
        profiles.add("image_granularity")
    if (
        any(k in t for k in ("xai", "explainable", "interpretability", "grad-cam", "saliency"))
        and any(k in t for k in ("physiolog", "patholog", "symptom", "biological"))
    ):
        profiles.add("physiology_xai")
    if (
        any(k in t for k in ("uav", "drone", "remote sensing", "multispectral", "vegetation index", "vegetation indices"))
        and any(k in t for k in ("threshold", "disease", "severity"))
    ):
        profiles.add("uav_thresholding")
    return profiles


def build_targeted_validation_queries(
    topic: str,
    gap: ProposedGap,
    llm_queries: List[str],
    profiles: set[str],
) -> List[str]:
    """Combine domain-anchored LLM queries with targeted specialized queries."""
    queries: List[str] = [f"{topic} {gap.title}"]
    queries.extend(llm_queries)
    if "image_granularity" in profiles:
        queries.extend([
            "plant disease classification whole leaf versus lesion cropped accuracy",
            "leaf image segmentation lesion localization plant disease classification",
            "image cropping input granularity plant disease dataset evaluation protocol",
        ])
    if "physiology_xai" in profiles:
        queries.extend([
            "explainable AI plant disease lesion localization Grad-CAM segmentation",
            "explainable AI crop disease expert plant pathologist annotation",
            "physiology-aligned explainable AI crop disease biological symptoms",
        ])
    if "uav_thresholding" in profiles:
        queries.extend([
            "UAV multispectral imagery plant disease detection automated threshold",
            "adaptive threshold selection vegetation index crop disease severity estimation",
            "data-driven threshold optimization UAV multispectral disease monitoring",
        ])

    seen_q: set[str] = set()
    unique_queries: List[str] = []
    for q in queries:
        ql = q.lower().strip()
        if ql and ql not in seen_q:
            seen_q.add(ql)
            unique_queries.append(q.strip())
    return unique_queries


def classify_xai_evidence_level(text: str) -> str:
    """Classify an XAI paper across 4 evidence tiers: general -> localization -> expert -> physiological."""
    t = text.lower()
    if any(
        k in t
        for k in (
            "physiological",
            "physiology-aligned",
            "physiology-based",
            "chlorosis",
            "necrosis",
            "pustule",
            "botanical symptom",
            "biological symptom",
            "pathological symptom",
            "biophysical",
        )
    ):
        return "physiology_grounded"
    if any(
        k in t
        for k in (
            "plant pathologist",
            "pathologist",
            "expert annotation",
            "agronomist",
            "ground-truth lesion",
            "domain expert validation",
        )
    ):
        return "expert_validated"
    if any(
        k in t
        for k in (
            "lesion localization",
            "localize lesion",
            "diseased region",
            "infected region",
            "affected region",
            "pointing game",
            "lesion mask",
            "segmentation mask",
            "iou",
            "dice",
        )
    ):
        return "lesion_localizing"
    if any(
        k in t
        for k in (
            "grad-cam",
            "gradcam",
            "saliency",
            "shap",
            "lime",
            "heatmap",
            "class activation",
            "explainable",
            "xai",
            "interpretability",
        )
    ):
        return "general_xai_only"
    return "none"


def _is_off_target_for_granularity(text: str) -> bool:
    t = text.lower()
    granularity_cues = (
        "lesion",
        "cropped",
        "cropping",
        "crop region",
        "roi",
        "region of interest",
        "segment",
        "granularity",
        "whole leaf",
        "entire leaf",
        "full leaf",
        "background removal",
        "bounding box",
        "evaluation protocol",
        "standardized protocol",
    )
    return not any(c in t for c in granularity_cues)


def _is_adjacent_agri_without_disease_focus(title: str, abstract: str) -> bool:
    """Detect UAV/remote sensing studies focused on irrigation, water, yield, or phenotyping rather than disease."""
    title_l = title.lower()
    abs_l = abstract.lower()
    full_l = f"{title_l}. {abs_l}"
    adjacent_cues = (
        "irrigation",
        "water status",
        "evapotranspiration",
        "water stress",
        "soil moisture",
        "yield prediction",
        "yield forecasting",
        "yield estimation",
        "crop phenotyping",
        "high-throughput phenotyping",
        "high throughput phenotyping",
        "phenomics",
        "nutrient status",
        "nitrogen",
    )
    disease_cues = (
        "disease",
        "pathogen",
        "blight",
        "rust",
        "mildew",
        "scab",
        "wilt",
        "leaf spot",
        "infection",
    )
    has_adj_title = any(c in title_l for c in adjacent_cues)
    has_adj_body = any(c in full_l for c in adjacent_cues)
    has_disease_title = any(c in title_l for c in disease_cues)
    disease_hits = sum(full_l.count(c) for c in disease_cues)
    # Title explicitly targets adjacent task without disease focus
    if has_adj_title and not has_disease_title:
        return True
    # Body targets irrigation/yield/phenotyping with zero or single incidental mention of disease
    if has_adj_body and not has_disease_title and disease_hits <= 1:
        return True
    return False


def _relation_to_evidence_category(relation: EvidenceRelation) -> Literal[
    "accepted_direct", "accepted_partial", "contextual", "rejected_irrelevant"
]:
    if relation == "directly_addresses":
        return "accepted_direct"
    if relation == "partially_addresses":
        return "accepted_partial"
    if relation == "irrelevant":
        return "rejected_irrelevant"
    return "contextual"


def reconcile_gap_consistency(
    gap_description: str,
    raw_status: ValidationStatus,
    refined_statement: str,
    synthesis_reasoning: str,
    comp_assessments: List[GapComponentAssessment],
    accepted_ev_papers: List[ValidationEvidencePaper],
    relevant_ev_papers: List[ValidationEvidencePaper],
    direct_addr_cnt: int,
    partial_addr_cnt: int,
) -> Tuple[ValidationStatus, str, str, List[GapComponentAssessment], List[str]]:
    """Enforce component-to-synthesis consistency and detect contradictory status/statement wording."""
    checks: List[str] = []
    accepted_pids = {ep.paper_id for ep in accepted_ev_papers}
    accepted_psg_ids = {
        mp.passage_id for ep in accepted_ev_papers for mp in ep.matched_passages
    }

    cleaned_comps: List[GapComponentAssessment] = []
    for ca in comp_assessments:
        valid_pids = [pid for pid in ca.supporting_paper_ids if pid in accepted_pids]
        valid_psgs = [pid for pid in ca.supporting_passage_ids if pid in accepted_psg_ids]
        st = ca.status
        expl = ca.explanation.strip()

        if st in {"addressed", "partially_addressed"} and not valid_pids:
            checks.append(
                f"Component {ca.component_id} downgraded from '{st}' to 'insufficiently_investigated' because no accepted direct/partial counter-evidence paper supports it."
            )
            st = "insufficiently_investigated"
            valid_psgs = []
            if ca.supporting_paper_ids:
                expl = (
                    f"{expl} (Inspected {', '.join(ca.supporting_paper_ids)} did not qualify as accepted direct/partial counter-evidence for this component.)"
                ).strip()
        elif st == "insufficiently_investigated" and ca.supporting_paper_ids:
            checks.append(
                f"Component {ca.component_id} marked 'insufficiently_investigated' had supporting_paper_ids ({', '.join(ca.supporting_paper_ids)}); moved references to explanation to avoid conflating contextual inspection with solved evidence."
            )
            if ", ".join(ca.supporting_paper_ids[:1]) not in expl:
                expl = (
                    f"{expl} (Related papers inspected: {', '.join(ca.supporting_paper_ids)}; none resolved this component.)"
                ).strip()
            valid_pids = []
            valid_psgs = []

        cleaned_comps.append(
            GapComponentAssessment(
                component_id=ca.component_id,
                component_statement=ca.component_statement,
                status=st,
                supporting_paper_ids=valid_pids,
                supporting_passage_ids=valid_psgs,
                explanation=expl,
            )
        )

    comp_addr = [c for c in cleaned_comps if c.status == "addressed"]
    comp_part = [c for c in cleaned_comps if c.status == "partially_addressed"]
    comp_open = [c for c in cleaned_comps if c.status == "insufficiently_investigated"]

    status = raw_status
    if len(relevant_ev_papers) == 0:
        status = "Insufficient Evidence"
    elif direct_addr_cnt >= 1 and len(comp_open) == 0 and len(comp_part) == 0:
        status = "Already Addressed"
    elif direct_addr_cnt >= 1 or partial_addr_cnt >= 1:
        status = "Partially Addressed"
    elif len(relevant_ev_papers) >= 2 and any(
        ep.domain_relevance == "direct_evidence" for ep in relevant_ev_papers
    ):
        status = "Potentially Unexplored" if raw_status == "Potentially Unexplored" else "Insufficient Evidence"
    else:
        status = "Insufficient Evidence"

    if status != raw_status:
        checks.append(
            f"Final status reconciled from '{raw_status}' to '{status}' based on passage-backed evidence ({direct_addr_cnt} direct, {partial_addr_cnt} partial) and component states ({len(comp_addr)} addressed, {len(comp_part)} partially addressed, {len(comp_open)} insufficiently investigated)."
        )

    # Reconcile refined_gap_statement against final status & components
    refined = refined_statement.strip()
    if status == "Insufficient Evidence":
        if not refined or "potentially unexplored" in refined.lower() or "already addressed" in refined.lower():
            if refined:
                checks.append(
                    "Resolved refined statement contradiction: replaced 'Potentially Unexplored'/'Already Addressed' framing with 'Insufficient Evidence'."
                )
            refined = (
                f"Insufficient domain-relevant counter-evidence was retrieved within searched literature to validate '{gap_description}'."
            )
    elif status == "Partially Addressed":
        if refined and "potentially unexplored" in refined.lower():
            refined = re.sub(
                r"potentially\s+unexplored",
                "insufficiently investigated",
                refined,
                flags=re.IGNORECASE,
            )
            checks.append(
                "Resolved refined statement contradiction: replaced 'Potentially Unexplored' wording with 'insufficiently investigated' to match Partially Addressed status."
            )
        if not refined:
            addr_ids = ", ".join(c.component_id for c in comp_addr + comp_part) or "some aspects"
            open_ids = ", ".join(c.component_id for c in comp_open) or "remaining integration aspects"
            refined = (
                f"Retrieved counter-evidence addresses or partially addresses {addr_ids}, while {open_ids} remain insufficiently investigated."
            )
    elif not refined:
        refined = (
            f"Potentially unexplored within the retrieved literature: {gap_description}"
            if status == "Potentially Unexplored"
            else gap_description
        )

    # Check synthesis_reasoning for component status contradictions
    synth = synthesis_reasoning.strip()
    for oc in comp_open:
        cid = re.escape(oc.component_id)
        contradiction_pat = rf"\b{cid}\b[^.:\n]{{0,70}}\b(?:is|was|are|were)\s+(?:partially\s+)?addressed\b"
        if re.search(contradiction_pat, synth, flags=re.IGNORECASE) and not re.search(
            rf"\b{cid}\b[^.:\n]{{0,90}}\b(?:insufficiently\s+investigated|remains\s+open|not\s+addressed|unaddressed)\b",
            synth,
            flags=re.IGNORECASE,
        ):
            checks.append(
                f"Detected contradiction in synthesis reasoning: insufficiently investigated component {oc.component_id} was described as addressed/partially addressed without distinguishing its open status."
            )

    summary_parts = [
        f"Addressed: {', '.join(c.component_id for c in comp_addr) or 'None'}",
        f"Partially addressed: {', '.join(c.component_id for c in comp_part) or 'None'}",
        f"Insufficiently investigated (remains open): {', '.join(c.component_id for c in comp_open) or 'None'}",
    ]
    reconciliation_line = f"Component-level status check — {'; '.join(summary_parts)}."
    if "Component-level status check" not in synth:
        synth = f"{synth} {reconciliation_line}".strip() if synth else reconciliation_line

    if not checks:
        checks.append(
            "Verified consistent: component-level statuses, synthesis explanation, refined gap statement, and final verdict align."
        )

    return status, refined, synth, cleaned_comps, checks


def assess_domain_relevance(
    topic: str,
    gap_text: str,
    paper: PaperRecord,
) -> Tuple[DomainRelevanceTier, float]:
    """Deterministically score whether a retrieved paper belongs to the research topic's domain."""
    paper_text = f"{paper.title}. {paper.abstract}".strip()
    if not paper_text:
        return "irrelevant", 0.0

    topic_anchors = _domain_anchor_tokens(topic)
    gap_anchors = _domain_anchor_tokens(gap_text)
    paper_tokens = _domain_anchor_tokens(paper_text)

    topic_overlap = (
        len(topic_anchors & paper_tokens) / max(1, len(topic_anchors))
        if topic_anchors
        else 0.0
    )
    combined_anchors = topic_anchors | gap_anchors
    combined_overlap = (
        len(combined_anchors & paper_tokens) / max(1, len(combined_anchors))
        if combined_anchors
        else 0.0
    )

    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        mat = vec.fit_transform([f"{topic}. {gap_text}", paper_text])
        tfidf_sim = float(cosine_similarity(mat[0:1], mat[1:2])[0][0])
    except Exception:
        tfidf_sim = 0.0

    topic_concepts = _to_concepts(topic)
    gap_concepts = _to_concepts(gap_text)
    paper_concepts = _to_concepts(paper_text)
    concept_topic_overlap = (
        len(topic_concepts & paper_concepts) / max(1, len(topic_concepts))
        if topic_concepts
        else 0.0
    )
    concept_combined = topic_concepts | gap_concepts
    concept_combined_overlap = (
        len(concept_combined & paper_concepts) / max(1, len(concept_combined))
        if concept_combined
        else 0.0
    )

    eff_topic_overlap = max(topic_overlap, concept_topic_overlap)
    eff_combined_overlap = max(combined_overlap, concept_combined_overlap)

    score = round(
        min(1.0, 0.50 * eff_topic_overlap + 0.25 * eff_combined_overlap + 0.25 * min(1.0, tfidf_sim * 2.5)),
        3,
    )

    if topic_anchors and eff_topic_overlap == 0.0 and tfidf_sim < 0.12:
        return "irrelevant", score
    if eff_topic_overlap >= 0.45 and (tfidf_sim >= 0.14 or eff_combined_overlap >= 0.30):
        return "direct_evidence", score
    if eff_topic_overlap > 0.0 or tfidf_sim >= 0.14:
        return "related_domain", score
    return "irrelevant", score


_CONCEPT_EQUIV_GROUPS: List[Tuple[str, Tuple[str, ...]]] = [
    ("dist_learning", ("federated", "decentralized", "distributed")),
    ("dist_shift", ("non-iid", "iid", "heterogeneous", "heterogeneity", "divergence", "shift", "skew", "imbalance")),
    ("drift_shift", ("drift", "drifting", "deviation")),
    ("mitigation", ("mitigation", "mitigate", "mitigating", "alleviate", "alleviating", "correcting", "correction", "handling", "addressing", "resolving", "reducing", "compensation", "remedy")),
    ("illumination", ("lighting", "illumination", "sunlight", "shadow", "shadows", "glare", "brightness")),
    ("uncontrolled_env", ("outdoor", "field", "wild", "uncontrolled")),
    ("summarization", ("summarization", "summarisation", "summary", "summaries", "abstraction")),
    ("verification", ("verification", "verify", "verifying", "consistency", "consistent", "checking", "auditing", "validation", "validate")),
    ("medication_dosage", ("medication", "medications", "drug", "drugs", "dosage", "dose", "doses", "prescription")),
    ("temporal", ("temporal", "longitudinal", "sequential", "chronological")),
    ("localization", ("localization", "localize", "localizing", "segmentation", "segment", "mask", "masks", "roi")),
    ("granularity", ("granularity", "cropping", "cropped", "crop", "lesion", "whole", "entire")),
    ("physiology", ("physiological", "physiology", "biological", "botanical", "pathology", "pathological", "symptom", "symptoms")),
    ("domain_invariant", ("invariant", "invariance", "generalization", "generalisation", "adaptation")),
    ("multi_site", ("cohort", "cohorts", "site", "sites", "hospital", "hospitals", "client", "clients", "center", "centers")),
    ("medical_care", ("medical", "clinical", "healthcare", "hospital", "hospitals")),
    ("imaging_vision", ("imaging", "image", "images", "mri", "ct", "radiograph", "vision", "visual", "camera", "cameras", "pixel", "pixels")),
    ("thresholding", ("threshold", "thresholding", "thresholds", "cutoff")),
    ("billing_coding", ("billing", "icd", "coding", "reimbursement", "administrative")),
    ("irrigation", ("irrigation", "moisture", "evapotranspiration", "watering")),
    ("yield", ("yield", "harvest", "biomass")),
]

_CONCEPT_LOOKUP: Dict[str, str] = {
    alias: canon
    for canon, aliases in _CONCEPT_EQUIV_GROUPS
    for alias in aliases
}

_SUBSTRATE_TOKENS = {
    "llm", "llms", "language", "model", "models", "neural", "network", "networks",
    "deep", "learning", "machine", "ai", "clinical", "medical", "healthcare",
    "hospital", "patient", "patients", "discharge", "note", "notes", "document",
    "documentation", "summary", "summaries", "summarization", "summarisation",
    "text", "image", "images", "imaging", "mri", "ct", "vision", "crop", "crops",
    "leaf", "leaves", "plant", "plants", "agricultural", "agriculture", "data",
    "dataset", "datasets", "workflow", "workflows", "pipeline", "system",
    "systems", "framework", "method", "methods", "approach", "approaches",
    "benchmark", "evaluation", "study", "studies", "paper", "review", "survey",
    "prediction", "detection", "recognition", "classification", "analysis",
    "automated", "novel", "proposed", "using", "based", "via",
}


def _to_concepts(text: str) -> set[str]:
    concepts: set[str] = set()
    for tok in re.findall(r"[a-z0-9]{3,}", (text or "").lower()):
        if tok in _GENERIC_METHOD_WORDS:
            continue
        if tok in _CONCEPT_LOOKUP:
            concepts.add(_CONCEPT_LOOKUP[tok])
        elif len(tok) >= 6:
            concepts.add(tok[:5])
        else:
            concepts.add(tok)
    return concepts


def assess_research_problem_alignment(
    topic: str,
    gap_text: str,
    paper: PaperRecord,
    matched_passages: List[MatchedPassage],
    assessment: Dict[str, Any],
) -> Tuple[bool, str]:
    """Check whether a candidate paper addresses the gap's research problem rather than only sharing terminology."""
    paper_text = f"{paper.title}. {paper.abstract} {' '.join(m.quote for m in matched_passages)}".strip()
    if not paper_text:
        return False, "No paper text available to verify research-problem alignment."

    topic_concepts = _to_concepts(topic)
    substrate_concepts = _to_concepts(" ".join(_SUBSTRATE_TOKENS))
    gap_concepts = _to_concepts(gap_text)
    gap_task = gap_concepts - topic_concepts - substrate_concepts
    if not gap_task:
        gap_task = gap_concepts - substrate_concepts or gap_concepts

    paper_concepts = _to_concepts(paper_text)
    title_task = _to_concepts(paper.title) - topic_concepts - substrate_concepts

    shared_task = gap_task & paper_concepts
    task_overlap = len(shared_task) / max(1, len(gap_task))
    max_psg_sim = max((m.similarity_score for m in matched_passages), default=0.0)
    llm_overlap = float(assessment.get("overlap_score", 0.0) or 0.0)
    has_nli_overlap = any(
        m.nli_label in {"contradicts_novelty", "partially_entails"} for m in matched_passages
    )

    # Disjoint task/output in paper title while missing core gap task concepts
    if title_task and len(title_task & gap_task) == 0 and task_overlap < 0.35:
        return (
            False,
            "Shares domain terminology, but candidate paper title targets a distinct task/output without sufficient objective alignment.",
        )

    # Related-method-only or contextual objective comparison cannot establish direct solution alignment
    obj_cmp = str(assessment.get("objectives_comparison") or "").lower()
    meth_cmp = str(assessment.get("methods_comparison") or "").lower()
    if any(cue in obj_cmp for cue in ("different task", "distinct task", "unrelated objective", "does not address")) or (
        any(cue in meth_cmp for cue in ("related method only", "different application", "unrelated task"))
        and task_overlap < 0.5
    ):
        return (
            False,
            "Objective/method comparison indicates an adjacent or related method rather than the target research problem.",
        )

    # NLI sentence-level overlap cannot override weak task-level alignment on its own
    if len(shared_task) == 0 and not (has_nli_overlap and max_psg_sim >= 0.45 and llm_overlap >= 0.65 and task_overlap >= 0.2):
        return (
            False,
            "Insufficient task-level evidence linking candidate paper objectives/outputs to the proposed gap.",
        )

    if task_overlap < 0.25 and len(shared_task) < 2 and llm_overlap < 0.55:
        return (
            False,
            "Task-level overlap is too weak or ambiguous to establish that the candidate paper addresses this gap.",
        )

    return True, "Task, objective, method, and problem-level concepts align with the proposed gap."


def _normalize_relation(
    raw_rel: object,
    has_passages: bool,
    domain_tier: DomainRelevanceTier,
    impl_status: ImplementationStatus = "contextual",
) -> EvidenceRelation:
    if domain_tier == "irrelevant":
        return "irrelevant"
    rel = str(raw_rel or "contextual_only").strip().lower()
    mapping = {
        "directly_addresses": "directly_addresses",
        "addresses_gap": "directly_addresses",
        "already_addressed": "directly_addresses",
        "partially_addresses": "partially_addresses",
        "contextual_only": "contextual_only",
        "contextual": "contextual_only",
        "supports_novelty": "contextual_only",
        "irrelevant": "irrelevant",
    }
    normalized: EvidenceRelation = mapping.get(rel, "contextual_only")  # type: ignore[assignment]
    # Require evidence passages for any addressing claim
    if not has_passages and normalized in {"directly_addresses", "partially_addresses"}:
        return "contextual_only"
    # G3 / contextual guard: papers that only evaluate an adjacent/contextual task cannot be direct counter-evidence
    if impl_status == "contextual" and normalized in {"directly_addresses", "partially_addresses"}:
        return "contextual_only"
    if impl_status == "discusses_only" and normalized == "directly_addresses":
        return "contextual_only"
    return normalized


def compute_calibrated_confidence(
    status: ValidationStatus,
    initial_papers: List[PaperRecord],
    relevant_papers: List[ValidationEvidencePaper],
    candidate_papers_lookup: Dict[str, PaperRecord],
    llm_raw_confidence: float,
) -> Tuple[float, Dict[str, Any], EvidenceStrengthLevel, str]:
    """Compute an evidence-coverage / validation-confidence score from 5 explicit signals."""
    corpus_size_factor = min(1.0, len(relevant_papers) / 5.0)

    checked_records = [
        candidate_papers_lookup[ep.paper_id]
        for ep in relevant_papers
        if ep.paper_id in candidate_papers_lookup
    ]
    all_records = list(initial_papers) + checked_records
    if all_records:
        ft_ratio = sum(1 for p in all_records if p.access_type == "full_text_pdf") / len(all_records)
        pt_ratio = sum(1 for p in all_records if p.access_type == "partial_text") / len(all_records)
        abs_ratio = sum(1 for p in all_records if len(p.abstract) > 80) / len(all_records)
        coverage_factor = round(0.25 * abs_ratio + 0.75 * (0.30 + 0.70 * (ft_ratio + 0.5 * pt_ratio)), 3)
    else:
        ft_ratio = 0.0
        coverage_factor = 0.0

    direct_cnt = sum(1 for ep in relevant_papers if ep.relation == "directly_addresses")
    partial_cnt = sum(1 for ep in relevant_papers if ep.relation == "partially_addresses")
    context_cnt = sum(1 for ep in relevant_papers if ep.relation == "contextual_only")

    if relevant_papers:
        rel_weights = [
            1.0 if ep.domain_relevance == "direct_evidence" else 0.55
            for ep in relevant_papers
        ]
        relevance_factor = round(sum(rel_weights) / len(rel_weights), 3)

        top_sims = [
            max((mp.similarity_score for mp in ep.matched_passages), default=0.0)
            for ep in relevant_papers
        ]
        papers_with_passages = sum(1 for ep in relevant_papers if ep.matched_passages) / len(relevant_papers)
        mean_sim = sum(top_sims) / len(top_sims)
        retrieval_factor = round(
            min(1.0, 0.55 * papers_with_passages + 0.45 * min(1.0, mean_sim * 1.4)), 3
        )

        # Strength & directness of counter-evidence
        if direct_cnt >= 1:
            directness_factor = min(1.0, 0.75 + 0.1 * direct_cnt)
        elif partial_cnt >= 1:
            directness_factor = min(0.75, 0.45 + 0.1 * partial_cnt)
        elif context_cnt >= 1:
            directness_factor = 0.30
        else:
            directness_factor = 0.15
    else:
        relevance_factor = 0.0
        retrieval_factor = 0.0
        directness_factor = 0.0

    raw_score = (
        0.20 * corpus_size_factor
        + 0.22 * coverage_factor
        + 0.20 * relevance_factor
        + 0.18 * retrieval_factor
        + 0.20 * directness_factor
    )

    if status == "Insufficient Evidence":
        raw_score = min(raw_score, 0.42)
    elif direct_cnt == 0 and partial_cnt == 0 and context_cnt > 0:
        # Indirect/contextual-only evidence cannot yield high validation confidence
        raw_score = min(raw_score, 0.55)

    final_score = round(max(0.15, min(0.92, raw_score)), 2)

    if status == "Insufficient Evidence" or len(relevant_papers) == 0:
        strength_level: EvidenceStrengthLevel = "Insufficient evidence"
    elif direct_cnt >= 1 and final_score >= 0.55:
        strength_level = "Strong evidence"
    elif partial_cnt >= 1 or direct_cnt >= 1:
        strength_level = "Partial evidence"
    else:
        strength_level = "Contextual evidence"

    explanation = (
        f"Validation-confidence score ({int(final_score * 100)}%, {strength_level}) reflects "
        f"{len(relevant_papers)} domain-relevant passage-backed papers "
        f"({direct_cnt} direct, {partial_cnt} partial, {context_cnt} contextual), "
        f"{int(ft_ratio * 100)}% full-text PDF coverage across analyzed literature, "
        f"domain relevance ({relevance_factor:.2f}), and passage retrieval quality ({retrieval_factor:.2f})."
    )

    breakdown = {
        "corpus_size_factor": round(corpus_size_factor, 3),
        "full_text_coverage_factor": coverage_factor,
        "full_text_ratio": round(ft_ratio, 3),
        "evidence_relevance_factor": relevance_factor,
        "retrieval_quality_factor": retrieval_factor,
        "counter_evidence_directness_factor": round(directness_factor, 3),
        "llm_raw_confidence": round(max(0.0, min(1.0, llm_raw_confidence)), 2),
        "note": "Evidence-coverage / validation-confidence score (not a calibrated statistical probability).",
    }
    return final_score, breakdown, strength_level, explanation


async def _validate_single_gap(
    gap: ProposedGap,
    gap_idx: int,
    state: EGRAVState,
    sem: asyncio.Semaphore,
) -> ValidatedGap:
    llm = state["llm_client"]
    req = state["request"]
    emit = state["emit"]
    initial_papers = state["papers"]
    initial_titles = {_normalize_title_key(p.title) for p in initial_papers}
    initial_dois = {p.doi.lower() for p in initial_papers if p.doi}
    initial_arxiv = {p.arxiv_id.lower() for p in initial_papers if p.arxiv_id}

    async with sem:
        await emit(
            "agent_progress",
            {
                "agent": "gap_validator",
                "message": f"Decomposing {gap.gap_id} into components and searching counter-evidence for '{gap.title}'...",
            },
        )

        # Step 1: Decompose gap into atomic components + generate component-targeted adversarial queries
        gap_query_text = f"{gap.title}. {gap.description}"
        profiles = detect_gap_profiles(f"{req.topic}. {gap_query_text}")
        llm_queries: List[str] = []
        components: List[Dict[str, str]] = []
        try:
            q_resp = await llm.complete_json(
                system_prompt=(
                    "You are an adversarial research validator. Break the proposed research gap into 2-4 atomic "
                    "components (e.g., Component A, Component B, and their Integration if applicable), then generate "
                    "2-3 targeted academic search queries anchored to the user's research topic to test each component."
                ),
                user_prompt=(
                    f"Research Topic (must stay in this domain): {req.topic}\n"
                    f"Proposed Gap Title: {gap.title}\n"
                    f"Proposed Gap Description: {gap.description}\n"
                    'Return JSON: {"components": [{"component_id": "C1", "statement": "atomic claim"}], '
                    '"queries": ["domain-anchored component query 1", "domain-anchored component query 2"]}'
                ),
                max_tokens=450,
            )
            for idx_c, c in enumerate(q_resp.get("components") or [], start=1):
                if isinstance(c, dict) and str(c.get("statement", "")).strip():
                    components.append(
                        {
                            "component_id": str(c.get("component_id") or f"C{idx_c}"),
                            "statement": str(c["statement"]).strip(),
                        }
                    )
            for q in (q_resp.get("queries") or [])[:3]:
                if isinstance(q, str) and q.strip():
                    llm_queries.append(q.strip())
        except (LLMConfigurationError, LLMProviderError):
            raise
        except Exception:
            llm_queries.append(gap.title)

        if not components:
            components = _split_gap_components_fallback(gap)

        unique_queries = build_targeted_validation_queries(req.topic, gap, llm_queries, profiles)

        # Step 2: Query OpenAlex, Semantic Scholar, arXiv for independent counter-evidence
        disc_res = await discover_papers(
            queries=unique_queries[:5],
            year_from=None,
            per_source_limit=10,
            max_results=14,
            ranking_query=f"{req.topic}. {gap.title}. {gap.description}",
            id_prefix=f"V{gap_idx}_P",
            return_status=True,
            return_detailed_status=True,
        )
        adv_papers = disc_res[0]
        adv_source_statuses: Dict[str, str] = (
            disc_res[4] if len(disc_res) >= 5 and isinstance(disc_res[4], dict) else {}
        )
        adv_source_detailed: Dict[str, Dict[str, Any]] = (
            disc_res[7] if len(disc_res) >= 8 and isinstance(disc_res[7], dict) else {}
        )

        # Strict leakage guard: exclude papers already in initial gap-generation corpus
        disjoint_papers: List[PaperRecord] = []
        excluded_leakage = 0
        for p in adv_papers:
            if _is_in_initial_corpus(p, initial_titles, initial_dois, initial_arxiv):
                excluded_leakage += 1
            else:
                disjoint_papers.append(p)

        scored_candidates: List[Tuple[PaperRecord, DomainRelevanceTier, float]] = []
        for p in disjoint_papers:
            tier, d_score = assess_domain_relevance(req.topic, gap_query_text, p)
            scored_candidates.append((p, tier, d_score))

        tier_rank = {"direct_evidence": 0, "related_domain": 1, "irrelevant": 2}
        scored_candidates.sort(key=lambda item: (tier_rank[item[1]], -item[2], -item[0].relevance_score))
        selected_triples = scored_candidates[:6]
        candidate_papers = [item[0] for item in selected_triples]
        pre_domain_map: Dict[str, Tuple[DomainRelevanceTier, float]] = {}

        for idx, (p, tier, d_score) in enumerate(selected_triples, start=1):
            p.paper_id = f"V{gap_idx}_P{idx}"
            pre_domain_map[p.paper_id] = (tier, d_score)

        non_irrelevant_candidates = [
            p for p in candidate_papers if pre_domain_map[p.paper_id][0] != "irrelevant"
        ]
        if non_irrelevant_candidates:
            await verify_paper_metadata(non_irrelevant_candidates)
            await enrich_paper_passages(
                non_irrelevant_candidates,
                fetch_pdfs=req.fetch_pdfs,
                max_pdf_papers=2,
            )

        for p in candidate_papers:
            if not p.passages and p.abstract.strip():
                p.passages = chunk_text_into_passages(
                    p.paper_id, p.abstract, default_section="Abstract"
                )

        # Step 3: Per-paper FAISS passage matching + NLI scoring
        nli_verifier = get_nli_verifier()
        matched_by_paper: Dict[str, List[MatchedPassage]] = {}
        for p in non_irrelevant_candidates:
            if not p.passages:
                continue
            p_store = PassageVectorStore(
                embedding_mode=req.embedding_mode or settings.embedding_mode,
                llm_client=llm,
                sentence_transformer_model=settings.sentence_transformer_model,
            )
            await p_store.build(p.passages)
            hits = await p_store.query(gap_query_text, top_k=min(3, len(p.passages)))
            for psg, score in hits:
                nli_label, ent_score = score_passage_entailment(
                    gap_query_text, psg.text, score, verifier=nli_verifier
                )
                nli_pair = nli_verifier.predict_pair(premise=psg.text, hypothesis=gap_query_text)
                matched_by_paper.setdefault(p.paper_id, []).append(
                    MatchedPassage(
                        passage_id=psg.passage_id,
                        section=psg.section,
                        quote=psg.text[:360],
                        page_number=psg.page_number,
                        block_type=psg.block_type,
                        similarity_score=score,
                        nli_label=nli_label,
                        entailment_score=ent_score,
                        nli_relation=nli_pair.label,
                        contradiction_score=nli_pair.contradiction_score,
                        nli_backend=nli_pair.backend,
                    )
                )

        if len(non_irrelevant_candidates) == 0:
            irrel_count = len(candidate_papers)
            conf, breakdown, strength_lvl, conf_exp = compute_calibrated_confidence(
                "Insufficient Evidence", initial_papers, [], {}, 0.2
            )
            comp_assessments = [
                GapComponentAssessment(
                    component_id=c["component_id"],
                    component_statement=c["statement"],
                    status="insufficiently_investigated",
                    explanation="No domain-relevant counter-evidence papers were retrieved for this component.",
                )
                for c in components
            ]
            refined = (
                f"Insufficient domain-relevant counter-evidence retrieved to validate '{gap.description}' within searched literature."
            )
            rejected_audit_papers = [
                ValidationEvidencePaper(
                    paper_id=p.paper_id,
                    title=p.title,
                    year=p.year,
                    authors=p.authors,
                    doi=p.doi,
                    url=p.url,
                    source=p.source,
                    domain_relevance="irrelevant",
                    domain_relevance_score=pre_domain_map[p.paper_id][1],
                    relation="irrelevant",
                    relevance_explanation="Excluded as off-domain / irrelevant during domain relevance filtering.",
                    implementation_status="contextual",
                    overlap_score=0.0,
                    matched_passages=[],
                )
                for p in candidate_papers
            ]
            failed_sources = [f"{k} ({v})" for k, v in adv_source_statuses.items() if v != "ok"]
            src_note = (
                f" Retrieval source failure(s): {', '.join(failed_sources)}; continued with available sources."
                if failed_sources
                else ""
            )
            zero_search_status = "extraction_failed" if failed_sources else "evidence_not_found_after_search"
            evolution = GapEvolution(
                original_gap_statement=gap.description,
                initial_supporting_papers=gap.evidence_paper_ids,
                initial_supporting_passages=gap.evidence_passage_ids,
                initial_confidence=gap.initial_confidence,
                adversarial_queries=unique_queries,
                counter_evidence_summary=f"No domain-relevant counter-evidence papers retrieved outside the initial corpus ({irrel_count} irrelevant excluded).",
                evidence_classifications={"directly_addresses": 0, "partially_addresses": 0, "contextual_only": 0, "irrelevant": irrel_count},
                components_addressed=[],
                components_partially_addressed=[],
                components_insufficiently_investigated=[f"[{c['component_id']}] {c['statement']}" for c in components],
                final_validation_status="Insufficient Evidence",
                refined_gap_statement=refined,
                recommended_research_direction="Refine domain-specific keywords or inspect venue databases manually.",
            )
            return ValidatedGap(
                gap_id=gap.gap_id,
                title=gap.title,
                description=gap.description,
                refined_gap_statement=refined,
                status="Insufficient Evidence",
                evidence_strength_level=strength_lvl,
                confidence_score=conf,
                confidence_breakdown=breakdown,
                confidence_explanation=conf_exp,
                uncertainty_notes=(
                    "No domain-relevant counter-evidence papers outside the initial corpus were retrieved "
                    f"(excluded {excluded_leakage} initial-corpus and {irrel_count} off-domain candidates).{src_note} "
                    "Validation-confidence score reflects evidence coverage, not a calibrated statistical probability."
                ),
                search_queries_used=unique_queries,
                adversarial_papers_checked=0,
                excluded_leakage_papers=excluded_leakage,
                excluded_irrelevant_papers=irrel_count,
                component_assessments=comp_assessments,
                evolution=evolution,
                evidence_papers=rejected_audit_papers,
                evidence_passage_ids=gap.evidence_passage_ids,
                accepted_passage_ids=[],
                contextual_passage_ids=[],
                rejected_passage_ids=[],
                consistency_checks=[
                    "Verified consistent: 0 domain-relevant counter-evidence papers; all components remain insufficiently investigated and status set to Insufficient Evidence."
                ],
                source_statuses=adv_source_statuses,
                sources_detailed_status=adv_source_detailed,
                search_outcome_status=zero_search_status,  # type: ignore[arg-type]
                synthesis_reasoning=(
                    (
                        f"Adversarial retrieval encountered source failure(s) ({', '.join(failed_sources)}) and yielded 0 domain-relevant counter-evidence papers; "
                        "this retrieval gap is NOT proof that no counter-evidence exists."
                    )
                    if failed_sources
                    else (
                        "No domain-relevant adversarial papers were found outside the initial corpus after completed search. "
                        "Per EGRAV policy, this is classified as Insufficient Evidence rather than claiming unexplored novelty."
                    )
                ),
                recommended_next_step="Refine domain-specific keywords or check venue databases manually.",
            )

        adv_context = []
        for p in non_irrelevant_candidates:
            tier, d_score = pre_domain_map[p.paper_id]
            top_matches = matched_by_paper.get(p.paper_id, [])[:3]
            adv_context.append(
                {
                    "paper_id": p.paper_id,
                    "title": p.title,
                    "year": p.year,
                    "doi": p.doi,
                    "source": p.source,
                    "access_type": p.access_type,
                    "pre_domain_tier": tier,
                    "pre_domain_score": d_score,
                    "abstract": p.abstract[:900],
                    "top_matched_passages": [m.model_dump() for m in top_matches],
                }
            )

        system_prompt = (
            "You are an independent adversarial Research Gap Validation Agent.\n"
            "CRITICAL RULES:\n"
            "1. Domain & Task Precision (avoid false direct evidence): Distinguish papers that merely discuss a broader/adjacent "
            "problem (e.g., general remote sensing, irrigation, water status, yield estimation, or crop phenotyping instead of UAV crop disease thresholding; "
            "generic CNN leaf classification instead of whole-leaf vs. lesion-cropped granularity comparison; "
            "or general Grad-CAM/saliency maps instead of physiology-aligned XAI validated against biological symptoms/pathology annotations). "
            "Set 'implementation_status' to 'implemented_solution', 'discusses_only', or 'contextual'. "
            "Papers marked 'contextual' MUST be classified 'contextual_only', NOT 'directly_addresses' or 'partially_addresses'.\n"
            "2. Evidence Classification: For each paper assign 'domain_relevance' ('direct_evidence' | 'related_domain' | 'irrelevant') "
            "and 'relation' ('directly_addresses' | 'partially_addresses' | 'contextual_only' | 'irrelevant').\n"
            "3. Component-Wise Analysis: Evaluate EVERY provided gap component independently, identifying which components are "
            "'addressed', 'partially_addressed', or 'insufficiently_investigated' using only papers with matched passages.\n"
            "4. Consistency & Refined Gap Statement: Your refined gap statement and synthesis_reasoning MUST strictly align with component statuses "
            "(never describe an insufficiently_investigated component as partially_addressed without explaining why, and never say 'Potentially Unexplored' when status is Insufficient Evidence or Partially Addressed)."
        )
        user_prompt = f"""Topic: {req.topic}

Proposed Gap ({gap.gap_id}):
Original Statement: {gap.description}
Components to Evaluate Independently:
{json.dumps(components, indent=2)}

Candidate Counter-Evidence Papers & Matched Passages:
{json.dumps(adv_context, indent=2)}

Return JSON:
{{
  "status": "Already Addressed | Partially Addressed | Potentially Unexplored | Insufficient Evidence",
  "refined_gap_statement": "evidence-grounded refined statement reflecting what remains open or why already addressed",
  "confidence_score": 0.72,
  "uncertainty_notes": "explicit note on corpus coverage, abstract-only papers, and retrieval limits",
  "contextual_exclusion_notes": "explain why any contextual_only papers were not treated as direct counter-evidence",
  "synthesis_reasoning": "evidence-grounded comparison citing paper_ids and passage_ids",
  "recommended_next_step": "concrete research direction",
  "component_assessments": [
    {{
      "component_id": "C1",
      "component_statement": "component text",
      "status": "addressed | partially_addressed | insufficiently_investigated",
      "supporting_paper_ids": ["V1_P1"],
      "supporting_passage_ids": ["V1_P1_S1"],
      "explanation": "whether counter-evidence implements this component or leaves it open"
    }}
  ],
  "paper_assessments": [
    {{
      "paper_id": "V1_P1",
      "domain_relevance": "direct_evidence | related_domain | irrelevant",
      "implementation_status": "implemented_solution | discusses_only | contextual",
      "relation": "directly_addresses | partially_addresses | contextual_only | irrelevant",
      "relevance_explanation": "how this paper relates to or challenges the proposed gap",
      "objectives_comparison": "objective overlap",
      "methods_comparison": "methodology/model overlap",
      "datasets_comparison": "dataset overlap",
      "experimental_conditions_comparison": "experimental condition comparison",
      "overlap_score": 0.75
    }}
  ]
}}"""

        eval_data: Dict[str, Any] = {}
        try:
            raw_eval = await llm.complete_json(system_prompt, user_prompt, max_tokens=2800)
            if isinstance(raw_eval, dict):
                eval_data = raw_eval
        except (LLMConfigurationError, LLMProviderError):
            raise
        except Exception:
            eval_data = {}

        assessments_map = {
            str(a.get("paper_id")): a
            for a in (eval_data.get("paper_assessments") or [])
            if isinstance(a, dict) and a.get("paper_id")
        }

        evidence_papers: List[ValidationEvidencePaper] = []
        excluded_irrelevant = len(candidate_papers) - len(non_irrelevant_candidates)
        candidate_lookup = {p.paper_id: p for p in candidate_papers}

        for p in candidate_papers:
            pre_tier, d_score = pre_domain_map[p.paper_id]
            assess = assessments_map.get(p.paper_id, {})
            llm_tier = str(assess.get("domain_relevance", pre_tier)).strip().lower()
            if llm_tier not in {"direct_evidence", "related_domain", "irrelevant"}:
                llm_tier = pre_tier

            final_tier: DomainRelevanceTier = (
                "irrelevant"
                if (pre_tier == "irrelevant" or llm_tier == "irrelevant")
                else llm_tier  # type: ignore[assignment]
            )

            impl_raw = str(assess.get("implementation_status", "contextual")).strip().lower()
            impl_status: ImplementationStatus = (
                impl_raw
                if impl_raw in {"implemented_solution", "discusses_only", "contextual"}
                else "contextual"
            )  # type: ignore[assignment]

            raw_matched = matched_by_paper.get(p.paper_id, [])
            full_paper_text = f"{p.title}. {p.abstract} {' '.join(m.quote for m in raw_matched)}".strip()

            guard_notes: List[str] = []
            has_passages = len(raw_matched) > 0
            final_rel = _normalize_relation(
                assess.get("relation"),
                has_passages=has_passages,
                domain_tier=final_tier,
                impl_status=impl_status,
            )

            # NLI availability / non-implemented solution guard:
            # Related-method / discusses_only papers or unavailable NLI cannot establish directly_addresses.
            if any(mp.nli_relation in {"unavailable", "error"} for mp in raw_matched) and final_rel in {
                "directly_addresses",
                "partially_addresses",
            }:
                final_rel = "contextual_only"
                impl_status = "contextual"
                guard_notes.append(
                    "NLI verifier unavailable/errored during passage check; downgraded from direct/partial counter-evidence."
                )

            if impl_status == "discusses_only" and final_rel == "directly_addresses":
                final_rel = "contextual_only"
                guard_notes.append(
                    "Paper discusses the problem/method without an implemented evaluation; treated as contextual rather than directly addressing the gap."
                )

            # General research-problem alignment check (prevents terminology-only false positives across any domain)
            if final_tier != "irrelevant" and final_rel in {"directly_addresses", "partially_addresses"}:
                prob_aligned, align_reason = assess_research_problem_alignment(
                    topic=req.topic,
                    gap_text=gap_query_text,
                    paper=p,
                    matched_passages=raw_matched,
                    assessment=assess,
                )
                if not prob_aligned:
                    impl_status = "contextual"
                    final_rel = "contextual_only"
                    if final_tier == "direct_evidence":
                        final_tier = "related_domain"
                    guard_notes.append(align_reason)

            # Specialized Domain/Task Precision Guards (G2 granularity, G3 physiology XAI, G4 UAV disease)
            if "image_granularity" in profiles and final_tier != "irrelevant":
                if _is_off_target_for_granularity(full_paper_text):
                    final_tier = "irrelevant"
                    final_rel = "irrelevant"
                    impl_status = "contextual"
                    guard_notes.append(
                        "Off-target for leaf-vs-lesion granularity: general crop/leaf disease study without lesion cropping, segmentation, or granularity evaluation."
                    )

            if "physiology_xai" in profiles and final_tier != "irrelevant":
                xai_lvl = classify_xai_evidence_level(full_paper_text)
                if xai_lvl == "general_xai_only":
                    impl_status = "contextual"
                    if final_rel in {"directly_addresses", "partially_addresses"}:
                        final_rel = "contextual_only"
                    guard_notes.append(
                        "General XAI (Grad-CAM/saliency only) without diseased-region localization metrics, plant-pathology expert validation, or physiological symptom grounding; excluded from direct XAI counter-evidence."
                    )
                elif xai_lvl in {"lesion_localizing", "expert_validated"}:
                    if final_rel == "directly_addresses":
                        final_rel = "partially_addresses"
                    guard_notes.append(
                        f"XAI tier '{xai_lvl.replace('_', ' ')}' provides lesion/pathology-level evidence without full physiological symptom grounding."
                    )
                elif xai_lvl == "physiology_grounded":
                    guard_notes.append(
                        "XAI tier 'physiology grounded' links visual attributions to biological/pathological plant symptoms."
                    )

            if "uav_thresholding" in profiles and final_tier != "irrelevant":
                if _is_adjacent_agri_without_disease_focus(p.title, p.abstract):
                    impl_status = "contextual"
                    if final_rel in {"directly_addresses", "partially_addresses"}:
                        final_rel = "contextual_only"
                    guard_notes.append(
                        "Focuses on adjacent agricultural remote sensing (irrigation, water status, yield estimation, or crop phenotyping) rather than primary UAV crop disease thresholding; retained as contextual background only."
                    )

            if final_tier == "irrelevant" or final_rel == "irrelevant":
                final_tier = "irrelevant"
                final_rel = "irrelevant"
                if p in non_irrelevant_candidates:
                    excluded_irrelevant += 1

            ev_cat = _relation_to_evidence_category(final_rel)
            # Keep up to 2 passages on rejected papers for auditability, tagged rejected_irrelevant (never counted!)
            kept_raw = raw_matched[:2] if final_rel == "irrelevant" else raw_matched[:3]
            passages_for_p = [
                mp.model_copy(update={"evidence_category": ev_cat}) for mp in kept_raw
            ]

            explanation = str(
                assess.get("relevance_explanation")
                or (
                    "Excluded as off-domain / irrelevant to the research topic."
                    if final_tier == "irrelevant"
                    else (p.abstract[:220] + "..." if len(p.abstract) > 220 else p.abstract)
                )
                or "Retrieved during adversarial literature check."
            )
            if guard_notes:
                explanation = f"{explanation} [{' '.join(guard_notes)}]".strip()

            overlap_val = (
                0.0
                if final_tier == "irrelevant"
                else round(max(0.0, min(1.0, float(assess.get("overlap_score", 0.0) or 0.0))), 2)
            )

            evidence_papers.append(
                ValidationEvidencePaper(
                    paper_id=p.paper_id,
                    title=p.title,
                    year=p.year,
                    authors=p.authors,
                    doi=p.doi,
                    url=p.url,
                    source=p.source,
                    domain_relevance=final_tier,
                    domain_relevance_score=d_score,
                    relation=final_rel,
                    relevance_explanation=explanation,
                    objectives_comparison=str(assess.get("objectives_comparison") or ""),
                    methods_comparison=str(assess.get("methods_comparison") or ""),
                    datasets_comparison=str(assess.get("datasets_comparison") or ""),
                    experimental_conditions_comparison=str(
                        assess.get("experimental_conditions_comparison") or ""
                    ),
                    implementation_status=impl_status,
                    overlap_score=overlap_val,
                    matched_passages=passages_for_p,
                )
            )

        relevant_ev_papers = [
            ep
            for ep in evidence_papers
            if ep.domain_relevance != "irrelevant"
            and ep.relation != "irrelevant"
            and len(ep.matched_passages) > 0
        ]
        accepted_ev_papers = [
            ep
            for ep in relevant_ev_papers
            if ep.relation in {"directly_addresses", "partially_addresses"}
        ]
        valid_comp_pids = {ep.paper_id for ep in accepted_ev_papers}
        valid_comp_psg_ids = {
            mp.passage_id for ep in accepted_ev_papers for mp in ep.matched_passages
        }

        # Parse & validate component-wise assessments strictly against accepted passage-backed counter-evidence
        topic_concepts = _to_concepts(req.topic)
        substrate_concepts = _to_concepts(" ".join(_SUBSTRATE_TOKENS))
        ev_paper_map = {ep.paper_id: ep for ep in accepted_ev_papers}

        comp_assessments: List[GapComponentAssessment] = []
        raw_comps = eval_data.get("component_assessments") or []
        for idx_c, rc in enumerate(raw_comps, start=1):
            if not isinstance(rc, dict) or not str(rc.get("component_statement", "")).strip():
                continue
            comp_stmt = str(rc["component_statement"]).strip()
            comp_id = str(rc.get("component_id") or f"C{idx_c}")
            spids = [str(pid) for pid in (rc.get("supporting_paper_ids") or []) if str(pid) in valid_comp_pids]
            spsgs = [str(pid) for pid in (rc.get("supporting_passage_ids") or []) if str(pid) in valid_comp_psg_ids]
            cst = str(rc.get("status", "insufficiently_investigated")).strip().lower()
            expl = str(rc.get("explanation") or "").strip()
            if cst not in {"addressed", "partially_addressed", "insufficiently_investigated"}:
                cst = "insufficiently_investigated"
            if not spids and cst in {"addressed", "partially_addressed"}:
                cst = "insufficiently_investigated"

            # Step 2: Verify retrieved passages for cited paper(s) actually cover this component's concepts/NLI
            if cst in {"addressed", "partially_addressed"} and spids:
                comp_core = _to_concepts(comp_stmt) - topic_concepts - substrate_concepts
                if not comp_core:
                    comp_core = _to_concepts(comp_stmt) - substrate_concepts or _to_concepts(comp_stmt)
                ev_texts: List[str] = []
                for spid in spids:
                    ep_obj = ev_paper_map.get(spid)
                    cand_obj = candidate_lookup.get(spid)
                    if ep_obj:
                        ev_texts.extend(mp.quote for mp in ep_obj.matched_passages)
                    if cand_obj:
                        ev_texts.append(cand_obj.title)
                        ev_texts.append(cand_obj.abstract)
                ev_combined = " ".join(ev_texts)
                ev_concepts = _to_concepts(ev_combined)
                comp_overlap = len(comp_core & ev_concepts) / max(1, len(comp_core))
                nli_comp = nli_verifier.predict_pair(premise=ev_combined[:1500], hypothesis=comp_stmt)
                if not nli_comp.available:
                    cst = "insufficiently_investigated"
                    spids = []
                    spsgs = []
                    expl = f"{expl} [Downgraded: NLI unavailable for component verification.]".strip()
                elif comp_core and (len(comp_core & ev_concepts) == 0 or (len(comp_core) >= 2 and comp_overlap < 0.30)):
                    cst = "insufficiently_investigated"
                    spids = []
                    spsgs = []
                    expl = (
                        f"{expl} [Component guard: retrieved passages from cited paper(s) do not establish '{comp_stmt}'.]"
                    ).strip()

            comp_assessments.append(
                GapComponentAssessment(
                    component_id=comp_id,
                    component_statement=comp_stmt,
                    status=cst,  # type: ignore[arg-type]
                    supporting_paper_ids=spids,
                    supporting_passage_ids=spsgs,
                    explanation=expl,
                )
            )

        # If a multi-component gap has at least one component still unaddressed, prevent any single paper
        # from retaining an overclaimed 'directly_addresses' label.
        if (
            len(comp_assessments) >= 2
            and any(ca.status == "insufficiently_investigated" for ca in comp_assessments)
            and any(ca.status in {"addressed", "partially_addressed"} for ca in comp_assessments)
        ):
            for idx_ep, ep in enumerate(evidence_papers):
                if ep.relation == "directly_addresses":
                    updated_passages = [
                        mp.model_copy(update={"evidence_category": "accepted_partial"}) for mp in ep.matched_passages
                    ]
                    evidence_papers[idx_ep] = ep.model_copy(
                        update={
                            "relation": "partially_addresses",
                            "matched_passages": updated_passages,
                            "relevance_explanation": f"{ep.relevance_explanation} [Scoped to Partially Addressed: covers subset of gap components.]".strip(),
                        }
                    )
            relevant_ev_papers = [
                ep
                for ep in evidence_papers
                if ep.domain_relevance != "irrelevant"
                and ep.relation != "irrelevant"
                and len(ep.matched_passages) > 0
            ]
            accepted_ev_papers = [
                ep
                for ep in relevant_ev_papers
                if ep.relation in {"directly_addresses", "partially_addresses"}
            ]

        if not comp_assessments:
            comp_assessments = [
                GapComponentAssessment(
                    component_id=c["component_id"],
                    component_statement=c["statement"],
                    status="insufficiently_investigated",
                    explanation="Component evaluated against retrieved evidence.",
                )
                for c in components
            ]

        raw_status: ValidationStatus = eval_data.get("status", "Insufficient Evidence")  # type: ignore[assignment]
        if raw_status not in VALID_STATUSES:
            raw_status = "Insufficient Evidence"

        direct_addr_cnt = sum(1 for ep in relevant_ev_papers if ep.relation == "directly_addresses")
        partial_addr_cnt = sum(1 for ep in relevant_ev_papers if ep.relation == "partially_addresses")

        status, refined_statement, synth_reasoning, comp_assessments, consistency_checks = reconcile_gap_consistency(
            gap_description=gap.description,
            raw_status=raw_status,
            refined_statement=str(eval_data.get("refined_gap_statement") or "").strip(),
            synthesis_reasoning=str(
                eval_data.get("synthesis_reasoning")
                or "Evaluated proposed gap against domain-filtered, passage-backed counter-evidence literature."
            ),
            comp_assessments=comp_assessments,
            accepted_ev_papers=accepted_ev_papers,
            relevant_ev_papers=relevant_ev_papers,
            direct_addr_cnt=direct_addr_cnt,
            partial_addr_cnt=partial_addr_cnt,
        )

        llm_raw_conf = float(eval_data.get("confidence_score", 0.55) or 0.55)
        calibrated_conf, conf_breakdown, strength_lvl, conf_exp = compute_calibrated_confidence(
            status=status,
            initial_papers=initial_papers,
            relevant_papers=relevant_ev_papers,
            candidate_papers_lookup=candidate_lookup,
            llm_raw_confidence=llm_raw_conf,
        )

        contextual_papers = [ep for ep in relevant_ev_papers if ep.relation == "contextual_only"]
        contextual_note = str(eval_data.get("contextual_exclusion_notes") or "").strip()
        if not contextual_note and contextual_papers:
            ctx_ids = ", ".join(ep.paper_id for ep in contextual_papers)
            contextual_note = (
                f"Contextual papers ({ctx_ids}) discuss related concepts or adjacent tasks without "
                "implementing and evaluating the exact target mechanism/problem, so they were retained "
                "as background context and excluded from establishing direct counter-evidence."
            )

        accepted_psg_ids = list(
            dict.fromkeys(mp.passage_id for ep in accepted_ev_papers for mp in ep.matched_passages)
        )
        contextual_psg_ids = list(
            dict.fromkeys(mp.passage_id for ep in contextual_papers for mp in ep.matched_passages)
        )
        rejected_psg_ids = list(
            dict.fromkeys(
                mp.passage_id
                for ep in evidence_papers
                if ep.relation == "irrelevant" or ep.domain_relevance == "irrelevant"
                for mp in ep.matched_passages
            )
        )
        all_ev_pids = list(dict.fromkeys(list(gap.evidence_passage_ids) + accepted_psg_ids))

        failed_sources = [f"{k} ({v})" for k, v in adv_source_statuses.items() if v != "ok"]
        uncertainty_base = str(
            eval_data.get("uncertainty_notes")
            or "Validation reflects disjoint domain-relevant scholarly records and is bounded by abstract/open-access PDF coverage."
        ).strip()
        if failed_sources:
            uncertainty_base += f" Adversarial source notice: {', '.join(failed_sources)}; continued with available providers."
        if "calibrated" not in uncertainty_base.lower():
            uncertainty_base += (
                f" Validation-confidence score ({int(calibrated_conf * 100)}%, {strength_lvl}) is an "
                "evidence-coverage index, not a calibrated statistical probability."
            )

        rel_counts = {
            "directly_addresses": sum(1 for ep in evidence_papers if ep.relation == "directly_addresses"),
            "partially_addresses": sum(1 for ep in evidence_papers if ep.relation == "partially_addresses"),
            "contextual_only": sum(1 for ep in evidence_papers if ep.relation == "contextual_only"),
            "irrelevant": sum(1 for ep in evidence_papers if ep.relation == "irrelevant"),
        }
        comps_addressed = [
            f"[{ca.component_id}] {ca.component_statement}"
            for ca in comp_assessments
            if ca.status == "addressed"
        ]
        comps_partially = [
            f"[{ca.component_id}] {ca.component_statement}"
            for ca in comp_assessments
            if ca.status == "partially_addressed"
        ]
        comps_open = [
            f"[{ca.component_id}] {ca.component_statement}"
            for ca in comp_assessments
            if ca.status == "insufficiently_investigated"
        ]
        counter_summary = (
            f"Checked {len(relevant_ev_papers)} relevant passage-backed papers "
            f"({rel_counts['directly_addresses']} direct, {rel_counts['partially_addresses']} partial, "
            f"{rel_counts['contextual_only']} contextual; {rel_counts['irrelevant']} irrelevant excluded). "
            f"Accepted passages: {len(accepted_psg_ids)}, Contextual passages: {len(contextual_psg_ids)}, Rejected irrelevant passages (audit only): {len(rejected_psg_ids)}."
        )
        next_step = str(
            eval_data.get("recommended_next_step")
            or "Inspect the domain-relevant evidence papers and passages before finalizing research scope."
        )

        evolution = GapEvolution(
            original_gap_statement=gap.description,
            initial_supporting_papers=gap.evidence_paper_ids,
            initial_supporting_passages=gap.evidence_passage_ids,
            initial_confidence=gap.initial_confidence,
            adversarial_queries=unique_queries,
            counter_evidence_summary=counter_summary,
            evidence_classifications=rel_counts,
            components_addressed=comps_addressed,
            components_partially_addressed=comps_partially,
            components_insufficiently_investigated=comps_open,
            final_validation_status=status,
            refined_gap_statement=refined_statement,
            recommended_research_direction=next_step,
        )

        main_search_status = (
            "reported"
            if accepted_ev_papers
            else ("extraction_failed" if failed_sources else "evidence_not_found_after_search")
        )
        return ValidatedGap(
            gap_id=gap.gap_id,
            title=gap.title,
            description=gap.description,
            refined_gap_statement=refined_statement,
            status=status,
            evidence_strength_level=strength_lvl,
            confidence_score=calibrated_conf,
            confidence_breakdown=conf_breakdown,
            confidence_explanation=conf_exp,
            uncertainty_notes=uncertainty_base,
            contextual_exclusion_notes=contextual_note,
            search_queries_used=unique_queries,
            adversarial_papers_checked=len(relevant_ev_papers),
            excluded_leakage_papers=excluded_leakage,
            excluded_irrelevant_papers=excluded_irrelevant,
            component_assessments=comp_assessments,
            evolution=evolution,
            evidence_papers=evidence_papers,
            evidence_passage_ids=all_ev_pids,
            accepted_passage_ids=accepted_psg_ids,
            contextual_passage_ids=contextual_psg_ids,
            rejected_passage_ids=rejected_psg_ids,
            consistency_checks=consistency_checks,
            source_statuses=adv_source_statuses,
            sources_detailed_status=adv_source_detailed,
            search_outcome_status=main_search_status,  # type: ignore[arg-type]
            synthesis_reasoning=synth_reasoning,
            recommended_next_step=next_step,
        )


async def run_gap_validator_agent(state: EGRAVState) -> EGRAVState:
    t0 = time.perf_counter()
    emit = state["emit"]
    proposed_gaps = state["proposed_gaps"]

    await emit(
        "agent_started",
        {
            "agent": "gap_validator",
            "label": "Agent 5: Adversarial Counter-Evidence Validation",
            "message": f"Independently challenging {len(proposed_gaps)} proposed gaps with component-wise analysis, domain filtering & NLI scoring...",
        },
    )

    if not proposed_gaps:
        elapsed = round(time.perf_counter() - t0, 2)
        timings = dict(state.get("agent_timings", {}))
        timings["gap_validator"] = elapsed
        await emit(
            "agent_completed",
            {
                "agent": "gap_validator",
                "duration_s": elapsed,
                "message": "No candidate gaps were proposed by Agent 4; skipping adversarial validation.",
            },
        )
        return {"validated_gaps": [], "agent_timings": timings}

    sem = asyncio.Semaphore(1 if state["llm_client"].provider == "gemini" else 2)
    validated = await asyncio.gather(
        *[
            _validate_single_gap(gap, idx, state, sem)
            for idx, gap in enumerate(proposed_gaps, start=1)
        ]
    )

    elapsed = round(time.perf_counter() - t0, 2)
    timings = dict(state.get("agent_timings", {}))
    timings["gap_validator"] = elapsed

    counts = {s: 0 for s in VALID_STATUSES}
    for vg in validated:
        counts[vg.status] = counts.get(vg.status, 0) + 1

    await emit(
        "agent_completed",
        {
            "agent": "gap_validator",
            "duration_s": elapsed,
            "status_counts": counts,
            "message": (
                f"Validated {len(validated)} gaps — "
                f"{counts['Already Addressed']} Already Addressed, "
                f"{counts['Partially Addressed']} Partially Addressed, "
                f"{counts['Potentially Unexplored']} Potentially Unexplored, "
                f"{counts['Insufficient Evidence']} Insufficient Evidence."
            ),
        },
    )

    return {"validated_gaps": list(validated), "agent_timings": timings}
