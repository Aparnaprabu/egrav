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
from app.nlp.nli import score_passage_entailment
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

    score = round(
        min(1.0, 0.50 * topic_overlap + 0.25 * combined_overlap + 0.25 * min(1.0, tfidf_sim * 2.5)),
        3,
    )

    if topic_anchors and topic_overlap == 0.0 and tfidf_sim < 0.12:
        return "irrelevant", score
    if topic_overlap >= 0.45 and (tfidf_sim >= 0.14 or combined_overlap >= 0.30):
        return "direct_evidence", score
    if topic_overlap > 0.0 or tfidf_sim >= 0.14:
        return "related_domain", score
    return "irrelevant", score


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
        queries: List[str] = [f"{req.topic} {gap.title}"]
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
                    queries.append(q.strip())
        except (LLMConfigurationError, LLMProviderError):
            raise
        except Exception:
            queries.append(gap.title)

        if not components:
            components = _split_gap_components_fallback(gap)

        seen_q = set()
        unique_queries: List[str] = []
        for q in queries:
            ql = q.lower().strip()
            if ql not in seen_q:
                seen_q.add(ql)
                unique_queries.append(q)

        # Step 2: Query OpenAlex, Semantic Scholar, arXiv for independent counter-evidence
        adv_papers, _, _, _ = await discover_papers(
            queries=unique_queries[:4],
            year_from=None,
            per_source_limit=10,
            max_results=14,
            ranking_query=f"{req.topic}. {gap.title}. {gap.description}",
            id_prefix=f"V{gap_idx}_P",
        )

        # Strict leakage guard: exclude papers already in initial gap-generation corpus
        disjoint_papers: List[PaperRecord] = []
        excluded_leakage = 0
        for p in adv_papers:
            if _is_in_initial_corpus(p, initial_titles, initial_dois, initial_arxiv):
                excluded_leakage += 1
            else:
                disjoint_papers.append(p)

        gap_query_text = f"{gap.title}. {gap.description}"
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
                nli_label, ent_score = score_passage_entailment(gap_query_text, psg.text, score)
                matched_by_paper.setdefault(p.paper_id, []).append(
                    MatchedPassage(
                        passage_id=psg.passage_id,
                        section=psg.section,
                        quote=psg.text[:360],
                        similarity_score=score,
                        nli_label=nli_label,
                        entailment_score=ent_score,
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
            refined = f"Insufficient evidence retrieved to validate '{gap.description}' within searched literature."
            evolution = GapEvolution(
                original_gap_statement=gap.description,
                initial_supporting_papers=gap.evidence_paper_ids,
                initial_supporting_passages=gap.evidence_passage_ids,
                initial_confidence=gap.initial_confidence,
                adversarial_queries=unique_queries,
                counter_evidence_summary="No domain-relevant counter-evidence papers retrieved outside the initial corpus.",
                evidence_classifications={"directly_addresses": 0, "partially_addresses": 0, "contextual_only": 0, "irrelevant": irrel_count},
                components_addressed=[],
                components_insufficiently_investigated=[c["statement"] for c in components],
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
                    f"(excluded {excluded_leakage} initial-corpus and {irrel_count} off-domain candidates). "
                    "Validation-confidence score reflects evidence coverage, not a calibrated statistical probability."
                ),
                search_queries_used=unique_queries,
                adversarial_papers_checked=0,
                excluded_leakage_papers=excluded_leakage,
                excluded_irrelevant_papers=irrel_count,
                component_assessments=comp_assessments,
                evolution=evolution,
                evidence_papers=[],
                evidence_passage_ids=gap.evidence_passage_ids,
                synthesis_reasoning=(
                    "No domain-relevant adversarial papers were found outside the initial corpus. "
                    "Per EGRAV policy, this is classified as Insufficient Evidence rather than claiming unexplored novelty."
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
            "problem (e.g., general remote sensing or crop mapping instead of crop disease detection; general index computation instead of "
            "automated disease-specific threshold selection; merely mentioning a problem vs. actually implementing and evaluating a solution). "
            "Set 'implementation_status' to 'implemented_solution', 'discusses_only', or 'contextual'. "
            "Papers marked 'contextual' MUST be classified 'contextual_only', NOT 'directly_addresses' or 'partially_addresses'.\n"
            "2. Evidence Classification: For each paper assign 'domain_relevance' ('direct_evidence' | 'related_domain' | 'irrelevant') "
            "and 'relation' ('directly_addresses' | 'partially_addresses' | 'contextual_only' | 'irrelevant').\n"
            "3. Component-Wise Analysis: Evaluate EVERY provided gap component independently, identifying which components are "
            "'addressed', 'partially_addressed', or 'insufficiently_investigated' using only papers with matched passages.\n"
            "4. Refined Gap Statement: Rewrite a precise refined gap statement reflecting what counter-evidence addressed vs. what remains open. "
            "If unexplored, phrase strictly as 'Potentially Unexplored within the retrieved literature'—NEVER claim global novelty."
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

            passages_for_p = matched_by_paper.get(p.paper_id, [])[:3] if final_tier != "irrelevant" else []
            final_rel = _normalize_relation(
                assess.get("relation"),
                has_passages=len(passages_for_p) > 0,
                domain_tier=final_tier,
                impl_status=impl_status,
            )

            if final_tier == "irrelevant" or final_rel == "irrelevant":
                final_tier = "irrelevant"
                final_rel = "irrelevant"
                if p in non_irrelevant_candidates:
                    excluded_irrelevant += 1

            explanation = str(
                assess.get("relevance_explanation")
                or (
                    "Excluded as off-domain / irrelevant to the research topic."
                    if final_tier == "irrelevant"
                    else (p.abstract[:220] + "..." if len(p.abstract) > 220 else p.abstract)
                )
                or "Retrieved during adversarial literature check."
            )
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
        valid_rel_pids = {ep.paper_id for ep in relevant_ev_papers}
        valid_rel_psg_ids = {
            mp.passage_id for ep in relevant_ev_papers for mp in ep.matched_passages
        }

        # Parse & validate component-wise assessments against passage-backed relevant papers
        comp_assessments: List[GapComponentAssessment] = []
        raw_comps = eval_data.get("component_assessments") or []
        for idx_c, rc in enumerate(raw_comps, start=1):
            if not isinstance(rc, dict) or not str(rc.get("component_statement", "")).strip():
                continue
            spids = [str(pid) for pid in (rc.get("supporting_paper_ids") or []) if str(pid) in valid_rel_pids]
            spsgs = [str(pid) for pid in (rc.get("supporting_passage_ids") or []) if str(pid) in valid_rel_psg_ids]
            cst = str(rc.get("status", "insufficiently_investigated")).strip().lower()
            if cst not in {"addressed", "partially_addressed", "insufficiently_investigated"}:
                cst = "insufficiently_investigated"
            if not spids and cst in {"addressed", "partially_addressed"}:
                cst = "insufficiently_investigated"
            comp_assessments.append(
                GapComponentAssessment(
                    component_id=str(rc.get("component_id") or f"C{idx_c}"),
                    component_statement=str(rc["component_statement"]).strip(),
                    status=cst,  # type: ignore[arg-type]
                    supporting_paper_ids=spids,
                    supporting_passage_ids=spsgs,
                    explanation=str(rc.get("explanation") or "").strip(),
                )
            )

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

        status: ValidationStatus = eval_data.get("status", "Insufficient Evidence")  # type: ignore[assignment]
        if status not in VALID_STATUSES:
            status = "Insufficient Evidence"

        direct_addr_cnt = sum(1 for ep in relevant_ev_papers if ep.relation == "directly_addresses")
        partial_addr_cnt = sum(1 for ep in relevant_ev_papers if ep.relation == "partially_addresses")
        comp_addr_cnt = sum(1 for ca in comp_assessments if ca.status == "addressed")
        comp_part_cnt = sum(1 for ca in comp_assessments if ca.status == "partially_addressed")
        comp_open_cnt = sum(1 for ca in comp_assessments if ca.status == "insufficiently_investigated")

        if len(relevant_ev_papers) == 0:
            status = "Insufficient Evidence"
        elif direct_addr_cnt >= 1 and comp_open_cnt == 0:
            status = "Already Addressed"
        elif (direct_addr_cnt >= 1 or partial_addr_cnt >= 1) and (comp_open_cnt > 0 or partial_addr_cnt >= 1):
            status = "Partially Addressed"
        elif direct_addr_cnt == 0 and partial_addr_cnt == 0:
            if comp_addr_cnt > 0 or comp_part_cnt > 0:
                status = "Partially Addressed"
            elif len(relevant_ev_papers) >= 2 and any(
                ep.domain_relevance == "direct_evidence" for ep in relevant_ev_papers
            ):
                status = "Potentially Unexplored" if status == "Potentially Unexplored" else "Insufficient Evidence"
            else:
                status = "Insufficient Evidence"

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

        refined_statement = str(eval_data.get("refined_gap_statement") or "").strip()
        if not refined_statement:
            if status == "Potentially Unexplored":
                refined_statement = f"Potentially unexplored within the retrieved literature: {gap.description}"
            else:
                refined_statement = gap.description

        all_ev_pids = list(gap.evidence_passage_ids)
        for ep in relevant_ev_papers:
            for mp in ep.matched_passages:
                if mp.passage_id not in all_ev_pids:
                    all_ev_pids.append(mp.passage_id)

        uncertainty_base = str(
            eval_data.get("uncertainty_notes")
            or "Validation reflects disjoint domain-relevant scholarly records and is bounded by abstract/open-access PDF coverage."
        ).strip()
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
            if ca.status in {"addressed", "partially_addressed"}
        ]
        comps_open = [
            f"[{ca.component_id}] {ca.component_statement}"
            for ca in comp_assessments
            if ca.status == "insufficiently_investigated"
        ]
        counter_summary = (
            f"Checked {len(relevant_ev_papers)} relevant passage-backed papers "
            f"({rel_counts['directly_addresses']} direct, {rel_counts['partially_addresses']} partial, "
            f"{rel_counts['contextual_only']} contextual; {rel_counts['irrelevant']} irrelevant excluded)."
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
            components_insufficiently_investigated=comps_open,
            final_validation_status=status,
            refined_gap_statement=refined_statement,
            recommended_research_direction=next_step,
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
            synthesis_reasoning=str(
                eval_data.get("synthesis_reasoning")
                or "Evaluated proposed gap against domain-filtered, passage-backed counter-evidence literature."
            ),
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
