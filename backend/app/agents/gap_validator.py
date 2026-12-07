from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List

from app.agents.state import EGRAVState
from app.config import settings
from app.nlp.nli import score_passage_entailment
from app.nlp.vector_store import PassageVectorStore
from app.retrieval.pdf_parser import chunk_text_into_passages, enrich_paper_passages
from app.retrieval.scholarly import discover_papers
from app.schemas import (
    MatchedPassage,
    PaperRecord,
    ProposedGap,
    ValidatedGap,
    ValidationEvidencePaper,
    ValidationStatus,
)


VALID_STATUSES = {
    "Already Addressed",
    "Partially Addressed",
    "Potentially Unexplored",
    "Insufficient Evidence",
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
                "message": f"Adversarially investigating {gap.gap_id}: '{gap.title}' (leakage-separated search)...",
            },
        )

        # Step 1: Formulate targeted adversarial search queries to DISPROVE novelty
        queries: List[str] = [gap.title]
        try:
            q_resp = await llm.complete_json(
                system_prompt=(
                    "You are an adversarial research validator. Generate 2 targeted academic search "
                    "queries designed to find existing papers that have ALREADY solved, addressed, or "
                    "investigated the proposed research gap."
                ),
                user_prompt=(
                    f"Topic: {req.topic}\n"
                    f"Proposed Gap Title: {gap.title}\n"
                    f"Proposed Gap Description: {gap.description}\n"
                    'Return JSON: {"queries": ["adversarial query 1", "adversarial query 2"]}'
                ),
                max_tokens=250,
            )
            for q in (q_resp.get("queries") or [])[:2]:
                if isinstance(q, str) and q.strip():
                    queries.append(q.strip())
        except Exception:
            queries.append(f"{req.topic} {gap.title}")

        seen_q = set()
        unique_queries: List[str] = []
        for q in queries:
            ql = q.lower().strip()
            if ql not in seen_q:
                seen_q.add(ql)
                unique_queries.append(q)

        # Step 2: Query OpenAlex, Semantic Scholar, arXiv for independent counter-evidence
        adv_papers, _, _, _ = await discover_papers(
            queries=unique_queries[:3],
            year_from=None,  # Search all years when checking prior literature!
            per_source_limit=10,
            max_results=12,
            ranking_query=f"{gap.title}. {gap.description}",
            id_prefix=f"V{gap_idx}_P",
        )

        # Strict leakage guard: keep adversarial test papers disjoint from initial gap-generation corpus
        disjoint_papers: List[PaperRecord] = []
        excluded_leakage = 0
        for p in adv_papers:
            if _is_in_initial_corpus(p, initial_titles, initial_dois, initial_arxiv):
                excluded_leakage += 1
            else:
                disjoint_papers.append(p)

        candidate_papers = disjoint_papers[:6]
        for idx, p in enumerate(candidate_papers, start=1):
            p.paper_id = f"V{gap_idx}_P{idx}"

        if candidate_papers:
            await enrich_paper_passages(
                candidate_papers,
                fetch_pdfs=req.fetch_pdfs,
                max_pdf_papers=2,
            )

        all_adv_passages = [psg for p in candidate_papers for psg in p.passages]
        for p in candidate_papers:
            if not p.passages and (p.abstract or p.title):
                p.passages = chunk_text_into_passages(
                    p.paper_id, p.abstract or p.title, default_section="Abstract"
                )
                all_adv_passages.extend(p.passages)

        # Step 3: FAISS similarity + NLI / entailment scoring
        gap_query_text = f"{gap.title}. {gap.description}"
        matched_by_paper: Dict[str, List[MatchedPassage]] = {}
        if all_adv_passages:
            vstore = PassageVectorStore(
                embedding_mode=req.embedding_mode or settings.embedding_mode,
                llm_client=llm,
                sentence_transformer_model=settings.sentence_transformer_model,
            )
            await vstore.build(all_adv_passages)
            hits = await vstore.query(gap_query_text, top_k=min(16, len(all_adv_passages)))
            for psg, score in hits:
                nli_label, ent_score = score_passage_entailment(gap_query_text, psg.text, score)
                matched_by_paper.setdefault(psg.paper_id, []).append(
                    MatchedPassage(
                        passage_id=psg.passage_id,
                        section=psg.section,
                        quote=psg.text[:360],
                        similarity_score=score,
                        nli_label=nli_label,
                        entailment_score=ent_score,
                    )
                )

        if len(candidate_papers) == 0:
            return ValidatedGap(
                gap_id=gap.gap_id,
                title=gap.title,
                description=gap.description,
                status="Insufficient Evidence",
                confidence_score=0.25,
                uncertainty_notes=(
                    "No independent (non-overlapping) counter-evidence papers were retrieved across "
                    f"OpenAlex, Semantic Scholar, and arXiv (excluded {excluded_leakage} initial-corpus records to prevent data leakage)."
                ),
                search_queries_used=unique_queries,
                adversarial_papers_checked=0,
                excluded_leakage_papers=excluded_leakage,
                evidence_papers=[],
                evidence_passage_ids=gap.evidence_passage_ids,
                synthesis_reasoning=(
                    "No independent adversarial comparison papers could be retrieved outside the initial corpus. "
                    "Per EGRAV uncertainty policy, this is reported as Insufficient Evidence rather than claiming novelty."
                ),
                recommended_next_step="Broaden adversarial search terms or inspect domain-specific venues manually.",
            )

        adv_context = []
        for p in candidate_papers:
            top_matches = matched_by_paper.get(p.paper_id, [])[:3]
            adv_context.append(
                {
                    "paper_id": p.paper_id,
                    "title": p.title,
                    "year": p.year,
                    "source": p.source,
                    "access_type": p.access_type,
                    "abstract": p.abstract[:900],
                    "top_matched_passages": [m.model_dump() for m in top_matches],
                }
            )

        system_prompt = (
            "You are an independent adversarial Research Gap Validation Agent. "
            "Your job is to verify whether a proposed research gap has ALREADY been addressed in published literature "
            "by comparing research objectives, methods, datasets, and contributions.\n"
            "Classify strictly into one of four labels:\n"
            "1. 'Already Addressed': Existing literature substantially investigates/solves this exact gap.\n"
            "2. 'Partially Addressed': Related work exists covering parts of the gap, but clear sub-aspects remain open.\n"
            "3. 'Potentially Unexplored': Retrieved adversarial papers do not address this gap; note clearly this is conditional on searched sources.\n"
            "4. 'Insufficient Evidence': Retrieved papers lack enough detail/abstracts or relevance to decide reliably.\n"
            "Never overclaim global novelty. Explicitly note abstract-only or coverage uncertainties."
        )
        user_prompt = f"""Topic: {req.topic}

Proposed Gap ({gap.gap_id}):
Title: {gap.title}
Description: {gap.description}
Initial Supporting Evidence Quotes: {json.dumps(gap.evidence_quotes)}

Independent Adversarially Retrieved Papers & NLI-Scored Passages:
{json.dumps(adv_context, indent=2)}

Return JSON:
{{
  "status": "Already Addressed | Partially Addressed | Potentially Unexplored | Insufficient Evidence",
  "confidence_score": 0.78,
  "uncertainty_notes": "explicit note on limitations of retrieved evidence or abstract-only coverage",
  "synthesis_reasoning": "detailed evidence-grounded comparison against retrieved papers",
  "recommended_next_step": "concrete recommendation for the researcher",
  "paper_assessments": [
    {{
      "paper_id": "V1_P1",
      "relation": "addresses_gap | partially_addresses | supports_novelty | contextual",
      "relevance_explanation": "how this paper relates to or challenges the proposed gap",
      "objectives_comparison": "how paper objectives overlap with the gap",
      "methods_comparison": "how paper methods/algorithms address or miss the gap",
      "datasets_comparison": "dataset/evaluation setting overlap or difference",
      "overlap_score": 0.75
    }}
  ]
}}"""

        eval_data: Dict[str, Any] = {}
        try:
            raw_eval = await llm.complete_json(system_prompt, user_prompt, max_tokens=2200)
            if isinstance(raw_eval, dict):
                eval_data = raw_eval
        except Exception:
            eval_data = {}

        status: ValidationStatus = eval_data.get("status", "Insufficient Evidence")  # type: ignore[assignment]
        if status not in VALID_STATUSES:
            status = "Insufficient Evidence"

        meaningful_abstracts = sum(
            1 for p in candidate_papers if len(p.abstract) > 60 or len(p.passages) > 1
        )
        if meaningful_abstracts < 2 and status == "Potentially Unexplored":
            status = "Insufficient Evidence"

        assessments_map = {
            str(a.get("paper_id")): a
            for a in (eval_data.get("paper_assessments") or [])
            if isinstance(a, dict) and a.get("paper_id")
        }

        evidence_papers: List[ValidationEvidencePaper] = []
        for p in candidate_papers:
            assess = assessments_map.get(p.paper_id, {})
            rel = str(assess.get("relation", "contextual"))
            if rel not in {"addresses_gap", "partially_addresses", "supports_novelty", "contextual"}:
                rel = "contextual"
            explanation = str(
                assess.get("relevance_explanation")
                or (p.abstract[:220] + "..." if len(p.abstract) > 220 else p.abstract)
                or "Retrieved during adversarial literature check."
            )
            overlap_val = float(assess.get("overlap_score", 0.0) or 0.0)
            overlap_val = round(max(0.0, min(1.0, overlap_val)), 2)

            evidence_papers.append(
                ValidationEvidencePaper(
                    paper_id=p.paper_id,
                    title=p.title,
                    year=p.year,
                    authors=p.authors,
                    url=p.url,
                    source=p.source,
                    relation=rel,  # type: ignore[arg-type]
                    relevance_explanation=explanation,
                    objectives_comparison=str(assess.get("objectives_comparison") or ""),
                    methods_comparison=str(assess.get("methods_comparison") or ""),
                    datasets_comparison=str(assess.get("datasets_comparison") or ""),
                    overlap_score=overlap_val,
                    matched_passages=matched_by_paper.get(p.paper_id, [])[:3],
                )
            )

        confidence = float(eval_data.get("confidence_score", 0.55) or 0.55)
        confidence = round(max(0.0, min(1.0, confidence)), 2)

        all_ev_pids = list(gap.evidence_passage_ids)
        for ep in evidence_papers:
            for mp in ep.matched_passages:
                if mp.passage_id not in all_ev_pids:
                    all_ev_pids.append(mp.passage_id)

        return ValidatedGap(
            gap_id=gap.gap_id,
            title=gap.title,
            description=gap.description,
            status=status,
            confidence_score=confidence,
            uncertainty_notes=str(
                eval_data.get("uncertainty_notes")
                or "Validation reflects disjoint retrieved open scholarly records and is bounded by abstract/open-access PDF availability."
            ),
            search_queries_used=unique_queries,
            adversarial_papers_checked=len(candidate_papers),
            excluded_leakage_papers=excluded_leakage,
            evidence_papers=evidence_papers,
            evidence_passage_ids=all_ev_pids,
            synthesis_reasoning=str(
                eval_data.get("synthesis_reasoning")
                or "Evaluated proposed gap against independent adversarially retrieved literature."
            ),
            recommended_next_step=str(
                eval_data.get("recommended_next_step")
                or "Inspect the linked evidence papers and passages before finalizing research scope."
            ),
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
            "message": f"Independently challenging {len(proposed_gaps)} proposed gaps with leakage-separated scholarly searches & NLI scoring...",
        },
    )

    sem = asyncio.Semaphore(3)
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
