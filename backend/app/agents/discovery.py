from __future__ import annotations

import logging
import time
from typing import List

from app.agents.state import EGRAVState
from app.config import settings
from app.llm.client import LLMConfigurationError, LLMProviderError, llm_log_context
from app.nlp.vector_store import PassageVectorStore
from app.retrieval.pdf_parser import enrich_paper_passages
from app.retrieval.scholarly import classify_source_state, discover_papers, verify_paper_metadata
from app.schemas import DiscoveryStats

logger = logging.getLogger("egrav.discovery")


async def run_discovery_agent(state: EGRAVState) -> EGRAVState:
    t0 = time.perf_counter()
    emit = state["emit"]
    req = state["request"]
    llm = state["llm_client"]

    # Respect exact user-selected paper count (strictly capped at 15)
    requested_count = min(max(req.max_papers, 3), 15)

    await emit(
        "agent_started",
        {
            "agent": "discovery",
            "label": "Agent 1: Literature Discovery",
            "message": f"Expanding topic '{req.topic}' and querying OpenAlex, Semantic Scholar & arXiv (selecting up to {requested_count} papers)...",
        },
    )

    queries: List[str] = [req.topic]
    with llm_log_context(run_id=state.get("run_id", ""), agent="discovery"):
        try:
            q_data = await llm.complete_json(
                system_prompt=(
                    "You are an academic search strategist. Generate 2 concise scholarly search queries "
                    "for retrieving relevant research papers on the user's topic."
                ),
                user_prompt=(
                    f"Research topic: {req.topic}\n"
                    f"Domain filter: {req.domain_filter or 'None'}\n"
                    'Return JSON: {"queries": ["query 1", "query 2"]}'
                ),
                max_tokens=300,
            )
            for q in q_data.get("queries", [])[:2]:
                if isinstance(q, str) and q.strip() and q.strip().lower() != req.topic.lower():
                    queries.append(q.strip())
        except (LLMConfigurationError, LLMProviderError):
            raise
        except Exception:
            if req.domain_filter:
                queries.append(f"{req.topic} {req.domain_filter}")

    disc_res = await discover_papers(
        queries=queries,
        year_from=req.year_from,
        per_source_limit=12,
        max_results=requested_count,
        ranking_query=req.topic,
        id_prefix="P",
        return_status=True,
        filter_irrelevant=True,
        return_detailed_status=True,
    )
    ranked_papers = disc_res[0]
    total_raw = disc_res[1]
    dupes = disc_res[2]
    source_counts = disc_res[3]
    source_statuses = disc_res[4]
    rejected_cnt = disc_res[5] if len(disc_res) >= 6 else 0
    eligible_cnt = disc_res[6] if len(disc_res) >= 7 else len(ranked_papers)
    source_detailed_status = (
        disc_res[7]
        if len(disc_res) >= 8 and isinstance(disc_res[7], dict)
        else {
            src: {
                "state": classify_source_state(st, source_counts.get(src, 0)),
                "legacy_status": st,
                "results_count": source_counts.get(src, 0),
            }
            for src, st in source_statuses.items()
        }
    )

    degraded_sources = [f"{src}={st}" for src, st in source_statuses.items() if st != "ok"]
    if degraded_sources:
        logger.warning(
            "Discovery degraded sources | run_id=%s degraded=%s",
            state.get("run_id", ""),
            ",".join(degraded_sources),
        )

    if not ranked_papers:
        if source_statuses and all(st != "ok" for st in source_statuses.values()):
            detail = ", ".join(f"{src}: {st}" for src, st in source_statuses.items())
            raise RuntimeError(
                f"All scholarly retrieval sources failed ({detail}) for topic '{req.topic}'."
            )
        raise RuntimeError(
            f"No domain-relevant scholarly papers found for topic '{req.topic}' across OpenAlex, Semantic Scholar, and arXiv."
        )

    selection_note = (
        f"Selected {len(ranked_papers)} of {eligible_cnt} eligible domain-relevant papers (user requested {requested_count})."
    )
    if len(ranked_papers) < requested_count:
        selection_note = (
            f"Only {len(ranked_papers)} relevant papers met domain criteria out of {requested_count} requested "
            f"({rejected_cnt} off-topic candidates rejected rather than padding)."
        )
    if degraded_sources:
        selection_note += f" Unavailable/degraded provider(s): {', '.join(degraded_sources)}; continued with available sources."

    await emit(
        "agent_progress",
        {
            "agent": "discovery",
            "message": (
                f"Retrieved {total_raw} raw records (OpenAlex: {source_counts.get('openalex', 0)}, "
                f"Semantic Scholar: {source_counts.get('semantic_scholar', 0)} [{source_statuses.get('semantic_scholar', 'n/a')}], "
                f"arXiv: {source_counts.get('arxiv', 0)}), removed {dupes} duplicates, "
                f"rejected {rejected_cnt} off-topic. Verifying metadata & open-access PDFs for {len(ranked_papers)} papers..."
            ),
        },
    )

    await verify_paper_metadata(ranked_papers)
    enriched = await enrich_paper_passages(
        ranked_papers,
        fetch_pdfs=req.fetch_pdfs,
        max_pdf_papers=requested_count if req.fetch_pdfs else 0,
    )

    all_passages = [
        psg
        for p in enriched
        for psg in p.passages
        if psg.block_type != "diagram_ocr"
    ]
    emb_mode = req.embedding_mode or settings.embedding_mode
    vector_store = PassageVectorStore(
        embedding_mode=emb_mode,
        llm_client=llm,
        sentence_transformer_model=settings.sentence_transformer_model,
    )
    active_emb_mode = await vector_store.build(all_passages)

    full_text_count = sum(1 for p in enriched if p.access_type == "full_text_pdf")
    partial_text_count = sum(1 for p in enriched if p.access_type == "partial_text")
    abstract_only_count = sum(1 for p in enriched if p.access_type == "abstract_only")

    stats = DiscoveryStats(
        requested_papers=requested_count,
        total_raw_retrieved=total_raw,
        duplicates_removed=dupes,
        rejected_irrelevant_papers=rejected_cnt,
        eligible_papers=eligible_cnt,
        final_selected=len(enriched),
        full_text_pdfs_parsed=full_text_count,
        partial_text_papers=partial_text_count,
        abstract_only_papers=abstract_only_count,
        total_passages_indexed=len(all_passages),
        selection_note=selection_note,
        sources_breakdown=source_counts,
        sources_status=source_statuses,
        sources_detailed_status=source_detailed_status,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    timings = dict(state.get("agent_timings", {}))
    timings["discovery"] = elapsed

    await emit(
        "agent_completed",
        {
            "agent": "discovery",
            "duration_s": elapsed,
            "stats": stats.model_dump(),
            "message": (
                f"Selected {len(enriched)} papers ({full_text_count} full-text PDF, "
                f"{partial_text_count} partial-text, {abstract_only_count} abstract-only) "
                f"with {len(all_passages)} indexed passages."
            ),
        },
    )

    return {
        "papers": enriched,
        "discovery_stats": stats,
        "vector_store": vector_store,
        "embedding_mode_used": active_emb_mode,
        "agent_timings": timings,
    }
