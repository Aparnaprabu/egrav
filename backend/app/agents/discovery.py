from __future__ import annotations

import time
from typing import List

from app.agents.state import EGRAVState
from app.config import settings
from app.nlp.vector_store import PassageVectorStore
from app.retrieval.pdf_parser import enrich_paper_passages
from app.retrieval.scholarly import discover_papers
from app.schemas import DiscoveryStats


async def run_discovery_agent(state: EGRAVState) -> EGRAVState:
    t0 = time.perf_counter()
    emit = state["emit"]
    req = state["request"]
    llm = state["llm_client"]

    await emit(
        "agent_started",
        {
            "agent": "discovery",
            "label": "Agent 1: Literature Discovery",
            "message": f"Expanding topic '{req.topic}' and querying OpenAlex, Semantic Scholar & arXiv...",
        },
    )

    queries: List[str] = [req.topic]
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
    except Exception:
        if req.domain_filter:
            queries.append(f"{req.topic} {req.domain_filter}")

    ranked_papers, total_raw, dupes, source_counts = await discover_papers(
        queries=queries,
        year_from=req.year_from,
        per_source_limit=10,
        max_results=req.max_papers,
        ranking_query=req.topic,
        id_prefix="P",
    )

    if not ranked_papers:
        raise RuntimeError(
            f"No scholarly papers found for topic '{req.topic}' across OpenAlex, Semantic Scholar, and arXiv."
        )

    await emit(
        "agent_progress",
        {
            "agent": "discovery",
            "message": (
                f"Retrieved {total_raw} raw records, removed {dupes} duplicates, "
                f"selected top {len(ranked_papers)} papers. Parsing open-access PDFs & passages..."
            ),
        },
    )

    enriched = await enrich_paper_passages(
        ranked_papers,
        fetch_pdfs=req.fetch_pdfs,
        max_pdf_papers=settings.max_pdf_papers,
    )

    all_passages = [psg for p in enriched for psg in p.passages]
    emb_mode = req.embedding_mode or settings.embedding_mode
    vector_store = PassageVectorStore(
        embedding_mode=emb_mode,
        llm_client=llm,
        sentence_transformer_model=settings.sentence_transformer_model,
    )
    active_emb_mode = await vector_store.build(all_passages)

    full_text_count = sum(1 for p in enriched if p.access_type == "full_text_pdf")
    abstract_only_count = len(enriched) - full_text_count

    stats = DiscoveryStats(
        total_raw_retrieved=total_raw,
        duplicates_removed=dupes,
        final_selected=len(enriched),
        full_text_pdfs_parsed=full_text_count,
        abstract_only_papers=abstract_only_count,
        total_passages_indexed=len(all_passages),
        sources_breakdown=source_counts,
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
                f"{abstract_only_count} abstract-only) with {len(all_passages)} indexed passages."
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
