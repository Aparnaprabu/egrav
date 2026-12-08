from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict

from langgraph.graph import END, START, StateGraph

from app.agents.analysis import run_analysis_agent
from app.agents.comparative import run_comparative_agent
from app.agents.discovery import run_discovery_agent
from app.agents.gap_identifier import run_gap_identifier_agent
from app.agents.gap_validator import run_gap_validator_agent
from app.agents.reporter import run_reporter_agent
from app.agents.state import EGRAVState, EmitFn
from app.llm.client import LLMClient
from app.schemas import AnalysisRequest, EGRAVReport


def build_egrav_graph():
    builder = StateGraph(EGRAVState)
    builder.add_node("discovery", run_discovery_agent)
    builder.add_node("analysis", run_analysis_agent)
    builder.add_node("comparative", run_comparative_agent)
    builder.add_node("gap_identifier", run_gap_identifier_agent)
    builder.add_node("gap_validator", run_gap_validator_agent)
    builder.add_node("reporter", run_reporter_agent)

    builder.add_edge(START, "discovery")
    builder.add_edge("discovery", "analysis")
    builder.add_edge("analysis", "comparative")
    builder.add_edge("comparative", "gap_identifier")
    builder.add_edge("gap_identifier", "gap_validator")
    builder.add_edge("gap_validator", "reporter")
    builder.add_edge("reporter", END)

    return builder.compile()


_GRAPH = build_egrav_graph()


async def run_egrav_pipeline(
    run_id: str,
    request: AnalysisRequest,
    emit: EmitFn,
) -> EGRAVReport:
    async def on_llm_retry(msg: str) -> None:
        await emit("agent_progress", {"agent": "llm", "message": msg})

    llm_client = LLMClient(request.llm_config, on_retry=on_llm_retry)
    llm_client.validate_config()

    initial_state: EGRAVState = {
        "run_id": run_id,
        "request": request,
        "llm_client": llm_client,
        "emit": emit,
        "agent_timings": {},
    }

    final_state: Dict[str, Any] = await _GRAPH.ainvoke(initial_state)

    return EGRAVReport(
        run_id=run_id,
        topic=request.topic,
        domain_filter=request.domain_filter,
        year_from=request.year_from,
        created_at=datetime.now(timezone.utc).isoformat(),
        status="completed",
        llm_provider=llm_client.provider,
        llm_model=llm_client.model,
        embedding_mode=final_state.get("embedding_mode_used", "tfidf_svd_faiss"),
        discovery_stats=final_state["discovery_stats"],
        papers=final_state["papers"],
        extractions=final_state["extractions"],
        comparative_analysis=final_state["comparative_analysis"],
        proposed_gaps=final_state["proposed_gaps"],
        gap_generation_note=final_state.get("gap_generation_note", ""),
        validated_gaps=final_state["validated_gaps"],
        ablation=final_state.get("ablation"),
        executive_summary=final_state.get("executive_summary", ""),
        markdown_report=final_state.get("markdown_report", ""),
        agent_timings=final_state.get("agent_timings", {}),
    )
