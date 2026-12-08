from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from app.agents.state import EGRAVState
from app.llm.client import LLMConfigurationError, LLMProviderError, llm_log_context
from app.schemas import (
    ComparativeAnalysis,
    ComparativeMatrixRow,
    PaperExtraction,
    SharedLimitationItem,
)


def _summarize_extractions(extractions: List[PaperExtraction]) -> str:
    compact = []
    for ex in extractions:
        compact.append(
            {
                "paper_id": ex.paper_id,
                "title": ex.title,
                "year": ex.year,
                "analysis_scope": ex.analysis_scope,
                "paper_type": ex.paper_type,
                "problem": ex.problem_addressed,
                "objectives": ex.research_objectives[:4],
                "methodologies": ex.methodologies[:5],
                "models_and_algorithms": ex.models_and_algorithms[:5],
                "datasets": ex.datasets_used[:5],
                "evaluation_metrics": ex.evaluation_metrics[:5],
                "own_experimental_results": ex.own_experimental_results[:4],
                "quoted_literature_results": ex.quoted_literature_results[:3],
                "limitations": [
                    {"claim": l.claim, "passage_ids": l.passage_ids} for l in ex.limitations[:4]
                ],
                "future_directions": [
                    {"claim": f.claim, "passage_ids": f.passage_ids}
                    for f in ex.future_directions[:4]
                ],
            }
        )
    return json.dumps(compact, indent=2)


async def run_comparative_agent(state: EGRAVState) -> EGRAVState:
    t0 = time.perf_counter()
    emit = state["emit"]
    llm = state["llm_client"]
    extractions = state["extractions"]
    failed_papers = state.get("failed_papers") or []
    topic = state["request"].topic

    await emit(
        "agent_started",
        {
            "agent": "comparative",
            "label": "Agent 3: Comparative Literature Analysis",
            "message": f"Comparing objectives, methodologies, models, datasets, metrics, results & limitations across {len(extractions)} papers...",
        },
    )

    if len(extractions) == 1 and failed_papers:
        only_ex = extractions[0]
        failed_list = ", ".join(f"{fp.paper_id} ({fp.error_type})" for fp in failed_papers)
        partial_note = (
            f"Comparative analysis is limited because only {only_ex.paper_id} succeeded extraction; "
            f"failed paper(s): {failed_list}."
        )
        comparative = ComparativeAnalysis(
            common_methodologies=[],
            approach_differences=[partial_note],
            underexplored_areas=[partial_note],
            evidence_citations=[f"{only_ex.paper_id}: partial corpus coverage only ({len(failed_papers)} paper(s) failed)."],
            comparison_matrix=[
                ComparativeMatrixRow(
                    dimension="Partial Analysis Coverage",
                    synthesis=partial_note,
                    paper_notes={only_ex.paper_id: only_ex.problem_addressed[:140]},
                )
            ],
        )
        elapsed = round(time.perf_counter() - t0, 2)
        timings = dict(state.get("agent_timings", {}))
        timings["comparative"] = elapsed
        await emit(
            "agent_completed",
            {
                "agent": "comparative",
                "duration_s": elapsed,
                "message": f"Comparative matrix restricted due to partial failures ({len(extractions)} completed, {len(failed_papers)} failed).",
            },
        )
        return {"comparative_analysis": comparative, "agent_timings": timings}

    paper_id_list = [e.paper_id for e in extractions]
    failed_context = (
        f"\nNOTE: {len(failed_papers)} selected paper(s) failed extraction and MUST NOT be fabricated or referenced as analyzed: "
        + ", ".join(f"{fp.paper_id} ({fp.reason[:100]})" for fp in failed_papers)
        if failed_papers
        else ""
    )
    system_prompt = (
        "You are a senior scientific meta-analysis agent. Compare ALL provided paper extractions "
        "using genuine research characteristics (objectives, methodologies, models, datasets, experimental settings, "
        "evaluation metrics, results, limitations, future directions) rather than superficial keywords. "
        "Support comparisons with paper_ids and passage_ids. Distinguish contradictory findings from complementary findings, "
        "and identify differences caused by datasets, experimental conditions, or evaluation settings. "
        "Never claim a topic is globally unexplored merely because it is absent from these selected papers."
    )
    user_prompt = f"""Topic: {topic}
Papers to compare ({len(extractions)} completed): {", ".join(paper_id_list)}{failed_context}

Structured Paper Extractions:
{_summarize_extractions(extractions)}

Return JSON with this exact schema:
{{
  "common_methodologies": ["genuine similarities and areas addressed by multiple papers with paper_ids"],
  "approach_differences": ["genuine differences in methodologies/models with paper_ids"],
  "shared_limitations": [
    {{"theme": "string", "description": "string", "paper_ids": ["P1", "P2"]}}
  ],
  "underexplored_areas": ["areas receiving limited attention within these analyzed papers (not global novelty claims)"],
  "conflicting_or_complementary_findings": ["explicitly label whether findings are contradictory or complementary with paper_ids"],
  "dataset_and_setting_differences": ["differences caused by datasets, experimental conditions, or evaluation settings"],
  "evidence_citations": ["P1_S1: short justification", "P2_S2: short justification"],
  "suggested_future_directions": ["potential directions grounded in extractions"],
  "comparison_matrix": [
    {{
      "dimension": "Research Objectives",
      "synthesis": "cross-paper summary",
      "paper_notes": {{"P1": "concise note"}}
    }}
  ]
}}
You MUST include comparison_matrix rows covering all 9 dimensions:
1. Research Objectives
2. Methodologies
3. Models & Algorithms
4. Datasets
5. Experimental Settings
6. Evaluation Metrics
7. Experimental Results
8. Limitations
9. Future Research Directions
Include an entry in paper_notes for EVERY paper_id ({", ".join(paper_id_list)})."""

    data: Dict[str, Any] = {}
    last_exc: Exception | None = None
    with llm_log_context(run_id=state.get("run_id", ""), agent="comparative"):
        for attempt in range(2):
            try:
                raw = await llm.complete_json(system_prompt, user_prompt, max_tokens=3200)
                if isinstance(raw, dict) and raw.get("comparison_matrix"):
                    data = raw
                    break
                last_exc = ValueError("Comparative response missing comparison_matrix.")
            except (LLMConfigurationError, LLMProviderError):
                raise
            except Exception as exc:
                last_exc = exc

    if not data:
        raise LLMProviderError(f"Comparative analysis failed after retries: {last_exc}")

    valid_paper_ids = set(paper_id_list)
    shared_lims = [
        SharedLimitationItem(
            theme=str(it.get("theme", "Shared Limitation")),
            description=str(it.get("description", "")),
            paper_ids=[pid for pid in (it.get("paper_ids") or []) if pid in valid_paper_ids],
        )
        for it in (data.get("shared_limitations") or [])
        if isinstance(it, dict) and it.get("description")
    ]
    matrix_rows = [
        ComparativeMatrixRow(
            dimension=str(row.get("dimension", "Dimension")),
            synthesis=str(row.get("synthesis", "")),
            paper_notes={
                pid: str((row.get("paper_notes") or {}).get(pid, "Not reported in available text"))
                for pid in paper_id_list
            },
        )
        for row in (data.get("comparison_matrix") or [])
        if isinstance(row, dict)
    ]

    comparative = ComparativeAnalysis(
        common_methodologies=[str(x) for x in (data.get("common_methodologies") or []) if str(x).strip()],
        approach_differences=[str(x) for x in (data.get("approach_differences") or []) if str(x).strip()],
        shared_limitations=shared_lims,
        underexplored_areas=[str(x) for x in (data.get("underexplored_areas") or []) if str(x).strip()],
        conflicting_or_complementary_findings=[
            str(x)
            for x in (data.get("conflicting_or_complementary_findings") or [])
            if str(x).strip()
        ],
        dataset_and_setting_differences=[
            str(x)
            for x in (data.get("dataset_and_setting_differences") or [])
            if str(x).strip()
        ],
        evidence_citations=[
            str(x) for x in (data.get("evidence_citations") or []) if str(x).strip()
        ],
        suggested_future_directions=[
            str(x) for x in (data.get("suggested_future_directions") or []) if str(x).strip()
        ],
        comparison_matrix=matrix_rows,
    )

    elapsed = round(time.perf_counter() - t0, 2)
    timings = dict(state.get("agent_timings", {}))
    timings["comparative"] = elapsed

    await emit(
        "agent_completed",
        {
            "agent": "comparative",
            "duration_s": elapsed,
            "message": (
                f"Built {len(comparative.comparison_matrix)}-dimension matrix across {len(extractions)} papers; "
                f"found {len(comparative.shared_limitations)} shared limitations and {len(comparative.underexplored_areas)} underexplored areas."
            ),
        },
    )

    return {"comparative_analysis": comparative, "agent_timings": timings}
