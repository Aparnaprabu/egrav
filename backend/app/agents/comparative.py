from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from app.agents.state import EGRAVState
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
                "problem": ex.problem_addressed,
                "methodologies": ex.methodologies[:5],
                "datasets": ex.datasets_used[:5],
                "results": ex.experimental_results[:4],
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
    topic = state["request"].topic

    await emit(
        "agent_started",
        {
            "agent": "comparative",
            "label": "Agent 3: Comparative Literature Analysis",
            "message": f"Comparing methodologies, datasets, experimental settings & shared limitations across {len(extractions)} papers...",
        },
    )

    system_prompt = (
        "You are a senior scientific meta-analysis agent. Compare structured paper extractions "
        "strictly using the provided paper_ids. Do not fabricate citations or capabilities."
    )
    user_prompt = f"""Topic: {topic}

Structured Paper Extractions:
{_summarize_extractions(extractions)}

Return JSON with this exact schema:
{{
  "common_methodologies": ["string"],
  "approach_differences": ["string"],
  "shared_limitations": [
    {{"theme": "string", "description": "string", "paper_ids": ["P1", "P2"]}}
  ],
  "underexplored_areas": ["string"],
  "suggested_future_directions": ["string"],
  "comparison_matrix": [
    {{
      "dimension": "Core Methodology",
      "synthesis": "cross-paper summary",
      "paper_notes": {{"P1": "concise note", "P2": "concise note"}}
    }}
  ]
}}
Include 4-5 comparison_matrix dimensions such as Core Methodology, Datasets & Benchmarks, Experimental Setting, Primary Limitations, and Key Performance/Outcomes."""

    data: Dict[str, Any] = {}
    try:
        raw = await llm.complete_json(system_prompt, user_prompt, max_tokens=2600)
        if isinstance(raw, dict):
            data = raw
    except Exception:
        data = {}

    valid_paper_ids = {e.paper_id for e in extractions}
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
                str(k): str(v)
                for k, v in (row.get("paper_notes") or {}).items()
                if str(k) in valid_paper_ids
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
                f"Identified {len(comparative.shared_limitations)} shared limitation themes and "
                f"{len(comparative.underexplored_areas)} underexplored areas."
            ),
        },
    )

    return {"comparative_analysis": comparative, "agent_timings": timings}
