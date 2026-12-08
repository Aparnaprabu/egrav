from __future__ import annotations

import json
import time
from typing import Dict, List

from app.agents.state import EGRAVState
from app.llm.client import LLMConfigurationError, LLMProviderError
from app.schemas import ProposedGap


async def run_gap_identifier_agent(state: EGRAVState) -> EGRAVState:
    t0 = time.perf_counter()
    emit = state["emit"]
    llm = state["llm_client"]
    req = state["request"]
    papers = state["papers"]
    extractions = state["extractions"]
    comp = state["comparative_analysis"]
    vector_store = state["vector_store"]

    await emit(
        "agent_started",
        {
            "agent": "gap_identifier",
            "label": "Agent 4: Research Gap Identification",
            "message": f"Synthesizing comparative evidence into up to {req.max_gaps} candidate research gap hypotheses...",
        },
    )

    limitation_hits = await vector_store.query(
        f"{req.topic} limitations challenges future work dataset generalization evaluation gap",
        top_k=min(15, max(5, len(papers) * 3)),
    )
    passage_map = {psg.passage_id: psg for p in papers for psg in p.passages}
    valid_paper_ids = {p.paper_id for p in papers}

    rag_context = "\n".join(
        f"[{psg.passage_id} | {psg.paper_id} | {psg.section} | sim={score}] {psg.text}"
        for psg, score in limitation_hits
    )

    extraction_summaries = [
        {
            "paper_id": ex.paper_id,
            "title": ex.title,
            "analysis_scope": ex.analysis_scope,
            "problem_addressed": ex.problem_addressed,
            "methodologies": ex.methodologies,
            "models_and_algorithms": ex.models_and_algorithms,
            "datasets_used": ex.datasets_used,
            "evaluation_metrics": ex.evaluation_metrics,
            "limitations": [l.model_dump() for l in ex.limitations],
            "future_directions": [f.model_dump() for f in ex.future_directions],
        }
        for ex in extractions
    ]

    system_prompt = (
        "You are an evidence-grounded Research Gap Proposal Agent. "
        "Using the comparative analysis, individual paper extractions, and retrieved passages, "
        "identify specific, concrete candidate research gaps (up to the requested target). "
        "Do NOT invent facts or claim global novelty—these are candidate hypotheses for Agent 5 to challenge. "
        "Only return an empty proposed_gaps list if the provided papers truly contain no evidence of limitations, "
        "underexplored conditions, dataset/evaluation gaps, or methodological differences; in that case explain why in insufficient_evidence_reason."
    )
    user_prompt = f"""Topic: {req.topic}
Target maximum candidate gaps: {req.max_gaps}

Comparative Analysis:
{comp.model_dump_json(indent=2)}

Paper Extractions:
{json.dumps(extraction_summaries, indent=2)}

Top Grounded RAG Passages:
{rag_context}

Return JSON with this exact schema:
{{
  "proposed_gaps": [
    {{
      "gap_id": "G1",
      "title": "concise specific gap title",
      "description": "clear research gap statement",
      "rationale": "why the analyzed papers collectively point to this gap",
      "already_addressed_summary": "what existing analyzed studies have already addressed",
      "insufficiently_investigated_summary": "what specific aspect remains insufficiently investigated",
      "potential_research_direction": "concrete candidate research direction",
      "uncertainty_notes": "scope/abstract-only caveats on this hypothesis",
      "evidence_paper_ids": ["P1", "P2"],
      "evidence_passage_ids": ["P1_S1"],
      "evidence_quotes": ["exact short quote from evidence"],
      "initial_confidence": 0.72
    }}
  ],
  "insufficient_evidence_reason": ""
}}"""

    raw_gaps: List[Dict] = []
    gap_note = ""
    for attempt in range(2):
        try:
            resp = await llm.complete_json(system_prompt, user_prompt, max_tokens=2600)
            if isinstance(resp, dict):
                raw_gaps = resp.get("proposed_gaps") or []
                gap_note = str(resp.get("insufficient_evidence_reason") or "").strip()
                break
        except (LLMConfigurationError, LLMProviderError):
            raise
        except Exception:
            if attempt == 1:
                raw_gaps = []

    proposed: List[ProposedGap] = []
    for idx, g in enumerate(raw_gaps[: req.max_gaps], start=1):
        if not isinstance(g, dict) or not g.get("title"):
            continue
        epids = [str(pid) for pid in (g.get("evidence_paper_ids") or []) if str(pid) in valid_paper_ids]
        epsg_ids = [str(pid) for pid in (g.get("evidence_passage_ids") or []) if str(pid) in passage_map]
        # Ensure at least one valid paper/passage link if quotes or paper_ids were provided
        if not epids and epsg_ids:
            epids = list(dict.fromkeys(passage_map[pid].paper_id for pid in epsg_ids))
        quotes = [str(q).strip() for q in (g.get("evidence_quotes") or []) if str(q).strip()]
        if not quotes and epsg_ids:
            quotes = [passage_map[epsg_ids[0]].text[:220]]
        conf = float(g.get("initial_confidence", 0.55) or 0.55)
        proposed.append(
            ProposedGap(
                gap_id=f"G{idx}",
                title=str(g["title"]).strip(),
                description=str(g.get("description") or g["title"]).strip(),
                rationale=str(g.get("rationale") or "").strip(),
                already_addressed_summary=str(g.get("already_addressed_summary") or "").strip(),
                insufficiently_investigated_summary=str(
                    g.get("insufficiently_investigated_summary") or ""
                ).strip(),
                potential_research_direction=str(g.get("potential_research_direction") or "").strip(),
                uncertainty_notes=str(
                    g.get("uncertainty_notes")
                    or "Candidate hypothesis derived from analyzed corpus; subject to adversarial validation."
                ).strip(),
                evidence_paper_ids=epids,
                evidence_passage_ids=epsg_ids,
                evidence_quotes=quotes[:3],
                initial_confidence=max(0.0, min(1.0, conf)),
            )
        )

    if not proposed and not gap_note:
        gap_note = (
            "No candidate research gaps were supported with sufficient evidence across the analyzed papers."
        )

    elapsed = round(time.perf_counter() - t0, 2)
    timings = dict(state.get("agent_timings", {}))
    timings["gap_identifier"] = elapsed

    await emit(
        "agent_completed",
        {
            "agent": "gap_identifier",
            "duration_s": elapsed,
            "message": (
                f"Proposed {len(proposed)} candidate research gap hypotheses for adversarial validation."
                if proposed
                else f"0 candidate gaps proposed: {gap_note}"
            ),
        },
    )

    return {
        "proposed_gaps": proposed,
        "gap_generation_note": gap_note,
        "agent_timings": timings,
    }
