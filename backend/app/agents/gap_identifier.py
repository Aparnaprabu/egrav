from __future__ import annotations

import json
import time
from typing import Dict, List

from app.agents.state import EGRAVState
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

    # Retrieve top limitation & future-work passages from FAISS vector store for direct grounding
    limitation_hits = await vector_store.query(
        f"{req.topic} limitations challenges future work unexplored evaluation gap",
        top_k=10,
    )
    passage_map = {psg.passage_id: psg for p in papers for psg in p.passages}
    valid_paper_ids = {p.paper_id for p in papers}

    rag_context = "\n".join(
        f"[{psg.passage_id} | {psg.paper_id} | {psg.section} | sim={score}] {psg.text}"
        for psg, score in limitation_hits
    )

    extraction_limitations = []
    for ex in extractions:
        extraction_limitations.append(
            {
                "paper_id": ex.paper_id,
                "title": ex.title,
                "limitations": [l.model_dump() for l in ex.limitations],
                "future_directions": [f.model_dump() for f in ex.future_directions],
            }
        )

    system_prompt = (
        "You are a research gap hypothesis generator. Propose specific, testable, evidence-grounded "
        "potential research gaps based ONLY on the comparative analysis and extracted evidence passages. "
        "Treat these as tentative hypotheses pending adversarial validation—do NOT claim global novelty."
    )
    user_prompt = f"""Topic: {req.topic}
Target number of candidate gaps: {req.max_gaps}

Comparative Synthesis:
{comp.model_dump_json(indent=2)}

Paper Limitations & Future Directions:
{json.dumps(extraction_limitations, indent=2)}

Top Grounded RAG Passages:
{rag_context}

Return JSON:
{{
  "proposed_gaps": [
    {{
      "gap_id": "G1",
      "title": "concise specific title",
      "description": "precise statement of the potential research gap",
      "rationale": "why the analyzed papers point to this gap",
      "evidence_paper_ids": ["P1", "P2"],
      "evidence_passage_ids": ["P1_S2"],
      "evidence_quotes": ["exact short quote from evidence"],
      "initial_confidence": 0.72
    }}
  ]
}}"""

    raw_gaps: List[Dict] = []
    try:
        resp = await llm.complete_json(system_prompt, user_prompt, max_tokens=2200)
        if isinstance(resp, dict):
            raw_gaps = resp.get("proposed_gaps") or []
    except Exception:
        raw_gaps = []

    proposed: List[ProposedGap] = []
    for idx, g in enumerate(raw_gaps[: req.max_gaps], start=1):
        if not isinstance(g, dict) or not g.get("title"):
            continue
        epids = [str(pid) for pid in (g.get("evidence_paper_ids") or []) if str(pid) in valid_paper_ids]
        epsg_ids = [str(pid) for pid in (g.get("evidence_passage_ids") or []) if str(pid) in passage_map]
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
                evidence_paper_ids=epids,
                evidence_passage_ids=epsg_ids,
                evidence_quotes=quotes[:3],
                initial_confidence=max(0.0, min(1.0, conf)),
            )
        )

    elapsed = round(time.perf_counter() - t0, 2)
    timings = dict(state.get("agent_timings", {}))
    timings["gap_identifier"] = elapsed

    await emit(
        "agent_completed",
        {
            "agent": "gap_identifier",
            "duration_s": elapsed,
            "message": f"Proposed {len(proposed)} candidate research gap hypotheses for adversarial validation.",
        },
    )

    return {"proposed_gaps": proposed, "agent_timings": timings}
