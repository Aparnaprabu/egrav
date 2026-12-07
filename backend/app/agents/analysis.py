from __future__ import annotations

import asyncio
import time
from typing import Dict, List, Set

from app.agents.state import EGRAVState
from app.schemas import EvidenceClaim, PaperExtraction, PaperRecord


def _format_paper_passages(paper: PaperRecord, max_passages: int = 18) -> str:
    # Prioritize Abstract, Methodology, Experiments, Results, Limitations, Future Work, Conclusion
    priority = {
        "Abstract": 0,
        "Limitations": 1,
        "Future Work": 1,
        "Conclusion": 2,
        "Methodology": 3,
        "Results": 3,
        "Experiments": 4,
        "Datasets": 4,
        "Discussion": 4,
        "Introduction": 5,
        "Related Work": 6,
    }
    sorted_psgs = sorted(
        paper.passages,
        key=lambda p: (priority.get(p.section, 7), p.passage_id),
    )[:max_passages]

    lines = [
        f"Title: {paper.title}",
        f"Year: {paper.year or 'Unknown'} | Venue: {paper.venue or 'Unknown'} | Access: {paper.access_type}",
        "Passages:",
    ]
    for psg in sorted_psgs:
        lines.append(f"[{psg.passage_id} | {psg.section}] {psg.text}")
    return "\n".join(lines)


def _parse_claims(items: object, valid_ids: Set[str]) -> List[EvidenceClaim]:
    out: List[EvidenceClaim] = []
    if not isinstance(items, list):
        return out
    for it in items:
        if isinstance(it, str) and it.strip():
            out.append(EvidenceClaim(claim=it.strip()))
        elif isinstance(it, dict) and str(it.get("claim", "")).strip():
            pids = [
                str(pid).strip()
                for pid in (it.get("passage_ids") or [])
                if str(pid).strip() in valid_ids
            ]
            quotes = [str(q).strip() for q in (it.get("evidence_quotes") or []) if str(q).strip()]
            out.append(
                EvidenceClaim(
                    claim=str(it["claim"]).strip(),
                    passage_ids=pids,
                    evidence_quotes=quotes[:2],
                )
            )
    return out


async def _analyze_single_paper(
    paper: PaperRecord, state: EGRAVState, sem: asyncio.Semaphore
) -> PaperExtraction:
    llm = state["llm_client"]
    valid_ids = {p.passage_id for p in paper.passages}
    context = _format_paper_passages(paper)

    system_prompt = (
        "You are an expert scientific literature extraction agent. "
        "Extract structured facts ONLY from the provided paper passages. "
        "Every limitation, future direction, and key finding MUST reference exact passage_ids "
        "from the input and include short verbatim evidence_quotes. Do not invent datasets or metrics."
    )
    user_prompt = f"""Analyze paper {paper.paper_id}:

{context}

Return JSON with this exact schema:
{{
  "research_objectives": ["string"],
  "problem_addressed": "string",
  "methodologies": ["string"],
  "datasets_used": ["string"],
  "experimental_results": ["string"],
  "limitations": [{{"claim": "string", "passage_ids": ["{paper.paper_id}_S1"], "evidence_quotes": ["short quote"]}}],
  "future_directions": [{{"claim": "string", "passage_ids": ["{paper.paper_id}_S1"], "evidence_quotes": ["short quote"]}}],
  "key_findings": [{{"claim": "string", "passage_ids": ["{paper.paper_id}_S1"], "evidence_quotes": ["short quote"]}}]
}}"""

    async with sem:
        try:
            data = await llm.complete_json(system_prompt, user_prompt, max_tokens=1800)
        except Exception:
            data = {}

    if not isinstance(data, dict):
        data = {}

    return PaperExtraction(
        paper_id=paper.paper_id,
        title=paper.title,
        year=paper.year,
        url=paper.url,
        access_type=paper.access_type,
        research_objectives=[str(x) for x in (data.get("research_objectives") or []) if str(x).strip()],
        problem_addressed=str(data.get("problem_addressed") or paper.abstract[:260]).strip(),
        methodologies=[str(x) for x in (data.get("methodologies") or []) if str(x).strip()],
        datasets_used=[str(x) for x in (data.get("datasets_used") or []) if str(x).strip()],
        experimental_results=[str(x) for x in (data.get("experimental_results") or []) if str(x).strip()],
        limitations=_parse_claims(data.get("limitations"), valid_ids),
        future_directions=_parse_claims(data.get("future_directions"), valid_ids),
        key_findings=_parse_claims(data.get("key_findings"), valid_ids),
    )


async def run_analysis_agent(state: EGRAVState) -> EGRAVState:
    t0 = time.perf_counter()
    emit = state["emit"]
    papers = state["papers"]

    await emit(
        "agent_started",
        {
            "agent": "analysis",
            "label": "Agent 2: Individual Paper Analysis",
            "message": f"Extracting structured methodologies, results, limitations & evidence links from {len(papers)} papers...",
        },
    )

    sem = asyncio.Semaphore(4)
    extractions = await asyncio.gather(
        *[_analyze_single_paper(p, state, sem) for p in papers]
    )

    elapsed = round(time.perf_counter() - t0, 2)
    timings = dict(state.get("agent_timings", {}))
    timings["analysis"] = elapsed

    await emit(
        "agent_completed",
        {
            "agent": "analysis",
            "duration_s": elapsed,
            "message": f"Completed evidence-linked structured extraction for {len(extractions)} papers.",
        },
    )

    return {"extractions": list(extractions), "agent_timings": timings}
