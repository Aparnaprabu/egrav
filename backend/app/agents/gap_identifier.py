from __future__ import annotations

import json
import logging
import time
from typing import Dict, List

from app.agents.state import EGRAVState
from app.llm.client import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMProviderError,
    llm_log_context,
)
from app.retrieval.pdf_parser import verify_quote_against_passages
from app.schemas import ProposedGap, ProvenanceRef, QuoteVerification

logger = logging.getLogger("egrav.gap_identifier")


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
            "paper_type": ex.paper_type,
            "problem_addressed": ex.problem_addressed,
            "methodologies": ex.methodologies,
            "models_and_algorithms": ex.models_and_algorithms,
            "datasets_used": ex.datasets_used,
            "evaluation_metrics": ex.evaluation_metrics,
            "own_experimental_results": ex.own_experimental_results,
            "quoted_literature_results": ex.quoted_literature_results,
            "attributed_results": [r.model_dump() for r in ex.attributed_results],
            "key_findings": [kf.model_dump() for kf in ex.key_findings],
            "limitations": [l.model_dump() for l in ex.limitations],
            "future_directions": [f.model_dump() for f in ex.future_directions],
            "field_statuses": ex.field_statuses,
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
    comp_payload = comp.model_dump()
    if "comparison_matrix" in comp_payload:
        comp_payload["comparative_matrix"] = comp_payload.pop("comparison_matrix")

    user_prompt = f"""Topic: {req.topic}
Target maximum candidate gaps: {req.max_gaps}

Comparative Analysis:
{json.dumps(comp_payload, indent=2)}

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
      "comparative_links": ["Shared Limitation or ComparisonMatrix dimension linking to this gap"],
      "initial_confidence": 0.72
    }}
  ],
  "insufficient_evidence_reason": ""
}}"""

    raw_gaps: List[Dict] = []
    gap_note = ""
    parsed_ok = False
    last_exc: Exception | None = None
    run_id = state.get("run_id", "")
    with llm_log_context(run_id=run_id, agent="gap_identifier"):
        for attempt in range(2):
            try:
                resp = await llm.complete_json(system_prompt, user_prompt, max_tokens=2600)
                if isinstance(resp, dict) and isinstance(resp.get("proposed_gaps"), list):
                    raw_gaps = resp["proposed_gaps"]
                    gap_note = str(resp.get("insufficient_evidence_reason") or "").strip()
                    parsed_ok = True
                    break
                last_exc = ValueError(
                    "Gap identification response returned invalid JSON schema (missing 'proposed_gaps' list)."
                )
            except (LLMConfigurationError, LLMAuthenticationError, LLMProviderError):
                raise
            except (ValueError, json.JSONDecodeError, Exception) as exc:
                last_exc = exc

            if attempt == 0:
                logger.warning(
                    "Malformed JSON/schema for gap_identifier | run_id=%s err=%s; retrying JSON format.",
                    run_id,
                    str(last_exc)[:160],
                )
                await emit(
                    "agent_progress",
                    {
                        "agent": "gap_identifier",
                        "run_id": run_id,
                        "message": "Malformed JSON from Agent 4; requesting reformatted JSON...",
                    },
                )

    if not parsed_ok:
        err_msg = f"Gap identification JSON parsing failed after retries: {last_exc}"
        logger.error("Gap identification failed | run_id=%s reason=%s", run_id, str(last_exc)[:240])
        await emit(
            "agent_progress",
            {
                "agent": "gap_identifier",
                "run_id": run_id,
                "error_type": "MalformedJSONError",
                "message": err_msg[:220],
            },
        )
        raise LLMProviderError(err_msg)

    all_passages_flat = [psg for p in papers for psg in p.passages]
    proposed: List[ProposedGap] = []
    for idx, g in enumerate(raw_gaps[: req.max_gaps], start=1):
        if not isinstance(g, dict) or not g.get("title"):
            continue
        raw_epids = [str(pid).strip() for pid in (g.get("evidence_paper_ids") or []) if str(pid).strip()]
        raw_epsg_ids = [str(pid).strip() for pid in (g.get("evidence_passage_ids") or []) if str(pid).strip()]
        epids = [pid for pid in raw_epids if pid in valid_paper_ids]
        valid_pid_candidates = [pid for pid in raw_epsg_ids if pid in passage_map]
        invalid_pid_inputs = [pid for pid in raw_epsg_ids if pid not in passage_map]
        invalid_refs = [f"invalid_paper:{pid}" for pid in raw_epids if pid not in valid_paper_ids]
        invalid_refs.extend(f"invalid_passage:{pid}" for pid in invalid_pid_inputs)

        raw_quotes = [str(q).strip() for q in (g.get("evidence_quotes") or []) if str(q).strip()]
        quote_verifs: List[QuoteVerification] = []
        verified_quotes: List[str] = []
        quote_matched_pids: List[str] = []

        if raw_quotes:
            for q in raw_quotes[:3]:
                qv = verify_quote_against_passages(
                    q,
                    all_passages_flat,
                    preferred_passage_ids=valid_pid_candidates or None,
                )
                quote_verifs.append(qv)
                if qv.verification_status in {"verified_exact", "verified_normalized"}:
                    verified_quotes.append(qv.original_quote)
                    if qv.matched_passage_id and qv.matched_passage_id not in quote_matched_pids:
                        quote_matched_pids.append(qv.matched_passage_id)
                else:
                    reason_prefix = (
                        "unverified_quote_no_passages" if not all_passages_flat else "unverified_quote"
                    )
                    invalid_refs.append(f"{reason_prefix}:{qv.original_quote[:80]}")

            has_rejected_quote = any(
                qv.verification_status == "unverified_rejected" for qv in quote_verifs
            )
            if not verified_quotes:
                epsg_ids: List[str] = []
                rejected_valid_pids = list(dict.fromkeys(valid_pid_candidates))
                for rpid in rejected_valid_pids:
                    invalid_refs.append(f"unverified_passage_quote_mismatch:{rpid}")
            elif has_rejected_quote:
                epsg_ids = list(dict.fromkeys(quote_matched_pids))
                rejected_valid_pids = [
                    pid for pid in dict.fromkeys(valid_pid_candidates) if pid not in epsg_ids
                ]
                for rpid in rejected_valid_pids:
                    invalid_refs.append(f"unverified_passage_quote_mismatch:{rpid}")
            else:
                epsg_ids = list(dict.fromkeys(valid_pid_candidates + quote_matched_pids))
                rejected_valid_pids = []
        else:
            epsg_ids = list(dict.fromkeys(valid_pid_candidates))
            rejected_valid_pids = []

        if not epids and epsg_ids:
            epids = list(dict.fromkeys(passage_map[pid].paper_id for pid in epsg_ids if pid in passage_map))

        prov_refs: List[ProvenanceRef] = []
        seen_prov: set[str] = set()
        for pid in epsg_ids:
            psg = passage_map.get(pid)
            if psg and pid not in seen_prov:
                seen_prov.add(pid)
                prov_refs.append(
                    ProvenanceRef(
                        paper_id=psg.paper_id,
                        passage_id=psg.passage_id,
                        page_number=psg.page_number,
                        section=psg.section,
                        block_type=psg.block_type,
                        valid=True,
                    )
                )
        for rpid in rejected_valid_pids:
            psg = passage_map.get(rpid)
            if psg and rpid not in seen_prov:
                seen_prov.add(rpid)
                prov_refs.append(
                    ProvenanceRef(
                        paper_id=psg.paper_id,
                        passage_id=psg.passage_id,
                        page_number=psg.page_number,
                        section=psg.section,
                        block_type=psg.block_type,
                        valid=False,
                    )
                )
        for bad_pid in invalid_pid_inputs:
            if bad_pid not in seen_prov:
                seen_prov.add(bad_pid)
                prov_refs.append(
                    ProvenanceRef(
                        paper_id=bad_pid.split("_")[0],
                        passage_id=bad_pid,
                        valid=False,
                    )
                )

        comp_links = [str(x).strip() for x in (g.get("comparative_links") or []) if str(x).strip()]
        if not comp_links:
            for sl in comp.shared_limitations:
                if set(sl.paper_ids) & set(epids):
                    comp_links.append(f"Shared Limitation: {sl.theme} ({', '.join(sl.paper_ids)})")
            for row in comp.comparison_matrix:
                if row.dimension in {"Limitations", "Experimental Results", "Datasets", "Future Research Directions"}:
                    comp_links.append(f"Comparison Matrix: {row.dimension}")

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
                evidence_quotes=verified_quotes[:3],
                provenance_refs=prov_refs,
                quote_verifications=quote_verifs,
                comparative_links=comp_links[:6],
                invalid_references=invalid_refs,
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
