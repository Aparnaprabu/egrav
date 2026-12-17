from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Set

from app.agents.analysis import NOT_REPORTED, _match_best_passages_for_text
from app.agents.state import EGRAVState
from app.llm.client import LLMConfigurationError, LLMProviderError, llm_log_context
from app.schemas import (
    ComparativeAnalysis,
    ComparativeMatrixRow,
    MissingInfoStatus,
    PaperExtraction,
    PaperRecord,
    Passage,
    ProvenanceRef,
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
                "own_experimental_results": ex.own_experimental_results[:6],
                "quoted_literature_results": ex.quoted_literature_results[:4],
                "attributed_results": [
                    {
                        "text": ar.text,
                        "attribution": ar.attribution,
                        "passage_ids": ar.passage_ids,
                        "provenance": [r.model_dump() for r in ar.provenance_refs],
                    }
                    for ar in ex.attributed_results[:6]
                ],
                "limitations": [
                    {
                        "claim": l.claim,
                        "attribution": l.attribution,
                        "claim_support_status": l.claim_support_status,
                        "passage_ids": l.passage_ids,
                        "provenance": [r.model_dump() for r in l.provenance_refs],
                    }
                    for l in ex.limitations[:4]
                ],
                "future_directions": [
                    {
                        "claim": f.claim,
                        "attribution": f.attribution,
                        "claim_support_status": f.claim_support_status,
                        "passage_ids": f.passage_ids,
                        "provenance": [r.model_dump() for r in f.provenance_refs],
                    }
                    for f in ex.future_directions[:4]
                ],
                "key_findings": [
                    {
                        "claim": kf.claim,
                        "attribution": kf.attribution,
                        "claim_support_status": kf.claim_support_status,
                        "passage_ids": kf.passage_ids,
                        "provenance": [r.model_dump() for r in kf.provenance_refs],
                    }
                    for kf in ex.key_findings[:4]
                ],
                "field_statuses": ex.field_statuses,
            }
        )
    return json.dumps(compact, indent=2)


def _is_reported_items(vals: List[str]) -> bool:
    return bool(vals) and any(str(v).strip() and str(v).strip() != NOT_REPORTED for v in vals)


def _match_texts_to_refs(
    items: List[str],
    paper: Optional[PaperRecord],
    preferred_sections: Optional[Set[str]] = None,
) -> List[ProvenanceRef]:
    if not paper or not paper.passages:
        return []
    refs: List[ProvenanceRef] = []
    for txt in items[:5]:
        if not txt or txt.strip() == NOT_REPORTED:
            continue
        for psg in _match_best_passages_for_text(txt, paper.passages, preferred_sections=preferred_sections):
            refs.append(
                ProvenanceRef(
                    paper_id=psg.paper_id,
                    passage_id=psg.passage_id,
                    page_number=psg.page_number,
                    section=psg.section,
                    block_type=psg.block_type,
                    valid=True,
                )
            )
    return refs


def _dimension_provenance_for_paper(
    dimension: str,
    ex: PaperExtraction | None,
    is_failed: bool,
    paper: Optional[PaperRecord] = None,
) -> tuple[List[ProvenanceRef], MissingInfoStatus]:
    if is_failed or ex is None:
        return [], "extraction_failed"
    dim_low = dimension.lower()
    refs: List[ProvenanceRef] = []
    incomplete = ex.access_type in {"abstract_only", "partial_text"} or any(
        v == "incomplete_paper_coverage" for v in (ex.field_statuses or {}).values()
    )
    fallback_missing: MissingInfoStatus = (
        "incomplete_paper_coverage" if incomplete else "not_reported_in_paper"
    )
    status: MissingInfoStatus = "reported"

    if "objective" in dim_low:
        has_obj = _is_reported_items(ex.research_objectives)
        status = ex.field_statuses.get(
            "research_objectives", "reported" if has_obj else fallback_missing
        )
        if has_obj:
            refs = _match_texts_to_refs(
                ex.research_objectives, paper, preferred_sections={"Abstract", "Introduction"}
            )
            if not refs and ex.problem_addressed and ex.problem_addressed != NOT_REPORTED:
                refs = _match_texts_to_refs(
                    [ex.problem_addressed], paper, preferred_sections={"Abstract", "Introduction"}
                )
    elif "method" in dim_low:
        has_m = _is_reported_items(ex.methodologies)
        status = ex.field_statuses.get("methodologies", "reported" if has_m else fallback_missing)
        for it in ex.attributed_methodologies:
            refs.extend(it.provenance_refs)
        if not refs and has_m:
            refs = _match_texts_to_refs(
                ex.methodologies, paper, preferred_sections={"Methodology", "Abstract"}
            )
    elif "model" in dim_low:
        has_mod = _is_reported_items(ex.models_and_algorithms)
        status = ex.field_statuses.get(
            "models_and_algorithms", "reported" if has_mod else fallback_missing
        )
        if has_mod:
            refs = _match_texts_to_refs(
                ex.models_and_algorithms,
                paper,
                preferred_sections={"Methodology", "Experimental Setup", "Experiments", "Experimental Results", "Abstract"},
            )
    elif "dataset" in dim_low:
        has_ds = _is_reported_items(ex.datasets_used)
        status = ex.field_statuses.get("datasets_used", "reported" if has_ds else fallback_missing)
        for it in ex.attributed_datasets:
            refs.extend(it.provenance_refs)
        if not refs and has_ds:
            refs = _match_texts_to_refs(
                ex.datasets_used,
                paper,
                preferred_sections={"Datasets", "Experimental Setup", "Experiments"},
            )
    elif "setting" in dim_low or "setup" in dim_low:
        has_ds = _is_reported_items(ex.datasets_used)
        has_met = _is_reported_items(ex.evaluation_metrics)
        has_res = _is_reported_items(ex.own_experimental_results)
        has_settings = has_ds or has_met or has_res
        status = ex.field_statuses.get(
            "experimental_settings", "reported" if has_settings else fallback_missing
        )
        setting_secs = {"Experimental Setup", "Experiments", "Experimental Results", "Datasets"}
        all_setting_refs: List[ProvenanceRef] = []
        for it in (ex.attributed_datasets + ex.attributed_metrics + ex.attributed_results):
            all_setting_refs.extend(it.provenance_refs)
        sec_filtered = [r for r in all_setting_refs if r.section in setting_secs]
        refs = sec_filtered if sec_filtered else all_setting_refs
        if not refs and has_settings:
            refs = _match_texts_to_refs(
                ex.datasets_used + ex.evaluation_metrics + ex.own_experimental_results,
                paper,
                preferred_sections=setting_secs,
            )
    elif "metric" in dim_low:
        has_met = _is_reported_items(ex.evaluation_metrics)
        status = ex.field_statuses.get("evaluation_metrics", "reported" if has_met else fallback_missing)
        for it in ex.attributed_metrics:
            refs.extend(it.provenance_refs)
        if not refs and has_met:
            refs = _match_texts_to_refs(
                ex.evaluation_metrics,
                paper,
                preferred_sections={"Experimental Results", "Experiments", "Experimental Setup"},
            )
    elif "result" in dim_low:
        has_res = _is_reported_items(ex.own_experimental_results)
        status = ex.field_statuses.get(
            "own_experimental_results", "reported" if has_res else fallback_missing
        )
        for it in ex.attributed_results:
            refs.extend(it.provenance_refs)
        if not refs and has_res:
            refs = _match_texts_to_refs(
                ex.own_experimental_results,
                paper,
                preferred_sections={"Experimental Results", "Experiments", "Results"},
            )
    elif "limitation" in dim_low:
        has_lim = any(lim.claim and lim.claim != NOT_REPORTED for lim in ex.limitations)
        status = ex.field_statuses.get("limitations", "reported" if has_lim else fallback_missing)
        for lim in ex.limitations:
            if lim.claim != NOT_REPORTED:
                refs.extend(lim.provenance_refs)
    elif "future" in dim_low:
        has_fut = any(fut.claim and fut.claim != NOT_REPORTED for fut in ex.future_directions)
        status = ex.field_statuses.get("future_directions", "reported" if has_fut else fallback_missing)
        for fut in ex.future_directions:
            if fut.claim != NOT_REPORTED:
                refs.extend(fut.provenance_refs)

    dedup_refs: List[ProvenanceRef] = []
    seen_pids: Set[str] = set()
    for r in refs:
        key = f"{r.paper_id}:{r.passage_id}"
        if key not in seen_pids:
            seen_pids.add(key)
            dedup_refs.append(r)
    return dedup_refs[:6], status


def _validate_comparative_citations(
    raw_citations: List[str],
    valid_paper_ids: Set[str],
    passage_map: Dict[str, Passage],
) -> tuple[List[ProvenanceRef], List[str]]:
    validated: List[ProvenanceRef] = []
    invalid: List[str] = []
    seen_keys: Set[str] = set()

    for cit in raw_citations:
        psg_ids = re.findall(r"\b(P\d+_S\d+)\b", cit)
        paper_ids = re.findall(r"\b(P\d+)\b", cit)
        if not psg_ids and not paper_ids:
            invalid.append(cit)
            continue

        matched_any = False
        had_invalid_ref = False
        for pid in psg_ids:
            psg = passage_map.get(pid)
            if psg is not None:
                matched_any = True
                key = f"{psg.paper_id}:{psg.passage_id}"
                if key not in seen_keys:
                    seen_keys.add(key)
                    validated.append(
                        ProvenanceRef(
                            paper_id=psg.paper_id,
                            passage_id=psg.passage_id,
                            page_number=psg.page_number,
                            section=psg.section,
                            block_type=psg.block_type,
                            valid=True,
                        )
                    )
            else:
                had_invalid_ref = True
                validated.append(
                    ProvenanceRef(
                        paper_id=pid.split("_")[0],
                        passage_id=pid,
                        valid=False,
                    )
                )

        if not psg_ids:
            for p_id in paper_ids:
                if p_id in valid_paper_ids:
                    matched_any = True
                    key = f"{p_id}:None"
                    if key not in seen_keys:
                        seen_keys.add(key)
                        validated.append(ProvenanceRef(paper_id=p_id, valid=True))
                else:
                    had_invalid_ref = True
                    validated.append(ProvenanceRef(paper_id=p_id, valid=False))

        if had_invalid_ref or not matched_any:
            invalid.append(cit)

    return validated, invalid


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
        partial_notes = {only_ex.paper_id: only_ex.problem_addressed[:140]}
        partial_missing: Dict[str, MissingInfoStatus] = {only_ex.paper_id: "reported"}
        for fp in failed_papers:
            partial_notes[fp.paper_id] = "Not extracted (analysis failed)"
            partial_missing[fp.paper_id] = "extraction_failed"
        comparative = ComparativeAnalysis(
            common_methodologies=[],
            approach_differences=[partial_note],
            underexplored_areas=[partial_note],
            evidence_citations=[f"{only_ex.paper_id}: partial corpus coverage only ({len(failed_papers)} paper(s) failed)."],
            validated_citations=[ProvenanceRef(paper_id=only_ex.paper_id, valid=True)],
            comparison_matrix=[
                ComparativeMatrixRow(
                    dimension="Partial Analysis Coverage",
                    synthesis=partial_note,
                    paper_notes=partial_notes,
                    paper_missing_status=partial_missing,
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
    failed_ids = {fp.paper_id for fp in failed_papers}
    ex_by_id = {ex.paper_id: ex for ex in extractions}
    papers_in_state = state.get("papers") or []
    paper_by_id = {p.paper_id: p for p in papers_in_state}
    passage_map = {psg.passage_id: psg for p in papers_in_state for psg in p.passages}
    all_known_paper_ids = valid_paper_ids | {p.paper_id for p in papers_in_state}

    shared_lims = [
        SharedLimitationItem(
            theme=str(it.get("theme", "Shared Limitation")),
            description=str(it.get("description", "")),
            paper_ids=[pid for pid in (it.get("paper_ids") or []) if pid in valid_paper_ids],
        )
        for it in (data.get("shared_limitations") or [])
        if isinstance(it, dict) and it.get("description")
    ]
    matrix_paper_ids = list(
        dict.fromkeys(
            ([p.paper_id for p in papers_in_state] if papers_in_state else [])
            + paper_id_list
            + [fp.paper_id for fp in failed_papers]
        )
    )
    matrix_rows: List[ComparativeMatrixRow] = []
    for row in (data.get("comparison_matrix") or []):
        if not isinstance(row, dict):
            continue
        dim = str(row.get("dimension", "Dimension"))
        paper_notes_out: Dict[str, str] = {}
        paper_prov_out: Dict[str, List[ProvenanceRef]] = {}
        paper_missing_out: Dict[str, MissingInfoStatus] = {}
        for pid in matrix_paper_ids:
            ex_obj = ex_by_id.get(pid)
            refs, m_status = _dimension_provenance_for_paper(
                dim, ex_obj, pid in failed_ids, paper=paper_by_id.get(pid)
            )
            paper_prov_out[pid] = refs
            paper_missing_out[pid] = m_status
            raw_note = (
                ""
                if m_status != "reported"
                else str((row.get("paper_notes") or {}).get(pid, "")).strip()
            )
            if raw_note:
                paper_notes_out[pid] = raw_note
            elif m_status == "incomplete_paper_coverage":
                paper_notes_out[pid] = "Not available (incomplete paper coverage)"
            elif m_status == "extraction_failed":
                paper_notes_out[pid] = "Not extracted (analysis failed)"
            else:
                paper_notes_out[pid] = "Not reported in the paper"
        matrix_rows.append(
            ComparativeMatrixRow(
                dimension=dim,
                synthesis=str(row.get("synthesis", "")),
                paper_notes=paper_notes_out,
                paper_provenance=paper_prov_out,
                paper_missing_status=paper_missing_out,
            )
        )

    raw_cits = [str(x) for x in (data.get("evidence_citations") or []) if str(x).strip()]
    validated_cits, invalid_cits = _validate_comparative_citations(
        raw_cits, all_known_paper_ids, passage_map
    )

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
        evidence_citations=raw_cits,
        validated_citations=validated_cits,
        invalid_citations=invalid_cits,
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
