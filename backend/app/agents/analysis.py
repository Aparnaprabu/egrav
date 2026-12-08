from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, List, Set

from app.agents.state import EGRAVState
from app.config import settings
from app.llm.client import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMProviderError,
    llm_log_context,
    mask_sensitive_text,
)
from app.schemas import EvidenceClaim, FailedPaperAnalysis, PaperExtraction, PaperRecord

logger = logging.getLogger("egrav.analysis")
NOT_REPORTED = "Not reported in available text"


def _format_paper_passages(paper: PaperRecord, max_passages: int = 22) -> str:
    priority = {
        "Methodology": 0,
        "Datasets": 0,
        "Experiments": 0,
        "Experimental Results": 0,
        "Limitations": 1,
        "Future Work": 1,
        "Results": 1,
        "Conclusion": 2,
        "Abstract": 2,
        "Discussion": 3,
        "Introduction": 6,
        "Related Work": 7,
    }
    sorted_psgs = sorted(
        paper.passages,
        key=lambda p: (priority.get(p.section, 5), p.passage_id),
    )[:max_passages]

    if paper.access_type == "full_text_pdf":
        scope_label = "Full-text PDF content"
    elif paper.access_type == "partial_text":
        scope_label = "Partial-text PDF content"
    else:
        scope_label = "Abstract-only (full text unavailable)"
    lines = [
        f"Title: {paper.title}",
        f"Year: {paper.year or 'Unknown'} | Venue: {paper.venue or 'Unknown'} | Scope: {scope_label}",
        "Passages:",
    ]
    for psg in sorted_psgs:
        lines.append(
            f"[{psg.passage_id} | {psg.section}"
            f"{f' | p.{psg.page_number}' if psg.page_number else ''}] {psg.text}"
        )
    return "\n".join(lines)


def _normalize_list(raw: object) -> List[str]:
    if not isinstance(raw, list):
        return [NOT_REPORTED]
    cleaned = [str(x).strip() for x in raw if str(x).strip()]
    return cleaned if cleaned else [NOT_REPORTED]


_QUOTED_RESULT_CUES = (
    "studies show",
    "previous studies",
    "prior studies",
    "prior work",
    "existing systems",
    "literature",
    "et al.",
    "ranging from",
    "reported accuracies",
    "other researchers",
    "surveyed",
)

_OWN_EXPERIMENT_CUES = (
    "our model",
    "our proposed",
    "our approach",
    "our method",
    "our framework",
    "we achieved",
    "we obtained",
    "we trained",
    "we evaluated",
    "we tested",
    "this study achieves",
    "the proposed",
)


def classify_own_vs_quoted_results(
    paper_type: str,
    raw_own: object,
    raw_quoted: object,
    paper_text_hint: str = "",
) -> tuple[str, List[str], List[str]]:
    """Separate experimental results produced by the paper from figures quoted from other studies."""
    valid_types = {"empirical_study", "survey_or_review", "theoretical_or_framework", "unclear"}
    ptype = paper_type if paper_type in valid_types else "unclear"
    hint_low = paper_text_hint.lower()
    if ptype == "unclear" and any(
        k in hint_low for k in ("comprehensive review", "survey", "literature review", "this paper studies the role")
    ):
        ptype = "survey_or_review"

    own_list: List[str] = []
    quoted_list: List[str] = []

    if isinstance(raw_quoted, list):
        for item in raw_quoted:
            s = str(item).strip()
            if s and s != NOT_REPORTED and s not in quoted_list:
                quoted_list.append(s)

    if isinstance(raw_own, list):
        for item in raw_own:
            s = str(item).strip()
            if not s or s == NOT_REPORTED:
                continue
            low = s.lower()
            has_quote_cue = any(cue in low for cue in _QUOTED_RESULT_CUES)
            has_own_cue = any(cue in low for cue in _OWN_EXPERIMENT_CUES)
            if has_quote_cue or (ptype == "survey_or_review" and not has_own_cue):
                if s not in quoted_list:
                    quoted_list.append(s)
            else:
                if s not in own_list:
                    own_list.append(s)

    return ptype, own_list, quoted_list


def _parse_claims(items: object, valid_ids: Set[str], default_pid: str | None) -> List[EvidenceClaim]:
    out: List[EvidenceClaim] = []
    if not isinstance(items, list):
        return out
    for it in items:
        if isinstance(it, str) and it.strip():
            out.append(
                EvidenceClaim(
                    claim=it.strip(),
                    passage_ids=[default_pid] if default_pid else [],
                )
            )
        elif isinstance(it, dict) and str(it.get("claim", "")).strip():
            pids = [
                str(pid).strip()
                for pid in (it.get("passage_ids") or [])
                if str(pid).strip() in valid_ids
            ]
            if not pids and default_pid:
                pids = [default_pid]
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
    paper: PaperRecord,
    idx: int,
    total: int,
    state: EGRAVState,
    sem: asyncio.Semaphore,
    pace_delay: float,
) -> PaperExtraction:
    llm = state["llm_client"]
    emit = state["emit"]
    valid_ids = {p.passage_id for p in paper.passages}
    default_pid = paper.passages[0].passage_id if paper.passages else None
    context = _format_paper_passages(paper)
    if paper.access_type == "full_text_pdf":
        analysis_scope = "Full-text PDF analysis"
    elif paper.access_type == "partial_text":
        analysis_scope = "Partial-text PDF analysis"
    else:
        analysis_scope = "Abstract-only analysis (full text unavailable)"

    system_prompt = (
        "You are an expert scientific literature extraction agent. "
        "Extract structured facts ONLY from the provided paper passages. "
        "Prefer evidence from Methodology, Datasets, Experiments, Experimental Results, Limitations, and Future Work "
        "over generic introductory background statements. Preserve exact numerical figures accurately. "
        "Never invent missing details, datasets, metrics, or results. "
        f"If any field is not explicitly present in the provided text, return ['{NOT_REPORTED}'] "
        f"(or '{NOT_REPORTED}' for string fields). "
        "CRITICAL DISTINCTION: Separate experimental results actually produced by THIS paper's own "
        "experiments ('own_experimental_results') from performance numbers quoted from prior studies, "
        "surveys, or illustrative examples ('quoted_literature_results'). Survey/review papers must "
        "put cited benchmarks in 'quoted_literature_results', NOT 'own_experimental_results'. "
        "Every limitation, future direction, and key finding MUST reference valid passage_ids "
        "from the input and include short verbatim evidence_quotes."
    )
    user_prompt = f"""Analyze paper {paper.paper_id}:

{context}

Return JSON with this exact schema:
{{
  "paper_type": "empirical_study | survey_or_review | theoretical_or_framework | unclear",
  "problem_addressed": "string",
  "research_objectives": ["string"],
  "methodologies": ["string"],
  "models_and_algorithms": ["string"],
  "datasets_used": ["string"],
  "evaluation_metrics": ["string"],
  "own_experimental_results": ["results directly produced by THIS paper's own experiments, or empty []"],
  "quoted_literature_results": ["results quoted from other studies or survey summaries, or empty []"],
  "limitations": [{{"claim": "string", "passage_ids": ["{default_pid or paper.paper_id + '_S1'}"], "evidence_quotes": ["short quote"]}}],
  "future_directions": [{{"claim": "string", "passage_ids": ["{default_pid or paper.paper_id + '_S1'}"], "evidence_quotes": ["short quote"]}}],
  "key_findings": [{{"claim": "string", "passage_ids": ["{default_pid or paper.paper_id + '_S1'}"], "evidence_quotes": ["short quote"]}}]
}}"""

    data = None
    last_exc: Exception | None = None
    t_paper = time.perf_counter()
    with llm_log_context(
        run_id=state.get("run_id", ""),
        agent="analysis",
        paper_id=paper.paper_id,
    ):
        async with sem:
            if idx > 0 and pace_delay > 0:
                await asyncio.sleep(pace_delay)
            await emit(
                "paper_analysis_started",
                {
                    "agent": "analysis",
                    "run_id": state.get("run_id"),
                    "paper_id": paper.paper_id,
                    "index": idx + 1,
                    "total": total,
                    "provider": llm.provider,
                    "model": llm.model,
                    "message": f"Analyzing paper {paper.paper_id} ({idx + 1}/{total}, {paper.access_type})...",
                },
            )
            # LLMClient.complete_json handles transient HTTP/timeout/network retries & controlled fallback.
            # Retry once here ONLY for malformed/non-object JSON output, never for provider/auth failures.
            for attempt in range(2):
                try:
                    resp = await llm.complete_json(system_prompt, user_prompt, max_tokens=2000)
                    if isinstance(resp, dict):
                        data = resp
                        break
                    last_exc = ValueError("LLM returned non-object JSON for paper extraction.")
                except (LLMConfigurationError, LLMAuthenticationError, LLMProviderError):
                    raise
                except (ValueError, json.JSONDecodeError) as exc:
                    last_exc = exc
                    if attempt == 0:
                        logger.warning(
                            "Malformed JSON for paper=%s provider=%s model=%s (%s); retrying JSON format.",
                            paper.paper_id,
                            llm.last_used_provider,
                            llm.last_used_model,
                            str(exc)[:120],
                        )
                        await emit(
                            "agent_progress",
                            {
                                "agent": "analysis",
                                "paper_id": paper.paper_id,
                                "message": f"Malformed JSON for {paper.paper_id}; requesting reformatted JSON...",
                            },
                        )

    if data is None:
        raise ValueError(
            f"Paper {paper.paper_id} returned malformed JSON after retries: {last_exc}"
        )

    limitations = _parse_claims(data.get("limitations"), valid_ids, default_pid)
    if not limitations:
        limitations = [
            EvidenceClaim(
                claim=NOT_REPORTED,
                passage_ids=[default_pid] if default_pid else [],
            )
        ]

    future_dirs = _parse_claims(data.get("future_directions"), valid_ids, default_pid)
    if not future_dirs:
        future_dirs = [
            EvidenceClaim(
                claim=NOT_REPORTED,
                passage_ids=[default_pid] if default_pid else [],
            )
        ]

    key_findings = _parse_claims(data.get("key_findings"), valid_ids, default_pid)
    problem_str = str(data.get("problem_addressed") or "").strip()
    if not problem_str:
        problem_str = paper.abstract[:260].strip() if paper.abstract else NOT_REPORTED

    raw_own = data.get("own_experimental_results")
    if raw_own is None and "experimental_results" in data:
        raw_own = data.get("experimental_results")
    ptype, own_results, quoted_results = classify_own_vs_quoted_results(
        str(data.get("paper_type") or "unclear"),
        raw_own,
        data.get("quoted_literature_results"),
        paper_text_hint=f"{paper.title}. {paper.abstract}",
    )
    if own_results:
        combined_results = own_results
    elif quoted_results:
        combined_results = ["Not reported in available text (no own experiments; quoted literature figures listed separately)"]
    else:
        combined_results = [NOT_REPORTED]

    used_provider = llm.last_used_provider
    used_model = llm.last_used_model
    used_fallback = llm.last_fallback_used
    dur_s = round(time.perf_counter() - t_paper, 2)
    await emit(
        "paper_analysis_completed",
        {
            "agent": "analysis",
            "run_id": state.get("run_id"),
            "paper_id": paper.paper_id,
            "provider": used_provider,
            "model": used_model,
            "fallback_used": used_fallback,
            "duration_s": dur_s,
            "message": (
                f"Completed {paper.paper_id} via {used_provider}/{used_model}"
                f"{' (fallback)' if used_fallback else ''} in {dur_s}s."
            ),
        },
    )

    return PaperExtraction(
        paper_id=paper.paper_id,
        title=paper.title,
        year=paper.year,
        url=paper.url,
        access_type=paper.access_type,
        analysis_scope=analysis_scope,
        paper_type=ptype,  # type: ignore[arg-type]
        research_objectives=_normalize_list(data.get("research_objectives")),
        problem_addressed=problem_str,
        methodologies=_normalize_list(data.get("methodologies")),
        models_and_algorithms=_normalize_list(data.get("models_and_algorithms")),
        datasets_used=_normalize_list(data.get("datasets_used")),
        evaluation_metrics=_normalize_list(data.get("evaluation_metrics")),
        experimental_results=combined_results,
        own_experimental_results=own_results if own_results else [NOT_REPORTED],
        quoted_literature_results=quoted_results,
        limitations=limitations,
        future_directions=future_dirs,
        key_findings=key_findings,
        llm_provider_used=used_provider,
        llm_model_used=used_model,
        fallback_used=used_fallback,
    )


async def run_analysis_agent(state: EGRAVState) -> EGRAVState:
    t0 = time.perf_counter()
    emit = state["emit"]
    papers = state["papers"]
    run_id = state.get("run_id", "")

    await emit(
        "agent_started",
        {
            "agent": "analysis",
            "run_id": run_id,
            "label": "Agent 2: Individual Paper Analysis",
            "message": f"Extracting structured problem, objectives, methods, models, datasets, metrics, results & limitations from {len(papers)} papers...",
        },
    )

    llm = state["llm_client"]
    # Keep Gemini concurrency=1 by default while making pacing & concurrency configurable.
    if settings.analysis_concurrency > 0:
        concurrency = settings.analysis_concurrency
    else:
        concurrency = 1 if llm.provider == "gemini" else 2
    pace_delay = (
        settings.gemini_analysis_delay_seconds if llm.provider == "gemini" else 0.15
    )
    sem = asyncio.Semaphore(concurrency)

    async def _run_guarded(p: PaperRecord, idx: int) -> Any:
        try:
            return await _analyze_single_paper(p, idx, len(papers), state, sem, pace_delay)
        except (LLMConfigurationError, LLMAuthenticationError):
            raise
        except Exception as exc:
            return exc

    raw_outcomes = await asyncio.gather(
        *[_run_guarded(p, idx) for idx, p in enumerate(papers)]
    )

    extractions: List[PaperExtraction] = []
    failed_papers: List[FailedPaperAnalysis] = []
    last_provider_error: Exception | None = None

    for paper, outcome in zip(papers, raw_outcomes):
        if isinstance(outcome, PaperExtraction):
            extractions.append(outcome)
        else:
            last_provider_error = outcome
            safe_reason = mask_sensitive_text(str(outcome), [llm.api_key])
            err_type = type(outcome).__name__
            logger.error(
                "Paper analysis failed | run_id=%s agent=analysis paper_id=%s provider=%s model=%s error_type=%s reason=%s",
                run_id,
                paper.paper_id,
                llm.provider,
                llm.model,
                err_type,
                safe_reason[:240],
            )
            failed_papers.append(
                FailedPaperAnalysis(
                    paper_id=paper.paper_id,
                    title=paper.title,
                    error_type=err_type,
                    reason=safe_reason[:400],
                    provider=llm.provider,
                    model=llm.model,
                    passage_ids=[psg.passage_id for psg in paper.passages],
                )
            )
            await emit(
                "paper_analysis_failed",
                {
                    "agent": "analysis",
                    "run_id": run_id,
                    "paper_id": paper.paper_id,
                    "error_type": err_type,
                    "reason": safe_reason[:240],
                    "message": f"Paper {paper.paper_id} failed analysis ({err_type}): {safe_reason[:180]}",
                },
            )

    if not extractions:
        # Zero papers succeeded -> do not continue or return fabricated outputs.
        if isinstance(last_provider_error, LLMProviderError):
            raise last_provider_error
        raise LLMProviderError(
            f"All {len(papers)} paper analyses failed: {last_provider_error}"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    timings = dict(state.get("agent_timings", {}))
    timings["analysis"] = elapsed

    status_msg = (
        f"Completed evidence-linked extraction for {len(extractions)}/{len(papers)} papers "
        f"({len(failed_papers)} failed: {', '.join(fp.paper_id for fp in failed_papers)})."
        if failed_papers
        else f"Completed evidence-linked structured extraction for {len(extractions)} papers."
    )
    await emit(
        "agent_completed",
        {
            "agent": "analysis",
            "run_id": run_id,
            "duration_s": elapsed,
            "partial": bool(failed_papers),
            "completed_papers": len(extractions),
            "failed_paper_ids": [fp.paper_id for fp in failed_papers],
            "message": status_msg,
        },
    )

    return {
        "extractions": extractions,
        "failed_papers": failed_papers,
        "agent_timings": timings,
    }
