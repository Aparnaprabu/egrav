from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, Set

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from app.agents.graph import run_egrav_pipeline
from app.config import PROJECT_ROOT, settings
from app.db import delete_run, get_report, init_db, list_runs, save_report
from app.evaluation.metrics import compute_validation_metrics
from app.llm.client import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMProviderError,
    mask_sensitive_text,
)
from app.schemas import AnalysisRequest, EvaluationMetricsRequest

logger = logging.getLogger("egrav.api")
_ACTIVE_STREAM_TASKS: Set[asyncio.Task[Any]] = set()


def _safe_error_text(exc: Exception) -> str:
    secrets = [
        settings.gemini_api_key,
        settings.openai_api_key,
        settings.anthropic_api_key,
        settings.openai_compatible_api_key,
    ]
    return mask_sensitive_text(str(exc), [s for s in secrets if s])


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="EGRAV API",
    description="Evidence-Grounded Agentic AI Framework for Research Gap Identification & Validation",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_origins != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root() -> Dict[str, Any]:
    return {
        "service": "EGRAV API",
        "status": "ok",
        "health": "/api/health",
        "docs": "/docs",
    }


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    configured_providers = {
        "gemini": bool(settings.gemini_api_key),
        "openai": bool(settings.openai_api_key),
        "anthropic": bool(settings.anthropic_api_key),
        "openai_compatible": bool(
            settings.openai_compatible_api_key and settings.openai_compatible_base_url
        ),
        "ollama": True,
    }
    return {
        "status": "ok",
        "default_provider": settings.llm_provider,
        "default_model": settings.llm_model,
        "embedding_mode": settings.embedding_mode,
        "configured_providers": configured_providers,
    }


@app.post("/api/analyze/stream")
async def analyze_stream(request: AnalysisRequest):
    run_id = uuid.uuid4().hex[:12]
    queue: asyncio.Queue[Dict[str, Any] | None] = asyncio.Queue()

    async def emit(event_type: str, payload: Dict[str, Any]) -> None:
        await queue.put({"event": event_type, "data": payload})

    async def worker() -> None:
        try:
            await emit("run_started", {"run_id": run_id, "topic": request.topic})
            logger.info("Run started | run_id=%s topic=%s", run_id, request.topic[:80])
            report = await run_egrav_pipeline(run_id=run_id, request=request, emit=emit)
            save_report(report)
            logger.info(
                "Run finished | run_id=%s status=%s completed_papers=%s failed_papers=%s",
                run_id,
                report.status,
                len(report.extractions),
                len(report.failed_papers),
            )
            await emit("run_completed", {"run_id": run_id, "status": report.status, "report": report.model_dump()})
        except asyncio.CancelledError:
            logger.info("Run cancelled (stream disconnected) | run_id=%s", run_id)
            raise
        except LLMAuthenticationError as exc:
            safe_err = _safe_error_text(exc)
            logger.error("Run auth error | run_id=%s err=%s", run_id, safe_err)
            await emit("run_error", {"run_id": run_id, "error": safe_err, "code": "LLM_AUTH_ERROR"})
        except LLMConfigurationError as exc:
            safe_err = _safe_error_text(exc)
            logger.error("Run config error | run_id=%s err=%s", run_id, safe_err)
            await emit("run_error", {"run_id": run_id, "error": safe_err, "code": "LLM_NOT_CONFIGURED"})
        except LLMProviderError as exc:
            safe_err = _safe_error_text(exc)
            logger.error("Run provider error | run_id=%s err=%s", run_id, safe_err)
            await emit("run_error", {"run_id": run_id, "error": safe_err, "code": "LLM_PROVIDER_ERROR"})
        except Exception as exc:
            safe_err = _safe_error_text(exc)
            logger.exception("Run unexpected error | run_id=%s", run_id)
            await emit("run_error", {"run_id": run_id, "error": safe_err, "code": "PIPELINE_ERROR"})
        finally:
            await queue.put(None)

    worker_task = asyncio.create_task(worker())
    _ACTIVE_STREAM_TASKS.add(worker_task)
    worker_task.add_done_callback(_ACTIVE_STREAM_TASKS.discard)

    async def event_generator() -> AsyncGenerator[Dict[str, str], None]:
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield {"event": item["event"], "data": json.dumps(item["data"])}
        finally:
            if not worker_task.done():
                worker_task.cancel()
                await asyncio.gather(worker_task, return_exceptions=True)

    return EventSourceResponse(
        event_generator(),
        ping=15,
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/analyze")
async def analyze_sync(request: AnalysisRequest):
    run_id = uuid.uuid4().hex[:12]

    async def noop_emit(event_type: str, payload: Dict[str, Any]) -> None:
        return None

    try:
        report = await run_egrav_pipeline(run_id=run_id, request=request, emit=noop_emit)
    except LLMAuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    save_report(report)
    return report


@app.get("/api/runs")
async def get_runs():
    return {"runs": list_runs()}


@app.get("/api/runs/{run_id}")
async def get_run_detail(run_id: str):
    report = get_report(run_id)
    if not report:
        raise HTTPException(status_code=404, detail="Run not found.")
    return report


@app.get("/api/runs/{run_id}/markdown")
async def export_run_markdown(run_id: str):
    report = get_report(run_id)
    if not report:
        raise HTTPException(status_code=404, detail="Run not found.")
    return PlainTextResponse(
        content=report.markdown_report,
        media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="egrav-{run_id}.md"'},
    )


@app.get("/api/runs/{run_id}/benchmark")
async def export_run_benchmark(run_id: str):
    """Export leakage-separated benchmark entries (Section 9 & 10) for human validation annotation."""
    report = get_report(run_id)
    if not report:
        raise HTTPException(status_code=404, detail="Run not found.")

    paper_lookup = {p.paper_id: p for p in report.papers}
    proposed_lookup = {g.gap_id: g for g in report.proposed_gaps}
    initial_titles = {p.title.strip().lower() for p in report.papers}

    entries = []
    for vg in report.validated_gaps:
        prop = proposed_lookup.get(vg.gap_id)
        origin_papers = [
            {
                "paper_id": pid,
                "title": paper_lookup[pid].title,
                "year": paper_lookup[pid].year,
                "url": paper_lookup[pid].url,
            }
            for pid in (prop.evidence_paper_ids if prop else [])
            if pid in paper_lookup
        ]
        adv_papers = [
            {
                "paper_id": ep.paper_id,
                "title": ep.title,
                "year": ep.year,
                "url": ep.url,
                "relation": ep.relation,
                "matched_passages": [mp.model_dump() for mp in ep.matched_passages],
            }
            for ep in vg.evidence_papers
        ]
        overlap_detected = any(
            ep.title.strip().lower() in initial_titles for ep in vg.evidence_papers
        )
        entries.append(
            {
                "benchmark_id": f"{report.run_id}_{vg.gap_id}",
                "topic": report.topic,
                "gap_hypothesis": {
                    "gap_id": vg.gap_id,
                    "title": vg.title,
                    "description": vg.description,
                },
                "origin_papers": origin_papers,
                "adversarial_test_papers": adv_papers,
                "supporting_evidence_passages": vg.evidence_passage_ids,
                "predicted_validation_label": vg.status,
                "human_validation_label": None,
                "data_leakage_verified": not overlap_detected,
                "excluded_leakage_papers": vg.excluded_leakage_papers,
            }
        )

    return {
        "run_id": report.run_id,
        "topic": report.topic,
        "schema_version": "egrav-benchmark-v1",
        "entries": entries,
    }


@app.delete("/api/runs/{run_id}")
async def remove_run(run_id: str):
    ok = delete_run(run_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Run not found.")
    return {"deleted": True, "run_id": run_id}


@app.post("/api/evaluate")
async def evaluate_metrics(payload: EvaluationMetricsRequest):
    return compute_validation_metrics(
        samples=payload.samples,
        retrieval_relevant_ids=payload.retrieval_relevant_ids,
        retrieval_ranked_ids=payload.retrieval_ranked_ids,
        k=payload.k,
    )


_frontend_dist = PROJECT_ROOT / "frontend" / "dist"
if settings.serve_frontend and _frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=str(_frontend_dist), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=settings.host, port=settings.port)
