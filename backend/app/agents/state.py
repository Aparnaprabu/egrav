from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, List, Optional, TypedDict

from app.llm.client import LLMClient
from app.nlp.vector_store import PassageVectorStore
from app.schemas import (
    AblationComparison,
    AnalysisRequest,
    ComparativeAnalysis,
    DiscoveryStats,
    FailedPaperAnalysis,
    PaperExtraction,
    PaperRecord,
    ProposedGap,
    ValidatedGap,
)


EmitFn = Callable[[str, Dict[str, Any]], Awaitable[None]]


class EGRAVState(TypedDict, total=False):
    run_id: str
    request: AnalysisRequest
    llm_client: LLMClient
    vector_store: PassageVectorStore
    emit: EmitFn
    discovery_stats: DiscoveryStats
    papers: List[PaperRecord]
    extractions: List[PaperExtraction]
    failed_papers: List[FailedPaperAnalysis]
    comparative_analysis: ComparativeAnalysis
    proposed_gaps: List[ProposedGap]
    gap_generation_note: str
    validated_gaps: List[ValidatedGap]
    ablation: Optional[AblationComparison]
    executive_summary: str
    markdown_report: str
    agent_timings: Dict[str, float]
    embedding_mode_used: str
