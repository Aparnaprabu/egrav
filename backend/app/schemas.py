from __future__ import annotations

from typing import Dict, List, Literal, Optional, Any
from pydantic import BaseModel, Field


LLMProviderType = Literal["gemini", "openai", "anthropic", "ollama", "openai_compatible"]
ValidationStatus = Literal[
    "Already Addressed",
    "Partially Addressed",
    "Potentially Unexplored",
    "Insufficient Evidence",
]


class LLMConfig(BaseModel):
    provider: LLMProviderType = "openai"
    model: str = "gpt-4o-mini"
    base_url: Optional[str] = None
    temperature: float = 0.2


class AnalysisRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500)
    domain_filter: Optional[str] = None
    year_from: Optional[int] = Field(default=2019, ge=1970, le=2030)
    max_papers: int = Field(default=8, ge=3, le=18)
    max_gaps: int = Field(default=5, ge=2, le=8)
    fetch_pdfs: bool = True
    include_ablation: bool = True
    embedding_mode: Optional[str] = None
    llm_config: Optional[LLMConfig] = None


class Passage(BaseModel):
    passage_id: str
    paper_id: str
    section: str = "Abstract"
    text: str
    page_number: Optional[int] = None


class PaperRecord(BaseModel):
    paper_id: str
    title: str
    authors: List[str] = Field(default_factory=list)
    year: Optional[int] = None
    venue: Optional[str] = None
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    url: str
    pdf_url: Optional[str] = None
    abstract: str = ""
    source: str
    sources_merged: List[str] = Field(default_factory=list)
    citation_count: int = 0
    relevance_score: float = 0.0
    access_type: Literal["full_text_pdf", "abstract_only"] = "abstract_only"
    passages: List[Passage] = Field(default_factory=list)


class EvidenceClaim(BaseModel):
    claim: str
    passage_ids: List[str] = Field(default_factory=list)
    evidence_quotes: List[str] = Field(default_factory=list)


class PaperExtraction(BaseModel):
    paper_id: str
    title: str
    year: Optional[int] = None
    url: str
    access_type: Literal["full_text_pdf", "abstract_only"] = "abstract_only"
    research_objectives: List[str] = Field(default_factory=list)
    problem_addressed: str = ""
    methodologies: List[str] = Field(default_factory=list)
    datasets_used: List[str] = Field(default_factory=list)
    experimental_results: List[str] = Field(default_factory=list)
    limitations: List[EvidenceClaim] = Field(default_factory=list)
    future_directions: List[EvidenceClaim] = Field(default_factory=list)
    key_findings: List[EvidenceClaim] = Field(default_factory=list)


class ComparativeMatrixRow(BaseModel):
    dimension: str
    synthesis: str
    paper_notes: Dict[str, str] = Field(default_factory=dict)


class SharedLimitationItem(BaseModel):
    theme: str
    description: str
    paper_ids: List[str] = Field(default_factory=list)


class ComparativeAnalysis(BaseModel):
    common_methodologies: List[str] = Field(default_factory=list)
    approach_differences: List[str] = Field(default_factory=list)
    shared_limitations: List[SharedLimitationItem] = Field(default_factory=list)
    underexplored_areas: List[str] = Field(default_factory=list)
    suggested_future_directions: List[str] = Field(default_factory=list)
    comparison_matrix: List[ComparativeMatrixRow] = Field(default_factory=list)


class ProposedGap(BaseModel):
    gap_id: str
    title: str
    description: str
    rationale: str
    evidence_paper_ids: List[str] = Field(default_factory=list)
    evidence_passage_ids: List[str] = Field(default_factory=list)
    evidence_quotes: List[str] = Field(default_factory=list)
    initial_confidence: float = 0.5


class MatchedPassage(BaseModel):
    passage_id: str
    section: str
    quote: str
    similarity_score: float = 0.0
    nli_label: Literal[
        "contradicts_novelty", "partially_entails", "supports_novelty", "neutral"
    ] = "neutral"
    entailment_score: float = 0.0


class ValidationEvidencePaper(BaseModel):
    paper_id: str
    title: str
    year: Optional[int] = None
    authors: List[str] = Field(default_factory=list)
    url: str
    source: str
    relation: Literal["addresses_gap", "partially_addresses", "supports_novelty", "contextual"]
    relevance_explanation: str
    objectives_comparison: str = ""
    methods_comparison: str = ""
    datasets_comparison: str = ""
    overlap_score: float = 0.0
    matched_passages: List[MatchedPassage] = Field(default_factory=list)


class ValidatedGap(BaseModel):
    gap_id: str
    title: str
    description: str
    status: ValidationStatus
    confidence_score: float = Field(ge=0.0, le=1.0)
    uncertainty_notes: str
    search_queries_used: List[str] = Field(default_factory=list)
    adversarial_papers_checked: int = 0
    excluded_leakage_papers: int = 0
    evidence_papers: List[ValidationEvidencePaper] = Field(default_factory=list)
    evidence_passage_ids: List[str] = Field(default_factory=list)
    synthesis_reasoning: str
    recommended_next_step: str


class BaselineGapItem(BaseModel):
    title: str
    description: str
    grounded_citations: List[str] = Field(default_factory=list)
    self_assessed_status: Optional[str] = None
    validation_status_if_checked: Optional[str] = None


class AblationComparison(BaseModel):
    basic_llm_gaps: List[BaselineGapItem] = Field(default_factory=list)
    rag_only_gaps: List[BaselineGapItem] = Field(default_factory=list)
    single_agent_gaps: List[BaselineGapItem] = Field(default_factory=list)
    summary_metrics: Dict[str, Any] = Field(default_factory=dict)


class DiscoveryStats(BaseModel):
    total_raw_retrieved: int = 0
    duplicates_removed: int = 0
    final_selected: int = 0
    full_text_pdfs_parsed: int = 0
    abstract_only_papers: int = 0
    total_passages_indexed: int = 0
    sources_breakdown: Dict[str, int] = Field(default_factory=dict)


class EGRAVReport(BaseModel):
    run_id: str
    topic: str
    domain_filter: Optional[str] = None
    year_from: Optional[int] = None
    created_at: str
    status: Literal["running", "completed", "failed"] = "completed"
    llm_provider: str
    llm_model: str
    embedding_mode: str = "tfidf_faiss"
    discovery_stats: DiscoveryStats = Field(default_factory=DiscoveryStats)
    papers: List[PaperRecord] = Field(default_factory=list)
    extractions: List[PaperExtraction] = Field(default_factory=list)
    comparative_analysis: ComparativeAnalysis = Field(default_factory=ComparativeAnalysis)
    proposed_gaps: List[ProposedGap] = Field(default_factory=list)
    validated_gaps: List[ValidatedGap] = Field(default_factory=list)
    ablation: Optional[AblationComparison] = None
    executive_summary: str = ""
    markdown_report: str = ""
    agent_timings: Dict[str, float] = Field(default_factory=dict)
    error: Optional[str] = None


class EvaluationSample(BaseModel):
    gap_claim: str
    predicted_status: ValidationStatus
    ground_truth_status: ValidationStatus
    has_evidence_passage: bool = True


class EvaluationMetricsRequest(BaseModel):
    samples: List[EvaluationSample]
    retrieval_relevant_ids: Optional[List[str]] = None
    retrieval_ranked_ids: Optional[List[str]] = None
    k: int = 5
