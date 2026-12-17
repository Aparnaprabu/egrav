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
    fallback_enabled: bool = False
    fallback_provider: Optional[LLMProviderType] = None
    fallback_model: Optional[str] = None
    fallback_base_url: Optional[str] = None


class AnalysisRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500)
    domain_filter: Optional[str] = None
    year_from: Optional[int] = Field(default=2019, ge=1970, le=2030)
    max_papers: int = Field(default=8, ge=3, le=15)
    max_gaps: int = Field(default=5, ge=2, le=8)
    fetch_pdfs: bool = True
    include_ablation: bool = True
    embedding_mode: Optional[str] = None
    llm_config: Optional[LLMConfig] = None


SourceStatusCode = Literal[
    "SUCCESS_WITH_RESULTS",
    "SUCCESS_ZERO_RESULTS",
    "RATE_LIMITED",
    "AUTHENTICATION_ERROR",
    "API_ERROR",
    "NETWORK_ERROR",
    "TIMEOUT",
]
BlockType = Literal["narrative", "table", "figure_caption", "diagram_ocr", "references"]
ExtractionSourceType = Literal["selectable_text", "ocr", "abstract"]
VerificationStatus = Literal["verified_exact", "verified_normalized", "unverified_rejected"]
AttributionType = Literal["own_finding", "cited_literature", "comparative_benchmark", "unclear"]
MissingInfoStatus = Literal[
    "reported",
    "not_reported_in_paper",
    "extraction_failed",
    "incomplete_paper_coverage",
    "evidence_not_found_after_search",
]
ClaimSupportStatus = Literal[
    "supported",
    "quote_verified_claim_unverified",
    "unverified_rejected",
]
NLIRelation = Literal["entailment", "contradiction", "neutral", "unavailable", "error"]
SemanticClaimOutcome = Literal[
    "supported",
    "partially_supported",
    "contradicted",
    "unverified_insufficient_evidence",
]


class ProvenanceRef(BaseModel):
    paper_id: str
    passage_id: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    block_type: Optional[BlockType] = None
    valid: bool = True


class Passage(BaseModel):
    passage_id: str
    paper_id: str
    section: str = "Abstract"
    text: str
    page_number: Optional[int] = None
    page_end: Optional[int] = None
    block_type: BlockType = "narrative"
    extraction_source: ExtractionSourceType = "selectable_text"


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
    access_type: Literal["full_text_pdf", "partial_text", "abstract_only"] = "abstract_only"
    full_text_failure_reason: Optional[str] = None
    candidate_pdf_urls: List[str] = Field(default_factory=list)
    metadata_verified: bool = False
    metadata_sources: List[str] = Field(default_factory=list)
    total_pages: Optional[int] = None
    pages_processed: Optional[int] = None
    content_pages_processed: Optional[int] = None
    reference_pages_excluded: Optional[int] = None
    pages_not_processed: Optional[int] = None
    references_start_page: Optional[int] = None
    extraction_complete: Optional[bool] = None
    truncation_reason: Optional[str] = None
    passages: List[Passage] = Field(default_factory=list)


class QuoteVerification(BaseModel):
    original_quote: str
    normalized_quote: str = ""
    verification_status: VerificationStatus
    matched_passage_id: Optional[str] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    block_type: Optional[BlockType] = None
    context_snippet: Optional[str] = None


class PassageEvidenceAssessment(BaseModel):
    paper_id: str
    passage_id: str
    section: Optional[str] = None
    page_number: Optional[int] = None
    block_type: Optional[BlockType] = None
    provenance_valid: bool = True
    quote_verified: bool = False
    relation: NLIRelation = "neutral"
    entailment_score: float = 0.0
    contradiction_score: float = 0.0
    neutral_score: float = 0.0
    evidence_role: Literal["direct_support", "contradicting", "contextual", "rejected_unverified"] = "contextual"
    reason: str = ""


class ClauseAssessment(BaseModel):
    clause_text: str
    outcome: SemanticClaimOutcome
    nli_label: NLIRelation = "neutral"
    entailment_score: float = 0.0
    contradiction_score: float = 0.0
    neutral_score: float = 0.0
    supporting_passage_ids: List[str] = Field(default_factory=list)
    contradicting_passage_ids: List[str] = Field(default_factory=list)
    reason: str = ""


class ClaimNLISummary(BaseModel):
    status: Literal["available", "unavailable", "error"] = "available"
    backend: str = "deterministic_semantic_nli"
    model_name: str = "egrav-semantic-nli-v2"
    scores_calibrated: bool = False
    error_reason: Optional[str] = None
    max_entailment_score: float = 0.0
    max_contradiction_score: float = 0.0
    conflicting_evidence: bool = False
    deduplicated_source_count: int = 0


class EvidenceClaim(BaseModel):
    claim: str
    passage_ids: List[str] = Field(default_factory=list)
    evidence_quotes: List[str] = Field(default_factory=list)
    quote_verifications: List[QuoteVerification] = Field(default_factory=list)
    attribution: AttributionType = "unclear"
    claim_support_status: Optional[ClaimSupportStatus] = None
    semantic_outcome: Optional[SemanticClaimOutcome] = None
    support_reason: Optional[str] = None
    provenance_refs: List[ProvenanceRef] = Field(default_factory=list)
    rejected_quotes: List[str] = Field(default_factory=list)
    clause_assessments: List[ClauseAssessment] = Field(default_factory=list)
    passage_assessments: List[PassageEvidenceAssessment] = Field(default_factory=list)
    nli_summary: Optional[ClaimNLISummary] = None


class AttributedItem(BaseModel):
    text: str
    attribution: AttributionType = "unclear"
    passage_ids: List[str] = Field(default_factory=list)
    evidence_quotes: List[str] = Field(default_factory=list)
    quote_verifications: List[QuoteVerification] = Field(default_factory=list)
    provenance_refs: List[ProvenanceRef] = Field(default_factory=list)
    support_status: Optional[ClaimSupportStatus] = None
    semantic_outcome: Optional[SemanticClaimOutcome] = None


class PaperExtraction(BaseModel):
    paper_id: str
    title: str
    year: Optional[int] = None
    url: str
    access_type: Literal["full_text_pdf", "partial_text", "abstract_only"] = "abstract_only"
    analysis_scope: str = "Abstract-only analysis (full text unavailable)"
    paper_type: Literal[
        "empirical_study", "survey_or_review", "theoretical_or_framework", "unclear"
    ] = "unclear"
    research_objectives: List[str] = Field(default_factory=list)
    problem_addressed: str = ""
    methodologies: List[str] = Field(default_factory=list)
    models_and_algorithms: List[str] = Field(default_factory=list)
    datasets_used: List[str] = Field(default_factory=list)
    evaluation_metrics: List[str] = Field(default_factory=list)
    experimental_results: List[str] = Field(default_factory=list)
    own_experimental_results: List[str] = Field(default_factory=list)
    quoted_literature_results: List[str] = Field(default_factory=list)
    attributed_results: List[AttributedItem] = Field(default_factory=list)
    attributed_methodologies: List[AttributedItem] = Field(default_factory=list)
    attributed_datasets: List[AttributedItem] = Field(default_factory=list)
    attributed_metrics: List[AttributedItem] = Field(default_factory=list)
    limitations: List[EvidenceClaim] = Field(default_factory=list)
    future_directions: List[EvidenceClaim] = Field(default_factory=list)
    key_findings: List[EvidenceClaim] = Field(default_factory=list)
    rejected_claims: List[EvidenceClaim] = Field(default_factory=list)
    field_statuses: Dict[str, MissingInfoStatus] = Field(default_factory=dict)
    missing_info_reasons: Dict[str, str] = Field(default_factory=dict)
    llm_provider_used: Optional[str] = None
    llm_model_used: Optional[str] = None
    fallback_used: bool = False


class FailedPaperAnalysis(BaseModel):
    paper_id: str
    title: str
    error_type: str
    reason: str
    provider: str = ""
    model: str = ""
    passage_ids: List[str] = Field(default_factory=list)


class ComparativeMatrixRow(BaseModel):
    dimension: str
    synthesis: str
    paper_notes: Dict[str, str] = Field(default_factory=dict)
    paper_provenance: Dict[str, List[ProvenanceRef]] = Field(default_factory=dict)
    paper_missing_status: Dict[str, MissingInfoStatus] = Field(default_factory=dict)


class SharedLimitationItem(BaseModel):
    theme: str
    description: str
    paper_ids: List[str] = Field(default_factory=list)


class ComparativeAnalysis(BaseModel):
    common_methodologies: List[str] = Field(default_factory=list)
    approach_differences: List[str] = Field(default_factory=list)
    shared_limitations: List[SharedLimitationItem] = Field(default_factory=list)
    underexplored_areas: List[str] = Field(default_factory=list)
    conflicting_or_complementary_findings: List[str] = Field(default_factory=list)
    dataset_and_setting_differences: List[str] = Field(default_factory=list)
    evidence_citations: List[str] = Field(default_factory=list)
    validated_citations: List[ProvenanceRef] = Field(default_factory=list)
    invalid_citations: List[str] = Field(default_factory=list)
    suggested_future_directions: List[str] = Field(default_factory=list)
    comparison_matrix: List[ComparativeMatrixRow] = Field(default_factory=list)


class ProposedGap(BaseModel):
    gap_id: str
    title: str
    description: str
    rationale: str
    already_addressed_summary: str = ""
    insufficiently_investigated_summary: str = ""
    potential_research_direction: str = ""
    uncertainty_notes: str = ""
    evidence_paper_ids: List[str] = Field(default_factory=list)
    evidence_passage_ids: List[str] = Field(default_factory=list)
    evidence_quotes: List[str] = Field(default_factory=list)
    provenance_refs: List[ProvenanceRef] = Field(default_factory=list)
    quote_verifications: List[QuoteVerification] = Field(default_factory=list)
    comparative_links: List[str] = Field(default_factory=list)
    invalid_references: List[str] = Field(default_factory=list)
    initial_confidence: float = 0.5


class MatchedPassage(BaseModel):
    passage_id: str
    section: str
    quote: str
    page_number: Optional[int] = None
    block_type: Optional[BlockType] = None
    similarity_score: float = 0.0
    nli_label: Literal[
        "contradicts_novelty", "partially_entails", "supports_novelty", "neutral"
    ] = "neutral"
    entailment_score: float = 0.0
    nli_relation: Optional[NLIRelation] = None
    contradiction_score: float = 0.0
    nli_backend: Optional[str] = None
    evidence_category: Literal[
        "accepted_direct",
        "accepted_partial",
        "contextual",
        "rejected_irrelevant",
    ] = "contextual"


class ValidationEvidencePaper(BaseModel):
    paper_id: str
    title: str
    year: Optional[int] = None
    authors: List[str] = Field(default_factory=list)
    doi: Optional[str] = None
    url: str
    source: str
    domain_relevance: Literal["direct_evidence", "related_domain", "irrelevant"] = "related_domain"
    domain_relevance_score: float = 0.0
    relation: Literal[
        "directly_addresses",
        "partially_addresses",
        "contextual_only",
        "irrelevant",
        "addresses_gap",
        "supports_novelty",
        "contextual",
    ] = "contextual_only"
    relevance_explanation: str
    objectives_comparison: str = ""
    methods_comparison: str = ""
    datasets_comparison: str = ""
    experimental_conditions_comparison: str = ""
    implementation_status: Literal["implemented_solution", "discusses_only", "contextual"] = "contextual"
    overlap_score: float = 0.0
    matched_passages: List[MatchedPassage] = Field(default_factory=list)


class GapComponentAssessment(BaseModel):
    component_id: str
    component_statement: str
    status: Literal["addressed", "partially_addressed", "insufficiently_investigated"]
    supporting_paper_ids: List[str] = Field(default_factory=list)
    supporting_passage_ids: List[str] = Field(default_factory=list)
    explanation: str = ""


class GapEvolution(BaseModel):
    original_gap_statement: str
    initial_supporting_papers: List[str] = Field(default_factory=list)
    initial_supporting_passages: List[str] = Field(default_factory=list)
    initial_confidence: float = 0.5
    adversarial_queries: List[str] = Field(default_factory=list)
    counter_evidence_summary: str = ""
    evidence_classifications: Dict[str, int] = Field(default_factory=dict)
    components_addressed: List[str] = Field(default_factory=list)
    components_partially_addressed: List[str] = Field(default_factory=list)
    components_insufficiently_investigated: List[str] = Field(default_factory=list)
    final_validation_status: ValidationStatus
    refined_gap_statement: str
    recommended_research_direction: str = ""


class ValidatedGap(BaseModel):
    gap_id: str
    title: str
    description: str
    refined_gap_statement: str = ""
    status: ValidationStatus
    evidence_strength_level: Literal[
        "Strong evidence",
        "Partial evidence",
        "Contextual evidence",
        "Insufficient evidence",
    ] = "Insufficient evidence"
    confidence_score: float = Field(ge=0.0, le=1.0)
    confidence_breakdown: Dict[str, Any] = Field(default_factory=dict)
    confidence_explanation: str = ""
    uncertainty_notes: str
    contextual_exclusion_notes: str = ""
    search_queries_used: List[str] = Field(default_factory=list)
    adversarial_papers_checked: int = 0
    excluded_leakage_papers: int = 0
    excluded_irrelevant_papers: int = 0
    component_assessments: List[GapComponentAssessment] = Field(default_factory=list)
    evolution: Optional[GapEvolution] = None
    evidence_papers: List[ValidationEvidencePaper] = Field(default_factory=list)
    evidence_passage_ids: List[str] = Field(default_factory=list)
    accepted_passage_ids: List[str] = Field(default_factory=list)
    contextual_passage_ids: List[str] = Field(default_factory=list)
    rejected_passage_ids: List[str] = Field(default_factory=list)
    consistency_checks: List[str] = Field(default_factory=list)
    source_statuses: Dict[str, str] = Field(default_factory=dict)
    sources_detailed_status: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    search_outcome_status: Optional[MissingInfoStatus] = None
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
    requested_papers: int = 0
    total_raw_retrieved: int = 0
    duplicates_removed: int = 0
    rejected_irrelevant_papers: int = 0
    eligible_papers: int = 0
    final_selected: int = 0
    full_text_pdfs_parsed: int = 0
    partial_text_papers: int = 0
    abstract_only_papers: int = 0
    total_passages_indexed: int = 0
    selection_note: str = ""
    sources_breakdown: Dict[str, int] = Field(default_factory=dict)
    sources_status: Dict[str, str] = Field(default_factory=dict)
    sources_detailed_status: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class EGRAVReport(BaseModel):
    run_id: str
    topic: str
    domain_filter: Optional[str] = None
    year_from: Optional[int] = None
    created_at: str
    status: Literal["running", "completed", "partial", "failed"] = "completed"
    llm_provider: str
    llm_model: str
    providers_used: List[str] = Field(default_factory=list)
    llm_fallback_activations: int = 0
    embedding_mode: str = "tfidf_faiss"
    discovery_stats: DiscoveryStats = Field(default_factory=DiscoveryStats)
    papers: List[PaperRecord] = Field(default_factory=list)
    extractions: List[PaperExtraction] = Field(default_factory=list)
    failed_papers: List[FailedPaperAnalysis] = Field(default_factory=list)
    comparative_analysis: ComparativeAnalysis = Field(default_factory=ComparativeAnalysis)
    proposed_gaps: List[ProposedGap] = Field(default_factory=list)
    gap_generation_note: str = ""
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
