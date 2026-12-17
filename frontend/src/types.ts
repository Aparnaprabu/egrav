export type LLMProviderType = "gemini" | "openai" | "anthropic" | "ollama" | "openai_compatible";

export type ValidationStatus =
  | "Already Addressed"
  | "Partially Addressed"
  | "Potentially Unexplored"
  | "Insufficient Evidence";

export interface LLMConfig {
  provider: LLMProviderType;
  model: string;
  base_url?: string;
  temperature: number;
  fallback_enabled?: boolean;
  fallback_provider?: LLMProviderType;
  fallback_model?: string;
  fallback_base_url?: string;
}

export interface AnalysisRequest {
  topic: string;
  domain_filter?: string;
  year_from?: number;
  max_papers: number;
  max_gaps: number;
  fetch_pdfs: boolean;
  include_ablation: boolean;
  embedding_mode?: string;
  llm_config?: LLMConfig;
}

export type SourceStatusCode =
  | "SUCCESS_WITH_RESULTS"
  | "SUCCESS_ZERO_RESULTS"
  | "RATE_LIMITED"
  | "AUTHENTICATION_ERROR"
  | "API_ERROR"
  | "NETWORK_ERROR"
  | "TIMEOUT";

export interface SourceDetailedStatus {
  state: SourceStatusCode | string;
  legacy_status?: string;
  results_count?: number;
  queries_total?: number;
  queries_succeeded?: number;
  queries_failed?: number;
  failed_statuses?: string[];
  partial_results?: boolean;
  retry_after_seconds?: number;
}

export type BlockType = "narrative" | "table" | "figure_caption" | "diagram_ocr" | "references";
export type AttributionType = "own_finding" | "cited_literature" | "comparative_benchmark" | "unclear";
export type MissingInfoStatus =
  | "reported"
  | "not_reported_in_paper"
  | "extraction_failed"
  | "incomplete_paper_coverage"
  | "evidence_not_found_after_search";
export type ClaimSupportStatus = "supported" | "quote_verified_claim_unverified" | "unverified_rejected";
export type NLIRelation = "entailment" | "contradiction" | "neutral" | "unavailable" | "error";
export type SemanticClaimOutcome =
  | "supported"
  | "partially_supported"
  | "contradicted"
  | "unverified_insufficient_evidence";

export interface PassageEvidenceAssessment {
  paper_id: string;
  passage_id: string;
  section?: string | null;
  page_number?: number | null;
  block_type?: BlockType | null;
  provenance_valid?: boolean;
  quote_verified?: boolean;
  relation?: NLIRelation;
  entailment_score?: number;
  contradiction_score?: number;
  neutral_score?: number;
  evidence_role?: "direct_support" | "contradicting" | "contextual" | "rejected_unverified";
  reason?: string;
}

export interface ClauseAssessment {
  clause_text: string;
  outcome: SemanticClaimOutcome;
  nli_label?: NLIRelation;
  entailment_score?: number;
  contradiction_score?: number;
  neutral_score?: number;
  supporting_passage_ids?: string[];
  contradicting_passage_ids?: string[];
  reason?: string;
}

export interface ClaimNLISummary {
  status?: "available" | "unavailable" | "error";
  backend?: string;
  model_name?: string;
  scores_calibrated?: boolean;
  error_reason?: string | null;
  max_entailment_score?: number;
  max_contradiction_score?: number;
  conflicting_evidence?: boolean;
  deduplicated_source_count?: number;
}

export interface ProvenanceRef {
  paper_id: string;
  passage_id?: string | null;
  page_number?: number | null;
  section?: string | null;
  block_type?: BlockType | null;
  valid?: boolean;
}

export interface QuoteVerification {
  original_quote: string;
  normalized_quote?: string;
  verification_status: "verified_exact" | "verified_normalized" | "unverified_rejected";
  matched_passage_id?: string | null;
  page_number?: number | null;
  section?: string | null;
  block_type?: BlockType | null;
  context_snippet?: string | null;
}

export interface Passage {
  passage_id: string;
  paper_id: string;
  section: string;
  text: string;
  page_number?: number | null;
  page_end?: number | null;
  block_type?: BlockType;
  extraction_source?: "selectable_text" | "ocr" | "abstract";
}

export interface PaperRecord {
  paper_id: string;
  title: string;
  authors: string[];
  year?: number | null;
  venue?: string | null;
  doi?: string | null;
  arxiv_id?: string | null;
  url: string;
  pdf_url?: string | null;
  abstract: string;
  source: string;
  sources_merged: string[];
  citation_count: number;
  relevance_score: number;
  access_type: "full_text_pdf" | "partial_text" | "abstract_only";
  full_text_failure_reason?: string | null;
  candidate_pdf_urls?: string[];
  metadata_verified?: boolean;
  metadata_sources?: string[];
  total_pages?: number | null;
  pages_processed?: number | null;
  content_pages_processed?: number | null;
  reference_pages_excluded?: number | null;
  pages_not_processed?: number | null;
  references_start_page?: number | null;
  extraction_complete?: boolean | null;
  truncation_reason?: string | null;
  passages: Passage[];
}

export interface EvidenceClaim {
  claim: string;
  passage_ids: string[];
  evidence_quotes: string[];
  quote_verifications?: QuoteVerification[];
  attribution?: AttributionType;
  claim_support_status?: ClaimSupportStatus | null;
  semantic_outcome?: SemanticClaimOutcome | null;
  support_reason?: string | null;
  provenance_refs?: ProvenanceRef[];
  rejected_quotes?: string[];
  clause_assessments?: ClauseAssessment[];
  passage_assessments?: PassageEvidenceAssessment[];
  nli_summary?: ClaimNLISummary | null;
}

export interface AttributedItem {
  text: string;
  attribution: AttributionType;
  passage_ids: string[];
  evidence_quotes: string[];
  quote_verifications?: QuoteVerification[];
  provenance_refs?: ProvenanceRef[];
  support_status?: ClaimSupportStatus | null;
  semantic_outcome?: SemanticClaimOutcome | null;
}

export interface PaperExtraction {
  paper_id: string;
  title: string;
  year?: number | null;
  url: string;
  access_type: "full_text_pdf" | "partial_text" | "abstract_only";
  analysis_scope?: string;
  paper_type?: "empirical_study" | "survey_or_review" | "theoretical_or_framework" | "unclear";
  research_objectives: string[];
  problem_addressed: string;
  methodologies: string[];
  models_and_algorithms?: string[];
  datasets_used: string[];
  evaluation_metrics?: string[];
  experimental_results: string[];
  own_experimental_results?: string[];
  quoted_literature_results?: string[];
  attributed_results?: AttributedItem[];
  attributed_methodologies?: AttributedItem[];
  attributed_datasets?: AttributedItem[];
  attributed_metrics?: AttributedItem[];
  limitations: EvidenceClaim[];
  future_directions: EvidenceClaim[];
  key_findings: EvidenceClaim[];
  rejected_claims?: EvidenceClaim[];
  field_statuses?: Record<string, MissingInfoStatus>;
  missing_info_reasons?: Record<string, string>;
}

export interface ComparativeMatrixRow {
  dimension: string;
  synthesis: string;
  paper_notes: Record<string, string>;
  paper_provenance?: Record<string, ProvenanceRef[]>;
  paper_missing_status?: Record<string, MissingInfoStatus>;
}

export interface SharedLimitationItem {
  theme: string;
  description: string;
  paper_ids: string[];
}

export interface ComparativeAnalysis {
  common_methodologies: string[];
  approach_differences: string[];
  shared_limitations: SharedLimitationItem[];
  underexplored_areas: string[];
  conflicting_or_complementary_findings?: string[];
  dataset_and_setting_differences?: string[];
  evidence_citations?: string[];
  validated_citations?: ProvenanceRef[];
  invalid_citations?: string[];
  suggested_future_directions: string[];
  comparison_matrix: ComparativeMatrixRow[];
}

export interface ProposedGap {
  gap_id: string;
  title: string;
  description: string;
  rationale: string;
  already_addressed_summary?: string;
  insufficiently_investigated_summary?: string;
  potential_research_direction?: string;
  uncertainty_notes?: string;
  evidence_paper_ids: string[];
  evidence_passage_ids: string[];
  evidence_quotes: string[];
  provenance_refs?: ProvenanceRef[];
  quote_verifications?: QuoteVerification[];
  comparative_links?: string[];
  invalid_references?: string[];
  initial_confidence: number;
}

export type NLILabel =
  | "contradicts_novelty"
  | "partially_entails"
  | "supports_novelty"
  | "neutral";

export type EvidencePassageCategory =
  | "accepted_direct"
  | "accepted_partial"
  | "contextual"
  | "rejected_irrelevant";

export interface MatchedPassage {
  passage_id: string;
  section: string;
  quote: string;
  page_number?: number | null;
  block_type?: BlockType | null;
  similarity_score: number;
  nli_label: NLILabel;
  entailment_score: number;
  nli_relation?: NLIRelation | null;
  contradiction_score?: number;
  nli_backend?: string | null;
  evidence_category?: EvidencePassageCategory;
}

export interface ValidationEvidencePaper {
  paper_id: string;
  title: string;
  year?: number | null;
  authors: string[];
  doi?: string | null;
  url: string;
  source: string;
  domain_relevance?: "direct_evidence" | "related_domain" | "irrelevant";
  domain_relevance_score?: number;
  relation:
    | "directly_addresses"
    | "partially_addresses"
    | "contextual_only"
    | "irrelevant"
    | "addresses_gap"
    | "supports_novelty"
    | "contextual";
  relevance_explanation: string;
  objectives_comparison?: string;
  methods_comparison?: string;
  datasets_comparison?: string;
  experimental_conditions_comparison?: string;
  implementation_status?: "implemented_solution" | "discusses_only" | "contextual";
  overlap_score?: number;
  matched_passages: MatchedPassage[];
}

export interface GapComponentAssessment {
  component_id: string;
  component_statement: string;
  status: "addressed" | "partially_addressed" | "insufficiently_investigated";
  supporting_paper_ids: string[];
  supporting_passage_ids: string[];
  explanation: string;
}

export interface GapEvolution {
  original_gap_statement: string;
  initial_supporting_papers: string[];
  initial_supporting_passages: string[];
  initial_confidence: number;
  adversarial_queries: string[];
  counter_evidence_summary: string;
  evidence_classifications: Record<string, number>;
  components_addressed: string[];
  components_partially_addressed?: string[];
  components_insufficiently_investigated: string[];
  final_validation_status: ValidationStatus;
  refined_gap_statement: string;
  recommended_research_direction: string;
}

export interface ValidatedGap {
  gap_id: string;
  title: string;
  description: string;
  refined_gap_statement?: string;
  status: ValidationStatus;
  evidence_strength_level?:
    | "Strong evidence"
    | "Partial evidence"
    | "Contextual evidence"
    | "Insufficient evidence";
  confidence_score: number;
  confidence_breakdown?: Record<string, number | string>;
  confidence_explanation?: string;
  uncertainty_notes: string;
  contextual_exclusion_notes?: string;
  search_queries_used: string[];
  adversarial_papers_checked: number;
  excluded_leakage_papers?: number;
  excluded_irrelevant_papers?: number;
  component_assessments?: GapComponentAssessment[];
  evolution?: GapEvolution | null;
  evidence_papers: ValidationEvidencePaper[];
  evidence_passage_ids: string[];
  accepted_passage_ids?: string[];
  contextual_passage_ids?: string[];
  rejected_passage_ids?: string[];
  consistency_checks?: string[];
  source_statuses?: Record<string, string>;
  sources_detailed_status?: Record<string, SourceDetailedStatus>;
  search_outcome_status?: MissingInfoStatus | null;
  synthesis_reasoning: string;
  recommended_next_step: string;
}

export interface BaselineGapItem {
  title: string;
  description: string;
  grounded_citations: string[];
  self_assessed_status?: string | null;
  validation_status_if_checked?: string | null;
}

export interface AblationComparison {
  basic_llm_gaps: BaselineGapItem[];
  rag_only_gaps: BaselineGapItem[];
  single_agent_gaps?: BaselineGapItem[];
  summary_metrics: Record<string, number>;
}

export interface DiscoveryStats {
  requested_papers?: number;
  total_raw_retrieved: number;
  duplicates_removed: number;
  rejected_irrelevant_papers?: number;
  eligible_papers?: number;
  final_selected: number;
  full_text_pdfs_parsed: number;
  partial_text_papers?: number;
  abstract_only_papers: number;
  total_passages_indexed: number;
  selection_note?: string;
  sources_breakdown: Record<string, number>;
  sources_status?: Record<string, string>;
  sources_detailed_status?: Record<string, SourceDetailedStatus>;
}

export interface FailedPaperAnalysis {
  paper_id: string;
  title: string;
  error_type: string;
  reason: string;
  provider: string;
  model: string;
  passage_ids: string[];
}

export interface EGRAVReport {
  run_id: string;
  topic: string;
  domain_filter?: string | null;
  year_from?: number | null;
  created_at: string;
  status: "running" | "completed" | "partial" | "failed";
  llm_provider: string;
  llm_model: string;
  providers_used?: string[];
  llm_fallback_activations?: number;
  embedding_mode: string;
  discovery_stats: DiscoveryStats;
  papers: PaperRecord[];
  extractions: PaperExtraction[];
  failed_papers?: FailedPaperAnalysis[];
  comparative_analysis: ComparativeAnalysis;
  proposed_gaps: ProposedGap[];
  gap_generation_note?: string;
  validated_gaps: ValidatedGap[];
  ablation?: AblationComparison | null;
  executive_summary: string;
  markdown_report: string;
  agent_timings: Record<string, number>;
}

export interface RunSummary {
  run_id: string;
  topic: string;
  created_at: string;
  status: string;
  llm_provider: string;
  llm_model: string;
  papers_count: number;
  gaps_count: number;
  status_counts: Record<ValidationStatus, number>;
}

export interface HealthResponse {
  status: string;
  default_provider: LLMProviderType;
  default_model: string;
  embedding_mode: string;
  configured_providers: Record<string, boolean>;
}

export interface AgentStepState {
  id: string;
  label: string;
  shortLabel: string;
  status: "idle" | "running" | "completed" | "error";
  message?: string;
  duration_s?: number;
}

export interface StreamLogItem {
  ts: string;
  agent: string;
  message: string;
}
