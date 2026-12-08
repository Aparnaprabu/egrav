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

export interface Passage {
  passage_id: string;
  paper_id: string;
  section: string;
  text: string;
  page_number?: number | null;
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
  passages: Passage[];
}

export interface EvidenceClaim {
  claim: string;
  passage_ids: string[];
  evidence_quotes: string[];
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
  limitations: EvidenceClaim[];
  future_directions: EvidenceClaim[];
  key_findings: EvidenceClaim[];
}

export interface ComparativeMatrixRow {
  dimension: string;
  synthesis: string;
  paper_notes: Record<string, string>;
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
  similarity_score: number;
  nli_label: NLILabel;
  entailment_score: number;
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
