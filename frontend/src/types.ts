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
  access_type: "full_text_pdf" | "abstract_only";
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
  access_type: "full_text_pdf" | "abstract_only";
  research_objectives: string[];
  problem_addressed: string;
  methodologies: string[];
  datasets_used: string[];
  experimental_results: string[];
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
  suggested_future_directions: string[];
  comparison_matrix: ComparativeMatrixRow[];
}

export interface ProposedGap {
  gap_id: string;
  title: string;
  description: string;
  rationale: string;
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

export interface MatchedPassage {
  passage_id: string;
  section: string;
  quote: string;
  similarity_score: number;
  nli_label: NLILabel;
  entailment_score: number;
}

export interface ValidationEvidencePaper {
  paper_id: string;
  title: string;
  year?: number | null;
  authors: string[];
  url: string;
  source: string;
  relation: "addresses_gap" | "partially_addresses" | "supports_novelty" | "contextual";
  relevance_explanation: string;
  objectives_comparison?: string;
  methods_comparison?: string;
  datasets_comparison?: string;
  overlap_score?: number;
  matched_passages: MatchedPassage[];
}

export interface ValidatedGap {
  gap_id: string;
  title: string;
  description: string;
  status: ValidationStatus;
  confidence_score: number;
  uncertainty_notes: string;
  search_queries_used: string[];
  adversarial_papers_checked: number;
  excluded_leakage_papers?: number;
  evidence_papers: ValidationEvidencePaper[];
  evidence_passage_ids: string[];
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
  total_raw_retrieved: number;
  duplicates_removed: number;
  final_selected: number;
  full_text_pdfs_parsed: number;
  abstract_only_papers: number;
  total_passages_indexed: number;
  sources_breakdown: Record<string, number>;
}

export interface EGRAVReport {
  run_id: string;
  topic: string;
  domain_filter?: string | null;
  year_from?: number | null;
  created_at: string;
  status: "running" | "completed" | "failed";
  llm_provider: string;
  llm_model: string;
  embedding_mode: string;
  discovery_stats: DiscoveryStats;
  papers: PaperRecord[];
  extractions: PaperExtraction[];
  comparative_analysis: ComparativeAnalysis;
  proposed_gaps: ProposedGap[];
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
