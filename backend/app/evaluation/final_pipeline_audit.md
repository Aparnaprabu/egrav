# EGRAV Final Pipeline Audit (Read-Only Assessment)

**Date:** 2026-12-16
**Branch:** `feat/egrav-reliability`
**Audit Scope:** Read-only code, API, persistence, frontend, and test-coverage inspection of the 6-agent EGRAV pipeline. No source files, tests, dependencies, branches, or `P1.pdf`/`P2.pdf` were modified, and no live Gemini API calls were executed.

---

## 1. Executive Verdict

**Can EGRAV currently run from a user-submitted research topic to a final report?**
- **With mocked LLM + mocked scholarly/PDF retrieval:** **Yes** — **Tested end to end** (`test_full_six_agent_pipeline_with_openai_mock`, `test_partial_pipeline_marks_report_partial_and_records_warnings`, `test_zero_gap_case_and_quota_error_surfacing`; full backend suite: `111 passed, 0 failed, 0 skipped`).
- **Live end-to-end execution (topic → live OpenAlex/Semantic Scholar/arXiv → open-access PDFs → live LLM → SQLite → SSE UI):** **Working based on code inspection**, **Not verified** at runtime under current code because live Gemini API calls, live scholarly HTTP retrieval, `/api/analyze/stream` SSE streaming, and browser DOM execution were not run in this audit.

---

## 2. Six-Agent Pipeline Inspection

### Agent 1: Literature Discovery (`discovery`)
- **Files & Functions:** [discovery.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/discovery.py) (`run_discovery_agent`), [scholarly.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/retrieval/scholarly.py) (`discover_papers`, `verify_paper_metadata`, `deduplicate_and_rank`, `classify_source_state`), [pdf_parser.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/retrieval/pdf_parser.py) (`enrich_paper_passages`, `parse_pdf_bytes_to_passages`), [vector_store.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/nlp/vector_store.py) (`PassageVectorStore`).
- **Actual Input:** `EGRAVState` keys `request` (`AnalysisRequest`: `topic`, `domain_filter`, `year_from`, `max_papers` clamped `3..15`, `fetch_pdfs`, `embedding_mode`), `llm_client`, `emit`, `run_id`, `agent_timings`.
- **Actual Output & State Handoff:** Writes `papers: List[PaperRecord]`, `discovery_stats: DiscoveryStats`, `vector_store: PassageVectorStore`, `embedding_mode_used: str`, `agent_timings["discovery"]` to `EGRAVState` for Agents 2–6.
- **Error Handling:** Propagates `LLMConfigurationError`/`LLMProviderError` during query expansion; falls back to `[req.topic]` (+ `domain_filter`) on non-provider/JSON errors. Tracks per-provider retrieval degradation in `sources_status` / `sources_detailed_status` and `selection_note`. Raises `RuntimeError` if zero relevant papers survive filtering.
- **Evidence & Source Preservation:** Assigns unique paper IDs (`P1`..`Pk`) and passage IDs (`P1_S1`, ...) with `section`, `page_number`, `page_end`, `block_type`, `extraction_source`, `content_pages_processed`, `reference_pages_excluded`, `extraction_complete`, and `truncation_reason`. Excludes `diagram_ocr` blocks from the RAG FAISS index.
- **Status Classification:**
  - Scholarly dedup/backoff/error states & PDF parsing (`P1.pdf`/`P2.pdf` regression): **Tested independently**
  - End-to-end graph execution with mocked discovery/LLM: **Tested end to end** *(mocked external calls)*
  - Live scholarly network retrieval & live LLM query expansion: **Not verified**

---

### Agent 2: Individual Paper Analysis (`analysis`)
- **Files & Functions:** [analysis.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/analysis.py) (`run_analysis_agent`, `_analyze_single_paper`, `_build_paper_batches`, `classify_own_vs_quoted_results`, `_build_attributed_items`, `_parse_claims`, `_assess_claim_support_detailed`, `split_scientific_clauses`), [nli.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/nlp/nli.py) (`NLIVerifier`), [pdf_parser.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/retrieval/pdf_parser.py) (`verify_quote_against_passages`).
- **Actual Input:** `papers`, `llm_client`, `emit`, `run_id`, `agent_timings` (concurrency guarded via `asyncio.Semaphore`: `1` for Gemini, `2` otherwise, or `settings.analysis_concurrency`).
- **Actual Output & State Handoff:** Writes `extractions: List[PaperExtraction]`, `failed_papers: List[FailedPaperAnalysis]`, `agent_timings["analysis"]` to `EGRAVState` for Agent 3, Agent 4, and Agent 6 (`papers` in state remain untouched).
- **Error Handling:** `LLMConfigurationError`/`LLMAuthenticationError` abort immediately. Each passage batch retries malformed JSON up to 2 attempts. Individual paper exceptions (JSON/provider failure on a subset of papers) are recorded in `failed_papers` without fabricating results and emit `paper_analysis_failed`. If all papers fail (`not extractions`), raises `LLMProviderError`.
- **Evidence & Source Preservation:** Preserves `passage_ids`, `evidence_quotes`, `quote_verifications`, `provenance_refs` (`valid=True/False`), `rejected_quotes`, `rejected_claims`, `clause_assessments`, `passage_assessments`, `nli_summary`, attribution labels (`own_finding`, `cited_literature`, `comparative_benchmark`, `unclear`), and `field_statuses` / `missing_info_reasons`.
- **Status Classification:**
  - Quote verification, attribution, polarity/unit/clause/NLI checks, partial failure handling: **Tested independently**
  - Mocked pipeline extraction step: **Tested end to end** *(mocked LLM)*
  - Live Gemini batch extraction on real PDFs: **Not verified**

---

### Agent 3: Comparative Analysis (`comparative`)
- **Files & Functions:** [comparative.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/comparative.py) (`run_comparative_agent`, `_summarize_extractions`, `_dimension_provenance_for_paper`, `_validate_comparative_citations`).
- **Actual Input:** `extractions`, `failed_papers`, `papers`, `request.topic`, `llm_client`, `emit`, `agent_timings`.
- **Actual Output & State Handoff:** Writes `comparative_analysis: ComparativeAnalysis` (9-dimension `comparison_matrix`, `common_methodologies`, `approach_differences`, `shared_limitations`, `underexplored_areas`, `conflicting_or_complementary_findings`, `dataset_and_setting_differences`, `evidence_citations`, `validated_citations`, `invalid_citations`) and `agent_timings["comparative"]` for Agent 4 and Agent 6.
- **Error Handling:** Re-raises `LLMConfigurationError`/`LLMProviderError`; retries malformed or empty-matrix responses up to 2 attempts, raising `LLMProviderError` on exhaustion. If `len(extractions) == 1` with `failed_papers`, deterministically emits a partial single-paper matrix without failing. Failed papers receive `extraction_failed` status in matrix cells rather than fabricated notes.
- **Evidence & Source Preservation:** Populates `paper_provenance` (`ProvenanceRef`) and `paper_missing_status` (`reported`, `not_reported_in_paper`, `incomplete_paper_coverage`, `extraction_failed`) per paper across all 9 matrix dimensions; separates `validated_citations` (`valid=True/False`) from `invalid_citations`.
- **Status Classification:**
  - 9-dimension provenance, failed-paper preservation, citation validation, semantic comparison evaluation: **Tested independently**
  - Mocked pipeline comparative step: **Tested end to end** *(mocked LLM)*
  - Live Gemini synthesis over real extractions: **Not verified**

---

### Agent 4: Research Gap Identification (`gap_identifier`)
- **Files & Functions:** [gap_identifier.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/gap_identifier.py) (`run_gap_identifier_agent`).
- **Actual Input:** `request` (`topic`, `max_gaps`), `papers`, `extractions`, `comparative_analysis`, `vector_store`, `llm_client`, `emit`, `agent_timings`.
- **Actual Output & State Handoff:** Queries `vector_store` (`top_k = min(15, max(5, len(papers)*3))`) for limitations/future-work passages, then writes `proposed_gaps: List[ProposedGap]`, `gap_generation_note: str`, `agent_timings["gap_identifier"]` for Agent 5 and Agent 6.
- **Error Handling:** Re-raises `LLMConfigurationError`/`LLMProviderError`; retries non-provider errors once. **Audit Note:** If two attempts fail with non-provider exceptions (e.g., repeated malformed JSON), `raw_gaps` silently falls back to `[]` with default `gap_note` rather than raising an error, causing downstream Agent 5 to skip validation cleanly as a 0-gap outcome.
- **Evidence & Source Preservation:** Validates `evidence_paper_ids` and `evidence_passage_ids` against corpus IDs, verifies `evidence_quotes` via `verify_quote_against_passages`, strips passage IDs whose quotes fail verification from accepted `evidence_passage_ids`, preserves rejected refs with `valid=False` in `provenance_refs`, and records explicit rejection reasons in `invalid_references`.
- **Status Classification:**
  - Quote/passage verification, invalid reference auditing, zero-gap path: **Tested independently**
  - Mocked pipeline gap proposal step: **Tested end to end** *(mocked LLM)*
  - Live Gemini proposal synthesis: **Not verified**

---

### Agent 5: Adversarial Gap Validation (`gap_validator`)
- **Files & Functions:** [gap_validator.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/gap_validator.py) (`run_gap_validator_agent`, `_validate_single_gap`, `assess_domain_relevance`, `assess_research_problem_alignment`, `_normalize_relation`, `reconcile_gap_consistency`, `compute_calibrated_confidence`), [scholarly.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/retrieval/scholarly.py), [nli.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/nlp/nli.py).
- **Actual Input:** `proposed_gaps`, `papers` (used for initial-corpus leakage exclusion), `request`, `llm_client`, `emit`, `agent_timings`.
- **Actual Output & State Handoff:** Writes `validated_gaps: List[ValidatedGap]` (with 4-way `status`, `confidence_score`, `evidence_strength_level`, `component_assessments`, `evolution`, `evidence_papers`, `accepted_passage_ids`, `contextual_passage_ids`, `rejected_passage_ids`, `search_outcome_status`) and `agent_timings["gap_validator"]` for Agent 6.
- **Error Handling:** Fast-paths `[]` when `proposed_gaps` is empty. Propagates `LLMConfigurationError`/`LLMProviderError`; falls back to `_split_gap_components_fallback` + `gap.title` if decomposition JSON fails, and to deterministic heuristic reconciliation (`eval_data = {}`) if evaluation JSON fails. Handles zero non-irrelevant retrieved papers with explicit `Insufficient Evidence` status and `evidence_not_found_after_search` / `extraction_failed`. Downgrades NLI `unavailable`/`error` or `discusses_only` / problem-mismatched papers to `contextual_only`.
- **Evidence & Source Preservation:** Enforces disjoint adversarial paper IDs (`V{g}_P{i}`), excludes initial-corpus titles/DOIs/arXiv IDs (`excluded_leakage_papers`), indexes candidate passages via per-paper `PassageVectorStore`, scores passages with `NLIVerifier`, and partitions `MatchedPassage` records into `accepted_direct`, `accepted_partial`, `contextual`, and audit-only `rejected_irrelevant`.
- **Status Classification:**
  - Leakage guard, problem alignment, domain guards, NLI unavailability handling, component reconciliation: **Tested independently**
  - Mocked pipeline adversarial validation step: **Tested end to end** *(mocked scholarly/LLM)*
  - Live adversarial web discovery + PDF parsing + live Gemini judgment: **Not verified**

---

### Agent 6: Report Generation (`reporter`)
- **Files & Functions:** [reporter.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/reporter.py) (`run_reporter_agent`, `_build_markdown_report`, `_fmt_prov_refs`, `_fmt_claim_summary`), [ablation.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/evaluation/ablation.py) (`run_ablation_comparison`).
- **Actual Input:** Full `EGRAVState` (`request`, `discovery_stats`, `papers`, `extractions`, `failed_papers`, `comparative_analysis`, `proposed_gaps`, `gap_generation_note`, `validated_gaps`, `vector_store`, `llm_client`, `emit`, `agent_timings`).
- **Actual Output & State Handoff:** Optionally computes 4-way `AblationComparison` (`Basic LLM`, `RAG+LLM`, `Single-Agent`, `EGRAV`), generates `executive_summary` (LLM plain text), renders 12-section `markdown_report`, and returns `ablation`, `executive_summary`, `markdown_report`, `agent_timings["reporter"]` to `run_egrav_pipeline`.
- **Error Handling:** Propagates `LLMConfigurationError`/`LLMProviderError` in summary and ablation baselines; falls back to deterministic template summary on non-provider exceptions and prepends a `[PARTIAL ANALYSIS]` notice when `failed_papers` is non-empty. Individual ablation baseline non-provider failures degrade gracefully to empty baseline lists.
- **Evidence & Source Preservation:** Formats `[INVALID]` badges cleanly for invalid `ProvenanceRef` items, separates `Own Experimental Results` vs. `Cited Literature Results`, prints `Missing-Information Status`, preserves `invalid_references` in Section 6, and breaks down Initial vs. Accepted vs. Contextual vs. Rejected irrelevant passages in Section 10.
- **Status Classification:**
  - 12-section Markdown builder, provenance/invalid rendering, partial-warning injection: **Tested independently**
  - Mocked pipeline report & ablation completion: **Tested end to end** *(mocked LLM)*
  - Live Gemini executive summary & 3 live ablation baseline calls: **Not verified**

---

## 3. Infrastructure, Persistence & UI Audit

| Subsystem | Key Files | Assessment & Findings | Classification |
|---|---|---|---|
| **LangGraph Orchestration** | [graph.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/graph.py), [state.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/state.py) | Linear compiled `StateGraph(EGRAVState)` (`START → discovery → analysis → comparative → gap_identifier → gap_validator → reporter → END`). Sets `status="partial"` if `failed_papers` else `"completed"`. | **Tested end to end** *(with mocked LLM/scholarly in `test_egrav.py`)* |
| **LLM Client & Retry/Fallback** | [client.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/llm/client.py), [config.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/config.py) | Multi-provider client (`gemini`, `openai`, `anthropic`, `ollama`, `openai_compatible`), credential redaction (`mask_sensitive_text`), retry backoff + `Retry-After`, controlled fallback. **Note:** Default backend config uses `gemini` / `gemini-3.5-flash-lite` (`GEMINI_API_KEY` is set in backend env; other provider keys unset). | **Tested independently** *(mocked HTTP; live Gemini API **Not verified** in current codebase)* |
| **Backend FastAPI Entry Points** | [main.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/main.py), [schemas.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/schemas.py) | Exposes `/api/health`, `/api/analyze`, `/api/analyze/stream` (SSE), `/api/runs`, `/api/runs/{run_id}`, `/markdown`, `/benchmark`, `/api/evaluate`. `TestClient` covers `/api/health`, `/api/runs*`, `/benchmark`, and serialized provenance contract. **Gap:** `/api/analyze/stream` and `/api/analyze` FastAPI endpoints lack dedicated HTTP integration tests. | `/api/health`, `/api/runs*`, `/benchmark`: **Tested independently**; `/api/analyze/stream`, `/api/analyze`: **Working based on code inspection** |
| **SQLite & Historical Compatibility** | [db.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/db.py), `backend/egrav.db` | Read-only check of `backend/egrav.db` (`876,544` bytes) confirmed **4 historical Gemini runs** (`1c852fdc7f81`, `9e75da831cdf`, `109c0b5ddb1d`, `5cbac0a656d6` from Dec 8–9, 2026) and **`4/4` deserialize cleanly** via `list_runs()` and `get_report()`. Pre-Step-1B schema compatibility also tested in `test_phase1a_pdf_and_verification.py`. | **Tested independently** & verified against existing SQLite records |
| **Frontend-to-Backend Integration** | [App.tsx](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/frontend/src/App.tsx), [api.ts](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/frontend/src/api.ts), [ConfigDrawer.tsx](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/frontend/src/components/ConfigDrawer.tsx), tab components | `npx tsc --noEmit && npm run build` passes cleanly (`vite` production build succeeded). SSE event names and `EGRAVReport` TypeScript interfaces align with [main.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/main.py) and [schemas.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/schemas.py). **Audit Observations:** (1) When `localStorage` is empty, `App.tsx` initializes `llmConfig` to `provider: "openai"` (`gpt-4o-mini`) rather than reading `/api/health`'s `default_provider` (`gemini`), so an unconfigured first run hits `LLM_NOT_CONFIGURED` unless the user opens Settings. (2) Frontend has no automated runtime/DOM test runner in `package.json`. | Build & types: **Tested independently**; Live browser/SSE rendering: **Working based on code inspection** / **Not verified** at runtime |
| **Existing Backend Test Suite** | `backend/tests/` (`9` test files, `111` tests total) | Covers discovery/scholarly retries, `P1.pdf`/`P2.pdf` extraction, Step 1B provenance/matrix/API contracts, Step 1C/1C.1 semantic evaluation, Step 2 NLI/clause verification, Step 2.1 real-paper benchmark, Step 2.2 remediation, and mocked 6-agent pipeline tests. Latest observed run: **`111 passed, 0 failed, 0 skipped`**. | **Tested independently** + **Tested end to end** *(offline mocks only)* |

---

## 4. Exact Remaining Blockers Before Final End-to-End Reliability Sign-Off

1. **No Live LLM End-to-End Pipeline Verification Run (Closes Step 1B & Live Pipeline Validation):**
   All current code (`feat/egrav-reliability`, Steps 1A–2.2) has only been run end-to-end with mocked LLM completions (`test_full_six_agent_pipeline_with_openai_mock`). Live Gemini calls (`gemini` / `gemini-3.5-flash-lite` or target production model) through Agents 1–6 — including live JSON schema compliance, multi-batch PDF analysis, rate-limit behavior, and ablation baselines — remain **Not verified**.
2. **No Live Scholarly & Open-Access PDF Network Run:**
   End-to-end tests monkeypatch `discover_papers` and `enrich_paper_passages`; live OpenAlex, Semantic Scholar, arXiv, CrossRef, and remote PDF download behavior against current `discovery` + `gap_validator` integration is **Not verified** in a live run.
3. **No Live FastAPI SSE Endpoint (`/api/analyze/stream`) or Browser Runtime Verification:**
   `/api/analyze/stream` event serialization/disconnect handling and React runtime rendering of live streams (plus historical runs and zero/invalid-reference states in Chromium) have no automated DOM or SSE endpoint tests and remain **Not verified** at runtime.
4. **Silent Malformed-JSON Degradation in Agent 4 (`gap_identifier.py`):**
   Code inspection shows that after 2 non-provider/JSON failures in `run_gap_identifier_agent`, `raw_gaps` silently collapses to `[]` (`"No candidate research gaps..."`), making an LLM formatting failure indistinguishable in UI status from genuine zero-gap evidence.
5. **Default Frontend Provider vs. Backend Health Mismatch (`App.tsx`):**
   Code inspection shows `App.tsx` defaults fresh browser sessions (`localStorage` unset) to `"openai"` even when backend `/api/health` advertises `default_provider: "gemini"` (`openai: false, gemini: true`), requiring manual user selection in `ConfigDrawer` before a first live run succeeds.
6. **Neural NLI Weights Offline:**
   Only `deterministic_semantic_nli` is exercised (`111/111` passing); genuine neural cross-encoder inference remains unverified offline due to absent local `.onnx`/HF checkpoints and `tokenizers` wheel.
