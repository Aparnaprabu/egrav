# EGRAV: An Evidence-Grounded Multi-Agent Framework for Adversarial Research Gap Validation Using Large Language Models

## 1. Project Overview

Identifying meaningful research gaps from academic literature is difficult because single-pass LLM summaries frequently confuse cited prior results with a paper's own contributions, over-generalize isolated limitations, or label a topic "novel" based on a small set of abstracts without checking whether newer studies already solved the problem.

**EGRAV** addresses this problem using a **six-agent LangGraph pipeline** that grounds literature synthesis in verified source passages and actively tries to **disprove** every proposed research gap against a disjoint external corpus of counter-evidence papers before reporting final findings. Every extracted claim, comparison cell, gap proposal, and validation verdict preserves traceable paper IDs, passage IDs, verbatim/normalized quotation verification, and explicit missing-information statuses.

---

## 2. Key Features

Only implemented features present in this repository are listed below:

- **Multi-Source Academic Retrieval (`openalex`, `semantic_scholar`, `arxiv`):** Asynchronous scholarly search with query expansion, DOI/arXiv/title deduplication, TF-IDF relevance filtering, retry backoff with `Retry-After` handling, CrossRef metadata verification, and per-source degradation tracking (`sources_detailed_status`).
- **Layout-Aware PDF Extraction & Mechanical Quotation Verification (`PyMuPDF`):** Parses open-access PDFs into unique passage IDs (`P1_S1`, ...) with multi-column reading order, bibliography cutoff detection, table/figure-caption tagging, OCR/diagram filtering, page coverage metrics (`extraction_complete`, `content_pages_processed`), and exact/normalized quote verification.
- **FAISS Vector Indexing:** Builds passage-level FAISS (`IndexFlatIP`) indices using `tfidf_faiss` (`TfidfVectorizer` + `TruncatedSVD`) by default, with configurable API embeddings (`openai`, `gemini`) or optional local `sentence_transformers`.
- **Attribution & Clause-Level Claim Verification:** Distinguishes a paper's `own_experimental_results` from `quoted_literature_results`, splits multi-clause scientific claims, preserves rejected/unverified claims for auditing (`rejected_claims`, `valid=False`), and flags missing data using explicit statuses (`reported`, `not_reported_in_paper`, `incomplete_paper_coverage`, `extraction_failed`, `evidence_not_found_after_search`).
- **Deterministic Semantic-Structural NLI Verifier (`NLIVerifier`):** Scores entailment, contradiction, and neutrality offline (`deterministic_semantic_nli`) with comparative role-swap checks, negative metric-direction detection, ablation-contrast guards, canonicalized numerical/unit consistency, duplicate-passage deduplication, and explicit `unavailable`/`error` safe fallback states.
- **Adversarial Gap Validation with Leakage Prevention:** Decomposes each candidate gap into atomic components, excludes initial-corpus papers by title/DOI/arXiv ID, checks domain relevance and task/problem alignment, separates accepted counter-evidence from contextual background and rejected off-topic papers, and assigns conservative statuses (`Already Addressed`, `Partially Addressed`, `Potentially Unexplored`, `Insufficient Evidence`).
- **Multi-Provider LLM Client & Failure Handling:** Supports `openai`, `gemini`, `anthropic`, `ollama`, and `openai_compatible` backends with credential redaction, transient HTTP retry, optional fallback routing, Agent 2 partial-paper failure isolation, and strict malformed-JSON detection in Agents 2, 3, and 4.
- **Interactive Web Dashboard & Persistence:** React + TypeScript UI streamed in real time via Server-Sent Events (`/api/analyze/stream`), persisted in SQLite (`egrav.db`), and exportable as a 12-section Markdown report (`/api/runs/{run_id}/markdown`) or leakage-checked benchmark JSON (`/api/runs/{run_id}/benchmark`), alongside a 4-way ablation module (`Basic LLM`, `RAG-Only`, `Single-Agent`, `EGRAV`).

---

## 3. System Architecture

EGRAV coordinates six specialized agents over a shared `EGRAVState` defined in `backend/app/agents/state.py`:

1. **Agent 1 — Literature Discovery (`backend/app/agents/discovery.py`)**  
   Expands the user's topic via LLM query generation, queries OpenAlex, Semantic Scholar, and arXiv, deduplicates and filters off-topic records, verifies metadata, downloads/parses available open-access PDFs into `Passage` objects, and indexes passages into `PassageVectorStore`.
2. **Agent 2 — Individual Paper Analysis (`backend/app/agents/analysis.py`)**  
   Batches passages per paper in natural document order and prompts the LLM for problem, objectives, methodologies, models, datasets, metrics, results, limitations, findings, and future directions. Verifies every quote mechanically, classifies own vs. cited findings, runs clause-level + NLI support checks, and isolates failed papers in `FailedPaperAnalysis` without fabricating missing values.
3. **Agent 3 — Comparative Analysis (`backend/app/agents/comparative.py`)**  
   Synthesizes completed extractions across nine matrix dimensions (*Research Objectives*, *Methodologies*, *Models & Algorithms*, *Datasets*, *Experimental Settings*, *Evaluation Metrics*, *Experimental Results*, *Limitations*, *Future Research Directions*), attaches passage provenance refs and missing-information statuses per paper/dimension, and audits comparative citations.
4. **Agent 4 — Research Gap Identification (`backend/app/agents/gap_identifier.py`)**  
   Combines the comparative analysis, structured extractions, and RAG-retrieved limitation passages to propose bounded `ProposedGap` hypotheses with quote-verified supporting passages (`valid=True/False`) and explicit `invalid_references`. Fails loudly with `LLMProviderError` on repeated malformed JSON rather than emitting a misleading empty gap list.
5. **Agent 5 — Adversarial Gap Validation (`backend/app/agents/gap_validator.py`)**  
   For each candidate gap, decomposes claims into atomic components, searches OpenAlex/Semantic Scholar/arXiv for *new* counter-evidence disjoint from the initial corpus, filters domain relevance and task alignment, indexes candidate passages via FAISS + `NLIVerifier`, evaluates per-component coverage, and reconciles final classification and uncalibrated coverage confidence (`confidence_score`).
6. **Agent 6 — Report Generation (`backend/app/agents/reporter.py` + `backend/app/evaluation/ablation.py`)**  
   Optionally runs the 4-way ablation baselines, generates an executive summary grounded in extraction coverage, and compiles the 12-section Markdown/JSON `EGRAVReport`.

---

## 4. Workflow

```text
User Topic (React UI / POST /api/analyze/stream)
   │
   ▼  LangGraph StateGraph (backend/app/agents/graph.py)
[1. discovery]        ──► papers, discovery_stats, vector_store (FAISS)
   │
   ▼
[2. analysis]         ──► extractions (verified quotes, NLI/clause checks, attribution), failed_papers
   │
   ▼
[3. comparative]      ──► 9-dimension comparison_matrix, provenance_refs, shared_limitations
   │
   ▼
[4. gap_identifier]   ──► proposed_gaps (validated passage/quote provenance) or explicit JSON error
   │
   ▼
[5. gap_validator]    ──► disjoint adversarial search ─► FAISS + NLI ─► component & gap reconciliation
   │
   ▼
[6. reporter]         ──► optional 4-way ablation + 12-section Markdown/JSON report
   │
   ▼
SQLite Persistence (backend/app/db.py → egrav.db) + Live SSE UI Tabs
```

**FastAPI Entry Points (`backend/app/main.py`):**
- `GET /` and `GET /api/health` — Service health, configured backend keys, and `default_provider`/`default_model`.
- `POST /api/analyze/stream` — Executes `run_egrav_pipeline(...)` with live SSE events (`run_started`, `agent_started`, `agent_progress`, `paper_analysis_*`, `agent_completed`, `run_completed`, `run_error`) and saves completed/partial reports to SQLite.
- `POST /api/analyze` — Synchronous JSON pipeline execution.
- `GET /api/runs`, `GET /api/runs/{run_id}`, `DELETE /api/runs/{run_id}` — Run history listing, detail inspection, and deletion.
- `GET /api/runs/{run_id}/markdown` — Downloadable 12-section Markdown report.
- `GET /api/runs/{run_id}/benchmark` — Export leakage-checked validation records for human annotation.
- `POST /api/evaluate` — Computes precision, recall, F1, false-novelty rate, and Recall@k (`backend/app/evaluation/metrics.py`).

---

## 5. Technology Stack

- **Backend & Orchestration:** Python 3, FastAPI, Uvicorn, Pydantic v2, LangGraph (`StateGraph`), LangChain Core, `sse-starlette`, `httpx`, `python-dotenv`, SQLite3 (`sqlite3`).
- **NLP, Retrieval & PDF Parsing:** `PyMuPDF` (`pymupdf`), `faiss-cpu`, `scikit-learn` (`TfidfVectorizer`, `TruncatedSVD`, cosine similarity), `numpy`, custom deterministic `NLIVerifier`.
- **Frontend:** React 19, TypeScript 5.7, Vite 6, Tailwind CSS v4 (`@tailwindcss/vite`), `lucide-react`.
- **Testing & Deployment:** `pytest`, `pytest-asyncio`, Node built-in test runner (`node --test`), `render.yaml`, `backend/Procfile`.

---

## 6. Project Folder Structure

```text
.
├── .env.example                                  # Environment variable template (no real secrets)
├── .gitignore
├── README.md
├── render.yaml                                   # Render deployment blueprint (backend + static frontend)
├── run.sh                                        # Local dev launcher (FastAPI :8000 + Vite :5173)
├── backend/
│   ├── Procfile                                  # Uvicorn production start command
│   ├── pytest.ini                                # Sets pythonpath = ., testpaths = tests
│   ├── requirements.txt                          # Python dependencies
│   ├── app/
│   │   ├── main.py                               # FastAPI routes, SSE streaming, CORS, static mount
│   │   ├── config.py                             # Settings loader from OS env and .env
│   │   ├── db.py                                 # SQLite persistence (runs table)
│   │   ├── schemas.py                            # Pydantic models for API, provenance, NLI & reports
│   │   ├── agents/
│   │   │   ├── state.py                          # EGRAVState TypedDict definition
│   │   │   ├── graph.py                          # Compiled 6-agent LangGraph workflow
│   │   │   ├── discovery.py                      # Agent 1: Literature Discovery
│   │   │   ├── analysis.py                       # Agent 2: Paper Analysis & claim verification
│   │   │   ├── comparative.py                    # Agent 3: 9-dimension Comparative Analysis
│   │   │   ├── gap_identifier.py                 # Agent 4: Gap Identification
│   │   │   ├── gap_validator.py                  # Agent 5: Adversarial Gap Validation
│   │   │   └── reporter.py                       # Agent 6: 12-section Report Generation
│   │   ├── llm/
│   │   │   └── client.py                         # Multi-provider async LLM client, retry, redaction
│   │   ├── nlp/
│   │   │   ├── nli.py                            # NLIVerifier & deterministic_semantic_nli engine
│   │   │   └── vector_store.py                   # FAISS PassageVectorStore (TF-IDF/SVD/API/ST)
│   │   ├── retrieval/
│   │   │   ├── scholarly.py                      # OpenAlex, Semantic Scholar, arXiv & CrossRef clients
│   │   │   └── pdf_parser.py                     # PyMuPDF parser & quotation verification
│   │   └── evaluation/
│   │       ├── ablation.py                       # 4-way baseline comparison runner
│   │       ├── metrics.py                        # Classification & Recall@k metrics calculator
│   │       ├── semantic_eval.py                  # Offline Step 1C & Step 2 deterministic evaluators
│   │       ├── real_world_benchmark.py           # 40-item single-annotator real-paper benchmark
│   │       ├── step2_1_real_world_benchmark_report.md
│   │       ├── step2_2_semantic_remediation_report.md
│   │       └── final_pipeline_audit.md
│   └── tests/
│       ├── test_egrav.py                         # Pipeline, API, LLM retry/fallback, domain guard tests
│       ├── test_final_audit_fixes.py             # Agent 4 JSON error surfacing regression tests
│       ├── test_phase1a_pdf_and_verification.py  # PDF parsing, P1/P2 extraction & quote verification
│       ├── test_scholarly_reliability.py         # Semantic Scholar error/backoff regression tests
│       ├── test_stage6_7_provenance_and_reporter.py # Provenance, comparative matrix & reporter tests
│       ├── test_step1c_semantic_evaluation.py    # Step 1C offline claim/comparative/gap eval tests
│       ├── test_step1c1_remediation.py           # Causal, token-boundary & alignment regressions
│       ├── test_step2_nli_validation.py          # Clause-level NLI & unavailability tests
│       ├── test_step2_1_real_world_benchmark.py  # Real-paper provenance & feasibility tests
│       └── test_step2_2_semantic_remediation.py  # Step 2.2 semantic remediation regression tests
└── frontend/
    ├── index.html
    ├── package.json
    ├── package-lock.json
    ├── tsconfig.json
    ├── vite.config.ts                            # Proxies /api to http://127.0.0.1:8000 in dev
    ├── src/
    │   ├── App.tsx                               # Main workbench, SSE listener, dynamic health defaults
    │   ├── api.ts                                # Backend HTTP & SSE stream helpers
    │   ├── llmConfig.ts                          # Storage & /api/health default resolution logic
    │   ├── types.ts                              # Shared TypeScript interfaces matching backend schemas
    │   ├── main.tsx
    │   ├── index.css
    │   └── components/
    │       ├── AblationTab.tsx
    │       ├── ComparisonTab.tsx
    │       ├── ConfigDrawer.tsx
    │       ├── GapsValidationTab.tsx
    │       ├── HistorySidebar.tsx
    │       ├── OverviewTab.tsx
    │       ├── PapersTab.tsx
    │       ├── PipelineProgress.tsx
    │       ├── ReportTab.tsx
    │       └── StatusBadge.tsx
    └── tests/
        └── llmConfig.test.ts                     # Node unit tests for provider default & config logic
```

*(Note: Local runtime/user directories such as `.venv/`, `frontend/node_modules/`, `frontend/dist/`, `backend/.env`, `backend/egrav.db`, and sample papers in `papers/` are gitignored or local to your machine.)*

---

## 7. Installation and Setup

### Prerequisites
- **Python 3.12+** (verified with Python `3.13.3` in `backend/.venv`)
- **Node.js 20+** and `npm` (verified with Node `v26.7.0` and Vite `6`)

### Backend Setup

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Optional)* To use local HuggingFace transformer embeddings instead of the default `tfidf_faiss` mode, uncomment `sentence-transformers>=3.2.0` in `backend/requirements.txt` (requires ~1.5 GB model/PyTorch download).

### Frontend Setup

```bash
cd frontend
npm install
```

---

## 8. Environment Variables

EGRAV reads configuration on the **backend** from OS environment variables, `backend/.env`, or root `.env` (`backend/app/config.py`). Copy `.env.example` without committing real credentials:

```bash
cp .env.example backend/.env
```

Never place API keys in `frontend/` files or commit `.env` files. Key variables from `.env.example`:

| Variable | Default / Options | Purpose |
|---|---|---|
| `EGRAV_LLM_PROVIDER` | `openai` *(set e.g. `gemini`, `anthropic`, `ollama`, `openai_compatible`)* | Default backend provider advertised by `/api/health` |
| `EGRAV_LLM_MODEL` | `gpt-4o-mini` | Default model ID for the configured provider |
| `OPENAI_API_KEY` | empty | Server-side key for OpenAI |
| `GEMINI_API_KEY` | empty | Server-side key for Google Gemini |
| `ANTHROPIC_API_KEY` | empty | Server-side key for Anthropic Claude |
| `OPENAI_COMPATIBLE_BASE_URL` / `OPENAI_COMPATIBLE_API_KEY` | empty | Optional endpoint/key (Groq, OpenRouter, vLLM, etc.) |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Optional local Ollama base URL |
| `SEMANTIC_SCHOLAR_API_KEY` | empty | Optional API key for higher Semantic Scholar rate limits |
| `OPENALEX_EMAIL` | empty | Optional polite-pool email header for OpenAlex |
| `EGRAV_EMBEDDING_MODE` | `tfidf_faiss` (`openai`, `gemini`, `sentence_transformers`) | Passage embedding mode for FAISS retrieval |
| `EGRAV_DB_PATH` | `egrav.db` | SQLite database file path |
| `EGRAV_MAX_PDF_PAPERS` | `4` | Default PDF enrichment cap (`request.max_papers` clamps `3..15`) |
| `CORS_ORIGINS` / `SERVE_FRONTEND` | `*` / `false` | CORS origins and optional FastAPI serving of `frontend/dist/` |
| `VITE_API_BASE_URL` | unset | Frontend override when hosted separately from the backend |

Fresh browser sessions automatically inherit `default_provider` and `default_model` from `/api/health` unless the user saves custom settings in the UI Settings drawer.

---

## 9. Running the Application

### Option A: Start Both Servers Together (macOS / Linux)

```bash
chmod +x run.sh
./run.sh
```

This runs FastAPI with auto-reload on `http://127.0.0.1:8000` and the Vite dev server on `http://localhost:5173`.

### Option B: Run Backend and Frontend Separately

**Terminal 1 — Backend (FastAPI):**
```bash
cd backend
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- API Docs: `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/api/health`

**Terminal 2 — Frontend (Vite Dev Server):**
```bash
cd frontend
npm run dev
```
- Web UI: `http://localhost:5173` (forwards `/api/*` requests to `127.0.0.1:8000` via `vite.config.ts`)

---

## 10. Evaluation and Testing

All automated tests run **offline** without consuming LLM API credits, using deterministic fixtures, sample PDFs, and mocked HTTP/LLM calls where external services would otherwise be called.

### Running Automated Tests & Checks

```bash
# Full backend test suite (10 test files)
cd backend && .venv/bin/pytest -v

# Frontend configuration unit tests
node --test frontend/tests/llmConfig.test.ts

# Frontend TypeScript check and production bundle
cd frontend && npx tsc --noEmit && npm run build
```

### Verified Offline Results (Observed on `feat/egrav-reliability`)

- **Complete Backend Pytest Suite:** `116 passed, 0 failed, 0 skipped` (covers unit tests, `P1.pdf`/`P2.pdf` extraction regressions, mocked six-agent end-to-end runs, SQLite historical run compatibility, provenance contracts, and evaluation suites).
- **Frontend Unit Tests (`node --test`):** `5 passed, 0 failed`; `npx tsc --noEmit` exit `0`; `vite build` succeeded (`1591` modules transformed).

#### Distinction Between Manually Authored Fixtures and Real-World Evaluation

1. **Manually Authored Deterministic Fixtures (`backend/app/evaluation/semantic_eval.py`)**  
   Evaluates known semantic and structural failure modes under deterministic inputs and mocked gap-validator payloads:
   - **Step 1C Claim Verification Fixture (`n = 37` claims across 10 categories):** Precision `1.0`, Recall `1.0`, F1 `1.0`, False Support Rate `0/25`.
   - **Step 2 NLI & Clause-Level Fixture (`n = 50` pairs):** 4-way Outcome Accuracy `50/50`, Outcome Macro F1 `1.0000`, Single-Shot NLI Macro F1 `0.9658`, False Support Rate `0/39`, Valid Paraphrase Rejection Rate `0/10`.
   - *Scope note:* Deterministic fixtures verify engineered regression scenarios and cannot measure open-world scientific generalization.

2. **Real-Paper Single-Annotator Benchmark (`backend/app/evaluation/real_world_benchmark.py`)**  
   Contains `40` human-reviewed claim–passage pairs extracted from `8` real research papers across two domains (*Sign Language Recognition and Translation* and *AI-Based Crop Disease Detection*), annotated by a single author (`Cohen's kappa` not evaluated):
   - **Step 2.1 Blind Baseline (`n = 40`):** Accuracy `29/40 (72.50%)`, Macro F1 `0.7591`, False Support Rate `3/29 (10.34%)`, Contradiction Detection `7/11 (63.64%)`, Provenance Verified `40/40`.
   - **Step 2.2 Post-Remediation Diagnostic (`n = 40`, same pairs inspected during remediation — NOT a blind test):** Accuracy `37/40 (92.50%)`, Macro F1 `0.8930`, False Support Rate `0/29 (0.00%)`, Contradiction Detection `11/11 (100.0%)`, Valid Paraphrase Rejection `2/6 (33.33%)`, Partial-Support Detection `3/4 (75.00%)`, Provenance Verified `40/40` (`3` documented failures remain: `RW-06`, `RW-10`, `RW-30`).
   - Detailed methodology and failure analysis are recorded in `backend/app/evaluation/step2_1_real_world_benchmark_report.md` and `backend/app/evaluation/step2_2_semantic_remediation_report.md`.

---

## 11. Limitations

- **Offline / Heuristic NLI Only:** `NLIVerifier` currently runs the deterministic semantic-structural backend (`deterministic_semantic_nli`), which relies on clause splitting, role-swap patterns, canonical unit matching, and lexical/concept equivalence rules rather than a pretrained neural cross-encoder. Complex syntactic paraphrases and cross-passage coreferences (e.g., `RW-10`) remain challenging.
- **Neural Cross-Encoder Availability:** While `onnxruntime` is installed, `torch`, `transformers`, `sentence_transformers`, `tokenizers`, and local cached neural NLI checkpoints (`.onnx` or HuggingFace weights) are not present offline, so neural cross-encoder inference has **not** been executed.
- **Dependence on External Scholarly & LLM Providers:** Live runs require outbound network access and valid LLM credentials, and remain bounded by Semantic Scholar / OpenAlex / arXiv availability, open-access PDF fetchability (abstract-only papers restrict experimental verification), and upstream LLM rate limits or JSON adherence.
- **Evaluation Scope & Runtime Test Gaps:** The `40`-item real-paper benchmark is small, covers two research domains with a single annotator, and lacks a large external multi-paper adversarial gap-validation benchmark (`step2_1` gap audit was deferred with only 6 stored historical gaps). Additionally, full six-agent end-to-end runs on `feat/egrav-reliability` have been verified with mocked LLMs and mocked scholarly retrieval rather than a live Gemini run or automated browser DOM/SSE test suite.

---

## 12. Future Improvements

*(Not yet implemented; clearly separated from current functionality)*

- **Local ONNX Neural Cross-Encoder Integration:** Integrate an INT8/FP32 ONNX NLI checkpoint (such as `cross-encoder/nli-deberta-v3-small` or `cross-encoder/nli-MiniLM2-L6-H768` with `tokenizers`) inside `NLIVerifier` while retaining deterministic numerical, unit, polarity, and quotation guards as fallbacks.
- **Blind Multi-Annotator Benchmark:** Expand evaluation to an unseen external corpus (`>= 50` real claim pairs and multi-domain gap-validation ground truth) with multiple independent annotators and inter-annotator agreement (`Cohen's kappa`).
- **Live End-to-End & Runtime UI Verification:** Execute a complete live LLM run against real OpenAlex/Semantic Scholar/arXiv responses, and add automated FastAPI `/api/analyze/stream` SSE and headless browser UI tests.
