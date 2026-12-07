# EGRAV — An Evidence-Grounded Multi-Agent Framework for Adversarial Research Gap Validation Using Large Language Models

EGRAV is a full-stack NLP and multi-agent research assistant that discovers scholarly literature across **OpenAlex**, **Semantic Scholar**, and **arXiv**, parses open-access PDFs via **PyMuPDF**, indexes passage-level evidence in **FAISS**, proposes candidate research gaps, and **adversarially validates** every proposed gap with a separate counter-evidence investigation agent.

## Architecture

### 6-Agent LangGraph Pipeline (`backend/app/agents/`)
1. **Agent 1 — Literature Discovery (`discovery.py`)**: Multi-query search across OpenAlex, Semantic Scholar, and arXiv; DOI/arXiv/title deduplication; TF-IDF + metadata relevance ranking; PyMuPDF open-access PDF parsing & passage chunking; FAISS vector indexing.
2. **Agent 2 — Paper Analysis (`analysis.py`)**: Extracts objectives, problems, methodologies, datasets, results, limitations, and future directions linked to exact `passage_id`s and verbatim quotes.
3. **Agent 3 — Comparative Analysis (`comparative.py`)**: Builds cross-paper comparison matrices, shared limitation themes, approach differences, and underexplored areas.
4. **Agent 4 — Research Gap Identification (`gap_identifier.py`)**: Proposes grounded candidate research gap hypotheses with supporting paper/passage citations.
5. **Agent 5 — Adversarial Research Gap Validation (`gap_validator.py`)**: Formulates adversarial counter-evidence queries per gap, runs fresh scholarly searches, matches passages via FAISS similarity, and classifies each gap into:
   - `Already Addressed`
   - `Partially Addressed`
   - `Potentially Unexplored`
   - `Insufficient Evidence`
6. **Agent 6 — Report Generation & Ablation (`reporter.py`)**: Compiles the evidence-linked Markdown/JSON report, persists runs to SQLite, and optionally runs a **Basic LLM vs. RAG-Only vs. Full EGRAV** ablation comparison.

## Setup & Running

### 1. Configure Environment
Copy `.env.example` to `.env` and add at least one LLM API key (or configure it directly in the Web UI via **LLM Settings**):
```bash
cp .env.example .env
```

### 2. Run Both Backend & Frontend
```bash
chmod +x run.sh
./run.sh
```
- **Frontend Product UI:** http://localhost:5173
- **Backend FastAPI Docs:** http://localhost:8000/docs

### 3. Run Backend Tests
```bash
cd backend && .venv/bin/pytest -v
```
