# EGRAV Step 2.2 — Targeted Semantic Remediation & Neural NLI Feasibility Report

> [!IMPORTANT]
> **Evaluation & Diagnostic Scope Disclosure:** Post-fix results on the 40-item single-annotator real-world benchmark ([real_world_benchmark.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/evaluation/real_world_benchmark.py)) are a **diagnostic / development evaluation**, NOT an independent blind-test performance estimate, because those 40 items were inspected during Step 2.1 failure analysis. This dataset cannot establish general domain-wide performance or zero real-world hallucinations.

---

## 1. Executive Summary
Step 2.2 audited all `11` real-paper failures surfaced by Step 2.1, resolved `8` of `11` using domain-agnostic linguistic/semantic fixes in [nli.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/nlp/nli.py) and [analysis.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/analysis.py), preserved `100%` of Step 2 synthetic fixture performance (`50/50`), eliminated all false-positive support errors on the 40-item real-paper benchmark (`3/29 = 10.34%` -> `0/29 = 0.00%`), raised diagnostic real-paper accuracy from `29/40 (72.50%)` to `37/40 (92.50%)` and Macro F1 from `0.7591` to `0.8930`, and completed an updated ONNX Runtime + HuggingFace neural cross-encoder feasibility audit.

### Implementation Status Summary
- **Implemented:** Domain-agnostic comparative role-swap detection (`_detect_comparative_role_reversal`), negative metric-direction rules (`_NEGATIVE_METRIC_OUTCOME_RE`), focus-sentence polarity anchoring (`_best_focus_sentence`), ablation contrast guard (`_is_ablation_contrast`), leading concessive clause splitting (`split_scientific_clauses`), context/unit-scoped numerical contradiction checks (`_metric_context_num_conflict`, `_UNIT_CANON_MAP`), and PDF ligature/hyphenation normalization (`normalize_scientific_text`).
- **Tested:** Step 2 synthetic NLI fixtures (`50` pairs), Step 2.1 real-paper benchmark (`40` claims across `8` real papers, untouched ground truth), `14` new Step 2.2 regression tests ([test_step2_2_semantic_remediation.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/tests/test_step2_2_semantic_remediation.py)), full backend `pytest` suite (`111` total tests), and frontend TypeScript + Vite build.
- **Not Implemented:** Live transformer cross-encoder NLI weight execution (no `torch`/`transformers`/`sentence_transformers`/`tokenizers` packages or local cached weights exist offline; network downloads prohibited).
- **Deferred:** Quantitative real-paper research gap validation benchmark (only `6` offline historical DB gap records available) and multi-annotator inter-rater reliability (`Cohen's kappa`).

---

## 2. Initial Step 2.1 Weaknesses
Baseline Step 2.1 real-paper evaluation (`n = 40`) revealed:
- Accuracy: `29/40` (`72.50%`), Macro F1: `0.7591`
- False Support Rate: `3/29` (`10.34%` — `RW-16`, `RW-19`, `RW-33`)
- Valid Paraphrase Rejection Rate: `5/6` (`83.33%` — `RW-05`, `RW-06`, `RW-07`, `RW-09`, `RW-10`)
- Contradiction Detection Rate: `7/11` (`63.64%` — missed `RW-15`, `RW-16`, `RW-19`, `RW-33`)
- Unrelated missing hyperparameters treated as numerical contradictions (`RW-39`, `RW-40`)

---

## 3. Root-Cause Analysis & Resolution Status

| Case ID(s) | Original Expected | Step 2.1 Predicted | Root Cause in Code | Correction Implemented | Status |
|---|---|---|---|---|---|
| `RW-19` | `contradicted` | `supported` (`FP`) | Bag-of-lemmas NLI could not distinguish `A superior to B` from `B superior to A`; comparative extraction also truncated clauses >85 chars. | Added `_extract_comparative_relations` and `_detect_comparative_role_reversal` (`3..220` char spans, normalized concept matching). | **Resolved** (`contradicted`) |
| `RW-16`, `RW-33` | `contradicted` | `supported` (`FP`) | `"accuracy ... was reduced"` lacked negative metric polarity (`reduced` only appeared under mitigation), and whole-passage earlier positive sentences hid localized drops. | Added `_NEGATIVE_METRIC_OUTCOME_RE` and `_best_focus_sentence` polarity-tied sentence anchoring. | **Resolved** (`contradicted`) |
| `RW-07` | `supported` | `contradicted` (`FN`) | Global negated-absence regex flagged `"without strawberry"` in `"model 1 without strawberry ... model 1 with strawberry"`. | Added `_is_ablation_contrast` checking for paired `with/adding/using <X>` experimental contrast. | **Resolved** (`supported`) |
| `RW-06` | `supported` | `contradicted` (`FN`) | Leading `"Although C1, C2"` was not split cleanly and `achieve` lacked positive polarity parity with `surpass`. | Added leading concessive split in `split_scientific_clauses` + `achieve*` polarity parity (`mixed` rather than `contradicted`, though `C1` still scores `0.564 < 0.62` -> `partially_supported`). | **Partially Improved** (`contradicted` -> `partially_supported`, remaining FN) |
| `RW-05`, `RW-09`, `RW-10`, `RW-15` | `supported` (`05,09,10`) / `contradicted` (`15`) | `neutral` / `unverified` (`FN`) | Missing ligature/line-wrap normalization (`over-ﬁt` -> `overfit`), missing `"does not require"` <-> `"removes the need for"` neutrality, and vocabulary/suffix gaps (`potential`/`ability`, `none`/`lack`). | Added `normalize_scientific_text`, inflection stripping in `_normalize_lemma`, requirement-exemption neutrality, and standard paraphrase concept groups. | **`RW-05, RW-09, RW-15` Resolved**; **`RW-10` Remaining** (`'leaf'` absent from passage `P5_S18`) |
| `RW-39`, `RW-40` | `unverified_insufficient_evidence` | `contradicted` | Any non-unit numeral in a passage (`2094 data points`, `five models`) caused missing hyperparameters (`150 epochs`, `8 layers`, `0.0005 lr`) to fire contradiction. | Replaced broad non-unit mismatch with context/unit-scoped `_metric_context_num_conflict` excluding structural labels (`step 1`) and mismatched units (`4 GB` vs `4000 MB`). | **Resolved** (`unverified_insufficient_evidence`) |

*(Note: `RW-24` `"2 m"` vs `"120 meters"` required unit canonicalization `meters -> m` via `_UNIT_CANON_MAP` and now resolves cleanly as `contradicted`. Conversely, `RW-30` shifted from `partially_supported` to `contradicted` because fabricated `"15 tropical cereal crops"` matched premise `"3150 tomato"` adjacent to `"crop classification"` within 32 chars — reported honestly below.)*

---

## 4. Files Modified & Added
- Modified:
  - [nli.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/nlp/nli.py) — Ligature/hyphenation cleanup, `_NEGATIVE_METRIC_OUTCOME_RE`, `_detect_comparative_role_reversal`, `_is_ablation_contrast`, `_metric_context_num_conflict`, `_UNIT_CANON_MAP`, `_best_focus_sentence`, suffix normalization, paraphrase concept normalization.
  - [analysis.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/agents/analysis.py) — Shared helpers imported from `nli.py`, leading concessive clause splitting in `split_scientific_clauses`, canonicalized unit checking, ablation-aware negated-absence guard, and focus-sentence polarity check.
- Added:
  - [test_step2_2_semantic_remediation.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/tests/test_step2_2_semantic_remediation.py) (`14` regression tests).
  - [step2_2_semantic_remediation_report.md](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/evaluation/step2_2_semantic_remediation_report.md) (this report).
- **Untouched ground truth:** [real_world_benchmark.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/evaluation/real_world_benchmark.py) annotations were NOT modified.

---

## 5. Neural NLI Feasibility & ONNX Runtime Audit
Re-inspected live `.venv` and cache (`2026-12-16`):
- **Environment state:** `torch`: False, `transformers`: False, `sentence_transformers`: False, `tokenizers`: False, `huggingface_hub`: False, `~/.cache` directories: `[]`; installed: `onnxruntime 1.32.0`, `faiss-cpu 1.16.1`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `numpy 2.5.5`.
- **ONNX Runtime Feasibility Finding:** Even though `onnxruntime` is installed without PyTorch (~45 MB), a genuine neural cross-encoder (`cross-encoder/nli-deberta-v3-small`, MIT, ~44M params / ~180 MB; `cross-encoder/nli-MiniLM2-L6-H768`, Apache-2.0, ~82M params / ~330 MB) cannot run offline right now because:
  1. Zero `.onnx` NLI model checkpoints exist locally.
  2. Neither HuggingFace `tokenizers` nor `sentencepiece` is installed (WordPiece `.txt` models like `nli-MiniLM2-L6-H768` could be tokenized in ~60 lines of pure Python or via the small ~5 MB `tokenizers` wheel, whereas DeBERTa-v3 requires SentencePiece/HF fast tokenizer `tokenizer.json`).
  3. Downloading external model weights or modifying `requirements.txt` offline without approval violates project constraints.
- **Concrete Implementation Plan (for approved online/neural step):**
  - Export or cache an INT8/FP32 ONNX NLI checkpoint (e.g., `Xenova/nli-deberta-v3-small` or `nli-MiniLM2-L6-H768` ONNX + `tokenizer.json`), add optional `tokenizers` wheel (no 1.5 GB `torch` stack needed!), wire an `ONNXCrossEncoderBackend` into `NLIVerifier`, keep `deterministic_semantic_nli` as automatic zero-dependency fallback, and retain deterministic numeric, unit, negation, and provenance guards unconditionally.
- **Honesty Check:** **No neural cross-encoder weights were loaded or executed in Step 2.2**; all NLI inference remains `deterministic_semantic_nli`.

---

## 6. Before-and-After Metrics

### A. Real-World Scientific Benchmark (`n = 40`, Single-Annotator — *Step 2.1 Blind Baseline vs. Step 2.2 Diagnostic*)
| Metric | Before (Step 2.1 Blind) | After (Step 2.2 Diagnostic) | Delta |
|---|---:|---:|---:|
| **Accuracy** | `29 / 40` (`0.7250`) | **`37 / 40` (`0.9250`)** | `+0.2000` |
| **Macro F1 (4-Way)** | `0.7591` | **`0.8930`** | `+0.1339` |
| **False Support Rate (`FP_sup / Non-Sup`)** | `3 / 29` (`0.1034`) | **`0 / 29` (`0.0000`)** | `-0.1034` |
| **Valid Paraphrase Rejection Rate** | `5 / 6` (`0.8333`) | **`2 / 6` (`0.3333`)** | `-0.5000` |
| **Contradiction Detection Rate** | `7 / 11` (`0.6364`) | **`11 / 11` (`1.0000`)** | `+0.3636` |
| **Partial-Support Detection Rate** | `4 / 4` (`1.0000`) | `3 / 4` (`0.7500`) | `-0.2500` (`RW-30`) |
| **Numerical Consistency Accuracy** | `9 / 12` (`0.7500`) | **`10 / 12` (`0.8333`)** | `+0.0833` |
| **Causal Overstatement Rejection Rate** | `4 / 4` (`1.0000`) | `4 / 4` (`1.0000`) | `0.0000` |
| **Provenance Integrity** | `40 / 40` | **`40 / 40`** | Preserved |

### B. Step 2 Synthetic Deterministic Fixtures (`n = 50`)
- Accuracy: `50 / 50` (`1.0000`) -> **`50 / 50` (`1.0000`)**
- Macro F1 (4-Way Outcome): `1.0000` -> **`1.0000`**
- Single-Shot NLI Macro F1: `0.9829` -> **`0.9658`** (`19/20` contradiction recall, `1` neutral FP from anchored `'3150'`/`'4'` window edge; clause-level & claim-level outcome remains `50/50 = 1.0000`)
- False Support Rate: `0 / 39` (`0.0000`) -> **`0 / 39` (`0.0000`)**
- Valid Paraphrase Rejection Rate: `0 / 10` (`0.0000`) -> **`0 / 10` (`0.0000`)**

---

## 7. Full Regression & Validation Results
- **Step 2.2 New Regression Tests:** `14 passed, 0 failed` (`58.38s`, `test_s22_01` through `test_s22_14` in [test_step2_2_semantic_remediation.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/tests/test_step2_2_semantic_remediation.py)).
- **Complete Backend Pytest Suite:** Ran `cd backend && .venv/bin/pytest -v` -> **`111 passed, 0 failed, 0 skipped`** (`85.76s`, `7` SWIG/importlib deprecation warnings).
- **Frontend Validation:** Ran `cd frontend && npx tsc --noEmit && npm run build` -> **`tsc --noEmit` exit `0`, `tsc -b && vite build` built cleanly in `1.08s` (`1590 modules transformed`)**.

---

## 8. Remaining Limitations & What Must Happen Before Step 3
1. **3 Remaining Real-Paper Diagnostic Failures (`RW-06`, `RW-10`, `RW-30`):**
   - `RW-06`: Concessive clause `"surpass 95% ... imagery"` scored `0.564 < 0.62` against `"achieve > 95% ... datasets"`.
   - `RW-10`: Cross-passage noun (`"leaf"` present in preceding `P5_S17`, omitted in `P5_S18`) causes lexical NLI rejection (`0.253`).
   - `RW-30`: Proximity numerical window flagged fabricated `"15 tropical cereal crops"` against premise `"3150 tomato"` near `"crop classification"` (`contradicted` instead of `partially_supported`).
2. **Offline Heuristic Ceiling:** Lexical deterministic logic still cannot match true pretrained neural NLI on complex syntactic rewrites without risking over-permissive matching.
3. **Requirements Before Step 3:**
   - Optional ONNX (`cross-encoder/nli-MiniLM2-L6-H768` or `nli-deberta-v3-small`) neural checkpoint integration + A/B comparison against deterministic NLI.
   - Multi-annotator blind evaluation on an unseen external corpus of real papers (`>= 50` pairs).
   - Live Gemini API end-to-end validation run to close **Step 1B** properly.
