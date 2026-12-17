# EGRAV Step 2.1 — Real-World Scientific Evidence Benchmark Report

> [!IMPORTANT]
> **Evaluation & Ground-Truth Classification:** Every empirical metric in Sections 7–8 is a **Real-paper, single-annotator evaluation** computed strictly on verbatim source passages from published papers without optimizing EGRAV to pass the benchmark and without live Gemini API calls. Synthetic numbers in Section 13 are explicitly labelled **Synthetic deterministic fixture evaluation** and are never combined with real-paper metrics.

---

## 1. Evaluation Objectives
Determine how EGRAV's Step 2 claim verification, clause-level entailment, conservative evidence aggregation, deterministic NLI verifier, and provenance pipelines perform on **actual peer-reviewed research papers** across distinct scientific domains — and uncover genuine failure modes hidden by synthetic fixtures.

---

## 2. Actual Source Papers Used
All `40` benchmark items draw verbatim `Passage` records at runtime from two local workspace PDFs (`papers/P1.pdf`, `papers/P2.pdf`) and read-only persisted EGRAV SQLite runs (`backend/egrav.db`, runs `1c852fdc7f81` and `9e75da831cdf`):

| Source Key | Paper ID | Title | DOI | Paper Type | Source Origin | Claims |
|---|---|---|---|---|---|---:|
| `SLR_P1` | `P1` | Sign Language Transformers: Joint End-to-End Sign Language Recognition and Translation | `10.1109/cvpr42600.2020.01004` | `empirical_study` | `papers/P1.pdf` (`77` passages) | 13 |
| `SLR_P2` | `P2` | A Comprehensive Study on Deep Learning-Based Methods for Sign Language Recognition | `10.1109/tmm.2021.3070438` | `empirical_and_survey` | `papers/P2.pdf` (`116` passages) | 7 |
| `SLR_P3` | `P3` | Real-time Assamese Sign Language Recognition using MediaPipe and Deep Learning | `10.1016/j.procs.2023.01.117` | `empirical_study` | `egrav.db` (`1c852fdc7f81`) | 2 |
| `SLR_P4` | `P4` | Deep Learning for Sign Language Recognition: Current Techniques, Benchmarks, and Open Issues | `10.1109/access.2021.3110912` | `survey_or_review` | `egrav.db` (`1c852fdc7f81`) | 2 |
| `SLR_P5` | `P5` | A Comparative Analysis of Glove-Based and Image-Based Sign Language Recognition Systems | `10.5220/0013337000004558` | `survey_or_review` | `egrav.db` (`1c852fdc7f81`) | 1 |
| `CROP_P2` | `P2` | Recent Advances in Crop Disease Detection Using UAV and Deep Learning Techniques | `10.3390/rs15092450` | `survey_or_review` | `egrav.db` (`9e75da831cdf`, `45` passages) | 3 |
| `CROP_P3` | `P3` | A comprehensive review on AI-based crop disease detection using leaf image classification and explainable AI | `10.1007/s42452-026-08684-0` | `survey_or_review` | `egrav.db` (`9e75da831cdf`) | 2 |
| `CROP_P5` | `P5` | Construction of deep learning-based disease detection model in plants (*Scientific Reports*) | `10.1038/s41598-023-34549-2` | `empirical_study` | `egrav.db` (`9e75da831cdf`, `45` passages) | 10 |

---

## 3. Dataset Size & Category Distribution
**Classification:** *Real-paper, single-annotator evaluation dataset* (`40` claim–passage pairs in [real_world_benchmark.py](file:///Users/aparnaprabu/Desktop/SEM6/NLP/project/backend/app/evaluation/real_world_benchmark.py))
- `1_exact_support`: **4**
- `2_valid_paraphrase`: **6**
- `3_unsupported`: **4**
- `4_contradiction`: **5**
- `5_incorrect_number`: **5**
- `6_unsupported_causal`: **4**
- `7_partial_multi_clause`: **6** (`4` partial support, `1` multi-clause contradiction, `1` multi-clause entailment)
- `8_related_insufficient`: **3**
- `9_missing_information`: **3**

---

## 4. Research Topic Distribution
- **Sign Language Recognition and Translation:** `25 / 40` (`62.5%`, across `5` papers)
- **AI-Based Crop Disease Detection:** `15 / 40` (`37.5%`, across `3` papers)

---

## 5. Annotation Procedure
Labels were assigned strictly prior to running EGRAV using verbatim extracted text (`ANNOTATION_GUIDELINES` in `real_world_benchmark.py`):
- **Topical relevance vs. Support:** Shared keywords (`PHOENIX14T`, `PlantVillage`, `transformer`, `CNN`) are insufficient; every factual clause must follow from the source text.
- **Causal claims:** Problem observations, future-work proposals, conditional statements (`"could and should"`), and partial reductions are **Neutral / Insufficient Evidence** when a claim asserts demonstrated or complete causal elimination.
- **Numerical disagreements:** Conflicting values on the same metric/unit (`21.80` vs. `34.80`, `70.62%` vs. `91.20%`, `12 GB` vs. `48 GB`, `2 m` vs. `120 m`) are **Contradiction**; unmentioned figures on unreported dimensions (e.g., FPS, epochs, learning rate) are **Neutral / Insufficient Evidence**.
- **Missing information:** Unreported settings/hyperparameters (`Supplementary Table S2`, missing Jetson FPS) are **Neutral / Insufficient Evidence**.
- **Disagreement rule:** Model outputs never revise human ground-truth labels.

---

## 6. Annotator Agreement
- **Classification:** *Not evaluated.*
- **Limitation Disclosure:** Because all `40` examples have `annotation_status = "single_annotator_author_reviewed"`, no second independent human annotator labelled the corpus, so inter-annotator agreement (`Cohen's kappa`) could not be measured.

---

## 7. Real-Paper Claim Verification Metrics
**Classification:** *Real-paper, single-annotator evaluation* (`n = 40`, evaluated on unmodified Step 2 EGRAV):

| Metric | Numerator / Denominator | Value |
|---|---|---:|
| **Overall 4-Way Accuracy** | `29 / 40` | **0.7250** |
| **Macro F1 (4 Classes)** | Macro average across 4 classes | **0.7591** |
| **False Support Rate (`FP_sup / Non-Supported`)** | `3 / 29` | **0.1034** |
| **Valid Paraphrase Rejection Rate** | `5 / 6` | **0.8333** |
| **Contradiction Detection Rate** | `7 / 11` | **0.6364** |
| **Partial-Support Detection Rate** | `4 / 4` | **1.0000** |
| **Numerical Consistency Accuracy** | `9 / 12` | **0.7500** |
| **Causal Overstatement Rejection Rate** | `4 / 4` | **1.0000** |

### Per-Class Metrics (`n = 40`)
| Class (`SemanticClaimOutcome`) | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `supported` (`Entailment`) | 11 | 6 | 3 | 5 | 0.6667 | 0.5455 | 0.6000 |
| `partially_supported` (`Partial Support`) | 4 | 4 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| `contradicted` (`Contradiction`) | 11 | 7 | 4 | 4 | 0.6364 | 0.6364 | 0.6364 |
| `unverified_insufficient_evidence` (`Neutral`) | 14 | 12 | 4 | 2 | 0.7500 | 0.8571 | 0.8000 |

### 4x4 Confusion Matrix (`n = 40`, Rows = Expected Human Label, Cols = Predicted)
| Expected \ Predicted | `supported` | `partially_supported` | `contradicted` | `unverified_insufficient_evidence` |
|---|---:|---:|---:|---:|
| **`supported`** (`n=11`) | **6** | 0 | 2 | 3 |
| **`partially_supported`** (`n=4`) | 0 | **4** | 0 | 0 |
| **`contradicted`** (`n=11`) | **3** (`RW-16, RW-19, RW-33`) | 0 | **7** | 1 |
| **`unverified_insufficient_evidence`** (`n=14`) | 0 | 0 | 2 | **12** |

---

## 8. Provenance Integrity Results
**Classification:** *Real-paper, single-annotator evaluation* (`n = 40` + negative provenance controls):
- Exact source passage exists & `paper_id` matches paper metadata: **`40 / 40`**
- Quotation matched verbatim or normalized (`verified_exact` / `verified_normalized`, handling PDF ligatures like `ﬁ`): **`40 / 40`**
- Accepted (`supported`) claims grounded in an actual matched source passage of the correct paper: **`9 / 9`** (note: while all `9` carry valid passage provenance, `3` of those `9` failed *semantic* contradiction checks — proving why a valid passage ID + quote never guarantees semantic truth)
- Negative provenance controls on `P1.pdf` (`P1_S3`):
  - Fabricated quotation rejected (`unverified_rejected` / `unverified_insufficient_evidence`): **True**
  - Invalid `preferred_passage_ids=["P1_S999"]` never trusted blindly without text verification: **True**
  - Missing source passages (`had_passages=False`) never silently substituted (`unverified_rejected`): **True**

---

## 9. Comparative Analysis Results
**Classification:** *Real-paper comparative provenance audit (`P1.pdf` vs `P2.pdf`)*:
- All **9** comparative matrix dimensions (`Research Objectives`, `Methodologies`, `Models & Algorithms`, `Datasets Used`, `Experimental Settings`, `Evaluation Metrics`, `Own Experimental Results`, `Limitations`, `Future Directions`) resolved to `status = "reported"` with verified provenance refs grounded in extracted `P1.pdf` (`77` passages) and `P2.pdf` (`116` passages) chunks (`all_valid_provenance = True`).
- Note: Full end-to-end comparative LLM synthesis on unseen paper pairs without mocking remains **Not evaluated** offline.

---

## 10. Research Gap Evaluation Results
**Classification:** *Not evaluated (Deferred quantitative benchmark)* + Historical DB audit (`backend/egrav.db`):
- Only `2` local full-text PDFs (`P1.pdf`, `P2.pdf`) and `6` stored historical `validated_gaps` (`2` in `1c852fdc7f81`: both `Insufficient Evidence`; `4` in `9e75da831cdf`: `G1, G3, G4` `Partially Addressed`, `G2` `Insufficient Evidence`) exist without live academic API retrieval and Gemini calls.
- Because `6` snapshot gaps without external unseen retrieval cannot yield a valid statistical False Novelty Rate or Precision/Recall metric, quantitative real-paper gap evaluation is **honestly deferred** pending Step 2.2 / live-corpus evaluation.

---

## 11. Failure Examples (`11 / 40` Failures Observed — Exact Causes)
All `11` errors occurred naturally on unmodified EGRAV:
1. **Role-Swap Blind Spot — False Support (`RW-19`, Expected `Contradiction`, Predicted `Supported`):**
   - *Source (`P4_S2`):* *"recognition based on a combination of data sources, including vision-based and sensor-based channels, is superior to a unimodal analysis."*
   - *Claim:* *"Unimodal sign language recognition using only one sensor channel is superior to combining vision and sensor data sources."*
   - *Cause:* Lexical bag-of-lemmas NLI shares `superior`, `unimodal`, `combining`, `vision`, `sensor` and cannot model comparative argument direction (`A superior to B` vs `B superior to A`).
2. **Contextual Negation-of-Metric Blind Spot — False Support (`RW-16` & `RW-33`, Expected `Contradiction`, Predicted `Supported`):**
   - *Source (`P5_S28`):* *"The accuracy of the classification models was reduced when analyzing lesion cropped images in both early blight and late blight"*
   - *Claim:* *"Classification models using cropped lesion images achieved higher accuracy..."* (`RW-16`) / *"...while cropped lesion models improved late blight classification accuracy."* (`RW-33`).
   - *Cause:* `"reduced"` when modifying `"accuracy"` indicates negative degradation, NOT mitigation of error; our mitigation filter exempted `"reduce*"` from negative polarity cues.
3. **Literal `"without <noun>"` Over-Triggering on Ablation Comparisons (`RW-07`, Expected `Entailment`, Predicted `Contradiction`):**
   - *Source (`P5_S23`):* *"63.64% ... in the model 1 without strawberry and 74.55% ... in the model 1 with strawberry"*
   - *Claim:* *"Adding strawberry training data increased field classification accuracy from 63.64% to 74.55% over 110 images."*
   - *Cause:* Deterministic negated-absence regex flagged `"without strawberry"` in a model name (`model 1 without strawberry`) even though the same sentence immediately contrasted `"with strawberry"`.
4. **Multi-Polarity Mixed Sentence Conflict (`RW-06`, Expected `Entailment`, Predicted `Contradiction`):**
   - *Source (`P3_S2`):* *"while DL models achieve > 95% accuracy on controlled datasets like PlantVillage, performance degrades significantly under field conditions..."*
   - *Cause:* Claim captures both clauses (`surpass 95%` AND `field accuracy drops`), but sentence-level polarity check collided between positive and negative clauses in a single claim.
5. **High-Recall Paraphrase Rejections (`RW-05`, `RW-09`, `RW-10`, Expected `Entailment`, Predicted `Neutral`, raw NLI `0.224–0.251`):**
   - Synonym/syntax paraphrases such as `"does not require any ground-truth timing information"` vs. `"removes the need for ground-truth timing annotations"`, `"none currently possess the necessary generalization potential"` vs. `"lack sufficient generalization ability"`, and `"overfitting"` vs. `"over-ﬁt"` (`RW-15` hyphenated ligature) fell below the lexical NLI threshold.
6. **Non-Unit Numerals in Passage Treating Missing Hyperparameters as Numerical Contradictions (`RW-39`, `RW-40`, Expected `Neutral / Insufficient Evidence`, Predicted `Contradiction`):**
   - Because `P3_S3` (`2094 data points`) and `P5_S12` (`five models`) contained non-unit numerals on different concepts, unstated epoch/layer/learning-rate numbers (`150`, `8`, `0.0005`) triggered the conflicting non-unit number heuristic.

---

## 12. Neural NLI Feasibility Audit
**Classification:** *Offline dependency audit — Neural evaluation Not Completed*
- **Exact Blocker:** `torch`, `transformers`, and `sentence_transformers` are NOT installed in `backend/.venv`, and `~/.cache/huggingface/hub` does not exist. Under offline rules prohibiting silent downloads, a neural cross-encoder could not be executed. (Installed: `onnxruntime 1.32.0`, `faiss-cpu 1.16.1`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `numpy 2.5.5`.)
- **Compatible Candidates for Optional Step 2.2 Integration (via `NLIVerifier._cross_encoder`):**
  1. `cross-encoder/nli-deberta-v3-small` (MIT, ~44M params, ~180 MB weights; strong accuracy/latency trade-off on CPU or MPS/CUDA, easily ONNX-exportable).
  2. `cross-encoder/nli-MiniLM2-L6-H768` (Apache-2.0, ~82M params, ~330 MB weights; fast Transformer NLI baseline).
  3. `FacebookAI/roberta-large-mnli` (MIT, ~355M params, ~1.4 GB weights; heavy RAM `~1.5-2.5 GB`, slow on CPU).
- **Integration Plan:** Preserving `deterministic_semantic_nli` as the zero-dependency offline fallback while combining numeric/unit + provenance rules with a neural `CrossEncoder` when cached locally directly addresses `RW-19` (role swap), `RW-16`/`RW-33` (`accuracy was reduced`), and `RW-05`/`RW-09`/`RW-10` (paraphrase generalization).

---

## 13. Comparison With Synthetic Fixture Results (Separated)
| Metric | *Synthetic deterministic fixture evaluation* (`n = 50`, Step 2) | *Real-paper, single-annotator evaluation* (`n = 40`, Step 2.1) |
|---|---:|---:|
| **Accuracy** | `1.0000` (`50/50`) | **`0.7250` (`29/40`)** |
| **Macro F1 (4-way)** | `1.0000` | **`0.7591`** |
| **False Support Rate** | `0.0000` (`0/39`) | **`0.1034` (`3/29`)** |
| **Valid Paraphrase Rejection Rate** | `0.0000` (`0/10`) | **`0.8333` (`5/6`)** |
| **Contradiction Detection Rate** | `1.0000` (`20/20`) | **`0.6364` (`7/11`)** |
| **Partial-Support Detection Rate** | `1.0000` (`7/7`) | **`1.0000` (`4/4`)** |
| **Causal Overstatement Rejection** | `1.0000` (`3/3`) | **`1.0000` (`4/4`)** |

This `27.5%` gap between synthetic fixtures (`1.0000`) and real academic text (`0.7250`) demonstrates why Step 2.1's un-optimized real-paper benchmark was essential before claiming readiness.

---

## 14. Remaining Limitations
1. Single annotator (`Cohen's kappa` unmeasured).
2. Two research domains (`Sign Language Recognition/Translation` and `Crop Disease Detection`), `8` papers total (`2` local PDFs + `6` persisted DB papers).
3. No live neural cross-encoder comparison (`torch` / `sentence_transformers` absent offline).
4. Quantitative real-paper gap-validation benchmark deferred due to small offline corpus (`6` snapshot gaps).
5. Lexical deterministic NLI remains brittle on comparative argument swaps (`RW-19`), context-dependent `"accuracy was reduced"` (`RW-16`), and cross-clause negations (`RW-06`, `RW-07`).

---

## 15. Recommendations for Step 2.2
1. **Fix deterministic real-paper bugs identified cleanly (without overfitting):**
   - Handle `<metric> was reduced/decreased` (`accuracy was reduced`, `precision dropped`) as negative performance polarity (`RW-16`, `RW-33`).
   - Scope negated-absence (`without <X>`) only when `<X>` is NOT paired with a `"with <X>"` experimental contrast in the same passage (`RW-07`).
   - Restrict conflicting non-unit numbers heuristic (`RW-39`, `RW-40`) unless surrounding metric/entity nouns match, preventing missing hyperparameters from triggering `"contradicted"`.
   - Split multi-clause sentences cleanly or evaluate polarity clause-by-clause (`RW-06`).
2. **Integrate an optional cached neural Cross-Encoder NLI (`cross-encoder/nli-deberta-v3-small` / ONNX) behind `NLIVerifier`** to handle argument order (`RW-19`) and natural paraphrases (`RW-05`, `RW-09`, `RW-10`) while keeping numerical/unit and provenance guardrails mandatory.
3. **Add a second independent annotator** on an expanded `50–100` real-paper benchmark spanning additional open-access domains before concluding live Step 1B/Step 2 validation.
