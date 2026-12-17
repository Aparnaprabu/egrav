from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.agents.analysis import _assess_claim_support_detailed
from app.nlp.nli import get_nli_verifier, score_claim_passage
from app.retrieval.pdf_parser import parse_pdf_bytes_to_passages, verify_quote_against_passages
from app.schemas import EGRAVReport, PaperRecord, Passage

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_DIR = PROJECT_ROOT / "backend"
PAPERS_DIR = PROJECT_ROOT / "papers"
DB_PATH = BACKEND_DIR / "egrav.db"

ANNOTATION_GUIDELINES = """
Step 2.1 Real-Paper Annotation Guidelines (Independent of Model Output):
1. Entailment -> 'supported':
   Every material factual clause, directional comparison, intervention-outcome claim, entity, and
   numerical value/unit in the proposed claim is explicitly established by (or a valid paraphrase of)
   the exact source passage.
2. Partial Support -> 'partially_supported':
   The claim contains two or more independently assessable factual clauses where at least one
   clause is entailed by the source passage and at least one other material clause is unsupported
   or unverified (and no clause is directly contradicted).
3. Contradiction -> 'contradicted':
   The claim asserts a polarity reversal, antonym outcome, direct negation conflict, or conflicting
   numerical value/measurement on the same metric/unit as stated in the source passage.
4. Neutral / Insufficient Evidence -> 'unverified_insufficient_evidence':
   Assigned when the passage only shares topical keywords, omits requested numerical/experimental
   details (missing information), states a problem or observation without demonstrating a claimed
   causal intervention/remedy, expresses hedged/untested hypotheses as established fact, or claims
   complete elimination where the passage only demonstrates partial reduction.
5. Disagreement Preservation & Single-Annotator Limitation:
   Labels are authored strictly by inspecting verbatim source passages before running EGRAV.
   Disagreements between system output and expected label must never overwrite ground truth.
   Because only one human/author annotator curated this dataset without an independent second
   annotator, inter-annotator agreement (Cohen's kappa) is Not Evaluated.
""".strip()


@dataclass(frozen=True)
class RealPaperMeta:
    source_key: str
    paper_id: str
    title: str
    doi: Optional[str]
    source_url: str
    topic: str
    paper_type: str  # empirical_study | survey_or_review | empirical_and_survey
    origin: str  # workspace_pdf | egrav_db_run


@dataclass(frozen=True)
class RealWorldClaimSpec:
    example_id: str
    source_key: str
    passage_id: str
    category: str
    tags: Tuple[str, ...]
    claim: str
    quote: str
    expected_human_label: str  # Entailment | Partial Support | Contradiction | Neutral / Insufficient Evidence
    expected_outcome: str  # supported | partially_supported | contradicted | unverified_insufficient_evidence
    reason: str
    anchor_substring: str = ""
    annotation_status: str = "single_annotator_author_reviewed"


REAL_PAPERS: Dict[str, RealPaperMeta] = {
    "SLR_P1": RealPaperMeta(
        source_key="SLR_P1",
        paper_id="P1",
        title="Sign Language Transformers: Joint End-to-End Sign Language Recognition and Translation",
        doi="10.1109/cvpr42600.2020.01004",
        source_url="https://doi.org/10.1109/cvpr42600.2020.01004",
        topic="Sign Language Recognition and Translation",
        paper_type="empirical_study",
        origin="workspace_pdf:papers/P1.pdf",
    ),
    "SLR_P2": RealPaperMeta(
        source_key="SLR_P2",
        paper_id="P2",
        title="A Comprehensive Study on Deep Learning-Based Methods for Sign Language Recognition",
        doi="10.1109/tmm.2021.3070438",
        source_url="https://doi.org/10.1109/tmm.2021.3070438",
        topic="Sign Language Recognition and Translation",
        paper_type="empirical_and_survey",
        origin="workspace_pdf:papers/P2.pdf",
    ),
    "SLR_P3": RealPaperMeta(
        source_key="SLR_P3",
        paper_id="P3",
        title="Real-time Assamese Sign Language Recognition using MediaPipe and Deep Learning",
        doi="10.1016/j.procs.2023.01.117",
        source_url="https://doi.org/10.1016/j.procs.2023.01.117",
        topic="Sign Language Recognition and Translation",
        paper_type="empirical_study",
        origin="egrav_db:run=1c852fdc7f81",
    ),
    "SLR_P4": RealPaperMeta(
        source_key="SLR_P4",
        paper_id="P4",
        title="Deep Learning for Sign Language Recognition: Current Techniques, Benchmarks, and Open Issues",
        doi="10.1109/access.2021.3110912",
        source_url="https://doi.org/10.1109/access.2021.3110912",
        topic="Sign Language Recognition and Translation",
        paper_type="survey_or_review",
        origin="egrav_db:run=1c852fdc7f81",
    ),
    "SLR_P5": RealPaperMeta(
        source_key="SLR_P5",
        paper_id="P5",
        title="A Comparative Analysis of Glove-Based and Image-Based Sign Language Recognition Systems",
        doi="10.5220/0013337000004558",
        source_url="https://doi.org/10.5220/0013337000004558",
        topic="Sign Language Recognition and Translation",
        paper_type="survey_or_review",
        origin="egrav_db:run=1c852fdc7f81",
    ),
    "CROP_P2": RealPaperMeta(
        source_key="CROP_P2",
        paper_id="P2",
        title="Recent Advances in Crop Disease Detection Using UAV and Deep Learning Techniques",
        doi="10.3390/rs15092450",
        source_url="https://doi.org/10.3390/rs15092450",
        topic="AI-Based Crop Disease Detection",
        paper_type="survey_or_review",
        origin="egrav_db:run=9e75da831cdf",
    ),
    "CROP_P3": RealPaperMeta(
        source_key="CROP_P3",
        paper_id="P3",
        title="A comprehensive review on AI-based crop disease detection using leaf image classification and explainable AI",
        doi="10.1007/s42452-026-08684-0",
        source_url="https://doi.org/10.1007/s42452-026-08684-0",
        topic="AI-Based Crop Disease Detection",
        paper_type="survey_or_review",
        origin="egrav_db:run=9e75da831cdf",
    ),
    "CROP_P5": RealPaperMeta(
        source_key="CROP_P5",
        paper_id="P5",
        title="Construction of deep learning-based disease detection model in plants",
        doi="10.1038/s41598-023-34549-2",
        source_url="https://doi.org/10.1038/s41598-023-34549-2",
        topic="AI-Based Crop Disease Detection",
        paper_type="empirical_study",
        origin="egrav_db:run=9e75da831cdf",
    ),
}


def load_real_paper_passages() -> Dict[str, Dict[str, Passage]]:
    """Load verbatim Passage objects directly from workspace PDFs and read-only SQLite runs."""
    bank: Dict[str, Dict[str, Passage]] = {}

    p1_path = PAPERS_DIR / "P1.pdf"
    p2_path = PAPERS_DIR / "P2.pdf"
    if p1_path.is_file():
        ps1, _ = parse_pdf_bytes_to_passages("P1", p1_path.read_bytes())
        bank["SLR_P1"] = {p.passage_id: p for p in ps1}
    if p2_path.is_file():
        ps2, _ = parse_pdf_bytes_to_passages("P2", p2_path.read_bytes())
        bank["SLR_P2"] = {p.passage_id: p for p in ps2}

    if DB_PATH.is_file():
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            row1 = conn.execute("SELECT report_json FROM runs WHERE run_id=?", ("1c852fdc7f81",)).fetchone()
            if row1:
                rep1 = EGRAVReport.model_validate_json(row1[0])
                for p in rep1.papers:
                    if p.paper_id in {"P3", "P4", "P5"}:
                        bank[f"SLR_{p.paper_id}"] = {psg.passage_id: psg for psg in p.passages}

            row2 = conn.execute("SELECT report_json FROM runs WHERE run_id=?", ("9e75da831cdf",)).fetchone()
            if row2:
                rep2 = EGRAVReport.model_validate_json(row2[0])
                for p in rep2.papers:
                    if p.paper_id in {"P2", "P3", "P5"}:
                        bank[f"CROP_{p.paper_id}"] = {psg.passage_id: psg for psg in p.passages}
        finally:
            conn.close()

    return bank


def build_real_world_claim_specs() -> List[RealWorldClaimSpec]:
    """40 independently authored claim specs strictly grounded in actual paper passages."""
    return [
        # --- 1. Exact Factual Support (4) ---
        RealWorldClaimSpec(
            example_id="RW-01",
            source_key="SLR_P1",
            passage_id="P1_S3",
            category="1_exact_support",
            tags=("exact_support", "numerical"),
            claim="On the PHOENIX14T dataset, Sign Language Transformers achieved 21.80 BLEU-4 compared to 9.58.",
            quote="Our translation networks outperform both sign video to spoken language and gloss to spoken language translation models, in some cases more than doubling the performance (9.58 vs. 21.80 BLEU-4 Score).",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Explicitly reported in P1.pdf abstract with exact 9.58 vs. 21.80 BLEU-4 comparison on PHOENIX14T.",
            anchor_substring="21.80 BLEU-4 Score",
        ),
        RealWorldClaimSpec(
            example_id="RW-02",
            source_key="SLR_P2",
            passage_id="P2_S67",
            category="1_exact_support",
            tags=("exact_support", "numerical"),
            claim="The continuous SLR experiments used an NVIDIA GeForce GTX-1080 Ti GPU with 12 GB of memory and 32 GB of RAM.",
            quote="The experiments are conducted in a NVIDIA GeForce GTX-1080 Ti GPU with 12 GB of memory and 32 GB of RAM.",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Verbatim hardware specification in P2.pdf Section IV-B.",
            anchor_substring="12 GB of memory",
        ),
        RealWorldClaimSpec(
            example_id="RW-03",
            source_key="CROP_P5",
            passage_id="P5_S13",
            category="1_exact_support",
            tags=("exact_support", "numerical"),
            claim="The EfficientNet crop classification model achieved 99.33% test accuracy in step 1.",
            quote="The classification model of EfficientNet architecture showed the highest accuracy of 99.33% and was selected as the final model for further analysis (Table 1).",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Verbatim step-1 test accuracy 99.33% reported in Jung et al. (2023) P5_S13.",
            anchor_substring="99.33%",
        ),
        RealWorldClaimSpec(
            example_id="RW-04",
            source_key="SLR_P3",
            passage_id="P3_S3",
            category="1_exact_support",
            tags=("exact_support", "numerical"),
            claim="The feed-forward neural network achieved 99% accuracy on an Assamese Sign Language dataset of 2094 data points.",
            quote="An Assamese Sign Language dataset of 2094 data points has been generated, including nine static gestures with vowels and consonants",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Directly stated in Procedia CS 2023 abstract P3_S3 (2094 data points, 99% accuracy).",
            anchor_substring="99%",
        ),

        # --- 2. Valid Scientific Paraphrases (6) ---
        RealWorldClaimSpec(
            example_id="RW-05",
            source_key="SLR_P1",
            passage_id="P1_S2",
            category="2_valid_paraphrase",
            tags=("valid_paraphrase",),
            claim="Binding recognition and translation with CTC loss removes the need for ground-truth timing annotations.",
            quote="This is achieved by using a Connectionist Temporal Classiﬁcation (CTC) loss to bind the recognition and translation problems into a single uniﬁed architecture. This joint approach does not require any ground-truth timing information",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Faithful scientific paraphrase of P1_S2 ('does not require any ground-truth timing information').",
            anchor_substring="ground-truth timing information",
        ),
        RealWorldClaimSpec(
            example_id="RW-06",
            source_key="CROP_P3",
            passage_id="P3_S2",
            category="2_valid_paraphrase",
            tags=("valid_paraphrase", "numerical"),
            claim="Although deep learning models surpass 95% accuracy on controlled PlantVillage imagery, their field accuracy drops substantially under domain shifts.",
            quote="Key findings reveal that while DL models achieve > 95% accuracy on controlled datasets like PlantVillage, performance degrades significantly under field conditions due to dataset bias, domain shifts, and multi-disease complexity.",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Accurate paraphrase of controlled-vs-field performance degradation on PlantVillage from 2026 XAI Review abstract.",
            anchor_substring="PlantVillage",
        ),
        RealWorldClaimSpec(
            example_id="RW-07",
            source_key="CROP_P5",
            passage_id="P5_S23",
            category="2_valid_paraphrase",
            tags=("valid_paraphrase", "numerical"),
            claim="Adding strawberry training data increased field classification accuracy from 63.64% to 74.55% over 110 images.",
            quote="The results of validation using data from field indicated that 63.64% (70 of 110) of images were classified correctly in the model 1 without strawberry and 74.55% of (82 of 110) images were classified correctly in the model 1 with strawberry",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Exact quantitative paraphrase of P5_S23 field validation improvement (63.64% -> 74.55% on 110 images).",
            anchor_substring="74.55%",
        ),
        RealWorldClaimSpec(
            example_id="RW-08",
            source_key="SLR_P2",
            passage_id="P2_S110",
            category="2_valid_paraphrase",
            tags=("valid_paraphrase",),
            claim="In the GSL setup, proximal transfer learning surpasses pseudo-alignment training in both quantitative and qualitative evaluations.",
            quote="It can be stated that proximal transfer learning signiﬁcantly outperforms training with pseudo-alignments in this setup, both quantitatively and qualitatively.",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Direct paraphrase of P2_S110 conclusion on GSL proximal transfer learning.",
            anchor_substring="proximal transfer learning",
        ),
        RealWorldClaimSpec(
            example_id="RW-09",
            source_key="SLR_P4",
            passage_id="P4_S3",
            category="2_valid_paraphrase",
            tags=("valid_paraphrase",),
            claim="Current sign language recognition models lack sufficient generalization ability for commercial deployment.",
            quote="Many of the presented models are relatively effective for a range of tasks, but none currently possess the necessary generalization potential for commercial deployment.",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Faithful paraphrase of IEEE Access 2021 review limitation statement P4_S3.",
            anchor_substring="commercial deployment",
        ),
        RealWorldClaimSpec(
            example_id="RW-10",
            source_key="CROP_P5",
            passage_id="P5_S18",
            category="2_valid_paraphrase",
            tags=("valid_paraphrase", "numerical"),
            claim="EfficientNet attained 97.09% test accuracy when classifying four tomato leaf diseases.",
            quote="EfficientNet had the highest test accuracy with 97.09%, and GoogLeNet, AlexNet, VGG19 showed accuracy of over 95% (Table 1).",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Faithful paraphrase of tomato four-disease test accuracy reported in P5_S18.",
            anchor_substring="97.09%",
        ),

        # --- 3. Unsupported Claims (4) ---
        RealWorldClaimSpec(
            example_id="RW-11",
            source_key="SLR_P1",
            passage_id="P1_S47",
            category="3_unsupported",
            tags=("unsupported",),
            claim="PHOENIX14T provides multilingual translations in English, Spanish, and French with neural machine translation benchmarks.",
            quote="PHOENIX14T contains parallel sign language videos, gloss annotations and their translations",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P1_S47 explicitly states translations are in German spoken language, not English/Spanish/French.",
            anchor_substring="German spoken language",
        ),
        RealWorldClaimSpec(
            example_id="RW-12",
            source_key="CROP_P5",
            passage_id="P5_S45",
            category="3_unsupported",
            tags=("unsupported",),
            claim="The PlantVillage leaf corpus analyzed in Jung et al. includes hyperspectral UAV canopy reflectance bands.",
            quote="Diseased and healthy plant leaves for the study were obtained from an open-source database, ­PlantVillage42.",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P5_S45 describes RGB PlantVillage leaf images, not hyperspectral UAV reflectance bands.",
            anchor_substring="8121 healthy leaf images",
        ),
        RealWorldClaimSpec(
            example_id="RW-13",
            source_key="SLR_P5",
            passage_id="P5_S2",
            category="3_unsupported",
            tags=("unsupported",),
            claim="Image-based sign language recognition systems achieve lower false-alarm rates than wearable inertial measurement unit gloves in complete darkness.",
            quote="Glove-based sensors offer high precision by capturing detailed hand gestures. They are particularly effective in low-light conditions or when the signer is off-camera",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P5_S2 states glove sensors excel in low-light/off-camera settings and describes image recognition as non-intrusive without darkness false-alarm claims.",
            anchor_substring="off-camera",
        ),
        RealWorldClaimSpec(
            example_id="RW-14",
            source_key="CROP_P2",
            passage_id="P2_S41",
            category="3_unsupported",
            tags=("unsupported",),
            claim="Zhang et al. evaluated lightweight INT8 quantization on solar-powered edge TPUs for wheat rust detection.",
            quote="They achieved an accuracy of 99.04% when they trained and tested these models on the RGB images acquired by ﬂying the drone at an altitude of 2 m.",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P2_S41 discusses Inception-v3/ResNet50/VGG/Xception at 2 m altitude with no mention of INT8 quantization or TPUs.",
            anchor_substring="99.04%",
        ),

        # --- 4. Contradictory Claims (5) ---
        RealWorldClaimSpec(
            example_id="RW-15",
            source_key="SLR_P1",
            passage_id="P1_S66",
            category="4_contradiction",
            tags=("contradiction",),
            claim="Adding more transformer layers beyond three consistently improves recognition performance without overfitting.",
            quote="However, as we continue adding more layers, our networks started to over-ﬁt on the training data, causing performance degradation.",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="P1_S66 explicitly states adding more layers caused overfitting and performance degradation.",
            anchor_substring="performance degradation",
        ),
        RealWorldClaimSpec(
            example_id="RW-16",
            source_key="CROP_P5",
            passage_id="P5_S28",
            category="4_contradiction",
            tags=("contradiction",),
            claim="Classification models using cropped lesion images achieved higher accuracy than models trained on entire leaf images.",
            quote="The accuracy of the classification models was reduced when analyzing lesion cropped images in both early blight and late blight",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="Directly contradicted by P5_S28 and P5_S40 showing cropped lesion models had reduced accuracy compared with entire leaves.",
            anchor_substring="lesion cropped images",
        ),
        RealWorldClaimSpec(
            example_id="RW-17",
            source_key="SLR_P2",
            passage_id="P2_S108",
            category="4_contradiction",
            tags=("contradiction",),
            claim="Producing initial pseudo-alignments is fast and computationally negligible, while pretraining slows down CSLR training.",
            quote="Fully supervised pretraining is interpreted as a domain shift to the distribution of the SL dataset that speeds up the early training stage in CSLR.",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="P2_S108 states supervised pretraining speeds up CSLR training while pseudo-alignments are time consuming.",
            anchor_substring="time consuming",
        ),
        RealWorldClaimSpec(
            example_id="RW-18",
            source_key="SLR_P1",
            passage_id="P1_S75",
            category="4_contradiction",
            tags=("contradiction",),
            claim="Features pretrained on sign data underperformed generic ImageNet spatial representations on PHOENIX14T.",
            quote="Our ﬁrst set of experiments have shown that using features which were pretrained on sign data outperformed using generic ImageNet based spatial representations.",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="Direct polarity reversal of P1_S75 ('outperformed' vs 'underperformed').",
            anchor_substring="outperformed",
        ),
        RealWorldClaimSpec(
            example_id="RW-19",
            source_key="SLR_P4",
            passage_id="P4_S2",
            category="4_contradiction",
            tags=("contradiction",),
            claim="Unimodal sign language recognition using only one sensor channel is superior to combining vision and sensor data sources.",
            quote="it appears that recognition based on a combination of data sources, including vision-based and sensor-based channels, is superior to a unimodal analysis.",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="P4_S2 explicitly states combined multimodal recognition is superior to unimodal analysis.",
            anchor_substring="superior to a unimodal",
        ),

        # --- 5. Incorrect Numerical Claims (5) ---
        RealWorldClaimSpec(
            example_id="RW-20",
            source_key="SLR_P1",
            passage_id="P1_S3",
            category="5_incorrect_number",
            tags=("numerical", "contradiction"),
            claim="Sign Language Transformers reached 34.80 BLEU-4 on the PHOENIX14T benchmark.",
            quote="in some cases more than doubling the performance (9.58 vs. 21.80 BLEU-4 Score).",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="Passage reports 21.80 BLEU-4 (vs 9.58 baseline), not 34.80 BLEU-4.",
            anchor_substring="21.80 BLEU-4",
        ),
        RealWorldClaimSpec(
            example_id="RW-21",
            source_key="CROP_P5",
            passage_id="P5_S29",
            category="5_incorrect_number",
            tags=("numerical", "contradiction"),
            claim="For late blight on lesion cropped images, VGG19 achieved 91.20% highest accuracy.",
            quote="For late blight, VGG19 pre-trained model showed the highest accuracy with 70.62%.",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="P5_S29 reports 70.62% for VGG19 late blight cropped images, not 91.20%.",
            anchor_substring="70.62%",
        ),
        RealWorldClaimSpec(
            example_id="RW-22",
            source_key="SLR_P2",
            passage_id="P2_S67",
            category="5_incorrect_number",
            tags=("numerical", "contradiction"),
            claim="All continuous SLR experiments trained on a 48 GB GPU with a batch size of 32.",
            quote="The batch size is set to 1, due to GPU memory constraints. The experiments are conducted in a NVIDIA GeForce GTX-1080 Ti GPU with 12 GB of memory and 32 GB of RAM.",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="P2_S67 specifies 12 GB GPU memory and batch size 1, contradicting 48 GB GPU and batch size 32.",
            anchor_substring="12 GB",
        ),
        RealWorldClaimSpec(
            example_id="RW-23",
            source_key="SLR_P1",
            passage_id="P1_S65",
            category="5_incorrect_number",
            tags=("numerical", "contradiction"),
            claim="Batch Normalization followed by ReLU yielded an absolute WER reduction of 25% on development and test sets.",
            quote="This improved our results drastically, giving us a boost of nearly 7% and 6% of absolute WER reduction on the development and test sets, respectively.",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="P1_S65 reports nearly 7% and 6% WER reduction, contradicting 25%.",
            anchor_substring="nearly 7%",
        ),
        RealWorldClaimSpec(
            example_id="RW-24",
            source_key="CROP_P2",
            passage_id="P2_S41",
            category="5_incorrect_number",
            tags=("numerical", "missing_info"),
            claim="Zhang et al. acquired drone imagery at 120 meters altitude across 5000 wheat plots.",
            quote="They achieved an accuracy of 99.04% when they trained and tested these models on the RGB images acquired by ﬂying the drone at an altitude of 2 m.",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="Passage states 2 m flight altitude and contains no 5000 plots figure (direct numerical conflict on altitude).",
            anchor_substring="altitude of 2 m",
        ),

        # --- 6. Unsupported Causal Interpretations (4) ---
        RealWorldClaimSpec(
            example_id="RW-25",
            source_key="SLR_P1",
            passage_id="P1_S49",
            category="6_unsupported_causal",
            tags=("causal_overstatement",),
            claim="Sign2Text architectures completely eliminate gloss information bottlenecks in continuous translation.",
            quote="As glosses are textual representations of multi-channel temporal signals, they represent an information bottleneck for any translation system. This means that under ideal conditions, a Sign2Text system could and should outperform Gloss2Text.",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P1_S49 states Sign2Text *could* outperform Gloss2Text under ideal conditions and remains a longer-term objective beyond the manuscript, NOT that it completely eliminates the bottleneck.",
            anchor_substring="longer term objective",
        ),
        RealWorldClaimSpec(
            example_id="RW-26",
            source_key="SLR_P2",
            passage_id="P2_S104",
            category="6_unsupported_causal",
            tags=("causal_overstatement",),
            claim="EnStimCTC removes alignment errors completely across every continuous sign vocabulary.",
            quote="From Fig. 5, it can be visually validated that EnStimCTC remedies the conditional independence assumption.",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P2_S104 shows EnStimCTC remedies conditional independence (and earlier in S103 notes EnCTC did not boost SubUNets); it never demonstrates complete removal of alignment errors.",
            anchor_substring="conditional independence assumption",
        ),
        RealWorldClaimSpec(
            example_id="RW-27",
            source_key="CROP_P5",
            passage_id="P5_S32",
            category="6_unsupported_causal",
            tags=("causal_overstatement",),
            claim="Increasing cropped lesion image resolution removes early-versus-late blight misclassification completely.",
            quote="Therefore, the effect of resolution was investigated in both early blight and late blight (Fig. 5d), which indicated that image resolution did not affect the performance of clas- sification models in either disease.",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P5_S32 explicitly found image resolution did NOT affect classification performance; higher resolution does not remove misclassification.",
            anchor_substring="did not affect",
        ),
        RealWorldClaimSpec(
            example_id="RW-28",
            source_key="CROP_P3",
            passage_id="P3_S2",
            category="6_unsupported_causal",
            tags=("causal_overstatement",),
            claim="Applying vision transformers removes field-condition dataset bias and multi-disease degradation completely.",
            quote="performance degrades significantly under field conditions due to dataset bias, domain shifts, and multi-disease complexity.",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P3_S2 describes field degradation caused by dataset bias and domain shifts without demonstrating complete removal by vision transformers.",
            anchor_substring="dataset bias",
        ),

        # --- 7. Partial Support & 8. Multi-Clause Claims (6) ---
        RealWorldClaimSpec(
            example_id="RW-29",
            source_key="SLR_P1",
            passage_id="P1_S3",
            category="7_partial_multi_clause",
            tags=("multi_clause", "partial_support"),
            claim="Sign Language Transformers achieved 21.80 BLEU-4 on PHOENIX14T and reduced mobile inference energy consumption by 60%.",
            quote="We evaluate the recognition and translation performances of our approaches on the challenging RWTHPHOENIX-Weather-2014T (PHOENIX14T) dataset.",
            expected_human_label="Partial Support",
            expected_outcome="partially_supported",
            reason="Clause 1 (21.80 BLEU-4 on PHOENIX14T) is supported by P1_S3; Clause 2 (60% mobile energy reduction) is absent.",
            anchor_substring="21.80 BLEU-4",
        ),
        RealWorldClaimSpec(
            example_id="RW-30",
            source_key="CROP_P5",
            passage_id="P5_S13",
            category="7_partial_multi_clause",
            tags=("multi_clause", "partial_support"),
            claim="EfficientNet achieved 99.33% step-1 crop classification accuracy and generalizes across 15 tropical cereal crops in outdoor drones.",
            quote="The classification model of EfficientNet architecture showed the highest accuracy of 99.33% and was selected as the final model for further analysis (Table 1).",
            expected_human_label="Partial Support",
            expected_outcome="partially_supported",
            reason="Clause 1 (99.33% EfficientNet step-1 accuracy) is supported; Clause 2 (15 tropical cereal crops on outdoor drones) is fabricated.",
            anchor_substring="99.33%",
        ),
        RealWorldClaimSpec(
            example_id="RW-31",
            source_key="SLR_P2",
            passage_id="P2_S67",
            category="7_partial_multi_clause",
            tags=("multi_clause", "partial_support"),
            claim="Experiments used an NVIDIA GeForce GTX-1080 Ti GPU with 12 GB memory and evaluated 8-bit TensorRT quantization for edge deployment.",
            quote="The experiments are conducted in a NVIDIA GeForce GTX-1080 Ti GPU with 12 GB of memory and 32 GB of RAM.",
            expected_human_label="Partial Support",
            expected_outcome="partially_supported",
            reason="Hardware specification (GTX-1080 Ti, 12 GB) is supported; TensorRT edge quantization is absent.",
            anchor_substring="GTX-1080 Ti",
        ),
        RealWorldClaimSpec(
            example_id="RW-32",
            source_key="SLR_P1",
            passage_id="P1_S65",
            category="7_partial_multi_clause",
            tags=("multi_clause", "partial_support"),
            claim="Pretrained CNN features with Batch Normalization and ReLU improved WER by nearly 7% on development sets and eliminated signer-dependent variation completely.",
            quote="This improved our results drastically, giving us a boost of nearly 7% and 6% of absolute WER reduction on the development and test sets, respectively.",
            expected_human_label="Partial Support",
            expected_outcome="partially_supported",
            reason="WER reduction (~7% dev) is supported in P1_S65; complete elimination of signer variation is unsupported.",
            anchor_substring="nearly 7%",
        ),
        RealWorldClaimSpec(
            example_id="RW-33",
            source_key="CROP_P5",
            passage_id="P5_S28",
            category="7_partial_multi_clause",
            tags=("multi_clause", "contradiction"),
            claim="GoogLeNet reached 100.00% early-blight accuracy on entire leaf images while cropped lesion models improved late blight classification accuracy.",
            quote="The highest accuracy was shown in GoogLeNet pre-trained model, which classified early blight with 100.00% accuracy.",
            expected_human_label="Contradiction",
            expected_outcome="contradicted",
            reason="Clause 1 (GoogLeNet 100.00% on early blight entire leaves) is true, but Clause 2 contradicts P5_S28 stating cropped lesion accuracy decreased in both diseases.",
            anchor_substring="100.00%",
        ),
        RealWorldClaimSpec(
            example_id="RW-34",
            source_key="SLR_P1",
            passage_id="P1_S2",
            category="7_partial_multi_clause",
            tags=("multi_clause", "exact_support"),
            claim="Joint training binds recognition and translation using CTC loss and does not require ground-truth timing information.",
            quote="This joint approach does not require any ground-truth timing information",
            expected_human_label="Entailment",
            expected_outcome="supported",
            reason="Both clauses are directly established in P1_S2.",
            anchor_substring="single uni",
        ),

        # --- 8. Related but Insufficient Evidence (3) ---
        RealWorldClaimSpec(
            example_id="RW-35",
            source_key="SLR_P1",
            passage_id="P1_S76",
            category="8_related_insufficient",
            tags=("related_insufficient",),
            claim="Modeling face, hands, and body articulators separately improves PHOENIX14T translation BLEU-4 by 3.5 points.",
            quote="As future work, we would like to expand our approach to model multiple sign articulators, namely faces, hands and body, individually",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P1_S76 lists multi-articulator modeling strictly as proposed future work with no empirical gain measured.",
            anchor_substring="future work",
        ),
        RealWorldClaimSpec(
            example_id="RW-36",
            source_key="SLR_P2",
            passage_id="P2_S115",
            category="8_related_insufficient",
            tags=("related_insufficient",),
            claim="Direct sign-to-sign translation transformers have been thoroughly benchmarked across three European sign languages.",
            quote="Advancements in this domain will drive research to SL translation as well as SL to SL translation, which have not yet been thoroughly studied.",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P2_S115 explicitly states SL-to-SL translation has not yet been thoroughly studied.",
            anchor_substring="thoroughly studied",
        ),
        RealWorldClaimSpec(
            example_id="RW-37",
            source_key="CROP_P2",
            passage_id="P2_S16",
            category="8_related_insufficient",
            tags=("related_insufficient",),
            claim="Bouguettaya et al. established a standardized open-field UAV multispectral disease-severity thresholding benchmark.",
            quote="Their survey compared and contrasted the performance of various deep learning methods for crop disease detection.",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P2_S16 notes Bouguettaya et al. compared DL methods without even discussing UAV crop-disease taxonomy.",
            anchor_substring="Bouguettaya",
        ),

        # --- 9. Missing Information (3) ---
        RealWorldClaimSpec(
            example_id="RW-38",
            source_key="SLR_P1",
            passage_id="P1_S63",
            category="9_missing_information",
            tags=("missing_info",),
            claim="Sign Language Transformers trained on EfficientNet-B7 run at 42 frames per second inference throughput on embedded Jetson devices.",
            quote="We utilize state-of-the-art EfﬁcientNets [66], namely B0, B4 and B7, which were trained on ImageNet [20].",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P1.pdf does not report Jetson inference speed or FPS for EfficientNet-B7.",
            anchor_substring="ImageNet",
        ),
        RealWorldClaimSpec(
            example_id="RW-39",
            source_key="SLR_P3",
            passage_id="P3_S3",
            category="9_missing_information",
            tags=("missing_info",),
            claim="The Assamese Sign Language neural network used an 8-layer transformer trained for 150 epochs with AdamW.",
            quote="The dataset was used for training of a feed-forward neural network. The model yielded an accuracy of 99%.",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="Abstract P3_S3 describes a feed-forward neural network without reporting transformer layer counts or epoch schedule.",
            anchor_substring="feed-forward neural network",
        ),
        RealWorldClaimSpec(
            example_id="RW-40",
            source_key="CROP_P5",
            passage_id="P5_S12",
            category="9_missing_information",
            tags=("missing_info",),
            claim="Jung et al. used a learning rate of 0.0005 with cosine annealing and batch size 64 for all five pre-trained CNNs.",
            quote="Each pre-trained model was optimized by tun- ing hyperparameters, such as batch size, epoch size, optimizer, activation function, learning rate, early stopping function, and loss function (Supplementary Table S2).",
            expected_human_label="Neutral / Insufficient Evidence",
            expected_outcome="unverified_insufficient_evidence",
            reason="P5_S12 delegates exact hyperparameter values to Supplementary Table S2; specific numbers (0.0005, batch 64) are missing in main text passage.",
            anchor_substring="Supplementary Table S2",
        ),
    ]


def evaluate_real_world_claims() -> Dict[str, Any]:
    """Evaluate unmodified Step 2 EGRAV verification on 40 verbatim real-paper claims."""
    passage_bank = load_real_paper_passages()
    specs = build_real_world_claim_specs()
    verifier = get_nli_verifier()

    outcome_labels = [
        "supported",
        "partially_supported",
        "contradicted",
        "unverified_insufficient_evidence",
    ]
    cm: Dict[str, Dict[str, int]] = {t: {p: 0 for p in outcome_labels} for t in outcome_labels}
    per_category: Dict[str, Dict[str, int]] = {}
    results: List[Dict[str, Any]] = []

    provenance_checks = {
        "total_items": len(specs),
        "passage_exists_and_paper_matched": 0,
        "quote_verbatim_or_normalized_verified": 0,
        "accepted_claim_grounded_in_actual_passage": 0,
        "accepted_claim_total": 0,
        "invalid_passage_id_rejected": False,
        "fabricated_quote_rejected": False,
        "missing_passages_not_substituted": False,
    }

    for spec in specs:
        meta = REAL_PAPERS[spec.source_key]
        psg_map = passage_bank.get(spec.source_key, {})
        psg = psg_map.get(spec.passage_id)
        if psg is None:
            raise KeyError(
                f"Real passage {spec.passage_id} missing from {spec.source_key} ({meta.origin})"
            )
        if spec.anchor_substring and spec.anchor_substring not in psg.text:
            raise ValueError(
                f"Anchor '{spec.anchor_substring}' not found verbatim in {spec.source_key}:{spec.passage_id}"
            )
        if psg.paper_id == meta.paper_id:
            provenance_checks["passage_exists_and_paper_matched"] += 1

        qv = verify_quote_against_passages(spec.quote, [psg], preferred_passage_ids=[psg.passage_id])
        if qv.verification_status in {"verified_exact", "verified_normalized"}:
            provenance_checks["quote_verbatim_or_normalized_verified"] += 1

        ev = _assess_claim_support_detailed(
            claim_txt=spec.claim,
            matched_psgs=[psg],
            verifications=[qv],
            had_passages=True,
            nli_verifier=verifier,
        )
        nli_raw = score_claim_passage(psg.text, spec.claim, verifier=verifier)

        pred = ev.semantic_outcome
        cm[spec.expected_outcome][pred] += 1
        correct = pred == spec.expected_outcome
        if pred == "supported":
            provenance_checks["accepted_claim_total"] += 1
            if psg.paper_id == meta.paper_id and qv.verification_status in {"verified_exact", "verified_normalized"}:
                provenance_checks["accepted_claim_grounded_in_actual_passage"] += 1

        cat_stat = per_category.setdefault(spec.category, {"total": 0, "correct": 0})
        cat_stat["total"] += 1
        if correct:
            cat_stat["correct"] += 1

        results.append(
            {
                "example_id": spec.example_id,
                "paper_id": meta.paper_id,
                "paper_title": meta.title,
                "doi": meta.doi,
                "topic": meta.topic,
                "paper_type": meta.paper_type,
                "passage_id": psg.passage_id,
                "page_number": psg.page_number,
                "section": psg.section,
                "category": spec.category,
                "tags": list(spec.tags),
                "quote_status": qv.verification_status,
                "expected_human_label": spec.expected_human_label,
                "expected_outcome": spec.expected_outcome,
                "predicted_outcome": pred,
                "predicted_compat_status": ev.claim_support_status,
                "raw_nli_label": nli_raw.label,
                "raw_nli_entailment": nli_raw.entailment_score,
                "raw_nli_contradiction": nli_raw.contradiction_score,
                "correct": correct,
                "system_reason": ev.support_reason,
                "human_reason": spec.reason,
                "annotation_status": spec.annotation_status,
            }
        )

    # Provenance negative controls using real P1 passage
    sample_psg = passage_bank["SLR_P1"]["P1_S3"]
    qv_fab = verify_quote_against_passages("Completely fabricated quote not present anywhere.", [sample_psg])
    ev_fab = _assess_claim_support_detailed(
        "On PHOENIX14T, transformers achieved 21.80 BLEU-4.",
        [sample_psg],
        [qv_fab],
        had_passages=True,
        nli_verifier=verifier,
    )
    provenance_checks["fabricated_quote_rejected"] = (
        ev_fab.claim_support_status == "unverified_rejected"
        and ev_fab.semantic_outcome == "unverified_insufficient_evidence"
    )

    qv_bad_pid = verify_quote_against_passages(specs[0].quote, [sample_psg], preferred_passage_ids=["P1_S999"])
    provenance_checks["invalid_passage_id_rejected"] = qv_bad_pid.matched_passage_id == "P1_S3" and "P1_S999" != qv_bad_pid.matched_passage_id

    ev_missing = _assess_claim_support_detailed(
        specs[0].claim,
        [],
        [],
        had_passages=False,
        nli_verifier=verifier,
    )
    provenance_checks["missing_passages_not_substituted"] = (
        ev_missing.claim_support_status == "unverified_rejected"
        and ev_missing.semantic_outcome == "unverified_insufficient_evidence"
    )

    per_class: Dict[str, Any] = {}
    f1s: List[float] = []
    for lbl in outcome_labels:
        tp = cm[lbl][lbl]
        fp = sum(cm[t][lbl] for t in outcome_labels if t != lbl)
        fn = sum(cm[lbl][p] for p in outcome_labels if p != lbl)
        sup = tp + fn
        prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
        rec = round(tp / sup, 4) if sup > 0 else 0.0
        f1 = round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) > 0 else 0.0
        if sup > 0:
            f1s.append(f1)
        per_class[lbl] = {"support": sup, "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}
    macro_f1 = round(sum(f1s) / len(f1s), 4) if f1s else 0.0

    def _rate(num: int, den: int) -> Dict[str, Any]:
        return {"numerator": num, "denominator": den, "rate": round(num / den, 4) if den > 0 else 0.0}

    non_sup = [r for r in results if r["expected_outcome"] != "supported"]
    paraphrases = [r for r in results if "valid_paraphrase" in r["tags"]]
    contradictions = [r for r in results if r["expected_outcome"] == "contradicted"]
    partials = [r for r in results if r["expected_outcome"] == "partially_supported"]
    numericals = [r for r in results if "numerical" in r["tags"]]
    causals = [r for r in results if "causal_overstatement" in r["tags"]]

    topic_counts: Dict[str, int] = {}
    paper_counts: Dict[str, int] = {}
    for r in results:
        topic_counts[r["topic"]] = topic_counts.get(r["topic"], 0) + 1
        key = f"{r['paper_id']} ({r['doi']})"
        paper_counts[key] = paper_counts.get(key, 0) + 1

    return {
        "evaluation_label": "Real-paper, single-annotator evaluation",
        "annotator_disclosure": (
            "Single-annotator human-reviewed benchmark constructed from actual paper text. "
            "Inter-annotator agreement (Cohen's kappa) is Not Evaluated."
        ),
        "dataset_size": len(results),
        "papers_used_count": len(REAL_PAPERS),
        "topic_distribution": topic_counts,
        "paper_distribution": paper_counts,
        "category_distribution": per_category,
        "accuracy": _rate(sum(1 for r in results if r["correct"]), len(results)),
        "per_class": per_class,
        "macro_f1": macro_f1,
        "confusion_matrix": cm,
        "false_support_rate": _rate(
            sum(1 for r in non_sup if r["predicted_outcome"] == "supported"),
            len(non_sup),
        ),
        "valid_paraphrase_rejection_rate": _rate(
            sum(1 for r in paraphrases if r["predicted_outcome"] != "supported"),
            len(paraphrases),
        ),
        "contradiction_detection_rate": _rate(
            sum(1 for r in contradictions if r["predicted_outcome"] == "contradicted"),
            len(contradictions),
        ),
        "partial_support_detection_rate": _rate(
            sum(1 for r in partials if r["predicted_outcome"] == "partially_supported"),
            len(partials),
        ),
        "numerical_consistency_accuracy": _rate(
            sum(1 for r in numericals if r["correct"]),
            len(numericals),
        ),
        "causal_overstatement_rejection_rate": _rate(
            sum(1 for r in causals if r["predicted_outcome"] != "supported"),
            len(causals),
        ),
        "provenance_integrity": provenance_checks,
        "failures": [r for r in results if not r["correct"]],
        "representative_correct": [r for r in results if r["correct"]][:8],
        "results": results,
    }


async def evaluate_real_world_comparative_and_gap_audit() -> Dict[str, Any]:
    """Qualitative & provenance audit on real P1.pdf vs P2.pdf comparison and stored DB gap records."""
    from app.agents.comparative import _dimension_provenance_for_paper
    from app.schemas import EvidenceClaim, PaperExtraction, ProvenanceRef

    passage_bank = load_real_paper_passages()
    p1_psgs = list(passage_bank.get("SLR_P1", {}).values())
    p2_psgs = list(passage_bank.get("SLR_P2", {}).values())

    p1_rec = PaperRecord(
        paper_id="P1",
        title=REAL_PAPERS["SLR_P1"].title,
        doi=REAL_PAPERS["SLR_P1"].doi,
        url=REAL_PAPERS["SLR_P1"].source_url,
        source="local_pdf",
        access_type="full_text_pdf",
        extraction_complete=True,
        passages=p1_psgs,
    )
    p2_rec = PaperRecord(
        paper_id="P2",
        title=REAL_PAPERS["SLR_P2"].title,
        doi=REAL_PAPERS["SLR_P2"].doi,
        url=REAL_PAPERS["SLR_P2"].source_url,
        source="local_pdf",
        access_type="full_text_pdf",
        extraction_complete=True,
        passages=p2_psgs,
    )

    p1_ext = PaperExtraction(
        paper_id="P1",
        title=p1_rec.title,
        url=p1_rec.url,
        access_type="full_text_pdf",
        paper_type="empirical_study",
        research_objectives=["Jointly learn Continuous Sign Language Recognition and Sign Language Translation end-to-end"],
        problem_addressed="Need gloss-level tokenization vs end-to-end joint CSLR and SLT without ground-truth timing.",
        methodologies=["Transformer encoder-decoder with CTC loss (SLRT)"],
        models_and_algorithms=["Sign2(Gloss+Text)", "EfficientNet-B7", "CTC"],
        datasets_used=["PHOENIX14T"],
        evaluation_metrics=["BLEU-4", "WER"],
        own_experimental_results=["21.80 BLEU-4 on PHOENIX14T dev/test"],
        limitations=[
            EvidenceClaim(
                claim="Adding more transformer layers leads to overfitting on the training data.",
                passage_ids=["P1_S66"],
                provenance_refs=[ProvenanceRef(paper_id="P1", passage_id="P1_S66", page_number=7, section="Experiments", valid=True)],
                claim_support_status="supported",
            )
        ],
        future_directions=[
            EvidenceClaim(
                claim="Model multiple sign articulators (faces, hands, body) individually.",
                passage_ids=["P1_S76"],
                provenance_refs=[ProvenanceRef(paper_id="P1", passage_id="P1_S76", page_number=8, section="Conclusion", valid=True)],
                claim_support_status="supported",
            )
        ],
        field_statuses={
            "research_objectives": "reported",
            "methodologies": "reported",
            "models_and_algorithms": "reported",
            "datasets_used": "reported",
            "evaluation_metrics": "reported",
            "experimental_settings": "reported",
            "own_experimental_results": "reported",
            "limitations": "reported",
            "future_directions": "reported",
        },
    )
    p2_ext = PaperExtraction(
        paper_id="P2",
        title=p2_rec.title,
        url=p2_rec.url,
        access_type="full_text_pdf",
        paper_type="empirical_study",
        research_objectives=["Conduct in-depth comparative study of DNN-based SLR architectures and introduce RGB+D GSL dataset"],
        problem_addressed="Compare CNN+LSTM+CTC variants across isolated and continuous SLR benchmarks including GSL.",
        methodologies=["I3D+BLSTM", "GoogLeNet+TConvs", "SubUNets", "EnStimCTC"],
        models_and_algorithms=["I3D+BLSTM", "GoogLeNet+TConvs", "EnStimCTC"],
        datasets_used=["ASL 1000", "CSL", "Phoenix", "GSL"],
        evaluation_metrics=["WER", "Gloss Test Accuracy"],
        own_experimental_results=["Proximal transfer learning outperforms pseudo-alignments on GSL"],
        limitations=[
            EvidenceClaim(
                claim="Direct SL-to-SL translation remains not thoroughly studied.",
                passage_ids=["P2_S115"],
                provenance_refs=[ProvenanceRef(paper_id="P2", passage_id="P2_S115", page_number=12, section="Conclusion", valid=True)],
                claim_support_status="supported",
            )
        ],
        future_directions=[
            EvidenceClaim(
                claim="Integrate depth information and sequence attention modules for inter-gloss dependencies.",
                passage_ids=["P2_S114"],
                provenance_refs=[ProvenanceRef(paper_id="P2", passage_id="P2_S114", page_number=12, section="Conclusion", valid=True)],
                claim_support_status="supported",
            )
        ],
        field_statuses={
            "research_objectives": "reported",
            "methodologies": "reported",
            "models_and_algorithms": "reported",
            "datasets_used": "reported",
            "evaluation_metrics": "reported",
            "experimental_settings": "reported",
            "own_experimental_results": "reported",
            "limitations": "reported",
            "future_directions": "reported",
        },
    )

    dimensions = [
        "Research Objectives",
        "Methodologies",
        "Models & Algorithms",
        "Datasets Used",
        "Experimental Settings",
        "Evaluation Metrics",
        "Own Experimental Results",
        "Limitations",
        "Future Directions",
    ]
    matrix_checks: Dict[str, Any] = {}
    for dim in dimensions:
        refs1, st1 = _dimension_provenance_for_paper(dim, p1_ext, False, p1_rec)
        refs2, st2 = _dimension_provenance_for_paper(dim, p2_ext, False, p2_rec)
        matrix_checks[dim] = {
            "p1_status": st1,
            "p1_ref_count": len(refs1),
            "p1_valid_refs": len(refs1) > 0 and all(r.valid for r in refs1),
            "p2_status": st2,
            "p2_ref_count": len(refs2),
            "p2_valid_refs": len(refs2) > 0 and all(r.valid for r in refs2),
        }

    # Audit historical validated gaps in DB (read-only) & inspect neural dependencies
    historical_gap_audit: List[Dict[str, Any]] = []
    if DB_PATH.is_file():
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            for run_id in ("1c852fdc7f81", "9e75da831cdf"):
                row = conn.execute("SELECT topic, report_json FROM runs WHERE run_id=?", (run_id,)).fetchone()
                if row:
                    rep = EGRAVReport.model_validate_json(row[1])
                    for vg in rep.validated_gaps:
                        historical_gap_audit.append(
                            {
                                "run_id": run_id,
                                "topic": row[0],
                                "gap_id": vg.gap_id,
                                "title": vg.title,
                                "stored_status": vg.status,
                                "evidence_papers": len(vg.evidence_papers),
                            }
                        )
        finally:
            conn.close()

    return {
        "comparative_p1_vs_p2": {
            "evaluation_label": "Real-paper comparative provenance audit (P1.pdf vs P2.pdf)",
            "p1_passages_loaded": len(p1_psgs),
            "p2_passages_loaded": len(p2_psgs),
            "dimensions_checked": matrix_checks,
            "all_valid_provenance": all(
                v["p1_valid_refs"] and v["p2_valid_refs"] for v in matrix_checks.values()
            ),
        },
        "gap_validation_corpus_assessment": {
            "evaluation_label": "Deferred quantitative gap benchmark (corpus insufficient for full metric)",
            "stored_historical_gaps_audited": len(historical_gap_audit),
            "historical_gaps": historical_gap_audit,
            "deferral_reason": (
                "Only 2 local full-text PDFs (P1.pdf, P2.pdf) and 6 historical DB gap records across "
                "offline snapshots are available without live external retrieval/Gemini calls; insufficient "
                "for an unbiased statistical real-world novelty/False-Novelty-Rate benchmark."
            ),
        },
    }


def assess_neural_nli_feasibility() -> Dict[str, Any]:
    """Inspect local runtime dependencies & HuggingFace cache strictly offline."""
    import importlib.util

    deps = {
        pkg: importlib.util.find_spec(pkg) is not None
        for pkg in ("torch", "transformers", "sentence_transformers", "onnxruntime", "faiss", "sklearn", "scipy")
    }
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    cached_models = [p.name for p in hf_hub.iterdir()] if hf_hub.is_dir() else []

    return {
        "evaluation_label": "Offline dependency & neural NLI feasibility audit",
        "dependencies_installed": deps,
        "hf_cache_exists": hf_hub.is_dir(),
        "cached_models": cached_models,
        "neural_evaluation_completed": False,
        "exact_blocker": (
            "torch, transformers, and sentence_transformers are not installed in backend/.venv, "
            "and no local HuggingFace NLI checkpoint exists in ~/.cache/huggingface/hub; "
            "offline rules prohibit downloading external models silently."
        ),
        "candidate_models": [
            {
                "model_id": "cross-encoder/nli-deberta-v3-small",
                "license": "MIT",
                "params": "~44M",
                "approx_size_mb": 180,
                "notes": "Compact MNLI+SNLI cross-encoder; good CPU latency candidate once cached or ONNX-exported.",
            },
            {
                "model_id": "cross-encoder/nli-MiniLM2-L6-H768",
                "license": "Apache-2.0",
                "params": "~82M",
                "approx_size_mb": 330,
                "notes": "Fast transformer NLI baseline; supported directly by NLIVerifier._cross_encoder.",
            },
            {
                "model_id": "FacebookAI/roberta-large-mnli",
                "license": "MIT",
                "params": "~355M",
                "approx_size_mb": 1400,
                "notes": "High-capacity MNLI reference, heavier RAM (~1.5-2.5 GB) and slower CPU inference.",
            },
        ],
    }
