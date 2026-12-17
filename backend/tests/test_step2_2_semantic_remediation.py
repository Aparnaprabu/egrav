from __future__ import annotations

from typing import List

from app.agents.analysis import (
    _assess_claim_support_detailed,
    split_scientific_clauses,
)
from app.evaluation.real_world_benchmark import (
    evaluate_real_world_claims,
    load_real_paper_passages,
)
from app.nlp.nli import NLIScoreResult, NLIVerifier
from app.retrieval.pdf_parser import verify_quote_against_passages
from app.schemas import Passage


def _psg(pid: str, text: str, paper_id: str = "P_S22", section: str = "Results") -> Passage:
    return Passage(
        passage_id=pid,
        paper_id=paper_id,
        section=section,
        text=text,
        page_number=5,
        block_type="narrative",
    )


def _eval(claim: str, passages: List[Passage], quote: str, verifier: NLIVerifier | None = None):
    verifs = [verify_quote_against_passages(quote, passages)]
    return _assess_claim_support_detailed(
        claim_txt=claim,
        matched_psgs=passages,
        verifications=verifs,
        had_passages=bool(passages),
        nli_verifier=verifier,
    )


# 1. Role reversal (real RW-19 + unseen asymmetric comparative)
def test_s22_01_comparative_role_reversal_detected():
    bank = load_real_paper_passages()
    p4_s2 = bank["SLR_P4"]["P4_S2"]
    ev_rw19 = _eval(
        "Unimodal sign language recognition using only one sensor channel is superior to combining vision and sensor data sources.",
        [p4_s2],
        "it appears that recognition based on a combination of data sources, including vision-based and sensor-based channels, is superior to a unimodal analysis.",
    )
    assert ev_rw19.semantic_outcome == "contradicted"
    assert ev_rw19.claim_support_status != "supported"

    # General unseen domain role-swap test
    p_unseen = _psg(
        "U1",
        "Sparse attention transformers outperform dense graph networks on clinical sequence forecasting.",
    )
    ev_swap = _eval(
        "Dense graph networks outperform sparse attention transformers on clinical sequence forecasting.",
        [p_unseen],
        "Sparse attention transformers outperform dense graph networks",
    )
    assert ev_swap.semantic_outcome == "contradicted"
    assert ev_swap.claim_support_status != "supported"

    # Same-order paraphrase must stay supported
    ev_same = _eval(
        "Sparse attention transformers surpass dense graph networks on clinical sequence forecasting.",
        [p_unseen],
        "Sparse attention transformers outperform dense graph networks",
    )
    assert ev_same.semantic_outcome == "supported"


# 2. Positive vs negative performance direction ('accuracy was reduced' vs error reduction)
def test_s22_02_negative_metric_direction_vs_error_mitigation():
    bank = load_real_paper_passages()
    p5_s28 = bank["CROP_P5"]["P5_S28"]
    ev_rw16 = _eval(
        "Classification models using cropped lesion images achieved higher accuracy than models trained on entire leaf images.",
        [p5_s28],
        "The accuracy of the classification models was reduced when analyzing lesion cropped images in both early blight and late blight",
    )
    assert ev_rw16.semantic_outcome == "contradicted"
    assert ev_rw16.claim_support_status != "supported"

    ev_rw33 = _eval(
        "GoogLeNet reached 100.00% early-blight accuracy on entire leaf images while cropped lesion models improved late blight classification accuracy.",
        [p5_s28],
        "The highest accuracy was shown in GoogLeNet pre-trained model, which classified early blight with 100.00% accuracy.",
    )
    assert ev_rw33.semantic_outcome == "contradicted"

    # Positive mitigation of degradation must stay supported
    p_err = _psg("E1", "Spectral normalization reduces gradient instability across deep recurrent generators.")
    ev_mit = _eval(
        "Spectral normalization mitigates gradient instability across deep recurrent generators.",
        [p_err],
        "Spectral normalization reduces gradient instability",
    )
    assert ev_mit.semantic_outcome == "supported"


# 3. Negation and literal ablation labels ('without strawberry ... with strawberry')
def test_s22_03_literal_ablation_label_not_mistaken_for_global_negation():
    bank = load_real_paper_passages()
    p5_s23 = bank["CROP_P5"]["P5_S23"]
    ev_rw07 = _eval(
        "Adding strawberry training data increased field classification accuracy from 63.64% to 74.55% over 110 images.",
        [p5_s23],
        "The results of validation using data from field indicated that 63.64% (70 of 110) of images were classified correctly in the model 1 without strawberry and 74.55% of (82 of 110) images were classified correctly in the model 1 with strawberry",
    )
    assert ev_rw07.semantic_outcome == "supported"
    assert ev_rw07.claim_support_status == "supported"

    # True global exclusion without positive contrast arm must still contradict
    p_excl = _psg("X1", "Sign translation runs end-to-end without gloss annotations during decoding.")
    ev_contra = _eval(
        "Sign translation requires gloss annotations during decoding.",
        [p_excl],
        "Sign translation runs end-to-end without gloss annotations",
    )
    assert ev_contra.semantic_outcome == "contradicted"


# 4. Mixed-polarity clauses
def test_s22_04_mixed_polarity_clause_handling():
    p_mix = _psg(
        "M1",
        "Although batch normalization improves convergence stability on clean inputs, precision drops sharply under noisy corruption.",
    )
    claim = "Although batch normalization improves convergence stability on clean inputs, precision drops sharply under noisy corruption."
    clauses = split_scientific_clauses(claim)
    assert len(clauses) == 2
    ev_mix = _eval(
        claim,
        [p_mix],
        "Although batch normalization improves convergence stability on clean inputs, precision drops sharply under noisy corruption.",
    )
    assert ev_mix.semantic_outcome == "supported"


# 5. Valid scientific paraphrases from real papers (RW-05, RW-09)
def test_s22_05_real_paper_valid_paraphrases():
    bank = load_real_paper_passages()
    ev_rw05 = _eval(
        "Binding recognition and translation with CTC loss removes the need for ground-truth timing annotations.",
        [bank["SLR_P1"]["P1_S2"]],
        "This is achieved by using a Connectionist Temporal Classiﬁcation (CTC) loss to bind the recognition and translation problems into a single uniﬁed architecture. This joint approach does not require any ground-truth timing information",
    )
    assert ev_rw05.semantic_outcome == "supported"

    ev_rw09 = _eval(
        "Current sign language recognition models lack sufficient generalization ability for commercial deployment.",
        [bank["SLR_P4"]["P4_S3"]],
        "Many of the presented models are relatively effective for a range of tasks, but none currently possess the necessary generalization potential for commercial deployment.",
    )
    assert ev_rw09.semantic_outcome == "supported"


# 6. Related but unsupported passages remain unverified
def test_s22_06_related_topical_passages_remain_unverified():
    bank = load_real_paper_passages()
    ev_rw11 = _eval(
        "PHOENIX14T provides multilingual translations in English, Spanish, and French with neural machine translation benchmarks.",
        [bank["SLR_P1"]["P1_S47"]],
        "PHOENIX14T contains parallel sign language videos, gloss annotations and their translations",
    )
    assert ev_rw11.semantic_outcome == "unverified_insufficient_evidence"
    assert ev_rw11.claim_support_status != "supported"


# 7. Genuine numerical contradictions (exact units and canonicalized units '2 m' vs '120 meters')
def test_s22_07_genuine_numerical_and_unit_contradictions():
    bank = load_real_paper_passages()
    ev_rw20 = _eval(
        "Sign Language Transformers reached 34.80 BLEU-4 on the PHOENIX14T benchmark.",
        [bank["SLR_P1"]["P1_S3"]],
        "in some cases more than doubling the performance (9.58 vs. 21.80 BLEU-4 Score).",
    )
    assert ev_rw20.semantic_outcome == "contradicted"

    ev_rw24 = _eval(
        "Zhang et al. acquired drone imagery at 120 meters altitude across 5000 wheat plots.",
        [bank["CROP_P2"]["P2_S41"]],
        "They achieved an accuracy of 99.04% when they trained and tested these models on the RGB images acquired by ﬂying the drone at an altitude of 2 m.",
    )
    assert ev_rw24.semantic_outcome == "contradicted"


# 8. Unrelated numerical values (missing hyperparameters RW-39/RW-40 + different explicit units '4 GB' vs '4000 MB')
def test_s22_08_unrelated_numbers_are_unverified_not_contradicted():
    bank = load_real_paper_passages()
    ev_rw39 = _eval(
        "The Assamese Sign Language neural network used an 8-layer transformer trained for 150 epochs with AdamW.",
        [bank["SLR_P3"]["P3_S3"]],
        "The dataset was used for training of a feed-forward neural network. The model yielded an accuracy of 99%.",
    )
    assert ev_rw39.semantic_outcome == "unverified_insufficient_evidence"

    ev_rw40 = _eval(
        "Jung et al. used a learning rate of 0.0005 with cosine annealing and batch size 64 for all five pre-trained CNNs.",
        [bank["CROP_P5"]["P5_S12"]],
        "Each pre-trained model was optimized by tun- ing hyperparameters, such as batch size, epoch size, optimizer, activation function, learning rate, early stopping function, and loss function (Supplementary Table S2).",
    )
    assert ev_rw40.semantic_outcome == "unverified_insufficient_evidence"

    p_gb = _psg("U_GB", "Peak memory footprint stayed under 4 GB on edge devices.")
    ev_unit_diff = _eval(
        "Peak memory footprint stayed under 4000 MB per GPU across 12 layers.",
        [p_gb],
        "Peak memory footprint stayed under 4 GB on edge devices.",
    )
    assert ev_unit_diff.semantic_outcome == "unverified_insufficient_evidence"


# 9. Partial support on multi-clause claims
def test_s22_09_partial_support_preserved():
    bank = load_real_paper_passages()
    ev_rw29 = _eval(
        "Sign Language Transformers achieved 21.80 BLEU-4 on PHOENIX14T and reduced mobile inference energy consumption by 60%.",
        [bank["SLR_P1"]["P1_S3"]],
        "We evaluate the recognition and translation performances of our approaches on the challenging RWTHPHOENIX-Weather-2014T (PHOENIX14T) dataset.",
    )
    assert ev_rw29.semantic_outcome == "partially_supported"
    assert ev_rw29.claim_support_status == "quote_verified_claim_unverified"


# 10. Insufficient evidence (untested / future work)
def test_s22_10_insufficient_evidence_and_hedged_future_work():
    bank = load_real_paper_passages()
    ev_rw35 = _eval(
        "Modeling face, hands, and body articulators separately improves PHOENIX14T translation BLEU-4 by 3.5 points.",
        [bank["SLR_P1"]["P1_S76"]],
        "As future work, we would like to expand our approach to model multiple sign articulators, namely faces, hands and body, individually",
    )
    assert ev_rw35.semantic_outcome == "unverified_insufficient_evidence"


# 11. Conflicting passages preserved without hiding either side
def test_s22_11_conflicting_passages_preserved():
    p_pos = _psg("CONF_A", "Our transformer improved segmentation recall under indoor fluorescent lighting.")
    p_neg = _psg("CONF_B", "However, segmentation recall degraded severely under indoor fluorescent lighting across multi-day trials.")
    ev = _eval(
        "Our transformer improved segmentation recall under indoor fluorescent lighting.",
        [p_pos, p_neg],
        "Our transformer improved segmentation recall under indoor fluorescent lighting.",
    )
    assert ev.semantic_outcome == "contradicted"
    assert ev.claim_support_status != "supported"
    assert ev.nli_summary and ev.nli_summary.conflicting_evidence is True
    roles = {pa.passage_id: pa.evidence_role for pa in ev.passage_assessments}
    assert roles["CONF_A"] == "direct_support"
    assert roles["CONF_B"] == "contradicting"


# 12. Missing or invalid provenance remains rejected
def test_s22_12_missing_or_invalid_provenance_rejected():
    p = _psg("PROV_1", "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T.")
    ev_bad_quote = _eval("Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T.", [p], "Fabricated non-matching quote.")
    assert ev_bad_quote.claim_support_status == "unverified_rejected"
    assert ev_bad_quote.semantic_outcome == "unverified_insufficient_evidence"

    ev_empty = _assess_claim_support_detailed(
        "Sign2(Gloss+Text) achieves 21.80 BLEU-4.",
        [],
        [],
        had_passages=False,
    )
    assert ev_empty.claim_support_status == "unverified_rejected"


# 13. Neural NLI unavailable and inference error states remain explicit and unverified
def test_s22_13_neural_unavailable_and_inference_error():
    v_unavail = NLIVerifier(mode="cross_encoder", model_name="cross-encoder/nli-deberta-v3-small")
    assert v_unavail.available is False
    assert v_unavail.backend == "unavailable"

    p = _psg("ERR_1", "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T.")
    ev_unavail = _eval(
        "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T.",
        [p],
        "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T.",
        verifier=v_unavail,
    )
    assert ev_unavail.semantic_outcome == "unverified_insufficient_evidence"
    assert ev_unavail.claim_support_status != "supported"
    assert ev_unavail.nli_summary and ev_unavail.nli_summary.status == "unavailable"

    class _ErrV(NLIVerifier):
        def predict_pair(self, premise: str, hypothesis: str) -> NLIScoreResult:
            return NLIScoreResult(
                label="error",
                available=False,
                error_reason="Simulated ONNX runtime failure.",
                evidence_reason="Inference error.",
            )

    ev_err = _eval(
        "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T.",
        [p],
        "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T.",
        verifier=_ErrV(mode="deterministic"),
    )
    assert ev_err.semantic_outcome == "unverified_insufficient_evidence"
    assert ev_err.nli_summary and ev_err.nli_summary.status == "error"


def test_s22_14_diagnostic_post_remediation_real_world_metrics():
    res = evaluate_real_world_claims()
    assert res["dataset_size"] == 40
    assert res["false_support_rate"]["numerator"] == 0
    assert res["contradiction_detection_rate"]["rate"] == 1.0
    assert res["accuracy"]["rate"] >= 0.90
