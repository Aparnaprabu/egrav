from __future__ import annotations

import pytest

from app.evaluation.real_world_benchmark import (
    ANNOTATION_GUIDELINES,
    REAL_PAPERS,
    assess_neural_nli_feasibility,
    build_real_world_claim_specs,
    evaluate_real_world_claims,
    evaluate_real_world_comparative_and_gap_audit,
)


def test_step2_1_real_world_dataset_integrity_and_guidelines():
    specs = build_real_world_claim_specs()
    assert len(specs) >= 30
    assert len(specs) == 40
    assert len(REAL_PAPERS) == 8
    topics = {REAL_PAPERS[s.source_key].topic for s in specs}
    assert len(topics) >= 2
    assert "Entailment" in ANNOTATION_GUIDELINES
    assert "Single-Annotator Limitation" in ANNOTATION_GUIDELINES
    assert all(s.annotation_status == "single_annotator_author_reviewed" for s in specs)


def test_step2_1_real_world_claims_and_provenance_integrity():
    res = evaluate_real_world_claims()
    assert res["dataset_size"] == 40
    assert res["evaluation_label"] == "Real-paper, single-annotator evaluation"

    # Provenance checks must hold independently of semantic failures
    prov = res["provenance_integrity"]
    assert prov["total_items"] == 40
    assert prov["passage_exists_and_paper_matched"] == 40
    assert prov["quote_verbatim_or_normalized_verified"] == 40
    assert prov["accepted_claim_grounded_in_actual_passage"] == prov["accepted_claim_total"]
    assert prov["invalid_passage_id_rejected"] is True
    assert prov["fabricated_quote_rejected"] is True
    assert prov["missing_passages_not_substituted"] is True

    # Verify confusion matrix sums to 40 and exposes honest real-paper metrics
    total_cm = sum(sum(row.values()) for row in res["confusion_matrix"].values())
    assert total_cm == 40
    assert res["accuracy"]["denominator"] == 40
    assert res["false_support_rate"]["denominator"] == 29
    assert res["valid_paraphrase_rejection_rate"]["denominator"] == 6
    assert res["partial_support_detection_rate"]["denominator"] == 4
    assert res["causal_overstatement_rejection_rate"]["denominator"] == 4


@pytest.mark.asyncio
async def test_step2_1_real_world_comparative_and_gap_audit():
    audit = await evaluate_real_world_comparative_and_gap_audit()
    comp = audit["comparative_p1_vs_p2"]
    assert comp["p1_passages_loaded"] == 77
    assert comp["p2_passages_loaded"] >= 100
    assert comp["all_valid_provenance"] is True
    assert len(comp["dimensions_checked"]) == 9

    gap_audit = audit["gap_validation_corpus_assessment"]
    assert gap_audit["stored_historical_gaps_audited"] == 6
    assert "Deferred" in gap_audit["evaluation_label"]


def test_step2_1_neural_nli_feasibility_audit_no_network_download():
    neural = assess_neural_nli_feasibility()
    assert neural["dependencies_installed"]["onnxruntime"] is True
    assert len(neural["candidate_models"]) >= 3
    if not (
        neural["dependencies_installed"]["torch"]
        and neural["dependencies_installed"]["sentence_transformers"]
        and neural["hf_cache_exists"]
    ):
        assert neural["neural_evaluation_completed"] is False
        assert "not installed" in neural["exact_blocker"] or "local" in neural["exact_blocker"].lower()
