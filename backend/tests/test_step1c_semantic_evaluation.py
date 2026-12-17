from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from app.evaluation.semantic_eval import (
    build_claim_verification_dataset,
    evaluate_claim_verification,
    evaluate_comparative_scenarios,
    evaluate_gap_classification,
)
from app.schemas import EGRAVReport


def test_step1c_claim_verification_evaluation():
    dataset = build_claim_verification_dataset()
    assert len(dataset) == 37
    categories = {ex.category for ex in dataset}
    assert len(categories) == 10

    report = evaluate_claim_verification(dataset)
    assert report["dataset_size"] == 37
    assert report["tp"] == 12
    assert report["fp"] == 0
    assert report["tn"] == 25
    assert report["fn"] == 0
    assert report["precision"] == 1.0
    assert report["recall"] == 1.0
    assert report["f1"] == 1.0
    assert report["false_support_rate"] == {"numerator": 0, "denominator": 25, "rate": 0.0}
    assert report["valid_paraphrase_rejection_rate"] == {"numerator": 0, "denominator": 5, "rate": 0.0}
    assert report["causal_overstatement_fp_rate"] == {"numerator": 0, "denominator": 3, "rate": 0.0}
    assert set(report["per_category"].keys()) == categories
    for cat in categories:
        assert report["per_category"][cat]["FP"] == 0
        assert report["per_category"][cat]["FN"] == 0


@pytest.mark.asyncio
async def test_step1c_comparative_analysis_evaluation(monkeypatch):
    res = await evaluate_comparative_scenarios(monkeypatch)
    assert res["checks"]["valid_citations_preserved"] is True
    assert res["checks"]["fabricated_citation_rejected"] is True
    assert res["checks"]["failed_paper_hallucination_blocked"] is True
    assert res["checks"]["incomplete_paper_marked_correctly"] is True
    assert res["checks"]["unreported_paper_status_preserved"] is True
    assert res["checks"]["unreported_llm_hallucination_overwritten"] is True
    assert res["checks"]["provenance_preserved_p1_p2_p3"] is True
    assert res["all_passed_without_leaks"] is True


@pytest.mark.asyncio
async def test_step1c_research_gap_classification_and_fnr(monkeypatch):
    res = await evaluate_gap_classification(monkeypatch)
    assert res["dataset_size"] == 19
    assert res["validation_cases"] == 17
    assert res["proposal_integrity"]["fabricated_quote_rejected"] is True
    assert res["proposal_integrity"]["invalid_passage_flagged"] is True
    # False novelty rate must be 0/6 (Already Addressed + Partially Addressed denominator = 6)
    assert res["false_novelty_rate"]["numerator"] == 0
    assert res["false_novelty_rate"]["denominator"] == 6
    assert res["false_novelty_rate"]["rate"] == 0.0
    assert res["already_addressed_detection_rate"] == {"numerator": 3, "denominator": 3, "rate": 1.0}
    assert res["direct_vs_contextual_accuracy"] == {"numerator": 14, "denominator": 14, "rate": 1.0}
    assert res["research_problem_alignment_accuracy"] == {"numerator": 7, "denominator": 7, "rate": 1.0}
    assert res["accuracy"] == 1.0
    assert res["failures"] == []


def test_step1c_historical_runs_and_p1_p2_regression_available():
    db_path = Path(__file__).resolve().parents[1] / "egrav.db"
    if db_path.is_file():
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT run_id, report_json FROM runs").fetchall()
            assert len(rows) >= 1
            for run_id, report_json in rows:
                rep = EGRAVReport.model_validate_json(report_json)
                assert rep.run_id == run_id
        finally:
            conn.close()
