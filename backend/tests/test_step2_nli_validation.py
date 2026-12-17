from __future__ import annotations

from typing import Any, Dict, List

import pytest

from app.agents.analysis import (
    _assess_claim_support_detailed,
    split_scientific_clauses,
)
from app.agents.gap_validator import run_gap_validator_agent
from app.agents.state import EGRAVState
from app.evaluation.semantic_eval import evaluate_step2_nli
from app.nlp.nli import NLIScoreResult, NLIVerifier
from app.retrieval.pdf_parser import verify_quote_against_passages
from app.schemas import (
    AnalysisRequest,
    EvidenceClaim,
    PaperRecord,
    Passage,
    ProposedGap,
)


def _psg(pid: str, text: str, paper_id: str = "P1", section: str = "Results") -> Passage:
    return Passage(
        passage_id=pid,
        paper_id=paper_id,
        section=section,
        text=text,
        page_number=4,
        block_type="narrative",
    )


def _eval_claim(claim: str, passages: List[Passage], quote: str, verifier: NLIVerifier | None = None):
    verifs = [verify_quote_against_passages(quote, passages)]
    return _assess_claim_support_detailed(
        claim_txt=claim,
        matched_psgs=passages,
        verifications=verifs,
        had_passages=bool(passages),
        nli_verifier=verifier,
    )


# ---------------------------------------------------------------------------
# Priority 8 Tests 1-13: Claim-level NLI, Clauses, Aggregation & Failures
# ---------------------------------------------------------------------------


def test_s2_01_exact_supported_claim():
    p = _psg("P1_S1", "Our transformer achieves 21.80 BLEU-4 on PHOENIX14T at 16 ms latency.")
    ev = _eval_claim(
        "Our transformer achieves 21.80 BLEU-4 on PHOENIX14T at 16 ms latency.",
        [p],
        "Our transformer achieves 21.80 BLEU-4 on PHOENIX14T at 16 ms latency.",
    )
    assert ev.semantic_outcome == "supported"
    assert ev.claim_support_status == "supported"
    assert len(ev.clause_assessments) == 1
    assert ev.clause_assessments[0].outcome == "supported"
    assert ev.nli_summary and ev.nli_summary.scores_calibrated is False


def test_s2_02_valid_paraphrased_claim():
    p = _psg(
        "P1_S2",
        "Decentralized hospital cohorts trained MRI segmentation without centralizing patient scans.",
    )
    ev = _eval_claim(
        "Federated clinical cohorts trained MRI segmentation without centralizing patient scans.",
        [p],
        "Decentralized hospital cohorts trained MRI segmentation",
    )
    assert ev.semantic_outcome == "supported"
    assert ev.claim_support_status == "supported"


def test_s2_03_contradictory_claim():
    p = _psg("P1_S3", "Adding residual connections increased inference latency compared with shallow encoders.")
    ev = _eval_claim(
        "Adding residual connections decreased inference latency compared with shallow encoders.",
        [p],
        "Adding residual connections increased inference latency",
    )
    assert ev.semantic_outcome == "contradicted"
    assert ev.claim_support_status == "quote_verified_claim_unverified"


def test_s2_04_neutral_claim():
    p = _psg("P1_S4", "MobileNetV3 uses depthwise separable convolutions for leaf classification.")
    ev = _eval_claim(
        "MobileNetV3 achieves superior cross-continent climate generalization on satellite imagery.",
        [p],
        "MobileNetV3 uses depthwise separable convolutions",
    )
    assert ev.semantic_outcome == "unverified_insufficient_evidence"
    assert ev.claim_support_status == "quote_verified_claim_unverified"


def test_s2_05_partially_supported_multi_clause_claim():
    p = _psg("P1_S5", "The proposed model improved classification accuracy on Dataset A.")
    claim = "The proposed model improved classification accuracy and reduced computational cost on Dataset A."
    clauses = split_scientific_clauses(claim)
    assert len(clauses) == 2
    # Compound noun phrases like 'Precision and Recall' must NOT be falsely split
    assert len(split_scientific_clauses("The model evaluated Precision and Recall on Dataset A.")) == 1

    ev = _eval_claim(
        claim,
        [p],
        "The proposed model improved classification accuracy on Dataset A.",
    )
    assert ev.semantic_outcome == "partially_supported"
    assert ev.claim_support_status == "quote_verified_claim_unverified"
    assert ev.clause_assessments[0].outcome == "supported"
    assert ev.clause_assessments[1].outcome == "unverified_insufficient_evidence"


def test_s2_06_unsupported_causal_assertion():
    p = _psg("P1_S6", "Severe occlusion degradation causes pose tracking errors in cluttered scenes.")
    ev = _eval_claim(
        "Adding temporal attention removes occlusion degradation completely.",
        [p],
        "Severe occlusion degradation causes pose tracking errors",
    )
    assert ev.semantic_outcome == "unverified_insufficient_evidence"
    assert ev.claim_support_status == "quote_verified_claim_unverified"


def test_s2_07_complete_elimination_overstatement():
    p = _psg("P1_S7", "Cross-view geometric filtering reduces occlusion degradation across tracking sequences.")
    ev = _eval_claim(
        "Cross-view geometric filtering eliminates occlusion degradation completely.",
        [p],
        "Cross-view geometric filtering reduces occlusion degradation",
    )
    assert ev.semantic_outcome == "unverified_insufficient_evidence"
    assert ev.claim_support_status == "quote_verified_claim_unverified"


def test_s2_08_numerical_contradiction():
    p = _psg("P1_S8", "Inference latency averages 16 ms per sequence on RTX GPUs.")
    ev = _eval_claim(
        "Inference latency averages 45 ms per sequence on RTX GPUs.",
        [p],
        "Inference latency averages 16 ms per sequence",
    )
    assert ev.semantic_outcome == "contradicted"
    assert ev.claim_support_status == "quote_verified_claim_unverified"


def test_s2_09_multiple_conflicting_passages():
    p_support = _psg(
        "P1_S9A",
        "Our model improves classification accuracy across noisy field cohorts.",
        section="Results",
    )
    p_contra = _psg(
        "P1_S9B",
        "In deployment trials, our model failed to improve classification accuracy across noisy field cohorts.",
        section="Limitations",
    )
    ev = _eval_claim(
        "Our model improves classification accuracy across noisy field cohorts.",
        [p_support, p_contra],
        "Our model improves classification accuracy across noisy field cohorts.",
    )
    assert ev.semantic_outcome == "contradicted"
    assert ev.claim_support_status != "supported"
    assert ev.nli_summary and ev.nli_summary.conflicting_evidence is True
    roles = {pa.passage_id: pa.evidence_role for pa in ev.passage_assessments}
    assert roles["P1_S9A"] == "direct_support"
    assert roles["P1_S9B"] == "contradicting"


def test_s2_10_duplicate_evidence_passages_deduplicated():
    p1 = _psg("P1_S10A", "Deep encoders extract visual features from agricultural images.", paper_id="P1")
    p2 = _psg("P1_S10B", "Deep encoders   extract visual features from agricultural images.", paper_id="P1")
    ev = _eval_claim(
        "Deep encoders employ federated reinforcement learning on multispectral drones.",
        [p1, p2],
        "Deep encoders extract visual features from agricultural images.",
    )
    assert ev.semantic_outcome == "unverified_insufficient_evidence"
    assert ev.nli_summary and ev.nli_summary.deduplicated_source_count == 1
    assert ev.claim_support_status != "supported"


def test_s2_11_invalid_provenance_cannot_pass_via_nli():
    p = _psg("P1_S11", "Our transformer achieves 21.80 BLEU-4 on PHOENIX14T.")
    # Fabricated quotation not in source passage must remain rejected regardless of NLI
    ev = _eval_claim(
        "Our transformer achieves 21.80 BLEU-4 on PHOENIX14T.",
        [p],
        "Fabricated quote absent from PDF text.",
    )
    assert ev.semantic_outcome == "unverified_insufficient_evidence"
    assert ev.claim_support_status == "unverified_rejected"


def test_s2_12_missing_nli_model_explicit_unavailable(monkeypatch):
    # Explicitly request a cross-encoder when torch/sentence_transformers & local cache are absent
    missing_ce = NLIVerifier(mode="cross_encoder", model_name="cross-encoder/nli-nonexistent-local")
    assert missing_ce.available is False
    assert missing_ce.backend == "unavailable"
    res = missing_ce.predict_pair("Model A achieves 90% F1.", "Model A achieves 90% F1.")
    assert res.available is False
    assert res.label == "unavailable"

    p = _psg("P1_S12", "Model A achieves 90% F1 on DatasetX.")
    ev = _eval_claim("Model A achieves 90% F1 on DatasetX.", [p], "Model A achieves 90% F1", verifier=missing_ce)
    assert ev.semantic_outcome == "unverified_insufficient_evidence"
    assert ev.claim_support_status != "supported"
    assert ev.nli_summary and ev.nli_summary.status == "unavailable"


def test_s2_13_nli_inference_failure_explicit_error_and_safe():
    class _FailingVerifier(NLIVerifier):
        def predict_pair(self, premise: str, hypothesis: str) -> NLIScoreResult:
            return NLIScoreResult(
                label="error",
                available=False,
                model_name="broken-nli",
                backend="local_cross_encoder",
                error_reason="Simulated CUDA out-of-memory error.",
                evidence_reason="Inference failed cleanly.",
            )

    p = _psg("P1_S13", "Model A achieves 90% F1 on DatasetX.")
    ev = _eval_claim(
        "Model A achieves 90% F1 on DatasetX.",
        [p],
        "Model A achieves 90% F1",
        verifier=_FailingVerifier(mode="deterministic"),
    )
    assert ev.semantic_outcome == "unverified_insufficient_evidence"
    assert ev.claim_support_status != "supported"
    assert ev.nli_summary and ev.nli_summary.status == "error"
    assert "out-of-memory" in (ev.nli_summary.error_reason or "")


# ---------------------------------------------------------------------------
# Priority 8 Tests 14-17: Gap Validation & Component Scoping with NLI
# ---------------------------------------------------------------------------


class _GapMockLLM:
    provider = "openai"

    def __init__(self, components: List[Dict[str, str]], paper_assessment: Dict[str, Any], comp_assessments: List[Dict[str, Any]], raw_status: str):
        self.components = components
        self.paper_assessment = paper_assessment
        self.comp_assessments = comp_assessments
        self.raw_status = raw_status

    async def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 800):
        import re as _re

        sp = system_prompt.lower()
        if "break the proposed research gap" in sp or "atomic components" in sp:
            return {"components": self.components, "queries": ["query 1"]}
        if "paper_assessments" in user_prompt.lower():
            m = _re.search(r'"paper_id":\s*"([^"]+)"', user_prompt)
            pid = m.group(1) if m else self.paper_assessment["paper_id"]
            pa = dict(self.paper_assessment)
            pa["paper_id"] = pid
            cas = []
            for ca in self.comp_assessments:
                c = dict(ca)
                c["supporting_paper_ids"] = [pid] if ca.get("supporting_paper_ids") else []
                cas.append(c)
            return {
                "status": self.raw_status,
                "refined_gap_statement": "Refined statement.",
                "confidence_score": 0.82,
                "synthesis_reasoning": pa.get("relevance_explanation", ""),
                "recommended_next_step": "Inspect evidence.",
                "component_assessments": cas,
                "paper_assessments": [pa],
            }
        return {}


async def _run_gap_case(
    monkeypatch,
    topic: str,
    gap_title: str,
    gap_desc: str,
    paper: PaperRecord,
    components: List[Dict[str, str]],
    paper_assessment: Dict[str, Any],
    comp_assessments: List[Dict[str, Any]],
    raw_status: str,
):
    async def _fake_discover(**kwargs):
        return [paper], None, None, None, {"semantic_scholar": "SUCCESS_WITH_RESULTS"}, []

    async def _fake_enrich(p, **kwargs):
        return p

    async def _noop_emit(event_type: str, payload: Dict[str, Any]):
        return None

    monkeypatch.setattr("app.agents.gap_validator.discover_papers", _fake_discover)
    monkeypatch.setattr("app.agents.gap_validator.enrich_paper_passages", _fake_enrich)

    state: EGRAVState = {
        "request": AnalysisRequest(topic=topic, max_papers=4, max_gaps=2),
        "papers": [],
        "proposed_gaps": [
            ProposedGap(
                gap_id="GAP_S2",
                title=gap_title,
                description=gap_desc,
                rationale="Step 2 evaluation.",
                evidence_paper_ids=["SRC_1"],
                evidence_passage_ids=["SRC_1_S1"],
            )
        ],
        "llm_client": _GapMockLLM(components, paper_assessment, comp_assessments, raw_status),
        "emit": _noop_emit,
    }
    return await run_gap_validator_agent(state)


@pytest.mark.asyncio
async def test_s2_14_research_problem_mismatch(monkeypatch):
    paper = PaperRecord(
        paper_id="MM_1",
        title="Automated ICD-10 billing code prediction from clinical discharge summaries using LLMs",
        abstract="We predict medical billing codes for hospital reimbursement using discharge summaries.",
        url="https://example.org/mm1",
        source="semantic_scholar",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="MM_1_S1",
                paper_id="MM_1",
                section="Abstract",
                text="We predict medical billing codes for hospital reimbursement using discharge summaries.",
            )
        ],
    )
    out = await _run_gap_case(
        monkeypatch,
        topic="Clinical LLM discharge summarization",
        gap_title="Temporal dosage factual verification in clinical LLM discharge summaries",
        gap_desc="Verify medication dosage temporal consistency in LLM clinical discharge summaries.",
        paper=paper,
        components=[{"component_id": "C1", "statement": "Verify longitudinal medication dosage consistency"}],
        paper_assessment={
            "paper_id": "MM_1",
            "domain_relevance": "direct_evidence",
            "relation": "directly_addresses",
            "implementation_status": "implemented_solution",
            "overlap_score": 0.85,
            "relevance_explanation": "Shares clinical discharge summary terminology.",
        },
        comp_assessments=[
            {
                "component_id": "C1",
                "component_statement": "Verify longitudinal medication dosage consistency",
                "status": "addressed",
                "supporting_paper_ids": ["MM_1"],
                "supporting_passage_ids": ["MM_1_S1"],
            }
        ],
        raw_status="Already Addressed",
    )
    assert out["validated_gaps"][0].status == "Insufficient Evidence"


@pytest.mark.asyncio
async def test_s2_15_genuine_cross_domain_research_equivalence(monkeypatch):
    paper = PaperRecord(
        paper_id="EQ_1",
        title="Decentralized multi-hospital MRI representation alignment under inter-site scanner shift",
        abstract="Hospital cohorts collaboratively train MRI segmentation under non-IID inter-site distribution divergence.",
        url="https://example.org/eq1",
        source="semantic_scholar",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="EQ_1_S1",
                paper_id="EQ_1",
                section="Abstract",
                text="Hospital cohorts collaboratively train MRI segmentation under non-IID inter-site distribution divergence.",
            )
        ],
    )
    out = await _run_gap_case(
        monkeypatch,
        topic="Federated medical imaging under non-IID client drift",
        gap_title="Cross-hospital federated MRI segmentation under non-IID client shift",
        gap_desc="Mitigate cross-site distribution drift during decentralized medical imaging training.",
        paper=paper,
        components=[{"component_id": "C1", "statement": "Mitigate cross-site distribution drift in decentralized MRI training"}],
        paper_assessment={
            "paper_id": "EQ_1",
            "domain_relevance": "direct_evidence",
            "relation": "directly_addresses",
            "implementation_status": "implemented_solution",
            "overlap_score": 0.90,
            "relevance_explanation": "Addresses decentralized hospital MRI under inter-site distribution divergence.",
        },
        comp_assessments=[
            {
                "component_id": "C1",
                "component_statement": "Mitigate cross-site distribution drift in decentralized MRI training",
                "status": "addressed",
                "supporting_paper_ids": ["EQ_1"],
                "supporting_passage_ids": ["EQ_1_S1"],
            }
        ],
        raw_status="Already Addressed",
    )
    assert out["validated_gaps"][0].status == "Already Addressed"


@pytest.mark.asyncio
async def test_s2_16_gap_partially_addressed_by_one_paper(monkeypatch):
    paper = PaperRecord(
        paper_id="PART_1",
        title="Illumination-invariant representation alignment under outdoor sunlight shifts",
        abstract="We normalize harsh outdoor sunlight shadows for vision encoders without edge quantization.",
        url="https://example.org/part1",
        source="semantic_scholar",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="PART_1_S1",
                paper_id="PART_1",
                section="Abstract",
                text="We normalize harsh outdoor sunlight shadows for vision encoders without edge quantization.",
            )
        ],
    )
    out = await _run_gap_case(
        monkeypatch,
        topic="Mobile field plant pathology vision",
        gap_title="Outdoor sunlight-robust quantized vision models for mobile pathology",
        gap_desc="Achieve outdoor lighting invariance and INT8 edge quantization on mobile phones.",
        paper=paper,
        components=[
            {"component_id": "C1", "statement": "Outdoor sunlight illumination invariance for vision encoders"},
            {"component_id": "C2", "statement": "INT8 quantized edge deployment on mobile phones"},
        ],
        paper_assessment={
            "paper_id": "PART_1",
            "domain_relevance": "direct_evidence",
            "relation": "partially_addresses",
            "implementation_status": "implemented_solution",
            "overlap_score": 0.72,
            "relevance_explanation": "Covers lighting invariance without edge quantization.",
        },
        comp_assessments=[
            {
                "component_id": "C1",
                "component_statement": "Outdoor sunlight illumination invariance for vision encoders",
                "status": "addressed",
                "supporting_paper_ids": ["PART_1"],
                "supporting_passage_ids": ["PART_1_S1"],
            },
            {
                "component_id": "C2",
                "component_statement": "INT8 quantized edge deployment on mobile phones",
                "status": "insufficiently_investigated",
                "supporting_paper_ids": [],
                "supporting_passage_ids": [],
            },
        ],
        raw_status="Partially Addressed",
    )
    assert out["validated_gaps"][0].status == "Partially Addressed"


@pytest.mark.asyncio
async def test_s2_17_paper_addressing_only_one_component_of_multicomponent_gap(monkeypatch):
    # Even if mocked LLM overclaims BOTH C1 and C2 as 'addressed' and raw_status='Already Addressed',
    # retrieved passage only covers C1 (outdoor sunlight invariance), NOT C2 (federated privacy calibration).
    paper = PaperRecord(
        paper_id="ONE_COMP",
        title="Illumination-invariant representation alignment under outdoor sunlight shifts",
        abstract="We normalize outdoor illumination and harsh shadow artifacts across daytime camera angles.",
        url="https://example.org/one",
        source="semantic_scholar",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="ONE_COMP_S1",
                paper_id="ONE_COMP",
                section="Abstract",
                text="We normalize outdoor illumination and harsh shadow artifacts across daytime camera angles.",
            )
        ],
    )
    out = await _run_gap_case(
        monkeypatch,
        topic="Agricultural computer vision",
        gap_title="Outdoor illumination invariance paired with federated privacy noise calibration",
        gap_desc="Combine outdoor illumination invariance with federated differential privacy noise calibration.",
        paper=paper,
        components=[
            {"component_id": "C1", "statement": "Normalize outdoor illumination and shadow artifacts"},
            {"component_id": "C2", "statement": "Federated differential privacy noise calibration across farms"},
        ],
        paper_assessment={
            "paper_id": "ONE_COMP",
            "domain_relevance": "direct_evidence",
            "relation": "directly_addresses",
            "implementation_status": "implemented_solution",
            "overlap_score": 0.88,
            "relevance_explanation": "Overclaimed direct address of all components.",
        },
        comp_assessments=[
            {
                "component_id": "C1",
                "component_statement": "Normalize outdoor illumination and shadow artifacts",
                "status": "addressed",
                "supporting_paper_ids": ["ONE_COMP"],
                "supporting_passage_ids": ["ONE_COMP_S1"],
            },
            {
                "component_id": "C2",
                "component_statement": "Federated differential privacy noise calibration across farms",
                "status": "addressed",
                "supporting_paper_ids": ["ONE_COMP"],
                "supporting_passage_ids": ["ONE_COMP_S1"],
            },
        ],
        raw_status="Already Addressed",
    )
    vg = out["validated_gaps"][0]
    c_map = {c.component_id: c for c in vg.component_assessments}
    assert c_map["C1"].status == "addressed"
    assert c_map["C2"].status == "insufficiently_investigated"
    assert vg.status == "Partially Addressed"
    assert vg.evidence_papers[0].relation == "partially_addresses"


@pytest.mark.asyncio
async def test_s2_18_step2_evaluation_dataset_and_metrics(monkeypatch):
    res = await evaluate_step2_nli(monkeypatch)
    dist = res["category_distribution"]
    assert res["dataset_size"] >= 20
    assert dist["multi_clause"]["total"] >= 10
    assert dist["contradiction"]["total"] >= 10
    assert dist["neutral_insufficient"]["total"] >= 10
    assert dist["valid_paraphrase"]["total"] >= 10
    assert dist["numerical_unit"]["total"] >= 10
    assert res["gap_alignment_summary"]["direct_vs_contextual_accuracy"]["denominator"] >= 10

    assert res["false_support_rate"]["rate"] == 0.0
    assert res["valid_paraphrase_rejection_rate"]["rate"] == 0.0
    assert res["multi_clause_partial_detection_rate"]["rate"] == 1.0
    assert res["nli_failure_handling"]["unavailable_marked_unverified"] is True
    assert res["nli_failure_handling"]["inference_error_marked_unverified"] is True
    assert res["macro_f1_outcome"] >= 0.90
    assert res["macro_f1_nli"] >= 0.90

    # Verify serialized schema contract for Step 2 EvidenceClaim fields
    claim = EvidenceClaim(
        claim="Test claim",
        semantic_outcome="partially_supported",
        claim_support_status="quote_verified_claim_unverified",
    )
    dumped = claim.model_dump()
    assert dumped["semantic_outcome"] == "partially_supported"
    assert "clause_assessments" in dumped
    assert "passage_assessments" in dumped
