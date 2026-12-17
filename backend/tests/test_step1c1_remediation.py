from __future__ import annotations

from typing import Any, Dict, List

import pytest

from app.agents.analysis import (
    _assess_claim_support,
    _match_best_passages_for_text,
)
from app.agents.gap_validator import (
    assess_domain_relevance,
    assess_research_problem_alignment,
    run_gap_validator_agent,
)
from app.agents.state import EGRAVState
from app.retrieval.pdf_parser import verify_quote_against_passages
from app.schemas import (
    AnalysisRequest,
    MatchedPassage,
    PaperRecord,
    Passage,
    ProposedGap,
)


def _verify_single(quote: str, passages: List[Passage]):
    return [verify_quote_against_passages(quote, passages)]


# ---------------------------------------------------------------------------
# Priority 1: Unsupported causal, remedy, overstatement, and valid causal claims
# ---------------------------------------------------------------------------


def test_p1_problem_mentioned_remedy_not_mentioned_rejected():
    passages = [
        Passage(
            passage_id="P_PROB_S1",
            paper_id="P_PROB",
            section="Results",
            text="Severe occlusion degradation causes pose tracking accuracy to drop under cluttered indoor scenes.",
            page_number=4,
            block_type="narrative",
        )
    ]
    quote = "Severe occlusion degradation causes pose tracking accuracy to drop under cluttered indoor scenes."
    claim = "Adding temporal attention removes occlusion degradation completely."
    verifs = _verify_single(quote, passages)
    status, reason = _assess_claim_support(claim, passages, verifs, had_passages=True)
    assert status == "quote_verified_claim_unverified"
    assert reason


def test_p1_remedy_mentioned_outcome_not_demonstrated_rejected():
    passages = [
        Passage(
            passage_id="P_OPEN_S1",
            paper_id="P_OPEN",
            section="Discussion",
            text=(
                "Adaptive threshold calibration could reduce lighting drift across field sensors, "
                "though this remains untested in our current evaluation."
            ),
            page_number=7,
            block_type="narrative",
        )
    ]
    quote = (
        "Adaptive threshold calibration could reduce lighting drift across field sensors, "
        "though this remains untested in our current evaluation."
    )
    claim = "Adaptive threshold calibration fixes lighting drift across field sensors."
    verifs = _verify_single(quote, passages)
    status, _ = _assess_claim_support(claim, passages, verifs, had_passages=True)
    assert status == "quote_verified_claim_unverified"


def test_p1_improvement_vs_complete_elimination_rejected():
    passages = [
        Passage(
            passage_id="P_MIT_S1",
            paper_id="P_MIT",
            section="Experiments",
            text="Cross-view geometric filtering reduces occlusion degradation across multi-camera tracking sequences.",
            page_number=5,
            block_type="narrative",
        )
    ]
    quote = "Cross-view geometric filtering reduces occlusion degradation across multi-camera tracking sequences."
    claim = "Cross-view geometric filtering eliminates occlusion degradation completely."
    verifs = _verify_single(quote, passages)
    status, reason = _assess_claim_support(claim, passages, verifs, had_passages=True)
    assert status == "quote_verified_claim_unverified"
    assert "elimination" in reason.lower() or "reduction" in reason.lower()


def test_p1_valid_causal_paraphrase_preserved():
    passages = [
        Passage(
            passage_id="P_PARA_S1",
            paper_id="P_PARA",
            section="Results",
            text="Cross-view geometric filtering reduces occlusion degradation across multi-camera tracking sequences.",
            page_number=5,
            block_type="narrative",
        )
    ]
    quote = "Cross-view geometric filtering reduces occlusion degradation across multi-camera tracking sequences."
    claim = "Multi-camera occlusion degradation decreases when cross-view geometric filtering is applied."
    verifs = _verify_single(quote, passages)
    status, _ = _assess_claim_support(claim, passages, verifs, had_passages=True)
    assert status == "supported"


def test_p1_compound_supported_plus_unsupported_clause_rejected():
    passages = [
        Passage(
            passage_id="P_COMP_S1",
            paper_id="P_COMP",
            section="Results",
            text="Quantized inference cut memory footprint by 40% on edge GPUs.",
            page_number=6,
            block_type="narrative",
        )
    ]
    quote = "Quantized inference cut memory footprint by 40% on edge GPUs."
    claim = "Quantized inference cut memory footprint by 40% on edge GPUs and achieved zero latency overhead on smartphones."
    verifs = _verify_single(quote, passages)
    status, _ = _assess_claim_support(claim, passages, verifs, had_passages=True)
    assert status == "quote_verified_claim_unverified"


def test_p1_genuine_complete_causal_claim_supported():
    passages = [
        Passage(
            passage_id="P_FULL_S1",
            paper_id="P_FULL",
            section="Results",
            text="Deterministic schema validation completely prevents malformed JSON outputs across all test runs.",
            page_number=3,
            block_type="narrative",
        )
    ]
    quote = "Deterministic schema validation completely prevents malformed JSON outputs across all test runs."
    claim = "Deterministic schema validation completely prevents malformed JSON outputs."
    verifs = _verify_single(quote, passages)
    status, _ = _assess_claim_support(claim, passages, verifs, had_passages=True)
    assert status == "supported"


# ---------------------------------------------------------------------------
# Priority 2: Technical token boundaries and substring collision prevention
# ---------------------------------------------------------------------------


def test_p2_f1_and_ai_match_only_at_token_boundaries():
    p_f1 = Passage(
        passage_id="P_T_F1",
        paper_id="P_T",
        section="Results",
        text="Our classifier achieves 88.4% F1 score across all test splits.",
    )
    p_f14 = Passage(
        passage_id="P_T_F14",
        paper_id="P_T",
        section="Methods",
        text="Patients aged F14 through F18 completed baseline screening questionnaires.",
    )
    matched_f1 = _match_best_passages_for_text("The model reaches high F1 on test splits.", [p_f1, p_f14])
    assert [p.passage_id for p in matched_f1] == ["P_T_F1"]

    matched_no_f14 = _match_best_passages_for_text("Macro F1 performance improved substantially.", [p_f14])
    assert matched_no_f14 == []

    p_ai = Passage(
        passage_id="P_T_AI",
        paper_id="P_T",
        section="Introduction",
        text="Explainable AI improves clinical decision trust during triage.",
    )
    p_unrelated = Passage(
        passage_id="P_T_UNREL",
        paper_id="P_T",
        section="Introduction",
        text="Rainy conditions impair visual contrast, said earlier pilot logs.",
    )
    matched_ai = _match_best_passages_for_text("Explainable AI trust", [p_ai, p_unrelated])
    assert [p.passage_id for p in matched_ai] == ["P_T_AI"]
    assert _match_best_passages_for_text("AI trust evaluation", [p_unrelated]) == []


def test_p2_gloss_does_not_match_inside_composite_identifier_and_matches_standalone():
    p_composite = Passage(
        passage_id="P_G_COMP",
        paper_id="P_G",
        section="Architecture",
        text="We evaluate Sign2(Gloss+Text) end-to-end without intermediate token supervision.",
    )
    p_standalone = Passage(
        passage_id="P_G_ALONE",
        paper_id="P_G",
        section="Dataset",
        text="Frame-level gloss annotations were manually verified for the Phoenix benchmark.",
    )
    quote_comp = "We evaluate Sign2(Gloss+Text) end-to-end without intermediate token supervision."
    claim_gloss = "Frame-level gloss annotations were manually verified on Phoenix."

    # Composite passage alone must not match standalone gloss concept or support the claim
    assert _match_best_passages_for_text("gloss annotations", [p_composite]) == []
    status_bad, _ = _assess_claim_support(
        claim_gloss,
        [p_composite],
        _verify_single(quote_comp, [p_composite]),
        had_passages=True,
    )
    assert status_bad == "quote_verified_claim_unverified"

    # Standalone gloss passage must match properly
    matched_standalone = _match_best_passages_for_text("gloss annotations verified", [p_composite, p_standalone])
    assert [p.passage_id for p in matched_standalone] == ["P_G_ALONE"]

    # Composite identifier itself should match when explicitly cited by identifier
    matched_ident = _match_best_passages_for_text("Sign2(Gloss+Text) model variant", [p_composite])
    assert [p.passage_id for p in matched_ident] == ["P_G_COMP"]


# ---------------------------------------------------------------------------
# Priority 3: General research-problem alignment vs keyword/domain overlap
# ---------------------------------------------------------------------------


class _MockGapLLM:
    provider = "openai"

    def __init__(self, assessment: Dict[str, Any], components: List[Dict[str, str]] | None = None):
        self.assessment = assessment
        self.components = components or [
            {"component_id": "C1", "statement": "Core gap objective component"}
        ]

    async def complete_json(self, system_prompt: str, user_prompt: str, max_tokens: int = 800):
        import json as _json
        import re as _re

        sp = system_prompt.lower()
        up = user_prompt.lower()
        if "break the proposed research gap" in sp or "atomic components" in sp:
            return {"components": self.components, "queries": ["query 1"]}
        if "paper_assessments" in up or "proposed gap (" in up:
            # Discover paper_id actually assigned by gap_validator (typically V1_P1)
            pid = self.assessment["paper_id"]
            psg_ids = list(self.assessment.get("matched_passage_ids") or [])
            m = _re.search(r'"paper_id":\s*"([^"]+)"', user_prompt)
            if m:
                pid = m.group(1)
            assessment = dict(self.assessment)
            assessment["paper_id"] = pid
            assessment.setdefault("domain_relevance", "direct_evidence")
            comp_list = []
            for idx, c in enumerate(self.components):
                if len(self.components) >= 2 and self.assessment.get("relation") == "partially_addresses":
                    st = "addressed" if idx == 0 else "insufficiently_investigated"
                elif self.assessment.get("relation") == "directly_addresses":
                    st = "addressed"
                elif self.assessment.get("relation") == "partially_addresses":
                    st = "partially_addressed"
                else:
                    st = "insufficiently_investigated"
                comp_list.append(
                    {
                        "component_id": c["component_id"],
                        "component_statement": c["statement"],
                        "status": st,
                        "supporting_paper_ids": [pid] if st != "insufficiently_investigated" else [],
                        "supporting_passage_ids": psg_ids if st != "insufficiently_investigated" else [],
                        "explanation": assessment.get("relevance_explanation", ""),
                    }
                )
            return {
                "status": (
                    "Already Addressed"
                    if self.assessment.get("relation") == "directly_addresses"
                    else (
                        "Partially Addressed"
                        if self.assessment.get("relation") == "partially_addresses"
                        else "Insufficient Evidence"
                    )
                ),
                "refined_gap_statement": "Refined statement.",
                "confidence_score": 0.85,
                "synthesis_reasoning": assessment.get("relevance_explanation", ""),
                "recommended_next_step": "Inspect evidence.",
                "component_assessments": comp_list,
                "paper_assessments": [assessment],
            }
        return {}


async def _run_validator_fixture(
    monkeypatch,
    topic: str,
    gap_title: str,
    gap_desc: str,
    paper: PaperRecord,
    llm_assessment: Dict[str, Any],
    components: List[Dict[str, str]] | None = None,
) -> EGRAVState:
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
                gap_id="GAP_TEST",
                title=gap_title,
                description=gap_desc,
                rationale="Evaluation fixture gap.",
                evidence_paper_ids=["SRC_P1"],
                evidence_passage_ids=["SRC_P1_S1"],
            )
        ],
        "llm_client": _MockGapLLM(
            llm_assessment,
            components=components or [{"component_id": "C1", "statement": gap_desc}],
        ),
        "emit": _noop_emit,
    }
    return await run_gap_validator_agent(state)


@pytest.mark.asyncio
async def test_p3_clinical_discharge_summarisation_vs_icd10_billing_rejected(monkeypatch):
    paper = PaperRecord(
        paper_id="BILL_P1",
        title="Automated ICD-10 billing code prediction from clinical discharge summaries using LLMs",
        abstract=(
            "We apply large language models to assign ICD-10 medical billing codes from hospital "
            "discharge summaries, evaluating billing reimbursement precision and micro-F1."
        ),
        url="https://example.org/bill",
        source="semantic_scholar",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="BILL_P1_S1",
                paper_id="BILL_P1",
                section="Abstract",
                text=(
                    "We apply large language models to assign ICD-10 medical billing codes from hospital "
                    "discharge summaries, evaluating billing reimbursement precision and micro-F1."
                ),
            )
        ],
    )
    out = await _run_validator_fixture(
        monkeypatch,
        topic="Clinical LLM discharge summarization",
        gap_title="Temporal dosage factual verification in clinical LLM discharge summaries",
        gap_desc=(
            "Validate medication dosage temporal consistency and faithful patient history generation "
            "when summarizing clinical discharge narratives."
        ),
        paper=paper,
        llm_assessment={
            "paper_id": "BILL_P1",
            "relation": "directly_addresses",
            "overlap_score": 0.85,
            "relevance_explanation": "Uses clinical discharge summaries and LLMs.",
            "implementation_status": "implemented_solution",
            "matched_passage_ids": ["BILL_P1_S1"],
        },
    )
    vg = out["validated_gaps"][0]
    assert vg.status == "Insufficient Evidence"
    assert vg.evidence_papers[0].relation != "directly_addresses"


@pytest.mark.asyncio
async def test_p3_medical_image_classification_vs_clinical_text_summarisation_rejected(monkeypatch):
    paper = PaperRecord(
        paper_id="CXR_P1",
        title="Chest X-ray pathology classification with residual convolutional networks",
        abstract="We classify thoracic pneumonia findings in chest radiograph pixels across 50,000 scans.",
        url="https://example.org/cxr",
        source="semantic_scholar",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="CXR_P1_S1",
                paper_id="CXR_P1",
                section="Abstract",
                text="We classify thoracic pneumonia findings in chest radiograph pixels across 50,000 scans.",
            )
        ],
    )
    out = await _run_validator_fixture(
        monkeypatch,
        topic="Clinical LLM discharge summarization",
        gap_title="Faithful clinical narrative generation for inpatient discharge summaries",
        gap_desc="Detect unsupported hallucinations in abstractive clinical text discharge summarization.",
        paper=paper,
        llm_assessment={
            "paper_id": "CXR_P1",
            "relation": "directly_addresses",
            "overlap_score": 0.8,
            "relevance_explanation": "Clinical diagnostic AI model.",
            "implementation_status": "implemented_solution",
            "matched_passage_ids": ["CXR_P1_S1"],
        },
    )
    assert out["validated_gaps"][0].status == "Insufficient Evidence"


@pytest.mark.asyncio
async def test_p3_same_underlying_problem_different_terminology_preserved(monkeypatch):
    paper = PaperRecord(
        paper_id="SYN_P1",
        title="Decentralized multi-hospital MRI representation alignment under inter-site scanner shift",
        abstract=(
            "Clinical centers collaboratively train MRI segmentation without sharing patient scans, "
            "correcting inter-site distribution divergence via proximal parameter regularization."
        ),
        url="https://example.org/syn",
        source="semantic_scholar",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="SYN_P1_S1",
                paper_id="SYN_P1",
                section="Abstract",
                text=(
                    "Clinical centers collaboratively train MRI segmentation without sharing patient scans, "
                    "correcting inter-site distribution divergence via proximal parameter regularization."
                ),
            )
        ],
    )
    out = await _run_validator_fixture(
        monkeypatch,
        topic="Federated medical imaging under non-IID client drift",
        gap_title="Cross-hospital federated MRI segmentation under non-IID client shift",
        gap_desc="Mitigate cross-site distribution shift during decentralized medical imaging training.",
        paper=paper,
        llm_assessment={
            "paper_id": "SYN_P1",
            "relation": "directly_addresses",
            "overlap_score": 0.9,
            "relevance_explanation": "Addresses decentralized hospital MRI training under distribution divergence.",
            "implementation_status": "implemented_solution",
            "matched_passage_ids": ["SYN_P1_S1"],
        },
    )
    assert out["validated_gaps"][0].status == "Already Addressed"


@pytest.mark.asyncio
async def test_p3_shared_terminology_different_tasks_rejected(monkeypatch):
    paper = PaperRecord(
        paper_id="YIELD_P1",
        title="Regional crop disease outbreak and harvest yield forecasting from seasonal weather logs",
        abstract=(
            "We predict county-level agricultural crop disease incidence and seasonal yield volume "
            "from meteorological rainfall and humidity time series."
        ),
        url="https://example.org/yield",
        source="semantic_scholar",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="YIELD_P1_S1",
                paper_id="YIELD_P1",
                section="Abstract",
                text=(
                    "We predict county-level agricultural crop disease incidence and seasonal yield volume "
                    "from meteorological rainfall and humidity time series."
                ),
            )
        ],
    )
    out = await _run_validator_fixture(
        monkeypatch,
        topic="Precision crop disease computer vision",
        gap_title="Fine-grained pixel lesion mask segmentation on smartphone leaf imagery",
        gap_desc="Segment individual necrotic leaf lesions in close-up RGB foliage photographs.",
        paper=paper,
        llm_assessment={
            "paper_id": "YIELD_P1",
            "relation": "directly_addresses",
            "overlap_score": 0.85,
            "relevance_explanation": "Studies crop disease.",
            "implementation_status": "implemented_solution",
            "matched_passage_ids": ["YIELD_P1_S1"],
        },
    )
    assert out["validated_gaps"][0].status == "Insufficient Evidence"


@pytest.mark.asyncio
async def test_p3_cross_domain_methodological_contribution_preserved(monkeypatch):
    paper = PaperRecord(
        paper_id="XDOM_P1",
        title="Illumination-invariant representation alignment under uncontrolled outdoor sunlight shifts",
        abstract=(
            "We normalize outdoor illumination and harsh shadow artifacts for field vision encoders, "
            "improving cross-lighting domain generalization without edge quantization deployment."
        ),
        url="https://example.org/xdom",
        source="semantic_scholar",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="XDOM_P1_S1",
                paper_id="XDOM_P1",
                section="Abstract",
                text=(
                    "We normalize outdoor illumination and harsh shadow artifacts for field vision encoders, "
                    "improving cross-lighting domain generalization without edge quantization deployment."
                ),
            )
        ],
    )
    out = await _run_validator_fixture(
        monkeypatch,
        topic="Mobile field plant pathology vision",
        gap_title="Outdoor sunlight-robust field vision models quantized for mobile pathology deployment",
        gap_desc=(
            "Address outdoor lighting and shadow distribution shifts while enabling 8-bit quantized "
            "deployment on offline mobile phones."
        ),
        paper=paper,
        llm_assessment={
            "paper_id": "XDOM_P1",
            "relation": "partially_addresses",
            "overlap_score": 0.72,
            "relevance_explanation": "Addresses outdoor lighting shift in vision models without mobile quantization.",
            "implementation_status": "implemented_solution",
            "matched_passage_ids": ["XDOM_P1_S1"],
        },
        components=[
            {"component_id": "C1", "statement": "Outdoor lighting and shadow distribution shift robustness"},
            {"component_id": "C2", "statement": "8-bit quantized deployment on offline mobile phones"},
        ],
    )
    assert out["validated_gaps"][0].status == "Partially Addressed"


def test_p3_insufficient_evidence_to_establish_problem_equivalence():
    paper = PaperRecord(
        paper_id="VAGUE_P1",
        title="Deep neural networks for hospital workflow efficiency analysis",
        abstract="We survey organizational bottlenecks in hospital administrative pipelines.",
        url="https://example.org/vague",
        source="semantic_scholar",
        passages=[
            Passage(
                passage_id="VAGUE_P1_S1",
                paper_id="VAGUE_P1",
                section="Abstract",
                text="We survey organizational bottlenecks in hospital administrative pipelines.",
            )
        ],
    )
    matched = [
        MatchedPassage(
            passage_id="VAGUE_P1_S1",
            section="Abstract",
            quote="We survey organizational bottlenecks in hospital administrative pipelines.",
            similarity_score=0.18,
            nli_label="neutral",
            entailment_score=0.12,
        )
    ]
    tier, _ = assess_domain_relevance(
        "Clinical interoperability validation",
        "Automated FHIR resource schema validation for structured electronic health record exchange",
        paper,
    )
    aligned, reason = assess_research_problem_alignment(
        "Clinical interoperability validation",
        "Automated FHIR resource schema validation for structured electronic health record exchange",
        paper,
        matched,
        {"overlap_score": 0.25},
    )
    assert aligned is False
    assert tier in {"related_domain", "irrelevant"}
    assert "insufficient" in reason.lower() or "distinct" in reason.lower() or "weak" in reason.lower()
