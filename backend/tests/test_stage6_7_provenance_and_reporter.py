from __future__ import annotations

import json

import pytest

from app.agents.analysis import run_analysis_agent
from app.agents.comparative import run_comparative_agent
from app.agents.gap_identifier import run_gap_identifier_agent
from app.agents.gap_validator import run_gap_validator_agent
from app.agents.reporter import _build_markdown_report
from app.llm.client import LLMClient
from app.schemas import (
    AnalysisRequest,
    ComparativeAnalysis,
    ComparativeMatrixRow,
    DiscoveryStats,
    EvidenceClaim,
    FailedPaperAnalysis,
    LLMConfig,
    PaperExtraction,
    PaperRecord,
    Passage,
    ProposedGap,
    ProvenanceRef,
)


async def _noop_emit(_ev, _pl):
    return None


@pytest.mark.asyncio
async def test_stage3_and_stage5_attribution_claim_support_and_missing_statuses(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-stage3-5")

    full_paper = PaperRecord(
        paper_id="P1",
        title="Sign Language Translation with Joint CTC",
        url="https://example.org/p1",
        source="arxiv",
        access_type="full_text_pdf",
        total_pages=8,
        pages_processed=8,
        content_pages_processed=7,
        reference_pages_excluded=1,
        pages_not_processed=0,
        extraction_complete=True,
        passages=[
            Passage(
                passage_id="P1_S1",
                paper_id="P1",
                section="Related Work",
                text="Prior work by Camgoz et al. [12] reported 18.40 BLEU-4 on PHOENIX14T.",
                page_number=2,
                block_type="narrative",
            ),
            Passage(
                passage_id="P1_S2",
                paper_id="P1",
                section="Experimental Results",
                text="Our proposed model achieves 21.80 BLEU-4 on PHOENIX14T, outperforming baseline [12].",
                page_number=6,
                block_type="table",
            ),
            Passage(
                passage_id="P1_S3",
                paper_id="P1",
                section="Limitations",
                text="Performance degrades under severe occlusion and noisy backgrounds.",
                page_number=7,
                block_type="narrative",
            ),
        ],
    )
    partial_paper = PaperRecord(
        paper_id="P2",
        title="Partial Coverage Sign Study",
        url="https://example.org/p2",
        source="openalex",
        access_type="partial_text",
        total_pages=12,
        pages_processed=4,
        extraction_complete=False,
        truncation_reason="Processed 4 of 12 pages",
        passages=[
            Passage(
                passage_id="P2_S1",
                paper_id="P2",
                section="Abstract",
                text="We evaluate sign recognition on WLASL.",
                page_number=1,
                block_type="narrative",
            )
        ],
    )

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        if "Analyze paper P1:" in user_prompt:
            return json.dumps(
                {
                    "paper_type": "empirical_study",
                    "problem_addressed": "Sign language translation",
                    "research_objectives": ["Joint recognition and translation"],
                    "methodologies": ["Transformer with CTC"],
                    "models_and_algorithms": ["SignTransformer"],
                    "datasets_used": [],
                    "evaluation_metrics": ["BLEU-4"],
                    "own_experimental_results": [
                        "Our proposed model achieves 21.80 BLEU-4 on PHOENIX14T, outperforming baseline [12]."
                    ],
                    "quoted_literature_results": [
                        "Prior work by Camgoz et al. [12] reported 18.40 BLEU-4 on PHOENIX14T."
                    ],
                    "limitations": [
                        {
                            "claim": "Performance degrades under severe occlusion and noisy backgrounds.",
                            "passage_ids": ["P1_S3"],
                            "evidence_quotes": ["Performance degrades under severe occlusion"],
                        },
                        {
                            "claim": "Model achieves 99.9% accuracy on ImageNet21K.",
                            "passage_ids": ["P1_S3"],
                            "evidence_quotes": ["Performance degrades under severe occlusion"],
                        },
                        {
                            "claim": "Completely fabricated limitation with no matching quote.",
                            "passage_ids": ["P1_S1"],
                            "evidence_quotes": ["This quote does not exist anywhere"],
                        },
                    ],
                    "future_directions": [],
                    "key_findings": [
                        {
                            "claim": "Our model reaches 21.80 BLEU-4 on PHOENIX14T.",
                            "passage_ids": ["P1_S2"],
                            "evidence_quotes": ["21.80 BLEU-4 on PHOENIX14T"],
                        }
                    ],
                }
            )
        return json.dumps(
            {
                "paper_type": "empirical_study",
                "problem_addressed": "Sign recognition on WLASL",
                "research_objectives": ["Evaluate WLASL"],
                "methodologies": [],
                "models_and_algorithms": [],
                "datasets_used": ["WLASL"],
                "evaluation_metrics": [],
                "own_experimental_results": [],
                "quoted_literature_results": [],
                "limitations": [],
                "future_directions": [],
                "key_findings": [],
            }
        )

    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    res = await run_analysis_agent(
        {
            "run_id": "stage3_5_test",
            "papers": [full_paper, partial_paper],
            "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
            "emit": _noop_emit,
            "agent_timings": {},
        }
    )
    ex1, ex2 = res["extractions"]

    # Attribution separation: comparative benchmark vs cited literature
    attrs_p1 = {it.text: it.attribution for it in ex1.attributed_results}
    assert any(
        "21.80 BLEU-4" in txt and attr == "comparative_benchmark"
        for txt, attr in attrs_p1.items()
    )
    assert any(
        "18.40 BLEU-4" in txt and attr == "cited_literature"
        for txt, attr in attrs_p1.items()
    )

    # 3-way claim support status & rejected_claims audit list
    assert ex1.limitations[0].claim_support_status == "supported"
    assert ex1.limitations[0].provenance_refs[0].page_number == 7
    assert ex1.limitations[1].claim_support_status == "quote_verified_claim_unverified"
    assert ex1.limitations[2].claim_support_status == "unverified_rejected"
    assert ex1.key_findings[0].claim_support_status == "supported"
    assert ex1.key_findings[0].provenance_refs[0].block_type == "table"
    assert len(ex1.rejected_claims) == 2

    # 4-way missing-info statuses: full text -> not_reported_in_paper; partial -> incomplete_paper_coverage
    assert ex1.field_statuses["datasets_used"] == "not_reported_in_paper"
    assert ex1.field_statuses["future_directions"] == "not_reported_in_paper"
    assert ex2.field_statuses["datasets_used"] == "reported"
    assert ex2.field_statuses["methodologies"] == "incomplete_paper_coverage"
    assert ex2.field_statuses["own_experimental_results"] == "incomplete_paper_coverage"


@pytest.mark.asyncio
async def test_stage4_and_stage5_comparative_and_gap_identifier_provenance(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-stage4")

    p1 = PaperRecord(
        paper_id="P1",
        title="Paper One",
        url="https://example.org/p1",
        source="arxiv",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="P1_S1",
                paper_id="P1",
                section="Experimental Results",
                text="Our Transformer model achieves 21.80 BLEU-4 on PHOENIX14T.",
                page_number=7,
                block_type="table",
            ),
            Passage(
                passage_id="P1_S2",
                paper_id="P1",
                section="Limitations",
                text="Limited evaluation on noisy field lighting.",
                page_number=8,
                block_type="narrative",
            ),
        ],
    )
    p2 = PaperRecord(
        paper_id="P2",
        title="Paper Two (Failed Analysis)",
        url="https://example.org/p2",
        source="openalex",
        access_type="abstract_only",
        passages=[
            Passage(
                passage_id="P2_S1",
                paper_id="P2",
                section="Abstract",
                text="Abstract text for P2.",
            )
        ],
    )
    p3 = PaperRecord(
        paper_id="P3",
        title="Paper Three (Failed Analysis)",
        url="https://example.org/p3",
        source="openalex",
        access_type="abstract_only",
        passages=[
            Passage(
                passage_id="P3_S1",
                paper_id="P3",
                section="Abstract",
                text="Abstract text for P3.",
            )
        ],
    )
    ex1 = PaperExtraction(
        paper_id="P1",
        title="Paper One",
        url="https://example.org/p1",
        access_type="full_text_pdf",
        problem_addressed="SLT",
        methodologies=["Transformer"],
        datasets_used=["PHOENIX14T"],
        own_experimental_results=["21.80 BLEU-4"],
        limitations=[
            EvidenceClaim(
                claim="Limited evaluation on noisy field lighting.",
                passage_ids=["P1_S2"],
                evidence_quotes=["Limited evaluation on noisy field lighting."],
                claim_support_status="supported",
                provenance_refs=[
                    ProvenanceRef(
                        paper_id="P1",
                        passage_id="P1_S2",
                        page_number=8,
                        section="Limitations",
                        block_type="narrative",
                        valid=True,
                    )
                ],
            )
        ],
        field_statuses={
            "methodologies": "reported",
            "datasets_used": "reported",
            "own_experimental_results": "reported",
            "limitations": "reported",
            "future_directions": "not_reported_in_paper",
        },
    )
    ex2 = PaperExtraction(
        paper_id="P2",
        title="Paper Two",
        url="https://example.org/p2",
        source="openalex",
        access_type="abstract_only",
        problem_addressed="SLR",
        methodologies=["CNN"],
        datasets_used=["WLASL"],
        own_experimental_results=["Not reported in available text"],
        limitations=[EvidenceClaim(claim="Not reported in available text", passage_ids=[])],
        field_statuses={
            "methodologies": "reported",
            "datasets_used": "reported",
            "limitations": "incomplete_paper_coverage",
        },
    )
    fp3 = FailedPaperAnalysis(
        paper_id="P3",
        title="Paper Three (Failed Analysis)",
        error_type="malformed_json",
        reason="JSON parse failed",
        provider="openai",
        model="gpt-4o-mini",
        passage_ids=["P3_S1"],
    )

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        if "You MUST include comparison_matrix rows" in user_prompt:
            return json.dumps(
                {
                    "common_methodologies": ["Transformer", "CNN"],
                    "approach_differences": ["P1 uses Transformer, P2 uses CNN"],
                    "shared_limitations": [
                        {
                            "theme": "Field lighting robustness",
                            "description": "Unvalidated in field lighting",
                            "paper_ids": ["P1"],
                        }
                    ],
                    "underexplored_areas": ["Noisy field lighting"],
                    "conflicting_or_complementary_findings": [],
                    "dataset_and_setting_differences": [],
                    "evidence_citations": [
                        "P1_S2 shows lighting gap",
                        "P9_S99 fabricated citation",
                    ],
                    "suggested_future_directions": ["Test noisy field lighting"],
                    "comparison_matrix": [
                        {
                            "dimension": "Limitations",
                            "synthesis": "Field lighting remains untested",
                            "paper_notes": {"P1": "Noisy field lighting", "P2": ""},
                        }
                    ],
                }
            )
        return json.dumps(
            {
                "proposed_gaps": [
                    {
                        "gap_id": "G1",
                        "title": "Noisy field lighting robustness gap",
                        "description": "Models lack evaluation under noisy field lighting.",
                        "rationale": "P1 notes noisy lighting limits.",
                        "evidence_paper_ids": ["P1", "P99"],
                        "evidence_passage_ids": ["P1_S2", "P1_S999"],
                        "evidence_quotes": [
                            "Limited evaluation on noisy field lighting.",
                            "Fabricated quote not in corpus",
                        ],
                        "comparative_links": ["Shared Limitation: Field lighting robustness (P1)"],
                        "initial_confidence": 0.74,
                    }
                ],
                "gap_generation_note": "",
            }
        )

    monkeypatch.setattr(LLMClient, "complete", fake_complete)
    llm = LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini"))

    # Restricted single-extraction + failed-paper branch
    partial_comp_res = await run_comparative_agent(
        {
            "run_id": "stage4_partial",
            "request": AnalysisRequest(topic="Sign Language Translation", max_gaps=2),
            "papers": [p1, p3],
            "extractions": [ex1],
            "failed_papers": [fp3],
            "llm_client": llm,
            "emit": _noop_emit,
            "agent_timings": {},
        }
    )
    partial_row = partial_comp_res["comparative_analysis"].comparison_matrix[0]
    assert partial_row.paper_missing_status["P1"] == "reported"
    assert partial_row.paper_missing_status["P3"] == "extraction_failed"

    # Full matrix with 2 completed papers + 1 failed paper
    comp_res = await run_comparative_agent(
        {
            "run_id": "stage4_test",
            "request": AnalysisRequest(topic="Sign Language Translation", max_gaps=2),
            "papers": [p1, p2, p3],
            "extractions": [ex1, ex2],
            "failed_papers": [fp3],
            "llm_client": llm,
            "emit": _noop_emit,
            "agent_timings": {},
        }
    )
    comp = comp_res["comparative_analysis"]
    lim_row = comp.comparison_matrix[0]
    assert lim_row.paper_missing_status["P1"] == "reported"
    assert lim_row.paper_missing_status["P2"] == "incomplete_paper_coverage"
    assert lim_row.paper_missing_status["P3"] == "extraction_failed"
    assert lim_row.paper_notes["P2"] == "Not available (incomplete paper coverage)"
    assert lim_row.paper_notes["P3"] == "Not extracted (analysis failed)"
    assert lim_row.paper_provenance["P1"][0].passage_id == "P1_S2"
    assert lim_row.paper_provenance["P1"][0].page_number == 8
    assert any(r.passage_id == "P1_S2" and r.valid for r in comp.validated_citations)
    assert any(r.passage_id == "P9_S99" and not r.valid for r in comp.validated_citations)
    assert "P9_S99 fabricated citation" in comp.invalid_citations

    from app.nlp.vector_store import PassageVectorStore

    vs = PassageVectorStore(embedding_mode="tfidf_faiss")
    await vs.build(p1.passages)

    gap_res = await run_gap_identifier_agent(
        {
            "run_id": "stage4_test",
            "request": AnalysisRequest(topic="Sign Language Translation", max_gaps=2),
            "papers": [p1, p2, p3],
            "extractions": [ex1, ex2],
            "comparative_analysis": comp,
            "vector_store": vs,
            "llm_client": llm,
            "emit": _noop_emit,
            "agent_timings": {},
        }
    )
    pg = gap_res["proposed_gaps"][0]
    assert pg.evidence_paper_ids == ["P1"]
    assert pg.evidence_passage_ids == ["P1_S2"]
    assert pg.evidence_quotes == ["Limited evaluation on noisy field lighting."]
    assert any(r.passage_id == "P1_S2" and r.valid and r.page_number == 8 for r in pg.provenance_refs)
    assert any(r.passage_id == "P1_S999" and not r.valid for r in pg.provenance_refs)
    assert "invalid_paper:P99" in pg.invalid_references
    assert "invalid_passage:P1_S999" in pg.invalid_references
    assert any(x.startswith("unverified_quote:") for x in pg.invalid_references)
    assert pg.comparative_links == ["Shared Limitation: Field lighting robustness (P1)"]


@pytest.mark.asyncio
async def test_stage5_and_stage6_validator_zero_candidate_fast_path_and_reporter(monkeypatch):
    import app.agents.gap_validator as val_mod

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-stage5-6")

    # 1. Zero domain-relevant candidates + RATE_LIMITED S2 -> extraction_failed without unnecessary eval LLM call
    eval_calls = 0

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        nonlocal eval_calls
        if '"queries"' in user_prompt:
            return '{"components": [{"component_id": "C1", "statement": "Field lighting robustness"}], "queries": ["crop disease field lighting"]}'
        eval_calls += 1
        return "{}"

    async def fake_adv_discover_rate_limited(queries, **kwargs):
        off_domain = PaperRecord(
            paper_id="V1_P1",
            title="Quantum Circuit Optimization Survey",
            url="https://example.org/q1",
            abstract="Quantum error correction with surface codes.",
            source="openalex",
            sources_merged=["openalex"],
        )
        return (
            [off_domain],
            1,
            0,
            {"openalex": 1, "semantic_scholar": 0, "arxiv": 0},
            {"openalex": "ok", "semantic_scholar": "http_429", "arxiv": "ok"},
            0,
            1,
            {
                "openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1},
                "semantic_scholar": {"state": "RATE_LIMITED", "results_count": 0, "retry_after_seconds": 15.0},
                "arxiv": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0},
            },
        )

    monkeypatch.setattr(val_mod, "discover_papers", fake_adv_discover_rate_limited)
    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    init_paper = PaperRecord(
        paper_id="P1",
        title="Crop Disease Detection in Lab",
        url="https://example.org/p1",
        source="arxiv",
        access_type="full_text_pdf",
        total_pages=10,
        pages_processed=10,
        content_pages_processed=8,
        reference_pages_excluded=2,
        pages_not_processed=0,
        extraction_complete=True,
        passages=[
            Passage(
                passage_id="P1_S1",
                paper_id="P1",
                section="Limitations",
                text="Limited outdoor field lighting validation.",
                page_number=8,
                block_type="table",
            )
        ],
    )
    prop_gap = ProposedGap(
        gap_id="G1",
        title="Outdoor field lighting validation",
        description="Lack of outdoor field lighting validation for crop disease models.",
        rationale="P1 notes limited outdoor validation.",
        evidence_paper_ids=["P1"],
        evidence_passage_ids=["P1_S1"],
        evidence_quotes=["Limited outdoor field lighting validation."],
        provenance_refs=[
            ProvenanceRef(
                paper_id="P1",
                passage_id="P1_S1",
                page_number=8,
                section="Limitations",
                block_type="table",
                valid=True,
            )
        ],
        comparative_links=["Comparison Matrix: Limitations"],
        invalid_references=["invalid_passage:P1_S99"],
        initial_confidence=0.7,
    )

    res_rate_lim = await run_gap_validator_agent(
        {
            "request": AnalysisRequest(topic="AI-Based Crop Disease Detection", fetch_pdfs=False, max_gaps=2),
            "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
            "emit": _noop_emit,
            "papers": [init_paper],
            "proposed_gaps": [prop_gap],
            "agent_timings": {},
        }
    )
    vg_fail = res_rate_lim["validated_gaps"][0]
    assert eval_calls == 0  # Fast path ran cleanly without calling LLM eval on empty context!
    assert vg_fail.status == "Insufficient Evidence"
    assert vg_fail.search_outcome_status == "extraction_failed"
    assert vg_fail.sources_detailed_status["semantic_scholar"]["state"] == "RATE_LIMITED"
    assert "source failure(s)" in vg_fail.synthesis_reasoning

    # 2. All sources OK with zero relevant papers -> evidence_not_found_after_search
    async def fake_adv_discover_ok_zero(queries, **kwargs):
        return (
            [],
            0,
            0,
            {"openalex": 0, "semantic_scholar": 0, "arxiv": 0},
            {"openalex": "ok", "semantic_scholar": "ok", "arxiv": "ok"},
            0,
            0,
            {
                "openalex": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0},
                "semantic_scholar": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0},
                "arxiv": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0},
            },
        )

    monkeypatch.setattr(val_mod, "discover_papers", fake_adv_discover_ok_zero)
    res_zero_ok = await run_gap_validator_agent(
        {
            "request": AnalysisRequest(topic="AI-Based Crop Disease Detection", fetch_pdfs=False, max_gaps=2),
            "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
            "emit": _noop_emit,
            "papers": [init_paper],
            "proposed_gaps": [prop_gap],
            "agent_timings": {},
        }
    )
    vg_zero = res_zero_ok["validated_gaps"][0]
    assert vg_zero.status == "Insufficient Evidence"
    assert vg_zero.search_outcome_status == "evidence_not_found_after_search"

    # 3. Verify Stage 6 Reporter markdown includes all new provenance, status, and audit fields
    ex1 = PaperExtraction(
        paper_id="P1",
        title="Crop Disease Detection in Lab",
        url="https://example.org/p1",
        access_type="full_text_pdf",
        problem_addressed="Crop disease detection",
        methodologies=["CNN"],
        models_and_algorithms=["ResNet"],
        datasets_used=["PlantVillage"],
        evaluation_metrics=["F1"],
        own_experimental_results=["94.2% F1 on PlantVillage"],
        limitations=[
            EvidenceClaim(
                claim="Limited outdoor field lighting validation.",
                passage_ids=["P1_S1"],
                evidence_quotes=["Limited outdoor field lighting validation."],
                claim_support_status="supported",
                provenance_refs=[
                    ProvenanceRef(
                        paper_id="P1",
                        passage_id="P1_S1",
                        page_number=8,
                        section="Limitations",
                        block_type="table",
                        valid=True,
                    )
                ],
            )
        ],
        future_directions=[EvidenceClaim(claim="Not reported in available text", passage_ids=[])],
        key_findings=[
            EvidenceClaim(
                claim="Achieves 94.2% F1 on PlantVillage.",
                passage_ids=["P1_S1"],
                evidence_quotes=["Limited outdoor field lighting validation."],
                claim_support_status="quote_verified_claim_unverified",
                provenance_refs=[
                    ProvenanceRef(paper_id="P1", passage_id="P1_S1", page_number=8, section="Limitations", block_type="table", valid=True)
                ],
            )
        ],
        rejected_claims=[
            EvidenceClaim(
                claim="Unverified claim",
                claim_support_status="unverified_rejected",
                support_reason="No verbatim quote matched.",
            )
        ],
        field_statuses={"future_directions": "not_reported_in_paper"},
        missing_info_reasons={"future_directions": "Full accessible text inspected; item not reported in the paper."},
    )
    comp = ComparativeAnalysis(
        common_methodologies=["CNN"],
        validated_citations=[
            ProvenanceRef(paper_id="P1", passage_id="P1_S1", page_number=8, section="Limitations", block_type="table", valid=True)
        ],
        invalid_citations=["P9_S99"],
        comparison_matrix=[
            ComparativeMatrixRow(
                dimension="Limitations",
                synthesis="Outdoor lighting remains unvalidated.",
                paper_notes={"P1": "Limited outdoor validation"},
                paper_provenance={"P1": [ProvenanceRef(paper_id="P1", passage_id="P1_S1", page_number=8, section="Limitations", block_type="table", valid=True)]},
                paper_missing_status={"P1": "reported"},
            )
        ],
    )
    stats = DiscoveryStats(
        requested_papers=1,
        total_raw_retrieved=3,
        duplicates_removed=0,
        final_selected=1,
        full_text_pdfs_parsed=1,
        abstract_only_papers=0,
        total_passages_indexed=1,
        sources_breakdown={"openalex": 1, "semantic_scholar": 0, "arxiv": 0},
        sources_status={"openalex": "ok", "semantic_scholar": "http_429", "arxiv": "ok"},
        sources_detailed_status={
            "openalex": {"state": "SUCCESS_WITH_RESULTS"},
            "semantic_scholar": {"state": "RATE_LIMITED"},
            "arxiv": {"state": "SUCCESS_ZERO_RESULTS"},
        },
    )
    md = _build_markdown_report(
        {
            "request": AnalysisRequest(topic="AI-Based Crop Disease Detection"),
            "discovery_stats": stats,
            "papers": [init_paper],
            "extractions": [ex1],
            "failed_papers": [],
            "comparative_analysis": comp,
            "proposed_gaps": [prop_gap],
            "validated_gaps": [vg_fail],
        },  # type: ignore[arg-type]
        "Executive summary text.",
    )
    assert "SUCCESS_WITH_RESULTS" in md
    assert "RATE_LIMITED" in md
    assert "8 content + 2 ref-excluded / 10 total (0 unprocessed)" in md
    assert "not_reported_in_paper" in md
    assert "Unverified / Audited Claims" in md
    assert "Validated Citation Provenance" in md
    assert "Invalid / Unresolved Citations" in md
    assert "Invalid / Unverified References" in md
    assert "Search Outcome Status:** `extraction_failed`" in md
    assert "Limitations | p.8 | table" in md


def test_priority1_claim_verification_polarity_units_divergence_and_paraphrase():
    from app.agents.analysis import _assess_claim_support
    from app.retrieval.pdf_parser import verify_quote_against_passages

    pos_psg = Passage(
        passage_id="P1_S10",
        paper_id="P1",
        section="Experimental Results",
        text="Our transformer model achieves 21.80 BLEU-4 on PHOENIX14T, outperforming LSTM baselines at 16 ms latency.",
        page_number=7,
        block_type="table",
    )
    neg_psg = Passage(
        passage_id="P1_S11",
        paper_id="P1",
        section="Limitations",
        text="Performance degrades under severe occlusion and noisy backgrounds.",
        page_number=8,
        block_type="narrative",
    )

    qv_pos = verify_quote_against_passages("21.80 BLEU-4 on PHOENIX14T", [pos_psg], ["P1_S10"])
    qv_pos_num = verify_quote_against_passages("21.80", [pos_psg], ["P1_S10"])
    qv_neg = verify_quote_against_passages("Performance degrades under severe occlusion", [neg_psg], ["P1_S11"])

    # 1. Positive passage paired with negative claim
    st1, _ = _assess_claim_support(
        "Sign language recognition and translation training degrades performance across all datasets.",
        [pos_psg],
        [qv_pos],
        True,
    )
    assert st1 == "quote_verified_claim_unverified"

    # 2. Negative passage paired with positive claim
    st2, _ = _assess_claim_support(
        "The model improves accuracy under severe occlusion and noisy backgrounds.",
        [neg_psg],
        [qv_neg],
        True,
    )
    assert st2 == "quote_verified_claim_unverified"

    # 3. Real numerical quote paired with unrelated claim (bare integer + unit)
    st3_int, _ = _assess_claim_support(
        "The transformer network trains for 500 epochs across 32 layers on PHOENIX14T.",
        [pos_psg],
        [qv_pos_num],
        True,
    )
    assert st3_int == "quote_verified_claim_unverified"

    st3_unit, _ = _assess_claim_support(
        "The transformer runs at 16 GB memory overhead on PHOENIX14T.",
        [pos_psg],
        [qv_pos_num],
        True,
    )
    assert st3_unit == "quote_verified_claim_unverified"

    # 4. Real quotation paired with topic-divergent claim sharing generic domain words
    st4, _ = _assess_claim_support(
        "Sign language recognition and translation networks use reinforcement learning over audio spectrograms.",
        [pos_psg],
        [qv_pos],
        True,
    )
    assert st4 == "quote_verified_claim_unverified"

    # 5. Valid paraphrased claims must NOT be rejected
    st5_pos, _ = _assess_claim_support(
        "Overall, the proposed transformer surpasses LSTM baselines with 21.80 BLEU-4 on PHOENIX14T at 16 ms latency.",
        [pos_psg],
        [qv_pos],
        True,
    )
    assert st5_pos == "supported"

    st5_neg, _ = _assess_claim_support(
        "Accuracy drops when severe occlusion and background noise occur.",
        [neg_psg],
        [qv_neg],
        True,
    )
    assert st5_neg == "supported"


def test_priority5_short_token_provenance_matching():
    from app.agents.analysis import _match_best_passages_for_text

    psg_f14 = Passage(
        passage_id="P1_S1",
        paper_id="P1",
        section="Methodology",
        text="We use an F14 camera sensor and training pipeline with detailed augmentation.",
        page_number=2,
    )
    psg_f1 = Passage(
        passage_id="P1_S2",
        paper_id="P1",
        section="Experimental Results",
        text="Evaluation reports macro F1 score and precision across test splits.",
        page_number=6,
    )
    psg_ai = Passage(
        passage_id="P1_S3",
        paper_id="P1",
        section="Introduction",
        text="Generative AI systems are applied to automated pathology.",
        page_number=1,
    )

    # F1 must match P1_S2 ('macro F1 score'), never P1_S1 ('F14')
    matched_f1 = _match_best_passages_for_text("F1", [psg_f14, psg_f1])
    assert [p.passage_id for p in matched_f1] == ["P1_S2"]

    # AI must match P1_S3 ('Generative AI'), never P1_S1 ('training', 'detailed')
    matched_ai = _match_best_passages_for_text("AI", [psg_f14, psg_ai])
    assert [p.passage_id for p in matched_ai] == ["P1_S3"]

    # Arbitrary 1- or 2-character tokens must NOT create false provenance
    assert _match_best_passages_for_text("in", [psg_f14, psg_f1, psg_ai]) == []
    assert _match_best_passages_for_text("a", [psg_f14, psg_f1, psg_ai]) == []
    assert _match_best_passages_for_text("xy", [psg_f14, psg_f1, psg_ai]) == []


@pytest.mark.asyncio
async def test_priority2_gap_identifier_rejects_fabricated_quotes_and_no_passages(monkeypatch):
    from app.nlp.vector_store import PassageVectorStore

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-prio2")

    p1 = PaperRecord(
        paper_id="P1",
        title="Sign Language Study",
        url="https://example.org/p1",
        source="arxiv",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="P1_S1",
                paper_id="P1",
                section="Abstract",
                text="We evaluate sign language translation on PHOENIX14T.",
                page_number=1,
            ),
            Passage(
                passage_id="P1_S2",
                paper_id="P1",
                section="Limitations",
                text="Models struggle under heavy motion blur and poor lighting.",
                page_number=8,
            ),
        ],
    )
    ex1 = PaperExtraction(
        paper_id="P1",
        title="Sign Language Study",
        url="https://example.org/p1",
        access_type="full_text_pdf",
        problem_addressed="SLT",
    )
    comp = ComparativeAnalysis()

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        return json.dumps(
            {
                "proposed_gaps": [
                    {
                        "gap_id": "G1",
                        "title": "Valid passage with fabricated quote",
                        "description": "Gap 1 description",
                        "rationale": "Rationale 1",
                        "evidence_paper_ids": ["P1"],
                        "evidence_passage_ids": ["P1_S2"],
                        "evidence_quotes": ["Completely fabricated quote absent from paper"],
                        "initial_confidence": 0.7,
                    },
                    {
                        "gap_id": "G2",
                        "title": "Invalid passage ID",
                        "description": "Gap 2 description",
                        "rationale": "Rationale 2",
                        "evidence_paper_ids": ["P1"],
                        "evidence_passage_ids": ["P1_S999"],
                        "evidence_quotes": [],
                        "initial_confidence": 0.6,
                    },
                    {
                        "gap_id": "G3",
                        "title": "Valid passage and valid quote",
                        "description": "Gap 3 description",
                        "rationale": "Rationale 3",
                        "evidence_paper_ids": ["P1"],
                        "evidence_passage_ids": ["P1_S2"],
                        "evidence_quotes": ["heavy motion blur and poor lighting"],
                        "initial_confidence": 0.8,
                    },
                ]
            }
        )

    monkeypatch.setattr(LLMClient, "complete", fake_complete)
    llm = LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini"))
    vs = PassageVectorStore(embedding_mode="tfidf_faiss")
    await vs.build(p1.passages)

    res = await run_gap_identifier_agent(
        {
            "run_id": "prio2_test",
            "request": AnalysisRequest(topic="Sign Language Translation", max_gaps=4),
            "papers": [p1],
            "extractions": [ex1],
            "comparative_analysis": comp,
            "vector_store": vs,
            "llm_client": llm,
            "emit": _noop_emit,
            "agent_timings": {},
        }
    )
    g1, g2, g3 = res["proposed_gaps"]

    # G1: valid passage ID paired with fabricated quote must NOT stay accepted evidence
    assert g1.evidence_passage_ids == []
    assert g1.evidence_quotes == []
    assert len(g1.provenance_refs) == 1
    assert g1.provenance_refs[0].passage_id == "P1_S2"
    assert g1.provenance_refs[0].valid is False
    assert any("unverified_quote:" in r for r in g1.invalid_references)
    assert any("unverified_passage_quote_mismatch:P1_S2" in r for r in g1.invalid_references)
    assert g1.quote_verifications[0].verification_status == "unverified_rejected"
    assert g1.quote_verifications[0].original_quote == "Completely fabricated quote absent from paper"

    # G2: invalid passage ID
    assert g2.evidence_passage_ids == []
    assert g2.provenance_refs[0].passage_id == "P1_S999"
    assert g2.provenance_refs[0].valid is False
    assert "invalid_passage:P1_S999" in g2.invalid_references

    # G3: valid passage + valid quote
    assert g3.evidence_passage_ids == ["P1_S2"]
    assert g3.evidence_quotes == ["heavy motion blur and poor lighting"]
    assert g3.provenance_refs[0].valid is True
    assert g3.provenance_refs[0].page_number == 8
    assert g3.invalid_references == []

    # No passages available case must reject unverified quotations
    p_empty = PaperRecord(
        paper_id="P1",
        title="No Passages Paper",
        url="https://example.org/p1",
        source="openalex",
        access_type="abstract_only",
        passages=[],
    )
    res_empty = await run_gap_identifier_agent(
        {
            "run_id": "prio2_empty",
            "request": AnalysisRequest(topic="Sign Language Translation", max_gaps=4),
            "papers": [p_empty],
            "extractions": [ex1],
            "comparative_analysis": comp,
            "vector_store": vs,
            "llm_client": llm,
            "emit": _noop_emit,
            "agent_timings": {},
        }
    )
    g_empty = res_empty["proposed_gaps"][2]
    assert g_empty.evidence_quotes == []
    assert g_empty.evidence_passage_ids == []
    assert g_empty.quote_verifications[0].verification_status == "unverified_rejected"
    assert any("unverified_quote_no_passages:" in r for r in g_empty.invalid_references)


@pytest.mark.asyncio
async def test_priority3_comparative_matrix_all_nine_dimensions(monkeypatch):
    from app.agents.analysis import NOT_REPORTED
    from app.schemas import AttributedItem

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-prio3")

    dimensions = [
        "Research Objectives",
        "Methodologies",
        "Models & Algorithms",
        "Datasets",
        "Experimental Settings",
        "Evaluation Metrics",
        "Experimental Results",
        "Limitations",
        "Future Research Directions",
    ]

    p1 = PaperRecord(
        paper_id="P1",
        title="Complete Empirical Paper",
        url="https://example.org/p1",
        source="arxiv",
        access_type="full_text_pdf",
        extraction_complete=True,
        passages=[
            Passage(passage_id="P1_S1", paper_id="P1", section="Abstract", text="Our objective is continuous sign language translation using SignTransformer.", page_number=1),
            Passage(passage_id="P1_S2", paper_id="P1", section="Methodology", text="We employ a CTC-regularized Transformer encoder with SignTransformer layers.", page_number=4),
            Passage(passage_id="P1_S3", paper_id="P1", section="Datasets", text="Experiments evaluate on PHOENIX14T under standard split protocols.", page_number=5),
            Passage(passage_id="P1_S4", paper_id="P1", section="Experimental Results", text="We report BLEU-4 and WER, achieving 21.80 BLEU-4 on PHOENIX14T.", page_number=7, block_type="table"),
            Passage(passage_id="P1_S5", paper_id="P1", section="Limitations", text="Limited generalization to noisy backgrounds.", page_number=8),
            Passage(passage_id="P1_S6", paper_id="P1", section="Future Work", text="Future work will test cross-corpus adaptation.", page_number=8),
        ],
    )
    p2 = PaperRecord(
        paper_id="P2",
        title="Full PDF With Unreported Fields",
        url="https://example.org/p2",
        source="arxiv",
        access_type="full_text_pdf",
        extraction_complete=True,
        passages=[Passage(passage_id="P2_S1", paper_id="P2", section="Abstract", text="Conceptual essay without experiments.", page_number=1)],
    )
    p3 = PaperRecord(
        paper_id="P3",
        title="Incomplete Abstract-Only Paper",
        url="https://example.org/p3",
        source="openalex",
        access_type="abstract_only",
        extraction_complete=False,
        passages=[Passage(passage_id="P3_S1", paper_id="P3", section="Abstract", text="Short abstract only.")],
    )
    p4 = PaperRecord(
        paper_id="P4",
        title="Failed Analysis Paper",
        url="https://example.org/p4",
        source="openalex",
        access_type="abstract_only",
        passages=[Passage(passage_id="P4_S1", paper_id="P4", section="Abstract", text="Failed extraction.")],
    )

    def _prov(pid: str, page: int, sec: str) -> ProvenanceRef:
        return ProvenanceRef(paper_id="P1", passage_id=pid, page_number=page, section=sec, block_type="narrative", valid=True)

    ex1 = PaperExtraction(
        paper_id="P1",
        title="Complete Empirical Paper",
        url="https://example.org/p1",
        access_type="full_text_pdf",
        problem_addressed="Continuous sign language translation",
        research_objectives=["Continuous sign language translation using SignTransformer"],
        methodologies=["CTC-regularized Transformer encoder"],
        models_and_algorithms=["SignTransformer"],
        datasets_used=["PHOENIX14T"],
        evaluation_metrics=["BLEU-4", "WER"],
        own_experimental_results=["21.80 BLEU-4 on PHOENIX14T"],
        attributed_methodologies=[AttributedItem(text="CTC-regularized Transformer", attribution="own_finding", passage_ids=["P1_S2"], provenance_refs=[_prov("P1_S2", 4, "Methodology")])],
        attributed_datasets=[AttributedItem(text="PHOENIX14T", attribution="own_finding", passage_ids=["P1_S3"], provenance_refs=[_prov("P1_S3", 5, "Datasets")])],
        attributed_metrics=[AttributedItem(text="BLEU-4", attribution="own_finding", passage_ids=["P1_S4"], provenance_refs=[_prov("P1_S4", 7, "Experimental Results")])],
        attributed_results=[AttributedItem(text="21.80 BLEU-4", attribution="own_finding", passage_ids=["P1_S4"], provenance_refs=[_prov("P1_S4", 7, "Experimental Results")])],
        limitations=[EvidenceClaim(claim="Noisy backgrounds", passage_ids=["P1_S5"], provenance_refs=[_prov("P1_S5", 8, "Limitations")])],
        future_directions=[EvidenceClaim(claim="Cross-corpus adaptation", passage_ids=["P1_S6"], provenance_refs=[_prov("P1_S6", 8, "Future Work")])],
        field_statuses={
            "research_objectives": "reported",
            "methodologies": "reported",
            "models_and_algorithms": "reported",
            "datasets_used": "reported",
            "evaluation_metrics": "reported",
            "own_experimental_results": "reported",
            "limitations": "reported",
            "future_directions": "reported",
        },
    )
    ex2 = PaperExtraction(
        paper_id="P2",
        title="Full PDF With Unreported Fields",
        url="https://example.org/p2",
        access_type="full_text_pdf",
        problem_addressed="Conceptual discussion",
        research_objectives=[NOT_REPORTED],
        methodologies=[NOT_REPORTED],
        models_and_algorithms=[NOT_REPORTED],
        datasets_used=[NOT_REPORTED],
        evaluation_metrics=[NOT_REPORTED],
        own_experimental_results=[NOT_REPORTED],
        limitations=[EvidenceClaim(claim=NOT_REPORTED, passage_ids=[])],
        future_directions=[EvidenceClaim(claim=NOT_REPORTED, passage_ids=[])],
        field_statuses={
            "research_objectives": "not_reported_in_paper",
            "methodologies": "not_reported_in_paper",
            "models_and_algorithms": "not_reported_in_paper",
            "datasets_used": "not_reported_in_paper",
            "evaluation_metrics": "not_reported_in_paper",
            "own_experimental_results": "not_reported_in_paper",
            "limitations": "not_reported_in_paper",
            "future_directions": "not_reported_in_paper",
        },
    )
    ex3 = PaperExtraction(
        paper_id="P3",
        title="Incomplete Abstract-Only Paper",
        url="https://example.org/p3",
        access_type="abstract_only",
        problem_addressed="Abstract only",
        research_objectives=[NOT_REPORTED],
        methodologies=[NOT_REPORTED],
        models_and_algorithms=[NOT_REPORTED],
        datasets_used=[NOT_REPORTED],
        evaluation_metrics=[NOT_REPORTED],
        own_experimental_results=[NOT_REPORTED],
        limitations=[EvidenceClaim(claim=NOT_REPORTED, passage_ids=[])],
        future_directions=[EvidenceClaim(claim=NOT_REPORTED, passage_ids=[])],
        field_statuses={
            "research_objectives": "incomplete_paper_coverage",
            "methodologies": "incomplete_paper_coverage",
            "models_and_algorithms": "incomplete_paper_coverage",
            "datasets_used": "incomplete_paper_coverage",
            "evaluation_metrics": "incomplete_paper_coverage",
            "own_experimental_results": "incomplete_paper_coverage",
            "limitations": "incomplete_paper_coverage",
            "future_directions": "incomplete_paper_coverage",
        },
    )
    fp4 = FailedPaperAnalysis(
        paper_id="P4",
        title="Failed Analysis Paper",
        error_type="timeout",
        reason="Timeout",
        provider="openai",
        model="gpt-4o-mini",
    )

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        return json.dumps(
            {
                "common_methodologies": ["Transformer"],
                "approach_differences": ["Empirical vs conceptual"],
                "shared_limitations": [],
                "underexplored_areas": ["Cross-corpus adaptation"],
                "evidence_citations": ["P1_S4"],
                "suggested_future_directions": ["Test cross-corpus"],
                "comparison_matrix": [
                    {
                        "dimension": dim,
                        "synthesis": f"Synthesis for {dim}",
                        "paper_notes": {"P1": f"P1 {dim}", "P2": "", "P3": ""},
                    }
                    for dim in dimensions
                ],
            }
        )

    monkeypatch.setattr(LLMClient, "complete", fake_complete)
    res = await run_comparative_agent(
        {
            "run_id": "prio3_test",
            "request": AnalysisRequest(topic="Sign Language Translation", max_gaps=2),
            "papers": [p1, p2, p3, p4],
            "extractions": [ex1, ex2, ex3],
            "failed_papers": [fp4],
            "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
            "emit": _noop_emit,
            "agent_timings": {},
        }
    )
    rows = res["comparative_analysis"].comparison_matrix
    assert len(rows) == 9
    for row in rows:
        assert row.paper_missing_status["P1"] == "reported"
        assert len(row.paper_provenance["P1"]) >= 1, f"Missing P1 provenance for dimension {row.dimension}"
        assert row.paper_missing_status["P2"] == "not_reported_in_paper"
        assert row.paper_missing_status["P3"] == "incomplete_paper_coverage"
        assert row.paper_missing_status["P4"] == "extraction_failed"
        assert row.paper_notes["P4"] == "Not extracted (analysis failed)"


def test_priority4_p1_and_p2_real_pdf_attribution():
    from pathlib import Path
    from app.agents.analysis import _build_attributed_items
    from app.retrieval.pdf_parser import parse_pdf_bytes_to_passages

    p1_path = Path(__file__).resolve().parents[2] / "papers" / "P1.pdf"
    p2_path = Path(__file__).resolve().parents[2] / "papers" / "P2.pdf"
    if not (p1_path.is_file() and p2_path.is_file()):
        pytest.skip("Local P1/P2 PDFs not present")

    p1_psgs, _, _ = parse_pdf_bytes_to_passages("P1", p1_path.read_bytes(), return_metadata=True)
    p2_psgs, _, _ = parse_pdf_bytes_to_passages("P2", p2_path.read_bytes(), return_metadata=True)
    p1_rec = PaperRecord(paper_id="P1", title="Sign Language Transformers", url="https://arxiv.org/abs/2003.13830", source="local", access_type="full_text_pdf", passages=p1_psgs)
    p2_rec = PaperRecord(paper_id="P2", title="Comprehensive SLR Study", url="https://arxiv.org/abs/2007.12530", source="local", access_type="full_text_pdf", passages=p2_psgs)

    p1_attr = _build_attributed_items(
        [
            "Sign2(Gloss+Text) achieves 21.80 BLEU-4 on PHOENIX14T",
            "Camgoz et al. [9] reported 19.26 BLEU-4 on PHOENIX14T",
        ],
        p1_rec,
        paper_type="empirical_study",
        is_result_field=True,
    )
    assert p1_attr[0].attribution == "own_finding"
    assert p1_attr[0].provenance_refs[0].page_number in {1, 7, 8}
    assert p1_attr[1].attribution == "cited_literature"

    p2_attr = _build_attributed_items(
        [
            "In our experiments, GoogLeNet+TConvs achieved 95.68% accuracy on ASL 1000",
            "SubUNets [30] achieved 40.99% WER in prior literature",
        ],
        p2_rec,
        paper_type="empirical_study",
        is_result_field=True,
    )
    assert p2_attr[0].attribution == "own_finding"
    assert p2_attr[0].provenance_refs
    assert p2_attr[1].attribution == "cited_literature"


def test_priority6_api_contract_serialized_provenance_fields(monkeypatch):
    from fastapi.testclient import TestClient
    import app.agents.discovery as disc_mod
    import app.agents.gap_validator as val_mod
    from app.db import delete_run
    from app.main import app

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-api-contract")

    p1 = PaperRecord(
        paper_id="P1",
        title="Crop Disease Detection in Lab",
        authors=["A. Researcher"],
        year=2024,
        url="https://example.org/p1",
        abstract="We achieve 92.5% F1 on PlantVillage under indoor lab lighting.",
        source="arxiv",
        sources_merged=["arxiv"],
        access_type="full_text_pdf",
        total_pages=10,
        pages_processed=10,
        content_pages_processed=8,
        reference_pages_excluded=2,
        pages_not_processed=0,
        extraction_complete=True,
        passages=[
            Passage(
                passage_id="P1_S1",
                paper_id="P1",
                section="Experimental Results",
                text="Our CNN achieves 92.5% F1 on PlantVillage.",
                page_number=6,
                block_type="table",
            ),
            Passage(
                passage_id="P1_S2",
                paper_id="P1",
                section="Limitations",
                text="Outdoor field lighting generalization remains untested.",
                page_number=8,
                block_type="narrative",
            ),
        ],
    )

    async def fake_disc(queries, **kwargs):
        prefix = kwargs.get("id_prefix", "P")
        if prefix.startswith("V"):
            adv = PaperRecord(
                paper_id=f"{prefix}1",
                title="Outdoor Field Crop Disease Adaptation",
                year=2024,
                url="https://example.org/v1",
                abstract="We test crop disease models under varying outdoor field lighting conditions.",
                source="openalex",
                sources_merged=["openalex"],
                access_type="abstract_only",
                passages=[
                    Passage(
                        passage_id=f"{prefix}1_S1",
                        paper_id=f"{prefix}1",
                        section="Abstract",
                        text="We test crop disease models under varying outdoor field lighting conditions.",
                        page_number=1,
                        block_type="narrative",
                    )
                ],
            )
            return (
                [adv],
                1,
                0,
                {"openalex": 1, "semantic_scholar": 0, "arxiv": 0},
                {"openalex": "ok", "semantic_scholar": "http_429", "arxiv": "ok"},
                0,
                1,
                {
                    "openalex": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1},
                    "semantic_scholar": {"state": "RATE_LIMITED", "results_count": 0},
                    "arxiv": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0},
                },
            )
        return (
            [p1],
            1,
            0,
            {"openalex": 0, "semantic_scholar": 0, "arxiv": 1},
            {"openalex": "ok", "semantic_scholar": "ok", "arxiv": "ok"},
            0,
            1,
            {
                "openalex": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0},
                "semantic_scholar": {"state": "SUCCESS_ZERO_RESULTS", "results_count": 0},
                "arxiv": {"state": "SUCCESS_WITH_RESULTS", "results_count": 1},
            },
        )

    async def fake_verify(papers):
        return papers

    async def fake_enrich(papers, **kwargs):
        return papers

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        if "Analyze paper P1:" in user_prompt:
            return json.dumps(
                {
                    "paper_type": "empirical_study",
                    "problem_addressed": "Lab crop disease detection",
                    "research_objectives": ["Evaluate CNN on PlantVillage"],
                    "methodologies": ["CNN"],
                    "models_and_algorithms": ["ResNet"],
                    "datasets_used": ["PlantVillage"],
                    "evaluation_metrics": ["F1"],
                    "own_experimental_results": ["Our CNN achieves 92.5% F1 on PlantVillage."],
                    "quoted_literature_results": [],
                    "limitations": [
                        {
                            "claim": "Outdoor field lighting generalization remains untested.",
                            "passage_ids": ["P1_S2"],
                            "evidence_quotes": ["Outdoor field lighting generalization remains untested."],
                        }
                    ],
                    "future_directions": [],
                    "key_findings": [],
                }
            )
        if "You MUST include comparison_matrix rows" in user_prompt:
            return json.dumps(
                {
                    "common_methodologies": ["CNN"],
                    "approach_differences": ["Single paper"],
                    "shared_limitations": [],
                    "underexplored_areas": ["Outdoor field lighting"],
                    "evidence_citations": ["P1_S2"],
                    "suggested_future_directions": ["Field evaluation"],
                    "comparison_matrix": [
                        {"dimension": "Limitations", "synthesis": "Outdoor untested", "paper_notes": {"P1": "Untested"}}
                    ],
                }
            )
        if "proposed_gaps" in user_prompt:
            return json.dumps(
                {
                    "proposed_gaps": [
                        {
                            "gap_id": "G1",
                            "title": "Outdoor field lighting gap",
                            "description": "Crop disease models lack outdoor field lighting evaluation.",
                            "rationale": "P1 tested indoor only.",
                            "evidence_paper_ids": ["P1"],
                            "evidence_passage_ids": ["P1_S2"],
                            "evidence_quotes": ["Outdoor field lighting generalization remains untested."],
                            "initial_confidence": 0.75,
                        }
                    ]
                }
            )
        if '"queries"' in user_prompt:
            return '{"components": [{"component_id": "C1", "statement": "Outdoor field lighting"}], "queries": ["crop disease outdoor lighting"]}'
        if "paper_assessments" in user_prompt:
            return json.dumps(
                {
                    "status": "Partially Addressed",
                    "confidence_score": 0.7,
                    "refined_gap_statement": "Outdoor field lighting partially addressed.",
                    "uncertainty_notes": "Abstract-only counter-evidence.",
                    "synthesis_reasoning": "V1_P1 tests outdoor lighting.",
                    "recommended_next_step": "Benchmark extreme glare.",
                    "component_assessments": [
                        {
                            "component_id": "C1",
                            "component_statement": "Outdoor field lighting",
                            "status": "partially_addressed",
                            "supporting_paper_ids": ["V1_P1"],
                            "supporting_passage_ids": ["V1_P1_S1"],
                            "explanation": "V1_P1 addresses partially.",
                        }
                    ],
                    "paper_assessments": [
                        {
                            "paper_id": "V1_P1",
                            "domain_relevance": "direct_evidence",
                            "implementation_status": "implemented_solution",
                            "relation": "partially_addresses",
                            "relevance_explanation": "Tests outdoor lighting.",
                            "overlap_score": 0.6,
                        }
                    ],
                }
            )
        return "Concise executive summary."

    monkeypatch.setattr(disc_mod, "discover_papers", fake_disc)
    monkeypatch.setattr(disc_mod, "verify_paper_metadata", fake_verify)
    monkeypatch.setattr(disc_mod, "enrich_paper_passages", fake_enrich)
    monkeypatch.setattr(val_mod, "discover_papers", fake_disc)
    monkeypatch.setattr(val_mod, "verify_paper_metadata", fake_verify)
    monkeypatch.setattr(val_mod, "enrich_paper_passages", fake_enrich)
    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    run_id = None
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/analyze",
                json={
                    "topic": "AI-Based Crop Disease Detection",
                    "max_papers": 3,
                    "max_gaps": 2,
                    "fetch_pdfs": False,
                    "include_ablation": False,
                    "llm_config": {"provider": "openai", "model": "gpt-4o-mini", "temperature": 0.2},
                },
            )
            assert resp.status_code == 200
            payload = resp.json()
            run_id = payload["run_id"]

            # Serialized API contract assertions for Step 1B provenance & status fields
            assert payload["discovery_stats"]["sources_detailed_status"]["arxiv"]["state"] == "SUCCESS_WITH_RESULTS"
            assert payload["papers"][0]["total_pages"] == 10
            assert payload["papers"][0]["content_pages_processed"] == 8
            ex = payload["extractions"][0]
            assert ex["attributed_results"][0]["provenance_refs"][0]["page_number"] == 6
            assert ex["attributed_results"][0]["provenance_refs"][0]["block_type"] == "table"
            assert ex["attributed_metrics"][0]["provenance_refs"][0]["passage_id"] == "P1_S1"
            assert ex["field_statuses"]["future_directions"] == "not_reported_in_paper"
            comp_row = payload["comparative_analysis"]["comparison_matrix"][0]
            assert comp_row["paper_provenance"]["P1"][0]["passage_id"] == "P1_S2"
            assert comp_row["paper_missing_status"]["P1"] == "reported"
            assert payload["comparative_analysis"]["validated_citations"][0]["valid"] is True
            pg = payload["proposed_gaps"][0]
            assert pg["provenance_refs"][0]["page_number"] == 8
            assert pg["quote_verifications"][0]["verification_status"] == "verified_exact"
            vg = payload["validated_gaps"][0]
            assert vg["search_outcome_status"] == "reported"
            assert vg["sources_detailed_status"]["semantic_scholar"]["state"] == "RATE_LIMITED"
            assert vg["evidence_papers"][0]["matched_passages"][0]["page_number"] == 1

            # Also verify persisted round-trip GET /api/runs/{run_id}
            get_resp = client.get(f"/api/runs/{run_id}")
            assert get_resp.status_code == 200
            assert get_resp.json()["proposed_gaps"][0]["provenance_refs"][0]["passage_id"] == "P1_S2"
    finally:
        if run_id:
            delete_run(run_id)
