from __future__ import annotations

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.evaluation.metrics import compute_validation_metrics, mean_reciprocal_rank, precision_at_k, recall_at_k
from app.llm.client import LLMClient, LLMConfigurationError, extract_json
from app.main import app
from app.nlp.nli import score_passage_entailment
from app.nlp.vector_store import PassageVectorStore
from app.retrieval.pdf_parser import chunk_text_into_passages, parse_pdf_bytes_to_passages
from app.retrieval.scholarly import deduplicate_and_rank
from app.agents.gap_validator import _is_in_initial_corpus
from app.db import delete_run, init_db, save_report
from app.schemas import EGRAVReport, EvaluationSample, LLMConfig, PaperRecord, ProposedGap, ValidatedGap, ValidationEvidencePaper


def test_deduplicate_and_rank_merges_sources():
    p1 = PaperRecord(
        paper_id="",
        title="Deep Learning for Crop Disease Detection under Field Conditions",
        authors=["Alice Smith"],
        year=2023,
        doi="10.1000/crop.1",
        url="https://doi.org/10.1000/crop.1",
        abstract="Short abstract.",
        source="openalex",
        sources_merged=["openalex"],
        citation_count=12,
    )
    p2 = PaperRecord(
        paper_id="",
        title="Deep Learning for Crop Disease Detection under Field Conditions!",
        authors=["Alice Smith", "Bob Lee"],
        year=2023,
        doi="https://doi.org/10.1000/crop.1",
        url="https://semanticscholar.org/paper/1",
        pdf_url="https://arxiv.org/pdf/2301.00001.pdf",
        abstract="A much longer and more informative abstract evaluating crop disease detection in outdoor lighting.",
        source="semantic_scholar",
        sources_merged=["semantic_scholar"],
        citation_count=18,
    )
    p3 = PaperRecord(
        paper_id="",
        title="Quantum Error Correction Codes",
        authors=["Carol White"],
        year=2022,
        url="https://arxiv.org/abs/2201.00002",
        abstract="We study surface codes for quantum fault tolerance.",
        source="arxiv",
        sources_merged=["arxiv"],
        citation_count=40,
    )

    ranked, dupes = deduplicate_and_rank(
        [p1, p2, p3], query="crop disease detection outdoor lighting", max_results=5
    )
    assert dupes == 1
    assert len(ranked) == 2
    assert ranked[0].paper_id == "P1"
    assert "crop disease" in ranked[0].title.lower()
    assert set(ranked[0].sources_merged) == {"openalex", "semantic_scholar"}
    assert ranked[0].citation_count == 18
    assert ranked[0].pdf_url == "https://arxiv.org/pdf/2301.00001.pdf"


def test_parse_pdf_bytes_to_passages():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Abstract\n"
        "We propose a lightweight vision transformer for crop disease detection.\n"
        "Methodology\n"
        "Our model trains on PlantVillage and field datasets with illumination augmentation.\n"
        "Limitations\n"
        "Performance degrades under severe occlusion and low-light outdoor conditions.",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    passages = parse_pdf_bytes_to_passages("P1", pdf_bytes)
    assert len(passages) >= 1
    assert any("crop disease" in p.text.lower() for p in passages)


@pytest.mark.asyncio
async def test_vector_store_build_and_query():
    passages = chunk_text_into_passages(
        "P1",
        "Existing crop disease models rely on controlled lab images from PlantVillage. "
        "Evaluation under varying outdoor lighting and background clutter remains limited. "
        "Quantum computing uses qubits for linear algebra speedups.",
        default_section="Limitations",
        chunk_chars=120,
    )
    store = PassageVectorStore(embedding_mode="tfidf_faiss")
    mode = await store.build(passages)
    assert "faiss" in mode
    hits = await store.query("outdoor lighting crop disease evaluation", top_k=2)
    assert len(hits) >= 1
    assert "lighting" in hits[0][0].text.lower() or "crop" in hits[0][0].text.lower()


def test_extract_json_handles_fences():
    raw = 'Here is the result:\n```json\n{"status": "Partially Addressed", "score": 0.8}\n```'
    parsed = extract_json(raw)
    assert parsed["status"] == "Partially Addressed"
    assert parsed["score"] == 0.8


def test_nli_entailment_scoring():
    gap = "Limited evaluation of crop disease detection models under varying outdoor lighting conditions"
    contra_psg = (
        "We propose and evaluate a crop disease detection model under varying outdoor lighting "
        "conditions and introduce an illumination-invariant benchmark to address outdoor lighting."
    )
    label, score = score_passage_entailment(gap, contra_psg, semantic_sim=0.72)
    assert label in {"contradicts_novelty", "partially_entails"}
    assert score > 0.3

    support_psg = (
        "However, crop disease detection under varying outdoor lighting conditions remains "
        "unexplored and is a major limitation for future work."
    )
    s_label, _ = score_passage_entailment(gap, support_psg, semantic_sim=0.68)
    assert s_label in {"supports_novelty", "partially_entails"}


def test_evaluation_metrics():
    assert precision_at_k(["a", "b"], ["a", "c", "b", "d"], 2) == 0.5
    assert recall_at_k(["a", "b"], ["a", "c", "b", "d"], 3) == 1.0
    assert mean_reciprocal_rank(["b"], ["a", "b", "c"]) == 0.5

    samples = [
        EvaluationSample(
            gap_claim="Gap 1",
            predicted_status="Already Addressed",
            ground_truth_status="Already Addressed",
            has_evidence_passage=True,
        ),
        EvaluationSample(
            gap_claim="Gap 2",
            predicted_status="Potentially Unexplored",
            ground_truth_status="Partially Addressed",
            has_evidence_passage=True,
        ),
    ]
    res = compute_validation_metrics(
        samples,
        retrieval_relevant_ids=["P1", "P2"],
        retrieval_ranked_ids=["P1", "P3", "P2"],
        k=2,
    )
    assert res["accuracy"] == 0.5
    assert res["human_agreement"] == 0.5
    assert res["false_novelty_claim_rate"] == 0.5
    assert res["evidence_grounding_rate"] == 1.0
    assert "cohens_kappa" in res
    assert res["retrieval"]["precision@2"] == 0.5


def test_api_health_and_runs():
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["status"] == "ok"

        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"

        runs_resp = client.get("/api/runs")
        assert runs_resp.status_code == 200
        assert "runs" in runs_resp.json()


def test_leakage_guard_and_benchmark_export():
    init_db()
    p_init = PaperRecord(
        paper_id="P1",
        title="Crop Disease Detection in Controlled Labs",
        doi="10.1000/init.1",
        arxiv_id="2401.0001",
        url="https://example.com/p1",
        source="arxiv",
    )
    p_dup = PaperRecord(
        paper_id="V1_P1",
        title="Different Title Variant",
        doi="10.1000/init.1",
        url="https://example.com/p1",
        source="openalex",
    )
    assert _is_in_initial_corpus(
        p_dup,
        initial_titles={"cropdiseasedetectionincontrolledlabs"},
        initial_dois={"10.1000/init.1"},
        initial_arxiv={"2401.0001"},
    )

    rep = EGRAVReport(
        run_id="testleak1",
        topic="Crop Disease Detection",
        created_at="2026-12-07T00:00:00Z",
        llm_provider="gemini",
        llm_model="gemini-2.5-flash",
        papers=[p_init],
        proposed_gaps=[
            ProposedGap(
                gap_id="G1",
                title="Outdoor lighting gap",
                description="Limited outdoor evaluation",
                rationale="P1 used lab images",
                evidence_paper_ids=["P1"],
            )
        ],
        validated_gaps=[
            ValidatedGap(
                gap_id="G1",
                title="Outdoor lighting gap",
                description="Limited outdoor evaluation",
                status="Partially Addressed",
                confidence_score=0.8,
                uncertainty_notes="Bounded by open access",
                adversarial_papers_checked=1,
                excluded_leakage_papers=1,
                evidence_papers=[
                    ValidationEvidencePaper(
                        paper_id="V1_P1",
                        title="Outdoor Field Crop Disease Benchmark",
                        url="https://example.com/v1",
                        source="openalex",
                        relation="partially_addresses",
                        relevance_explanation="Tests outdoor lighting partially",
                    )
                ],
                synthesis_reasoning="Partial coverage found",
                recommended_next_step="Test extreme shadow conditions",
            )
        ],
    )
    save_report(rep)
    try:
        with TestClient(app) as client:
            bench = client.get("/api/runs/testleak1/benchmark")
            assert bench.status_code == 200
            data = bench.json()
            assert data["entries"][0]["data_leakage_verified"] is True
            assert data["entries"][0]["excluded_leakage_papers"] == 1
    finally:
        delete_run("testleak1")


@pytest.mark.asyncio
async def test_openai_backend_only_key_and_missing_key_error(monkeypatch):
    # 1. Missing key must raise clear LLMConfigurationError and 400 on /api/analyze
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    client_no_key = LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini"))
    with pytest.raises(LLMConfigurationError) as exc_info:
        client_no_key.validate_config()
    assert "OPENAI_API_KEY" in str(exc_info.value)

    with TestClient(app) as tc:
        health_no_key = tc.get("/api/health").json()
        assert health_no_key["configured_providers"]["openai"] is False

        resp_400 = tc.post(
            "/api/analyze",
            json={
                "topic": "AI-Based Crop Disease Detection",
                "llm_config": {"provider": "openai", "model": "gpt-4o-mini", "temperature": 0.2},
            },
        )
        assert resp_400.status_code == 400
        assert "OPENAI_API_KEY" in resp_400.json()["detail"]

    # 2. Configured key must come only from backend env, never appear in /api/health, and mask in errors
    fake_secret = "sk-test-backend-only-987654321"
    monkeypatch.setenv("OPENAI_API_KEY", fake_secret)

    with TestClient(app) as tc:
        health_with_key = tc.get("/api/health")
        assert health_with_key.status_code == 200
        assert fake_secret not in health_with_key.text
        assert health_with_key.json()["configured_providers"]["openai"] is True

    # Verify LLMConfig schema does not accept/expose api_key field
    assert "api_key" not in LLMConfig.model_fields

    # Verify mocked OpenAI API call uses Authorization Bearer from backend env
    captured = {}

    class FakeResp:
        status_code = 200
        text = "{}"

        def json(self):
            return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    async def fake_post(self, url, headers=None, json=None, **kwargs):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeResp()

    import httpx

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    client_with_key = LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini"))
    res = await client_with_key.complete_json("sys", "usr")
    assert res == {"ok": True}
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == f"Bearer {fake_secret}"
    assert captured["json"]["model"] == "gpt-4o-mini"
    assert "[REDACTED]" in client_with_key._mask_secret(f"leak {fake_secret} end")
