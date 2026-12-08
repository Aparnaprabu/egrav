from __future__ import annotations

import pymupdf
import pytest
from fastapi.testclient import TestClient

from app.evaluation.metrics import compute_validation_metrics, mean_reciprocal_rank, precision_at_k, recall_at_k
from app.agents.gap_validator import _is_in_initial_corpus
from app.agents.graph import run_egrav_pipeline
from app.config import _load_env_file
from app.db import delete_run, init_db, save_report
from app.evaluation.metrics import compute_validation_metrics, mean_reciprocal_rank, precision_at_k, recall_at_k
from app.llm.client import LLMAuthenticationError, LLMClient, LLMConfigurationError, LLMProviderError, extract_json
from app.main import app
from app.nlp.nli import score_passage_entailment
from app.nlp.vector_store import PassageVectorStore
from app.retrieval.pdf_parser import chunk_text_into_passages, parse_pdf_bytes_to_passages
from app.retrieval.scholarly import deduplicate_and_rank
from app.schemas import AnalysisRequest, EGRAVReport, EvaluationSample, LLMConfig, PaperRecord, ProposedGap, ValidatedGap, ValidationEvidencePaper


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

    passages, _authors = parse_pdf_bytes_to_passages("P1", pdf_bytes)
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
        llm_model="gemini-3.5-flash-lite",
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


def test_load_env_file_ignores_empty_and_preserves_os_env(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    empty_env = tmp_path / "root.env"
    empty_env.write_text("OPENAI_API_KEY=\n")
    _load_env_file(empty_env)
    assert "OPENAI_API_KEY" not in __import__("os").environ

    backend_env = tmp_path / "backend.env"
    backend_env.write_text("OPENAI_API_KEY=sk-from-backend-env\n")
    _load_env_file(backend_env)
    assert __import__("os").environ["OPENAI_API_KEY"] == "sk-from-backend-env"

    # Non-empty OS env must not be overwritten
    other_env = tmp_path / "other.env"
    other_env.write_text("OPENAI_API_KEY=sk-should-not-overwrite\n")
    _load_env_file(other_env)
    assert __import__("os").environ["OPENAI_API_KEY"] == "sk-from-backend-env"


@pytest.mark.asyncio
async def test_invalid_openai_key_returns_401_and_stops_pipeline(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-invalid-key-000")

    class UnauthorizedResp:
        status_code = 401
        text = '{"error": {"message": "Incorrect API key provided"}}'

    async def fake_post(self, url, headers=None, json=None, **kwargs):
        return UnauthorizedResp()

    import httpx

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    client = LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini"))
    with pytest.raises(LLMAuthenticationError) as exc:
        await client.complete_json("sys", "usr")
    assert "OPENAI_API_KEY" in str(exc.value)
    assert "sk-invalid-key-000" not in str(exc.value)


@pytest.mark.asyncio
async def test_full_six_agent_pipeline_with_openai_mock(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-pipeline-key")
    calls = []

    async def fake_discover_papers(queries, **kwargs):
        prefix = kwargs.get("id_prefix", "P")
        return_status = kwargs.get("return_status", False)
        if prefix.startswith("V"):
            p = PaperRecord(
                paper_id=f"{prefix}1",
                title="Outdoor Field Crop Disease Detection with Illumination Adaptation",
                authors=["R. Patel"],
                year=2024,
                url="https://example.org/adv1",
                abstract="We evaluate crop disease detection under varying outdoor lighting conditions and achieve 91% F1.",
                source="openalex",
                sources_merged=["openalex"],
                citation_count=15,
            )
            if return_status:
                return [p], 1, 0, {"openalex": 1}, {"openalex": "ok"}
            return [p], 1, 0, {"openalex": 1}

        papers = [
            PaperRecord(
                paper_id="P1",
                title="PlantVillage CNN Crop Disease Classification",
                authors=["A. Kumar"],
                year=2022,
                url="https://example.org/p1",
                abstract="CNN trained on lab images. Limited evaluation under outdoor lighting conditions.",
                source="openalex",
                sources_merged=["openalex"],
                citation_count=20,
            ),
            PaperRecord(
                paper_id="P2",
                title="Vision Transformers for Leaf Pathology",
                authors=["B. Chen"],
                year=2023,
                url="https://example.org/p2",
                abstract="ViT evaluated on indoor leaf datasets; field generalization remains future work.",
                source="arxiv",
                sources_merged=["arxiv"],
                citation_count=10,
            ),
            PaperRecord(
                paper_id="P3",
                title="MobileNet Edge Crop Diagnosis",
                authors=["C. Silva"],
                year=2024,
                url="https://example.org/p3",
                abstract="Lightweight mobile CNN tested on standardized studio backgrounds.",
                source="openalex",
                sources_merged=["openalex"],
                citation_count=5,
            ),
            PaperRecord(
                paper_id="P4",
                title="Multispectral UAV Crop Stress Detection",
                authors=["D. Lopez"],
                year=2023,
                url="https://example.org/p4",
                abstract="UAV multispectral imaging for wheat rust detection using Random Forest.",
                source="semantic_scholar",
                sources_merged=["semantic_scholar"],
                citation_count=12,
            ),
            PaperRecord(
                paper_id="P5",
                title="Few-Shot Leaf Spot Recognition",
                authors=["E. Park"],
                year=2024,
                url="https://example.org/p5",
                abstract="Prototypical networks evaluated on TomatoLeaf dataset with 88% accuracy.",
                source="arxiv",
                sources_merged=["arxiv"],
                citation_count=8,
            ),
        ]
        counts = {"openalex": 2, "semantic_scholar": 1, "arxiv": 2}
        statuses = {"openalex": "ok", "semantic_scholar": "ok", "arxiv": "ok"}
        if return_status:
            return papers, 7, 2, counts, statuses, 0, 5
        return papers, 7, 2, counts

    async def fake_enrich(papers, fetch_pdfs=True, max_pdf_papers=4):
        from app.retrieval.pdf_parser import chunk_text_into_passages

        for idx, p in enumerate(papers):
            if idx == 2:  # Simulate 1 full-text PDF and 4 abstract-only papers
                p.access_type = "full_text_pdf"
                p.passages = chunk_text_into_passages(
                    p.paper_id,
                    p.abstract + " Experiments show 93% accuracy on PlantVillage. Limitations include indoor lighting bias.",
                    default_section="Methodology",
                )
            else:
                p.access_type = "abstract_only"
                p.passages = chunk_text_into_passages(p.paper_id, p.abstract, default_section="Abstract")
        return papers

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        calls.append(self.model)
        if not json_mode:
            return "Executive summary grounded in P1..P5."
        if '"queries"' in user_prompt:
            return '{"queries": ["crop disease outdoor lighting"]}'
        if "Analyze paper" in user_prompt:
            return (
                '{"problem_addressed": "Automated crop disease classification", '
                '"research_objectives": ["Classify leaf disease"], '
                '"methodologies": ["Supervised deep learning"], '
                '"models_and_algorithms": ["CNN"], '
                '"datasets_used": ["PlantVillage"], '
                '"evaluation_metrics": [], '
                '"experimental_results": ["95% lab accuracy"], '
                '"limitations": [{"claim": "Lab-only lighting", "passage_ids": [], "evidence_quotes": ["Limited evaluation under outdoor lighting"]}], '
                '"future_directions": [{"claim": "Field testing", "passage_ids": [], "evidence_quotes": ["future work"]}], '
                '"key_findings": []}'
            )
        if "proposed_gaps" in user_prompt:
            return (
                '{"proposed_gaps": [{"gap_id": "G1", "title": "Outdoor lighting evaluation", '
                '"description": "Limited evaluation under varying outdoor lighting", '
                '"rationale": "Analyzed studies rely on lab datasets", '
                '"already_addressed_summary": "High accuracy on indoor PlantVillage images", '
                '"insufficiently_investigated_summary": "Robustness under changing sunlight and shadows", '
                '"potential_research_direction": "Benchmark domain adaptation on in-field crop datasets", '
                '"uncertainty_notes": "4 of 5 initial papers are abstract-only", '
                '"evidence_paper_ids": ["P1", "P2"], '
                '"evidence_passage_ids": ["P1_S1"], '
                '"evidence_quotes": ["Limited evaluation under outdoor lighting"], '
                '"initial_confidence": 0.75}], "insufficient_evidence_reason": ""}'
            )
        if "comparison_matrix" in user_prompt:
            return (
                '{"common_methodologies": ["Supervised vision backbones (P1, P2, P3)"], '
                '"approach_differences": ["CNN (P1, P3) vs ViT (P2) vs Random Forest (P4)"], '
                '"shared_limitations": [{"theme": "Outdoor lighting", "description": "Lab datasets dominate", "paper_ids": ["P1", "P2", "P3"]}], '
                '"underexplored_areas": ["Outdoor illumination across field seasons"], '
                '"conflicting_or_complementary_findings": ["UAV multispectral (P4) complements RGB leaf models (P1-P3)"], '
                '"dataset_and_setting_differences": ["Lab datasets (PlantVillage P1, P3) vs uncontrolled UAV field imagery (P4)"], '
                '"evidence_citations": ["P1 used PlantVillage lab images", "P4 tested UAV multispectral imagery outdoors"], '
                '"suggested_future_directions": ["Cross-domain outdoor field benchmarks"], '
                '"comparison_matrix": ['
                '{"dimension": "Datasets", "synthesis": "Mostly lab", "paper_notes": {"P1": "PlantVillage", "P2": "Indoor leaves", "P3": "Studio", "P4": "UAV wheat", "P5": "TomatoLeaf"}}'
                ']}'
            )
        if "paper_assessments" in user_prompt:
            return (
                '{"status": "Partially Addressed", "confidence_score": 0.82, '
                '"refined_gap_statement": "Evaluation under extreme outdoor field lighting remains partially open.", '
                '"uncertainty_notes": "Abstract-only counter-evidence checked", '
                '"synthesis_reasoning": "V1_P1 evaluates outdoor lighting partially.", '
                '"recommended_next_step": "Focus on extreme shadow conditions.", '
                '"component_assessments": [{"component_id": "C1", "component_statement": "Outdoor lighting evaluation", "status": "partially_addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Partially addressed in V1_P1."}], '
                '"paper_assessments": [{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "partially_addresses", '
                '"relevance_explanation": "Evaluates outdoor lighting", '
                '"objectives_comparison": "Same domain", "methods_comparison": "Adaptation", '
                '"datasets_comparison": "Field images", "overlap_score": 0.7}]}'
            )
        return '{"gaps": []}'

    import app.agents.discovery as disc_mod
    import app.agents.gap_validator as val_mod

    monkeypatch.setattr(disc_mod, "discover_papers", fake_discover_papers)
    monkeypatch.setattr(disc_mod, "enrich_paper_passages", fake_enrich)
    monkeypatch.setattr(val_mod, "discover_papers", fake_discover_papers)
    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    events = []

    async def emit(ev, payload):
        events.append(ev)

    req = AnalysisRequest(
        topic="AI-Based Crop Disease Detection",
        fetch_pdfs=True,
        include_ablation=True,
        max_papers=5,
        max_gaps=2,
        llm_config=LLMConfig(provider="openai", model="gpt-4o-mini", temperature=0.2),
    )
    report = await run_egrav_pipeline("testrun99", req, emit)
    assert report.status == "completed"
    assert report.llm_provider == "openai"
    assert report.llm_model == "gpt-4o-mini"
    assert len(report.papers) == 5
    assert report.discovery_stats.full_text_pdfs_parsed == 1
    assert report.discovery_stats.abstract_only_papers == 4
    assert any(ex.analysis_scope == "Full-text PDF analysis" for ex in report.extractions)
    assert any(
        ex.analysis_scope == "Abstract-only analysis (full text unavailable)"
        and ex.evaluation_metrics == ["Not reported in available text"]
        for ex in report.extractions
    )
    assert len(report.comparative_analysis.comparison_matrix) >= 1
    assert len(report.comparative_analysis.dataset_and_setting_differences) >= 1
    assert len(report.comparative_analysis.evidence_citations) >= 1
    assert len(report.validated_gaps) == 1
    assert report.validated_gaps[0].status == "Partially Addressed"
    for section in [
        "## 1. Executive Summary",
        "## 2. Literature Discovery Summary",
        "## 3. Retrieved Papers",
        "## 4. Individual Paper Analysis",
        "## 5. Comparative Literature Matrix",
        "## 6. Candidate Research Gaps",
        "## 7. Adversarial Counter-Evidence",
        "## 8. Four-Category Validation Results",
        "## 9. Before-and-After Gap Evolution",
        "## 10. Evidence Citations",
        "## 11. Confidence and Uncertainty Notes",
        "## 12. Recommended Research Directions",
    ]:
        assert section in report.markdown_report
    assert all(m == "gpt-4o-mini" for m in calls)
    assert "agent_completed" in events


@pytest.mark.asyncio
async def test_zero_gap_case_and_quota_error_surfacing(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-zero-gap")

    async def fake_discover(queries, **kwargs):
        papers = [
            PaperRecord(
                paper_id=f"P{i}",
                title=f"Paper {i}",
                url=f"https://example.org/{i}",
                abstract="Short summary without experimental details.",
                source="openalex",
                sources_merged=["openalex"],
            )
            for i in range(1, 4)
        ]
        if kwargs.get("return_status"):
            return papers, 3, 0, {"openalex": 3}, {"openalex": "ok"}, 0, 3
        return papers, 3, 0, {"openalex": 3}

    async def fake_complete_zero_gap(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        if not json_mode:
            return "Executive summary: insufficient evidence for gap proposal."
        if '"queries"' in user_prompt:
            return '{"queries": ["crop disease"]}'
        if "Analyze paper" in user_prompt:
            return '{"problem_addressed": "Crop disease", "research_objectives": [], "methodologies": [], "models_and_algorithms": [], "datasets_used": [], "evaluation_metrics": [], "experimental_results": [], "limitations": [], "future_directions": []}'
        if "proposed_gaps" in user_prompt:
            return '{"proposed_gaps": [], "insufficient_evidence_reason": "Abstracts lack experimental details."}'
        if "comparison_matrix" in user_prompt:
            return '{"common_methodologies": ["Not reported"], "approach_differences": [], "shared_limitations": [], "underexplored_areas": [], "conflicting_or_complementary_findings": [], "suggested_future_directions": [], "comparison_matrix": [{"dimension": "Datasets", "synthesis": "Not reported", "paper_notes": {"P1": "Not reported"}}]}'
        return '{"gaps": []}'

    import app.agents.discovery as disc_mod

    monkeypatch.setattr(disc_mod, "discover_papers", fake_discover)
    monkeypatch.setattr(LLMClient, "complete", fake_complete_zero_gap)

    async def noop(ev, payload):
        return None

    req = AnalysisRequest(
        topic="Crop Disease",
        fetch_pdfs=False,
        include_ablation=False,
        max_papers=3,
        max_gaps=2,
        llm_config=LLMConfig(provider="openai", model="gpt-4o-mini"),
    )
    report = await run_egrav_pipeline("testzero", req, noop)
    assert report.proposed_gaps == []
    assert report.validated_gaps == []
    assert "Abstracts lack experimental details" in report.gap_generation_note
    assert "## 6. Candidate Research Gaps" in report.markdown_report

    # Verify HTTP 429 quota error raises LLMProviderError instead of silently yielding empty sections
    class QuotaResp:
        status_code = 429
        text = '{"error": {"message": "You exceeded your current quota", "type": "insufficient_quota"}}'

    async def fake_post_quota(self, url, headers=None, json=None, **kwargs):
        return QuotaResp()

    import httpx

    monkeypatch.undo()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-quota")
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_quota)
    client = LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini"))
    with pytest.raises(LLMProviderError) as err:
        await client.complete_json("sys", "usr")
    assert "insufficient_quota" in str(err.value)


@pytest.mark.asyncio
async def test_gemini_model_config_and_generate_content(monkeypatch):
    # Verify Gemini default model resolution even when global default provider is openai
    monkeypatch.setenv("EGRAV_LLM_PROVIDER", "openai")
    monkeypatch.setenv("EGRAV_LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestGeminiKey12345")

    gem_client = LLMClient(LLMConfig(provider="gemini", model=""))
    assert gem_client.model == "gemini-3.5-flash-lite"

    captured = {}

    class FakeGeminiResp:
        status_code = 200
        text = "{}"

        def json(self):
            return {
                "candidates": [
                    {"content": {"parts": [{"text": '{"status": "ok"}'}]}}
                ]
            }

    async def fake_post(self, url, headers=None, json=None, **kwargs):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return FakeGeminiResp()

    import httpx

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    gem_prefixed = LLMClient(
        LLMConfig(provider="gemini", model="models/gemini-3.5-flash-lite", temperature=0.2)
    )
    out = await gem_prefixed.complete_json("system prompt", "user prompt")
    assert out == {"status": "ok"}
    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
    )
    assert captured["headers"]["x-goog-api-key"] == "AIzaTestGeminiKey12345"
    assert captured["json"]["generationConfig"]["responseMimeType"] == "application/json"

    with TestClient(app) as tc:
        h = tc.get("/api/health")
        assert h.status_code == 200
        assert "AIzaTestGeminiKey12345" not in h.text
        assert h.json()["configured_providers"]["gemini"] is True


@pytest.mark.asyncio
async def test_gemini_503_retry_succeeds_and_emits_telemetry(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestRetry503")
    sleep_calls = []
    telemetry_events = []
    attempt_count = 0

    async def fake_sleep(delay):
        sleep_calls.append(delay)

    async def on_retry(msg):
        telemetry_events.append(msg)

    class FakeResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = str(body)

        def json(self):
            return self._body

    async def fake_post(self, url, headers=None, json=None, **kwargs):
        nonlocal attempt_count
        attempt_count += 1
        if attempt_count < 3:
            return FakeResp(
                503,
                {"error": {"code": 503, "status": "UNAVAILABLE", "message": "Model overloaded due to high demand"}},
            )
        return FakeResp(
            200,
            {"candidates": [{"content": {"parts": [{"text": '{"extracted": true}'}]}}]},
        )

    import asyncio
    import httpx

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    client = LLMClient(
        LLMConfig(provider="gemini", model="gemini-3.5-flash-lite"),
        on_retry=on_retry,
    )
    res = await client.complete_json("sys", "usr")
    assert res == {"extracted": True}
    assert attempt_count == 3
    assert len(sleep_calls) == 2
    # Exponential backoff with jitter: second sleep base (3.0s) > first sleep base (1.5s)
    assert sleep_calls[0] >= 1.5 and sleep_calls[1] >= 3.0
    assert len(telemetry_events) == 2
    assert "503" in telemetry_events[0]
    assert "AIzaTestRetry503" not in " ".join(telemetry_events)


@pytest.mark.asyncio
async def test_gemini_503_exhausts_3_attempts_and_permanent_errors_do_not_retry(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestFail503")
    sleep_calls = []
    telemetry_events = []
    attempt_count = 0

    async def fake_sleep(delay):
        sleep_calls.append(delay)

    async def on_retry(msg):
        telemetry_events.append(msg)

    class FakeResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = str(body)

        def json(self):
            return self._body

    async def fake_post_always_503(self, url, headers=None, json=None, **kwargs):
        nonlocal attempt_count
        attempt_count += 1
        return FakeResp(
            503,
            {"error": {"code": 503, "status": "UNAVAILABLE", "message": "High demand"}},
        )

    import asyncio
    import httpx
    from app.agents.analysis import run_analysis_agent
    from app.retrieval.pdf_parser import chunk_text_into_passages

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_always_503)

    client = LLMClient(
        LLMConfig(provider="gemini", model="gemini-3.5-flash-lite"),
        on_retry=on_retry,
    )
    paper = PaperRecord(
        paper_id="P1",
        title="Test Paper",
        url="https://example.org/p1",
        abstract="Abstract text.",
        source="openalex",
        passages=chunk_text_into_passages("P1", "Abstract text."),
    )

    async def noop_emit(ev, payload):
        return None

    with pytest.raises(LLMProviderError) as err:
        await run_analysis_agent({"papers": [paper], "llm_client": client, "emit": noop_emit})

    assert attempt_count == 3
    assert len(sleep_calls) == 2
    assert "after 3 attempts" in str(err.value)
    assert "503" in str(err.value)
    assert len(telemetry_events) == 3

    # Permanent errors (401 auth, 404 bad model, 429 quota) must NOT retry
    for status_code, err_body in [
        (401, {"error": {"message": "API key not valid"}}),
        (404, {"error": {"status": "NOT_FOUND", "message": "Model not found"}}),
        (429, {"error": {"status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded for free_tier_requests"}}),
    ]:
        perm_attempts = 0
        sleep_calls.clear()

        async def fake_post_perm(self, url, headers=None, json=None, **kwargs):
            nonlocal perm_attempts
            perm_attempts += 1
            return FakeResp(status_code, err_body)

        monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_perm)
        with pytest.raises((LLMAuthenticationError, LLMProviderError)):
            await client.complete_json("sys", "usr")
        assert perm_attempts == 1
        assert sleep_calls == []


def test_pdf_and_crossref_metadata_extraction_for_p3():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "e-ISSN: 2582-5208 International Research Journal\n"
        "USE OF ARTIFICIAL INTELLIGENCE IN FARMING FOR CROP DISEASE DETECTION\n"
        "Ganesh Dama Dhuri*1\n"
        "*1S.R.M College Kudal, India.\n"
        "DOI: https://www.doi.org/10.56726/IRJMETS89210\n"
        "ABSTRACT\n"
        "Agriculture is the backbone of many economies.\n",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    passages, authors = parse_pdf_bytes_to_passages(
        "P3",
        pdf_bytes,
        paper_title="Use of Artificial Intelligence in Farming for Crop Disease Detection",
    )
    assert authors == ["Ganesh Dama Dhuri"]
    assert len(passages) >= 1


def test_experimental_result_attribution_own_vs_quoted():
    from app.agents.analysis import classify_own_vs_quoted_results

    ptype, own, quoted = classify_own_vs_quoted_results(
        paper_type="survey_or_review",
        raw_own=[
            "AI-based systems can detect crop diseases with accuracy ranging from 85% to 98%, depending on the dataset and model used.",
            "A CNN model trained on tomato leaf images to detect early blight achieved 95%.",
        ],
        raw_quoted=[],
        paper_text_hint="This paper studies the role of AI in farming for detecting plant diseases.",
    )
    assert ptype == "survey_or_review"
    assert own == []
    assert len(quoted) == 2

    ptype2, own2, quoted2 = classify_own_vs_quoted_results(
        paper_type="empirical_study",
        raw_own=[
            "Our proposed lightweight MobileViT model achieved 94.2% F1 on field tomato leaves.",
            "Previous studies show 98% accuracy on controlled lab datasets.",
        ],
        raw_quoted=[],
        paper_text_hint="We propose and evaluate a lightweight MobileViT model.",
    )
    assert ptype2 == "empirical_study"
    assert len(own2) == 1 and "94.2%" in own2[0]
    assert len(quoted2) == 1 and "Previous studies" in quoted2[0]


@pytest.mark.asyncio
async def test_irrelevant_counter_evidence_rejection_and_direct_evidence_validation(monkeypatch):
    from app.agents.gap_validator import assess_domain_relevance, run_gap_validator_agent
    from app.schemas import AnalysisRequest

    # 1. Domain relevance rejects off-domain face recognition paper
    face_paper = PaperRecord(
        paper_id="X1",
        title="Robust Face Recognition Under Challenging Conditions: A Comprehensive Survey",
        url="https://example.org/face",
        abstract="We benchmark facial landmarks and pose-invariant face recognition in the wild.",
        source="openalex",
    )
    tier_face, _ = assess_domain_relevance(
        "AI-Based Crop Disease Detection",
        "Robustness of Lightweight AI Models Under Uncontrolled Field Lighting",
        face_paper,
    )
    assert tier_face == "irrelevant"

    crop_paper = PaperRecord(
        paper_id="X2",
        title="Lightweight Crop Disease Detection Under Field Illumination",
        url="https://example.org/crop-field",
        abstract="We evaluate lightweight CNNs for crop disease detection under uncontrolled field lighting.",
        source="openalex",
    )
    tier_crop, _ = assess_domain_relevance(
        "AI-Based Crop Disease Detection",
        "Robustness of Lightweight AI Models Under Uncontrolled Field Lighting",
        crop_paper,
    )
    assert tier_crop == "direct_evidence"

    # 2. Full validator excludes irrelevant paper, rejects passage-less claims, detects direct evidence,
    #    and computes calibrated confidence distinct from raw LLM self-score (0.99)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestValidator")

    async def fake_adv_discover(queries, **kwargs):
        adv = [
            PaperRecord(
                paper_id="V1_P1",
                title="Robust Face Recognition Under Challenging Conditions",
                url="https://example.org/face",
                abstract="Face recognition under occlusion and illumination.",
                source="openalex",
                sources_merged=["openalex"],
            ),
            PaperRecord(
                paper_id="V1_P2",
                title="Lightweight Crop Disease Detection in Uncontrolled Field Lighting",
                url="https://example.org/crop1",
                abstract="We propose a lightweight MobileNet for crop disease detection under varying outdoor field lighting conditions.",
                source="openalex",
                sources_merged=["openalex"],
            ),
            PaperRecord(
                paper_id="V1_P3",
                title="Crop Disease Imaging Without Abstract",
                url="https://example.org/empty",
                abstract="",
                source="arxiv",
                sources_merged=["arxiv"],
            ),
        ]
        return adv, 3, 0, {"openalex": 2, "arxiv": 1}

    async def fake_verify_meta(papers):
        return papers

    async def fake_enrich_adv(papers, fetch_pdfs=True, max_pdf_papers=2):
        for p in papers:
            if p.abstract:
                p.passages = chunk_text_into_passages(p.paper_id, p.abstract, default_section="Abstract")
            else:
                p.passages = []
        return papers

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        if '"queries"' in user_prompt:
            return '{"queries": ["AI-Based Crop Disease Detection field lighting"]}'
        return (
            '{"status": "Potentially Unexplored", "confidence_score": 0.99, '
            '"uncertainty_notes": "Checked available abstracts.", '
            '"synthesis_reasoning": "Direct crop paper found.", '
            '"recommended_next_step": "Narrow scope to extreme shadow.", '
            '"paper_assessments": ['
            '{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Directly addresses crop field lighting", "overlap_score": 0.9},'
            '{"paper_id": "V1_P2", "domain_relevance": "related_domain", "implementation_status": "discusses_only", "relation": "partially_addresses", "relevance_explanation": "No abstract available", "overlap_score": 0.5}'
            '], '
            '"component_assessments": ['
            '{"component_id": "C1", "component_statement": "Lightweight crop disease detection under uncontrolled field lighting", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": [], "explanation": "V1_P1 implements and evaluates lightweight crop disease detection in field lighting."}'
            ']}'
        )

    import app.agents.gap_validator as val_mod

    monkeypatch.setattr(val_mod, "discover_papers", fake_adv_discover)
    monkeypatch.setattr(val_mod, "verify_paper_metadata", fake_verify_meta)
    monkeypatch.setattr(val_mod, "enrich_paper_passages", fake_enrich_adv)
    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    initial = [
        PaperRecord(
            paper_id="P1",
            title="Initial Crop Paper",
            url="https://example.org/p1",
            abstract="Lab crop disease study.",
            source="openalex",
            access_type="abstract_only",
        )
    ]
    prop = ProposedGap(
        gap_id="G1",
        title="Lightweight crop disease detection under uncontrolled field lighting",
        description="Limited evaluation of lightweight crop disease models under field lighting.",
        rationale="P1 used lab images.",
        evidence_paper_ids=["P1"],
    )

    async def noop_emit(ev, payload):
        return None

    res = await run_gap_validator_agent(
        {
            "request": AnalysisRequest(
                topic="AI-Based Crop Disease Detection",
                fetch_pdfs=False,
                max_papers=5,
                max_gaps=2,
                llm_config=LLMConfig(provider="gemini", model="gemini-3.5-flash-lite"),
            ),
            "llm_client": LLMClient(LLMConfig(provider="gemini", model="gemini-3.5-flash-lite")),
            "emit": noop_emit,
            "papers": initial,
            "proposed_gaps": [prop],
            "agent_timings": {},
        }
    )
    vg = res["validated_gaps"][0]
    # Face recognition paper was filtered out by deterministic domain relevance
    face_ev = [e for e in vg.evidence_papers if "Face Recognition" in e.title][0]
    assert face_ev.domain_relevance == "irrelevant"
    assert face_ev.relation == "irrelevant"
    assert vg.excluded_irrelevant_papers >= 1
    # Empty-abstract paper had 0 passages so could NOT be partially_addresses
    empty_ev = [e for e in vg.evidence_papers if "Without Abstract" in e.title][0]
    assert empty_ev.relation == "contextual_only"
    # Direct crop paper forced upgrade from LLM's 'Potentially Unexplored' to 'Already Addressed'
    assert vg.status == "Already Addressed"
    # Calibrated confidence reflects corpus/coverage/relevance/retrieval instead of raw LLM 0.99
    assert vg.confidence_score < 0.90
    assert vg.confidence_breakdown["llm_raw_confidence"] == 0.99


@pytest.mark.asyncio
async def test_max_papers_limit_fuzzy_dedup_and_irrelevant_discovery_rejection():
    from pydantic import ValidationError

    # User-selected limit max 15 enforced
    with pytest.raises(ValidationError):
        AnalysisRequest(topic="AI-Based Crop Disease Detection", max_papers=16)

    req5 = AnalysisRequest(topic="AI-Based Crop Disease Detection", max_papers=5)
    assert req5.max_papers == 5

    p_a = PaperRecord(
        paper_id="",
        title="AI-Based Crop Disease Detection Using Deep Convolutional Neural Networks",
        url="https://example.org/a",
        abstract="We train CNNs on leaf images for crop disease detection.",
        source="openalex",
        sources_merged=["openalex"],
    )
    # Near-duplicate normalized title (fuzzy similarity >= 0.92)
    p_b = PaperRecord(
        paper_id="",
        title="AI Based Crop Disease Detection Using Deep Convolutional Neural Network",
        url="https://example.org/b",
        abstract="A longer abstract about CNNs on leaf images for crop disease detection in fields.",
        source="semantic_scholar",
        sources_merged=["semantic_scholar"],
    )
    p_off = PaperRecord(
        paper_id="",
        title="Quantum Annealing for Portfolio Optimization",
        url="https://example.org/q",
        abstract="Financial asset allocation using quantum Ising models.",
        source="arxiv",
        sources_merged=["arxiv"],
    )

    selected, dupes, rejected, eligible = deduplicate_and_rank(
        [p_a, p_b, p_off],
        query="AI-Based Crop Disease Detection",
        max_results=5,
        filter_irrelevant=True,
        return_counts=True,
    )
    assert dupes == 1
    assert rejected == 1
    assert eligible == 1
    assert len(selected) == 1


@pytest.mark.asyncio
async def test_pdf_retrieval_fallback_partial_text_and_bib_cutoff(monkeypatch):
    from app.retrieval.pdf_parser import enrich_paper_passages

    # Build a 2-page PDF with References on page 2 (must stop before bibliography entries)
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (72, 72),
        "Abstract\n"
        "We study crop disease detection under field conditions with MobileNetV3.\n"
        "Methodology\n"
        "Our model trains with illumination augmentation on tomato leaves.\n",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (72, 72),
        "References\n"
        "[1] Smith et al. achieved 99% accuracy on ImageNet in 2020.\n",
    )
    valid_pdf_bytes = doc.tobytes()
    doc.close()

    async def fake_download(url):
        if "blocked" in url:
            return None, "Access denied / paywalled (HTTP 403)"
        return valid_pdf_bytes, "ok"

    import app.retrieval.pdf_parser as pdf_mod

    monkeypatch.setattr(pdf_mod, "_try_download_pdf", fake_download)

    p_fallback = PaperRecord(
        paper_id="P1",
        title="Field Crop Disease MobileNet",
        url="https://example.org/p1",
        pdf_url="https://blocked.example.org/paper.pdf",
        candidate_pdf_urls=[
            "https://blocked.example.org/paper.pdf",
            "https://oa.example.org/paper.pdf",
        ],
        abstract="Crop disease detection with MobileNetV3.",
        source="openalex",
    )
    p_no_url = PaperRecord(
        paper_id="P2",
        title="Closed Access Crop Paper",
        url="https://example.org/p2",
        abstract="Only abstract is available for this study.",
        source="openalex",
    )

    await enrich_paper_passages([p_fallback, p_no_url], fetch_pdfs=True, max_pdf_papers=5)
    # Fallback succeeded on second URL, classified partial_text (<6 passages), bibliography excluded!
    assert p_fallback.access_type == "partial_text"
    assert p_fallback.pdf_url == "https://oa.example.org/paper.pdf"
    assert all("ImageNet" not in psg.text for psg in p_fallback.passages)
    assert p_no_url.access_type == "abstract_only"
    assert "No open-access PDF URL" in (p_no_url.full_text_failure_reason or "")


@pytest.mark.asyncio
async def test_component_wise_validation_g3_contextual_guard_and_evolution(monkeypatch):
    from app.agents.gap_validator import run_gap_validator_agent

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestComponentG3")

    async def fake_adv_discover(queries, **kwargs):
        adv = [
            PaperRecord(
                paper_id="V1_P1",
                title="Deep Learning for Crop Disease Severity Prediction",
                url="https://example.org/sev",
                abstract="We implement and evaluate a CNN for automated crop disease severity prediction on field leaves.",
                source="openalex",
                sources_merged=["openalex"],
            ),
            PaperRecord(
                paper_id="V1_P2",
                title="UAV Vegetation Indices for General Crop Mapping",
                url="https://example.org/uav",
                abstract="We compute NDVI and UAV vegetation indices for general crop mapping and land cover.",
                source="arxiv",
                sources_merged=["arxiv"],
            ),
        ]
        return adv, 2, 0, {"openalex": 1, "arxiv": 1}

    async def fake_verify_meta(papers):
        return papers

    async def fake_enrich(papers, fetch_pdfs=True, max_pdf_papers=2):
        for p in papers:
            p.passages = chunk_text_into_passages(p.paper_id, p.abstract, default_section="Abstract")
        return papers

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        if "components" in user_prompt and '"queries"' in user_prompt:
            return (
                '{"components": ['
                '{"component_id": "C1", "statement": "Disease severity prediction"}, '
                '{"component_id": "C2", "statement": "Crop loss estimation"}, '
                '{"component_id": "C3", "statement": "Unified integration of severity and crop loss"}'
                '], "queries": ["crop disease severity prediction", "crop loss estimation disease"]}'
            )
        return (
            '{"status": "Already Addressed", '
            '"refined_gap_statement": "While deep-learning disease severity prediction is addressed (V1_P1), unified integration with economic crop loss estimation remains insufficiently investigated.", '
            '"confidence_score": 0.90, '
            '"uncertainty_notes": "Bounded to searched abstracts.", '
            '"contextual_exclusion_notes": "V1_P2 focuses on general UAV crop mapping rather than disease severity or loss estimation.", '
            '"synthesis_reasoning": "C1 is addressed by V1_P1; C2 and C3 remain open; V1_P2 is contextual_only.", '
            '"recommended_next_step": "Combine disease severity grading with yield/economic crop loss datasets.", '
            '"component_assessments": ['
            '{"component_id": "C1", "component_statement": "Disease severity prediction", "status": "addressed", "supporting_paper_ids": ["V1_P1"], "supporting_passage_ids": ["V1_P1_S1"], "explanation": "Implemented by V1_P1."},'
            '{"component_id": "C2", "component_statement": "Crop loss estimation", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "No direct implementation found."},'
            '{"component_id": "C3", "component_statement": "Unified integration of severity and crop loss", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "No unified framework retrieved."}'
            '], '
            '"paper_assessments": ['
            '{"paper_id": "V1_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "partially_addresses", "relevance_explanation": "Addresses severity prediction only.", "overlap_score": 0.65},'
            '{"paper_id": "V1_P2", "domain_relevance": "related_domain", "implementation_status": "contextual", "relation": "directly_addresses", "relevance_explanation": "General UAV vegetation indices.", "overlap_score": 0.40}'
            ']}'
        )

    import app.agents.gap_validator as val_mod

    monkeypatch.setattr(val_mod, "discover_papers", fake_adv_discover)
    monkeypatch.setattr(val_mod, "verify_paper_metadata", fake_verify_meta)
    monkeypatch.setattr(val_mod, "enrich_paper_passages", fake_enrich)
    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    async def noop_emit(ev, payload):
        return None

    res = await run_gap_validator_agent(
        {
            "request": AnalysisRequest(
                topic="AI-Based Crop Disease Detection",
                fetch_pdfs=False,
                max_papers=5,
                max_gaps=2,
                llm_config=LLMConfig(provider="gemini", model="gemini-3.5-flash-lite"),
            ),
            "llm_client": LLMClient(LLMConfig(provider="gemini", model="gemini-3.5-flash-lite")),
            "emit": noop_emit,
            "papers": [
                PaperRecord(
                    paper_id="P1",
                    title="Crop Disease Detection Survey",
                    url="https://example.org/p1",
                    abstract="Existing crop disease models do not estimate disease severity.",
                    source="openalex",
                )
            ],
            "proposed_gaps": [
                ProposedGap(
                    gap_id="G1",
                    title="Integration of disease severity prediction and crop loss estimation",
                    description="Existing crop disease models do not integrate disease severity prediction with crop loss estimation.",
                    rationale="P1 discusses classification only.",
                    evidence_paper_ids=["P1"],
                    evidence_passage_ids=["P1_S1"],
                    initial_confidence=0.70,
                )
            ],
            "agent_timings": {},
        }
    )
    vg = res["validated_gaps"][0]
    # Contextual paper V1_P2 was downgraded from directly_addresses -> contextual_only by G3 guard!
    uav_ep = [e for e in vg.evidence_papers if e.paper_id == "V1_P2"][0]
    assert uav_ep.relation == "contextual_only"
    # Even though LLM said Already Addressed, open components C2/C3 force Partially Addressed!
    assert vg.status == "Partially Addressed"
    assert len(vg.component_assessments) == 3
    assert vg.evolution is not None
    assert vg.evolution.original_gap_statement != vg.evolution.refined_gap_statement
    assert "Disease severity prediction" in " ".join(vg.evolution.components_addressed)
    assert "Crop loss estimation" in " ".join(vg.evolution.components_insufficiently_investigated)
    assert vg.evidence_strength_level in {"Partial evidence", "Strong evidence"}
    assert "V1_P2" in vg.contextual_exclusion_notes or "general UAV" in vg.contextual_exclusion_notes



@pytest.mark.asyncio
async def test_scholarly_get_with_backoff_handles_429_503_and_timeout(monkeypatch):
    import asyncio
    import httpx
    from app.retrieval import scholarly

    sleep_delays: list[float] = []

    async def fake_sleep(delay: float):
        sleep_delays.append(delay)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    def make_response(status_code: int) -> httpx.Response:
        return httpx.Response(status_code=status_code, request=httpx.Request("GET", "https://example.org/test"))

    # Case 1: 429 -> 503 -> 200 succeeds on attempt 3
    seq_1 = [make_response(429), make_response(503), make_response(200)]

    class FakeClient1:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            return seq_1.pop(0)

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient1)
    resp1, status1 = await scholarly._get_with_backoff("https://example.org/test", max_attempts=3)
    assert status1 == "ok"
    assert resp1 is not None and resp1.status_code == 200
    assert sleep_delays == [pytest.approx(1.2), pytest.approx(2.4)]

    # Case 2: TimeoutException across all 3 attempts returns (None, "timeout")
    sleep_delays.clear()

    class FakeClient2:
        def __init__(self, *args, **kwargs):
            self.calls = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            self.calls += 1
            raise httpx.TimeoutException("read timeout")

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient2)
    resp2, status2 = await scholarly._get_with_backoff("https://example.org/test", max_attempts=3)
    assert resp2 is None
    assert status2 == "timeout"
    assert sleep_delays == [pytest.approx(1.0), pytest.approx(2.0)]

    # Case 3: Persistent 429 across all 3 attempts returns (None, "http_429")
    sleep_delays.clear()

    class FakeClient3:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            return make_response(429)

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient3)
    resp3, status3 = await scholarly._get_with_backoff("https://example.org/test", max_attempts=3)
    assert resp3 is None
    assert status3 == "http_429"
    assert sleep_delays == [pytest.approx(1.2), pytest.approx(2.4)]
