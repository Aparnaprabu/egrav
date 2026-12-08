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

    assert attempt_count == 5
    assert len(sleep_calls) == 4
    assert "after 5 attempts" in str(err.value)
    assert "503" in str(err.value)
    assert len(telemetry_events) == 5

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
    assert len(sleep_delays) == 2
    assert 1.2 <= sleep_delays[0] <= 1.8 and 2.4 <= sleep_delays[1] <= 3.0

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
    assert len(sleep_delays) == 2
    assert 1.0 <= sleep_delays[0] <= 1.6 and 2.0 <= sleep_delays[1] <= 2.6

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
    assert len(sleep_delays) == 2
    assert 1.2 <= sleep_delays[0] <= 1.8 and 2.4 <= sleep_delays[1] <= 3.0



def test_retrieved_passages_vs_accepted_evidence_counts_and_report_labels():
    from app.agents.reporter import _build_markdown_report
    from app.schemas import DiscoveryStats, MatchedPassage, ComparativeAnalysis

    direct_mp = MatchedPassage(
        passage_id="V1_P1_S1",
        section="Results",
        quote="Direct evaluation of cross-domain crop adaptation.",
        similarity_score=0.82,
        nli_label="contradicts_novelty",
        entailment_score=0.84,
        evidence_category="accepted_direct",
    )
    partial_mp = MatchedPassage(
        passage_id="V1_P2_S1",
        section="Methods",
        quote="Partial evaluation on mobile architectures.",
        similarity_score=0.61,
        nli_label="partially_entails",
        entailment_score=0.63,
        evidence_category="accepted_partial",
    )
    ctx_mp = MatchedPassage(
        passage_id="V1_P3_S1",
        section="Abstract",
        quote="General overview of agricultural sensing platforms.",
        similarity_score=0.42,
        nli_label="neutral",
        entailment_score=0.35,
        evidence_category="contextual",
    )
    rej_mp = MatchedPassage(
        passage_id="V1_P4_S1",
        section="Abstract",
        quote="Off-target facial recognition experiment.",
        similarity_score=0.30,
        nli_label="neutral",
        entailment_score=0.20,
        evidence_category="rejected_irrelevant",
    )

    vg = ValidatedGap(
        gap_id="G1",
        title="Cross-domain crop disease adaptation",
        description="Domain shift gap.",
        refined_gap_statement="Partially addressed by V1_P1 and V1_P2.",
        status="Partially Addressed",
        evidence_strength_level="Partial evidence",
        confidence_score=0.72,
        uncertainty_notes="Bounded to searched records.",
        adversarial_papers_checked=3,
        excluded_irrelevant_papers=1,
        accepted_passage_ids=["V1_P1_S1", "V1_P2_S1"],
        contextual_passage_ids=["V1_P3_S1"],
        rejected_passage_ids=["V1_P4_S1"],
        evidence_passage_ids=["P1_S1", "V1_P1_S1", "V1_P2_S1"],
        evidence_papers=[
            ValidationEvidencePaper(
                paper_id="V1_P1",
                title="Direct Crop Paper",
                url="https://example.org/d",
                source="openalex",
                domain_relevance="direct_evidence",
                relation="directly_addresses",
                relevance_explanation="Direct solution.",
                implementation_status="implemented_solution",
                matched_passages=[direct_mp],
            ),
            ValidationEvidencePaper(
                paper_id="V1_P2",
                title="Partial Crop Paper",
                url="https://example.org/p",
                source="openalex",
                domain_relevance="direct_evidence",
                relation="partially_addresses",
                relevance_explanation="Partial solution.",
                implementation_status="implemented_solution",
                matched_passages=[partial_mp],
            ),
            ValidationEvidencePaper(
                paper_id="V1_P3",
                title="Contextual Paper",
                url="https://example.org/c",
                source="arxiv",
                domain_relevance="related_domain",
                relation="contextual_only",
                relevance_explanation="Background context.",
                implementation_status="contextual",
                matched_passages=[ctx_mp],
            ),
            ValidationEvidencePaper(
                paper_id="V1_P4",
                title="Irrelevant Paper",
                url="https://example.org/r",
                source="openalex",
                domain_relevance="irrelevant",
                relation="irrelevant",
                relevance_explanation="Off-domain.",
                implementation_status="contextual",
                matched_passages=[rej_mp],
            ),
        ],
        synthesis_reasoning="V1_P1 directly addresses and V1_P2 partially addresses the gap.",
        recommended_next_step="Expand field trials.",
    )
    assert len(vg.accepted_passage_ids) == 2
    assert "V1_P3_S1" not in vg.accepted_passage_ids
    assert "V1_P4_S1" not in vg.accepted_passage_ids
    assert "V1_P4_S1" in vg.rejected_passage_ids

    md = _build_markdown_report(
        {
            "request": AnalysisRequest(topic="AI-Based Crop Disease Detection", max_papers=5),
            "discovery_stats": DiscoveryStats(final_selected=1, sources_breakdown={"openalex": 1}, sources_status={"openalex": "ok"}),
            "papers": [],
            "extractions": [],
            "comparative_analysis": ComparativeAnalysis(),
            "proposed_gaps": [
                ProposedGap(
                    gap_id="G1",
                    title="Cross-domain crop disease adaptation",
                    description="Domain shift gap.",
                    rationale="Initial finding.",
                    evidence_paper_ids=["P1"],
                    evidence_passage_ids=["P1_S1"],
                )
            ],
            "validated_gaps": [vg],
        },
        executive_summary="Summary.",
    )
    assert "[Accepted direct evidence]" in md
    assert "[Accepted partial evidence]" in md
    assert "[Contextual evidence]" in md
    assert "[Rejected irrelevant evidence]" in md
    assert "Accepted Counter-Evidence Passages (2)" in md
    assert "Rejected Irrelevant Passages (1 — audit only" in md


@pytest.mark.asyncio
async def test_g2_whole_leaf_vs_lesion_crop_queries_and_irrelevant_exclusion(monkeypatch):
    from app.agents.gap_validator import run_gap_validator_agent

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestG2Granularity")
    captured_queries: list[str] = []

    async def fake_adv_discover(queries, **kwargs):
        captured_queries.extend(queries)
        # Only generic crop disease CNN papers returned (do NOT discuss whole leaf vs lesion cropping or protocols)
        adv = [
            PaperRecord(
                paper_id="V2_P1",
                title="ToLeD: Tomato Leaf Disease Detection using Convolution Neural Network",
                url="https://example.org/toled",
                abstract="We train a standard CNN classifier to recognize nine tomato leaf diseases from images.",
                source="openalex",
                sources_merged=["openalex"],
            ),
            PaperRecord(
                paper_id="V2_P2",
                title="Enhanced Maize Leaf Disease Classification Using CNN-ViT",
                url="https://example.org/maize",
                abstract="We propose a hybrid CNN-ViT network for classifying maize leaf diseases accurately.",
                source="openalex",
                sources_merged=["openalex"],
            ),
        ]
        return adv, 2, 0, {"openalex": 2}, {"openalex": "ok"}, 0, 2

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
                '{"component_id": "C1", "statement": "Whole leaf versus lesion-cropped classification accuracy"}, '
                '{"component_id": "C2", "statement": "Standardized image granularity evaluation protocols"}'
                '], "queries": ["plant disease leaf image classification"]}'
            )
        # Even if LLM hallucinates 'Potentially Unexplored' and partial overlap, G2 guard + consistency fix must block it
        return (
            '{"status": "Potentially Unexplored", '
            '"refined_gap_statement": "Potentially Unexplored regarding standardized protocols comparing whole leaf vs lesion-cropped inputs.", '
            '"confidence_score": 0.85, '
            '"uncertainty_notes": "Checked generic leaf papers.", '
            '"synthesis_reasoning": "Only generic CNN papers retrieved.", '
            '"recommended_next_step": "Run whole-leaf vs lesion-crop benchmark.", '
            '"component_assessments": ['
            '{"component_id": "C1", "component_statement": "Whole leaf versus lesion-cropped classification accuracy", "status": "partially_addressed", "supporting_paper_ids": ["V2_P1"], "supporting_passage_ids": [], "explanation": "CNN used leaf images."},'
            '{"component_id": "C2", "component_statement": "Standardized image granularity evaluation protocols", "status": "insufficiently_investigated", "supporting_paper_ids": [], "supporting_passage_ids": [], "explanation": "No protocol."}'
            '], '
            '"paper_assessments": ['
            '{"paper_id": "V2_P1", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "partially_addresses", "relevance_explanation": "Generic tomato CNN.", "overlap_score": 0.4},'
            '{"paper_id": "V2_P2", "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "partially_addresses", "relevance_explanation": "Generic maize CNN-ViT.", "overlap_score": 0.35}'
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
                    paper_id="P5",
                    title="Whole Leaf vs Lesion Crop Evaluation",
                    url="https://example.org/p5",
                    abstract="Models trained on entire leaf vs lesion-cropped images show distinct accuracy profiles.",
                    source="openalex",
                )
            ],
            "proposed_gaps": [
                ProposedGap(
                    gap_id="G2",
                    title="Optimization of Image Granularity: Whole Leaf versus Lesion-Cropped Inputs",
                    description="Lack of standardized evaluation protocols comparing whole leaf images versus lesion-cropped inputs.",
                    rationale="P5 observes accuracy differences between entire leaf and lesion-cropped settings.",
                    evidence_paper_ids=["P5"],
                    evidence_passage_ids=["P5_S1"],
                    initial_confidence=0.78,
                )
            ],
            "agent_timings": {},
        }
    )
    vg = res["validated_gaps"][0]
    joined_q = " | ".join(captured_queries).lower()
    assert "lesion" in joined_q and "segmentation" in joined_q and "granularity" in joined_q
    assert vg.status == "Insufficient Evidence"
    assert "potentially unexplored" not in vg.refined_gap_statement.lower()
    assert vg.accepted_passage_ids == []
    assert vg.adversarial_papers_checked == 0
    assert all(ep.relation == "irrelevant" for ep in vg.evidence_papers)
    assert all(mp.evidence_category == "rejected_irrelevant" for ep in vg.evidence_papers for mp in ep.matched_passages)


@pytest.mark.asyncio
async def test_g3_general_xai_vs_physiology_aligned_xai(monkeypatch):
    from app.agents.gap_validator import classify_xai_evidence_level, run_gap_validator_agent

    assert (
        classify_xai_evidence_level("We apply Grad-CAM saliency maps to a ResNet50 leaf classifier.")
        == "general_xai_only"
    )
    assert (
        classify_xai_evidence_level("Our XAI module improves lesion localization with IoU=0.81 against lesion masks.")
        == "lesion_localizing"
    )
    assert (
        classify_xai_evidence_level("Attributions correlate with chlorosis, necrosis, and physiological symptoms.")
        == "physiology_grounded"
    )

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestG3XAI")

    async def fake_adv_discover(queries, **kwargs):
        adv = [
            PaperRecord(
                paper_id="V3_P1",
                title="Grad-CAM Visualization for Rice Leaf Disease Classification",
                url="https://example.org/gradcam",
                abstract="We train MobileNet and apply Grad-CAM heatmaps on rice leaf disease images to visualize classifications.",
                source="openalex",
                sources_merged=["openalex"],
            ),
            PaperRecord(
                paper_id="V3_P2",
                title="Lesion Localization XAI Evaluated Against Plant Pathologist Annotations",
                url="https://example.org/xai-lesion",
                abstract="We introduce an explainable crop disease detector validated via lesion localization IoU and plant pathologist annotations.",
                source="openalex",
                sources_merged=["openalex"],
            ),
        ]
        return adv, 2, 0, {"openalex": 2}, {"openalex": "ok"}, 0, 2

    async def fake_verify_meta(papers):
        return papers

    async def fake_enrich(papers, fetch_pdfs=True, max_pdf_papers=2):
        for p in papers:
            p.passages = chunk_text_into_passages(p.paper_id, p.abstract, default_section="Abstract")
        return papers

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        import json as _json

        if "components" in user_prompt and '"queries"' in user_prompt:
            return (
                '{"components": ['
                '{"component_id": "C1", "statement": "Lesion-localizing explainable AI"}, '
                '{"component_id": "C2", "statement": "Physiology-grounded biological symptom alignment"}'
                '], "queries": ["explainable AI crop disease physiology"]}'
            )
        grad_pid = "V1_P1"
        lesion_pid = "V1_P2"
        if '"Grad-CAM Visualization"' in user_prompt and '"paper_id": "V1_P2"' in user_prompt:
            ctx_chunk = user_prompt.split("Candidate Counter-Evidence Papers & Matched Passages:\n", 1)[1].split("\n\nReturn JSON:", 1)[0]
            for entry in _json.loads(ctx_chunk):
                if "Grad-CAM" in entry["title"]:
                    grad_pid = entry["paper_id"]
                else:
                    lesion_pid = entry["paper_id"]
        # LLM wrongly marks Grad-CAM-only paper as directly_addresses
        return _json.dumps({
            "status": "Already Addressed",
            "refined_gap_statement": "Grad-CAM already solves physiological XAI.",
            "confidence_score": 0.90,
            "uncertainty_notes": "Checked abstracts.",
            "synthesis_reasoning": f"{grad_pid} uses Grad-CAM.",
            "recommended_next_step": "Done.",
            "component_assessments": [
                {
                    "component_id": "C1",
                    "component_statement": "Lesion-localizing explainable AI",
                    "status": "partially_addressed",
                    "supporting_paper_ids": [lesion_pid],
                    "supporting_passage_ids": [f"{lesion_pid}_S1"],
                    "explanation": f"{lesion_pid} validates lesion localization with expert annotations.",
                },
                {
                    "component_id": "C2",
                    "component_statement": "Physiology-grounded biological symptom alignment",
                    "status": "insufficiently_investigated",
                    "supporting_paper_ids": [],
                    "supporting_passage_ids": [],
                    "explanation": "No physiological grounding verified.",
                },
            ],
            "paper_assessments": [
                {"paper_id": grad_pid, "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Uses Grad-CAM.", "overlap_score": 0.85},
                {"paper_id": lesion_pid, "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Lesion localization + pathologist annotations.", "overlap_score": 0.70},
            ],
        })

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
            "papers": [],
            "proposed_gaps": [
                ProposedGap(
                    gap_id="G3",
                    title="Integration of Physiology-Aligned Explainable AI (XAI) in Plant Pathology",
                    description="Lack of XAI methods grounded in biological plant symptoms rather than generic Grad-CAM.",
                    rationale="Reviews highlight Grad-CAM limits.",
                    evidence_paper_ids=[],
                )
            ],
            "agent_timings": {},
        }
    )
    vg = res["validated_gaps"][0]
    gradcam_ep = [e for e in vg.evidence_papers if "Grad-CAM" in e.title][0]
    lesion_ep = [e for e in vg.evidence_papers if "Lesion Localization" in e.title][0]
    # Grad-CAM alone is downgraded to contextual_only (cannot be direct or partial counter-evidence!)
    assert gradcam_ep.relation == "contextual_only"
    # Lesion-localization + expert annotation (without physiological trait grounding) is capped at partially_addresses
    assert lesion_ep.relation == "partially_addresses"
    assert vg.status == "Partially Addressed"


def test_component_level_and_final_status_consistency():
    from app.agents.gap_validator import reconcile_gap_consistency
    from app.schemas import GapComponentAssessment, MatchedPassage

    accepted_paper = ValidationEvidencePaper(
        paper_id="V1_P1",
        title="Field Adaptation Crop Model",
        url="https://example.org/v1",
        source="openalex",
        domain_relevance="direct_evidence",
        relation="partially_addresses",
        relevance_explanation="Covers C1.",
        implementation_status="implemented_solution",
        matched_passages=[
            MatchedPassage(
                passage_id="V1_P1_S1",
                section="Results",
                quote="Field adaptation test.",
                similarity_score=0.75,
                nli_label="partially_entails",
                entailment_score=0.72,
                evidence_category="accepted_partial",
            )
        ],
    )
    comps = [
        GapComponentAssessment(
            component_id="C1",
            component_statement="Component one",
            status="addressed",
            supporting_paper_ids=["V1_P1"],
            supporting_passage_ids=["V1_P1_S1"],
            explanation="Addressed by V1_P1.",
        ),
        GapComponentAssessment(
            component_id="C2",
            component_statement="Component two",
            status="addressed",
            # Only supported by an unaccepted/contextual ID -> must downgrade to insufficiently_investigated!
            supporting_paper_ids=["V1_P9_CTX"],
            supporting_passage_ids=[],
            explanation="Claimed addressed by contextual paper.",
        ),
        GapComponentAssessment(
            component_id="C3",
            component_statement="Component three",
            status="insufficiently_investigated",
            supporting_paper_ids=["V1_P1"],
            supporting_passage_ids=[],
            explanation="Not actually solved.",
        ),
    ]
    status, refined, synth, cleaned, checks = reconcile_gap_consistency(
        gap_description="Multi-component gap",
        raw_status="Already Addressed",
        refined_statement="Component two and three remain Potentially Unexplored.",
        synthesis_reasoning="C1 is addressed and C3 is partially addressed.",
        comp_assessments=comps,
        accepted_ev_papers=[accepted_paper],
        relevant_ev_papers=[accepted_paper],
        direct_addr_cnt=0,
        partial_addr_cnt=1,
    )
    assert status == "Partially Addressed"
    assert "potentially unexplored" not in refined.lower()
    assert cleaned[1].status == "insufficiently_investigated"
    assert cleaned[2].supporting_paper_ids == []
    assert any("Component C2 downgraded" in c for c in checks)
    assert any("insufficiently investigated component C3" in c for c in checks)
    assert "Component-level status check" in synth


@pytest.mark.asyncio
async def test_g4_uav_contextual_irrigation_phenotyping_exclusion(monkeypatch):
    from app.agents.gap_validator import run_gap_validator_agent

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestG4UAV")

    async def fake_adv_discover(queries, **kwargs):
        adv = [
            PaperRecord(
                paper_id="V4_P1",
                title="UAV-Based Remote Sensing Platforms for Crop Phenotyping",
                url="https://example.org/pheno",
                abstract="Review of UAV-RSPs and sensors for high throughput crop phenotyping and yield estimation.",
                source="openalex",
                sources_merged=["openalex"],
            ),
            PaperRecord(
                paper_id="V4_P2",
                title="Remote Sensing for Crop Water Status and Precision Irrigation Management",
                url="https://example.org/irrig",
                abstract="Overview of UAV indices for soil and crop water status and precision irrigation scheduling.",
                source="openalex",
                sources_merged=["openalex"],
            ),
            PaperRecord(
                paper_id="V4_P3",
                title="Adaptive Vegetation Index Thresholding for UAV Multispectral Crop Disease Severity",
                url="https://example.org/uav-dis",
                abstract="We propose data-driven adaptive threshold selection on UAV multispectral NDVI imagery to estimate wheat disease severity.",
                source="openalex",
                sources_merged=["openalex"],
            ),
        ]
        return adv, 3, 0, {"openalex": 3}, {"openalex": "ok"}, 0, 3

    async def fake_verify_meta(papers):
        return papers

    async def fake_enrich(papers, fetch_pdfs=True, max_pdf_papers=2):
        for p in papers:
            p.passages = chunk_text_into_passages(p.paper_id, p.abstract, default_section="Abstract")
        return papers

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        import json as _json

        if "components" in user_prompt and '"queries"' in user_prompt:
            return (
                '{"components": ['
                '{"component_id": "C1", "statement": "Adaptive threshold selection for UAV multispectral disease estimation"}'
                '], "queries": ["UAV multispectral vegetation index disease thresholding"]}'
            )
        ctx_chunk = user_prompt.split("Candidate Counter-Evidence Papers & Matched Passages:\n", 1)[1].split("\n\nReturn JSON:", 1)[0]
        pids = {}
        for entry in _json.loads(ctx_chunk):
            if "Phenotyping" in entry["title"]:
                pids["pheno"] = entry["paper_id"]
            elif "Irrigation" in entry["title"]:
                pids["irrig"] = entry["paper_id"]
            else:
                pids["disease"] = entry["paper_id"]
        # LLM erroneously treats phenotyping & irrigation reviews as directly/partially addressing disease thresholding
        return _json.dumps({
            "status": "Already Addressed",
            "refined_gap_statement": "Already addressed.",
            "confidence_score": 0.9,
            "uncertainty_notes": "Checked UAV studies.",
            "synthesis_reasoning": "UAV studies found.",
            "recommended_next_step": "Validate across crops.",
            "component_assessments": [
                {
                    "component_id": "C1",
                    "component_statement": "Adaptive threshold selection for UAV multispectral disease estimation",
                    "status": "partially_addressed",
                    "supporting_paper_ids": [pids["disease"]],
                    "supporting_passage_ids": [f"{pids['disease']}_S1"],
                    "explanation": "Implemented adaptive thresholding for wheat disease.",
                }
            ],
            "paper_assessments": [
                {"paper_id": pids["pheno"], "domain_relevance": "related_domain", "implementation_status": "implemented_solution", "relation": "partially_addresses", "relevance_explanation": "Phenotyping UAV.", "overlap_score": 0.5},
                {"paper_id": pids["irrig"], "domain_relevance": "related_domain", "implementation_status": "implemented_solution", "relation": "directly_addresses", "relevance_explanation": "Water status UAV.", "overlap_score": 0.6},
                {"paper_id": pids["disease"], "domain_relevance": "direct_evidence", "implementation_status": "implemented_solution", "relation": "partially_addresses", "relevance_explanation": "Disease severity adaptive thresholding.", "overlap_score": 0.8},
            ],
        })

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
            "papers": [],
            "proposed_gaps": [
                ProposedGap(
                    gap_id="G4",
                    title="Automated Adaptive Vegetation Index Thresholding in UAV Multispectral Crop Disease Estimation",
                    description="Manual thresholding in UAV multispectral crop disease estimation lacks adaptive automation.",
                    rationale="Survey P2 notes manual thresholds.",
                    evidence_paper_ids=[],
                )
            ],
            "agent_timings": {},
        }
    )
    vg = res["validated_gaps"][0]
    pheno_ep = [e for e in vg.evidence_papers if "Phenotyping" in e.title][0]
    irrig_ep = [e for e in vg.evidence_papers if "Irrigation" in e.title][0]
    disease_ep = [e for e in vg.evidence_papers if "Disease Severity" in e.title][0]

    # Adjacent phenotyping and irrigation studies stay visible but MUST be contextual_only, never direct/partial!
    assert pheno_ep.relation == "contextual_only"
    assert irrig_ep.relation == "contextual_only"
    assert disease_ep.relation == "partially_addresses"
    assert f"{disease_ep.paper_id}_S1" in vg.accepted_passage_ids
    assert not any(pid.startswith((f"{pheno_ep.paper_id}_", f"{irrig_ep.paper_id}_")) for pid in vg.accepted_passage_ids)


@pytest.mark.asyncio
async def test_semantic_scholar_rate_limit_cooldown_and_graceful_continuation(monkeypatch):
    import asyncio
    import httpx
    from app.retrieval import scholarly

    scholarly.reset_s2_rate_limiter()
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)

    async def fast_sleep(delay: float):
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    s2_http_calls = 0

    class MockMultiSourceClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        async def get(self, url, params=None, headers=None):
            nonlocal s2_http_calls
            if "api.semanticscholar.org" in url:
                s2_http_calls += 1
                return httpx.Response(
                    429,
                    headers={"Retry-After": "2"},
                    request=httpx.Request("GET", url),
                )
            if "api.openalex.org" in url:
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {
                                "id": "https://openalex.org/W1",
                                "doi": "https://doi.org/10.1000/oa1",
                                "title": "Crop Disease Detection with Field Adaptation",
                                "publication_year": 2024,
                                "cited_by_count": 12,
                                "authorships": [{"author": {"display_name": "Ada Lovelace"}}],
                                "primary_location": {},
                                "open_access": {},
                                "abstract_inverted_index": {"Crop": [0], "disease": [1], "detection": [2], "study": [3]},
                            }
                        ]
                    },
                    request=httpx.Request("GET", url),
                )
            if "export.arxiv.org" in url:
                xml_body = (
                    '<?xml version="1.0" encoding="UTF-8"?>'
                    '<feed xmlns="http://www.w3.org/2005/Atom">'
                    "<entry>"
                    "<id>http://arxiv.org/abs/2401.00001v1</id>"
                    "<published>2024-01-01T00:00:00Z</published>"
                    "<title>Vision Transformers for Plant Pathology</title>"
                    "<summary>Evaluation of crop disease models in outdoor conditions.</summary>"
                    "<author><name>Alan Turing</name></author>"
                    "</entry>"
                    "</feed>"
                )
                return httpx.Response(200, text=xml_body, request=httpx.Request("GET", url))
            return httpx.Response(404, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "AsyncClient", MockMultiSourceClient)

    papers, total_raw, dupes, counts, statuses, rejected, eligible = await scholarly.discover_papers(
        queries=["crop disease detection", "plant pathology vision", "crop leaf segmentation"],
        max_results=5,
        return_status=True,
    )
    # Query 1 tries S2 up to 3 attempts; remaining 2 queries hit the cooldown short-circuit without hammering S2!
    assert s2_http_calls == 3
    assert statuses["semantic_scholar"] == "http_429"
    assert statuses["openalex"] == "ok"
    assert statuses["arxiv"] == "ok"
    assert counts["semantic_scholar"] == 0
    assert counts["openalex"] >= 1
    assert counts["arxiv"] >= 1
    assert len(papers) == 2
    assert all(p.source in {"openalex", "arxiv"} for p in papers)
    scholarly.reset_s2_rate_limiter()



@pytest.mark.asyncio
async def test_llm_retry_temporary_429_timeout_network_and_retry_after_header(monkeypatch):
    import asyncio
    import httpx

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestTransientSecretKey999")
    sleeps: list[float] = []
    events: list[tuple[str, dict]] = []

    async def fake_sleep(delay: float):
        sleeps.append(delay)

    async def on_event(ev: str, payload: dict):
        events.append((ev, payload))

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    # Simulate: 429 (with Retry-After: 7) -> 502 -> TimeoutException -> ConnectError -> 200 OK
    call_idx = 0

    async def fake_post(self, url, headers=None, json=None, **kwargs):
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "7"},
                json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "Rate limit exceeded per minute"}},
                request=httpx.Request("POST", url),
            )
        if call_idx == 2:
            return httpx.Response(
                502,
                json={"error": {"status": "BAD_GATEWAY", "message": "Temporary gateway error"}},
                request=httpx.Request("POST", url),
            )
        if call_idx == 3:
            raise httpx.TimeoutException("read timeout with key AIzaTestTransientSecretKey999")
        if call_idx == 4:
            raise httpx.ConnectError("connection reset", request=httpx.Request("POST", url))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"recovered": true}'}]}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    client = LLMClient(
        LLMConfig(provider="gemini", model="gemini-3.5-flash-lite"),
        on_event=on_event,
    )
    out = await client.complete_json("system", "user")
    assert out == {"recovered": True}
    assert call_idx == 5
    # First delay honors Retry-After >= 7s
    assert sleeps[0] >= 7.0
    assert len(sleeps) == 4
    retry_events = [e for e in events if e[0] == "retry_triggered"]
    assert len(retry_events) == 4
    assert all("AIzaTestTransientSecretKey999" not in str(e[1]) for e in retry_events)


@pytest.mark.asyncio
async def test_llm_controlled_fallback_activation_isolation_and_failure(monkeypatch):
    import asyncio
    import httpx

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaPrimaryKeySecret")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-FallbackKeySecret12345")

    async def fast_sleep(delay: float):
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    # 1. With fallback_enabled=False (default), explicit Gemini NEVER silently falls back to OpenAI
    seen_urls: list[str] = []

    async def fake_post_always_503(self, url, headers=None, json=None, **kwargs):
        seen_urls.append(url)
        return httpx.Response(
            503,
            json={"error": {"status": "UNAVAILABLE", "message": "Model overloaded"}},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_always_503)

    no_fb_client = LLMClient(
        LLMConfig(provider="gemini", model="gemini-3.5-flash-lite", fallback_enabled=False)
    )
    with pytest.raises(LLMProviderError):
        await no_fb_client.complete_json("sys", "usr")
    assert all("generativelanguage.googleapis.com" in u for u in seen_urls)

    # 2. With fallback_enabled=True and valid OpenAI key, fallback triggers after Gemini 503 retries
    seen_urls.clear()
    captured_payloads: list[dict] = []
    fb_events: list[tuple[str, dict]] = []

    async def on_event(ev: str, payload: dict):
        fb_events.append((ev, payload))

    async def fake_post_fallback_succeeds(self, url, headers=None, json=None, **kwargs):
        seen_urls.append(url)
        captured_payloads.append(json or {})
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(
                503,
                json={"error": {"status": "UNAVAILABLE", "message": "Overloaded"}},
                request=httpx.Request("POST", url),
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"via_fallback": true}'}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_fallback_succeeds)
    fb_client = LLMClient(
        LLMConfig(
            provider="gemini",
            model="gemini-3.5-flash-lite",
            temperature=0.3,
            fallback_enabled=True,
            fallback_provider="openai",
            fallback_model="gpt-4o-mini",
        ),
        on_event=on_event,
    )
    res = await fb_client.complete_json("sys prompt", "usr prompt", max_tokens=1500)
    assert res == {"via_fallback": True}
    assert fb_client.last_used_provider == "openai"
    assert fb_client.last_used_model == "gpt-4o-mini"
    assert fb_client.last_fallback_used is True
    assert fb_client.fallback_activations == 1
    assert "openai/gpt-4o-mini" in fb_client.providers_used
    assert any(ev == "provider_fallback" for ev, _ in fb_events)
    openai_payload = captured_payloads[-1]
    assert openai_payload["temperature"] == 0.3
    assert openai_payload["response_format"] == {"type": "json_object"}
    assert "sys prompt" in openai_payload["messages"][0]["content"]

    # 3. Invalid API key on primary (401) must NEVER fall back silently
    seen_urls.clear()

    async def fake_post_401(self, url, headers=None, json=None, **kwargs):
        seen_urls.append(url)
        return httpx.Response(401, json={"error": {"message": "Invalid key"}}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_401)
    with pytest.raises(LLMAuthenticationError):
        await fb_client.complete_json("sys", "usr")
    assert len(seen_urls) == 1

    # 4. When BOTH primary and fallback fail, explicit combined error is raised (no silent empty output)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_always_503)
    with pytest.raises(LLMProviderError) as both_err:
        await fb_client.complete_json("sys", "usr")
    assert "Primary gemini/gemini-3.5-flash-lite failed" in str(both_err.value)
    assert "fallback openai/gpt-4o-mini also failed" in str(both_err.value)


@pytest.mark.asyncio
async def test_analysis_malformed_json_and_partial_paper_failure_preservation(monkeypatch):
    from app.agents.analysis import run_analysis_agent
    from app.retrieval.pdf_parser import chunk_text_into_passages

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestPartialAnalysis")
    monkeypatch.setenv("EGRAV_GEMINI_ANALYSIS_DELAY_SECONDS", "0")

    events: list[tuple[str, dict]] = []
    call_counts: dict[str, int] = {}

    async def emit(ev: str, payload: dict):
        events.append((ev, payload))

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        if "Analyze paper P1:" in user_prompt:
            self.last_used_provider = "gemini"
            self.last_used_model = "gemini-3.5-flash-lite"
            self.last_fallback_used = False
            return (
                '{"paper_type": "empirical_study", "problem_addressed": "Field adaptation", '
                '"research_objectives": ["Evaluate domain shift"], "methodologies": ["CNN"], '
                '"models_and_algorithms": ["MobileNetV3"], "datasets_used": ["FieldCrop"], '
                '"evaluation_metrics": ["Accuracy"], "own_experimental_results": ["We achieved 91% accuracy"], '
                '"quoted_literature_results": [], "limitations": [], "future_directions": [], "key_findings": []}'
            )
        if "Analyze paper P2:" in user_prompt:
            raise LLMProviderError("Gemini API failed after 5 attempts (503): UNAVAILABLE", fallback_eligible=True, status_code=503)
        if "Analyze paper P3:" in user_prompt:
            call_counts["P3"] = call_counts.get("P3", 0) + 1
            if call_counts["P3"] == 1:
                return "Here is a non-JSON explanation that cannot be parsed as JSON"
            self.last_used_provider = "gemini"
            self.last_used_model = "gemini-3.5-flash-lite"
            self.last_fallback_used = False
            return (
                '{"paper_type": "survey_or_review", "problem_addressed": "XAI gaps", '
                '"research_objectives": ["Survey XAI"], "methodologies": ["Literature review"], '
                '"models_and_algorithms": ["Grad-CAM"], "datasets_used": ["PlantVillage"], '
                '"evaluation_metrics": ["F1"], "own_experimental_results": [], '
                '"quoted_literature_results": ["Prior studies show 95% accuracy"], "limitations": [], "future_directions": [], "key_findings": []}'
            )
        return "{}"

    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    papers = [
        PaperRecord(
            paper_id=f"P{i}",
            title=f"Crop Paper {i}",
            url=f"https://example.org/p{i}",
            abstract=f"Abstract text for paper {i}.",
            source="openalex",
            passages=chunk_text_into_passages(f"P{i}", f"Abstract text for paper {i}."),
        )
        for i in (1, 2, 3)
    ]

    res = await run_analysis_agent(
        {
            "run_id": "partial01",
            "papers": papers,
            "llm_client": LLMClient(LLMConfig(provider="gemini", model="gemini-3.5-flash-lite")),
            "emit": emit,
            "agent_timings": {},
        }
    )
    # P1 & P3 succeed (P3 recovered from 1 malformed JSON retry); P2 preserved cleanly in failed_papers
    assert [e.paper_id for e in res["extractions"]] == ["P1", "P3"]
    assert call_counts["P3"] == 2
    assert len(res["failed_papers"]) == 1
    fp = res["failed_papers"][0]
    assert fp.paper_id == "P2"
    assert fp.error_type == "LLMProviderError"
    assert "503" in fp.reason
    assert fp.passage_ids == ["P2_S1"]
    ev_names = [ev for ev, _ in events]
    assert "paper_analysis_started" in ev_names
    assert "paper_analysis_completed" in ev_names
    assert "paper_analysis_failed" in ev_names


@pytest.mark.asyncio
async def test_partial_pipeline_marks_report_partial_and_records_warnings(monkeypatch):
    from app.retrieval.pdf_parser import chunk_text_into_passages

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestPartialPipeline")
    monkeypatch.setenv("EGRAV_GEMINI_ANALYSIS_DELAY_SECONDS", "0")

    async def fake_discover(queries, **kwargs):
        papers = [
            PaperRecord(
                paper_id=f"P{i}",
                title=f"Crop Disease Study {i}",
                url=f"https://example.org/p{i}",
                abstract=f"We evaluate crop disease detection model {i} on field images.",
                source="openalex",
                sources_merged=["openalex"],
                passages=chunk_text_into_passages(f"P{i}", f"We evaluate crop disease detection model {i} on field images."),
            )
            for i in (1, 2, 3)
        ]
        if kwargs.get("return_status"):
            return papers, 3, 0, {"openalex": 3, "semantic_scholar": 0, "arxiv": 0}, {"openalex": "ok", "semantic_scholar": "http_429", "arxiv": "ok"}, 0, 3
        return papers, 3, 0, {"openalex": 3}

    async def fake_verify_meta(papers):
        return papers

    async def fake_enrich(papers, fetch_pdfs=True, max_pdf_papers=5):
        return papers

    async def fake_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        if '"queries"' in user_prompt:
            return '{"queries": ["crop disease detection"]}'
        if "Analyze paper P2:" in user_prompt:
            raise LLMProviderError("Gemini API failed after 5 attempts (503): UNAVAILABLE", fallback_eligible=True, status_code=503)
        if "Analyze paper" in user_prompt:
            return (
                '{"paper_type": "empirical_study", "problem_addressed": "Field crop disease detection", '
                '"research_objectives": ["Classify diseases"], "methodologies": ["CNN"], '
                '"models_and_algorithms": ["ResNet18"], "datasets_used": ["FieldLeaves"], '
                '"evaluation_metrics": ["F1"], "own_experimental_results": ["Achieved 88% F1"], '
                '"quoted_literature_results": [], "limitations": [], "future_directions": [], "key_findings": []}'
            )
        if "comparison_matrix" in user_prompt:
            return (
                '{"common_methodologies": ["CNNs (P1, P3)"], "approach_differences": ["Variants"], '
                '"shared_limitations": [], "underexplored_areas": ["Outdoor lighting"], '
                '"conflicting_or_complementary_findings": [], "dataset_and_setting_differences": ["Field settings"], '
                '"evidence_citations": ["P1_S1", "P3_S1"], "suggested_future_directions": ["More crops"], '
                '"comparison_matrix": [{"dimension": "Datasets", "synthesis": "FieldLeaves", "paper_notes": {"P1": "FieldLeaves", "P3": "FieldLeaves"}}]}'
            )
        if "proposed_gaps" in user_prompt:
            return '{"proposed_gaps": [], "insufficient_evidence_reason": "Partial corpus."}'
        return "Summary of completed papers."

    import app.agents.discovery as disc_mod

    monkeypatch.setattr(disc_mod, "discover_papers", fake_discover)
    monkeypatch.setattr(disc_mod, "verify_paper_metadata", fake_verify_meta)
    monkeypatch.setattr(disc_mod, "enrich_paper_passages", fake_enrich)
    monkeypatch.setattr(LLMClient, "complete", fake_complete)

    async def noop_emit(ev, payload):
        return None

    report = await run_egrav_pipeline(
        "partialpipe01",
        AnalysisRequest(
            topic="AI-Based Crop Disease Detection",
            max_papers=3,
            include_ablation=False,
            llm_config=LLMConfig(provider="gemini", model="gemini-3.5-flash-lite"),
        ),
        noop_emit,
    )
    assert report.status == "partial"
    assert [e.paper_id for e in report.extractions] == ["P1", "P3"]
    assert [fp.paper_id for fp in report.failed_papers] == ["P2"]
    assert "PARTIAL ANALYSIS WARNING" in report.markdown_report
    assert "Incomplete / Failed Paper Analyses" in report.markdown_report
    assert "P2_S1" in report.markdown_report
