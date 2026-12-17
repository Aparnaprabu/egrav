from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from app.agents.gap_identifier import run_gap_identifier_agent
from app.agents.graph import run_egrav_pipeline
from app.llm.client import LLMClient, LLMProviderError
from app.main import app
from app.nlp.vector_store import PassageVectorStore
from app.schemas import (
    AnalysisRequest,
    ComparativeAnalysis,
    LLMConfig,
    PaperExtraction,
    PaperRecord,
    Passage,
)


def _sample_state_for_agent4(topic: str = "AI-Based Crop Disease Detection"):
    p1 = PaperRecord(
        paper_id="P1",
        title="Leaf Disease CNN Study",
        url="https://example.org/p1",
        source="openalex",
        access_type="full_text_pdf",
        passages=[
            Passage(
                passage_id="P1_S1",
                paper_id="P1",
                section="Limitations",
                text="Field illumination variance degrades accuracy significantly.",
                page_number=6,
                block_type="narrative",
            )
        ],
    )
    ex1 = PaperExtraction(
        paper_id="P1",
        title=p1.title,
        url=p1.url,
        access_type="full_text_pdf",
        problem_addressed="Crop leaf disease recognition",
    )
    return p1, ex1, AnalysisRequest(topic=topic, max_papers=4, max_gaps=3)


@pytest.mark.asyncio
async def test_gap_identifier_malformed_json_raises_and_emits_failure(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-agent4-malformed")
    p1, ex1, req = _sample_state_for_agent4()
    vs = PassageVectorStore()
    await vs.build(p1.passages)
    events = []

    async def emit(ev, payload):
        events.append((ev, payload))

    async def fake_bad_json(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        return "{not valid json at all"

    monkeypatch.setattr(LLMClient, "complete", fake_bad_json)

    with pytest.raises(LLMProviderError) as exc_info:
        await run_gap_identifier_agent(
            {
                "run_id": "test_malformed_a4",
                "request": req,
                "papers": [p1],
                "extractions": [ex1],
                "comparative_analysis": ComparativeAnalysis(),
                "vector_store": vs,
                "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
                "emit": emit,
                "agent_timings": {},
            }
        )

    assert "parsing failed" in str(exc_info.value).lower()
    progress_msgs = [p.get("message", "") for ev, p in events if ev == "agent_progress"]
    assert any("Malformed JSON" in m for m in progress_msgs)
    assert any("parsing failed" in m.lower() for m in progress_msgs)


@pytest.mark.asyncio
async def test_gap_identifier_invalid_schema_missing_proposed_gaps_raises(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-agent4-schema")
    p1, ex1, req = _sample_state_for_agent4()
    vs = PassageVectorStore()
    await vs.build(p1.passages)

    async def emit(ev, payload):
        return None

    async def fake_wrong_schema(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        return json.dumps({"unexpected_key": []})

    monkeypatch.setattr(LLMClient, "complete", fake_wrong_schema)

    with pytest.raises(LLMProviderError) as exc_info:
        await run_gap_identifier_agent(
            {
                "run_id": "test_schema_a4",
                "request": req,
                "papers": [p1],
                "extractions": [ex1],
                "comparative_analysis": ComparativeAnalysis(),
                "vector_store": vs,
                "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
                "emit": emit,
                "agent_timings": {},
            }
        )

    assert "invalid json schema" in str(exc_info.value).lower()


@pytest.mark.asyncio
async def test_gap_identifier_malformed_json_recovers_on_retry(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-agent4-retry")
    p1, ex1, req = _sample_state_for_agent4()
    vs = PassageVectorStore()
    await vs.build(p1.passages)
    calls = {"n": 0}
    events = []

    async def emit(ev, payload):
        events.append((ev, payload))

    async def fake_retry_succeeds(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        calls["n"] += 1
        if calls["n"] == 1:
            return "<<<broken json"
        return json.dumps(
            {
                "proposed_gaps": [
                    {
                        "gap_id": "G1",
                        "title": "Outdoor lighting gap",
                        "description": "Field illumination robustness gap",
                        "rationale": "Grounded in P1_S1",
                        "evidence_paper_ids": ["P1"],
                        "evidence_passage_ids": ["P1_S1"],
                        "evidence_quotes": ["Field illumination variance degrades accuracy"],
                        "initial_confidence": 0.7,
                    }
                ],
                "insufficient_evidence_reason": "",
            }
        )

    monkeypatch.setattr(LLMClient, "complete", fake_retry_succeeds)

    out = await run_gap_identifier_agent(
        {
            "run_id": "test_retry_a4",
            "request": req,
            "papers": [p1],
            "extractions": [ex1],
            "comparative_analysis": ComparativeAnalysis(),
            "vector_store": vs,
            "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
            "emit": emit,
            "agent_timings": {},
        }
    )

    assert calls["n"] == 2
    assert len(out["proposed_gaps"]) == 1
    assert out["proposed_gaps"][0].title == "Outdoor lighting gap"
    assert any("Malformed JSON" in p.get("message", "") for ev, p in events if ev == "agent_progress")


@pytest.mark.asyncio
async def test_gap_identifier_valid_zero_gaps_preserves_normal_behavior(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-agent4-zerook")
    p1, ex1, req = _sample_state_for_agent4()
    vs = PassageVectorStore()
    await vs.build(p1.passages)

    async def emit(ev, payload):
        return None

    async def fake_valid_zero(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        return json.dumps(
            {
                "proposed_gaps": [],
                "insufficient_evidence_reason": "Available abstracts do not expose comparative methodology gaps.",
            }
        )

    monkeypatch.setattr(LLMClient, "complete", fake_valid_zero)

    out = await run_gap_identifier_agent(
        {
            "run_id": "test_zero_ok_a4",
            "request": req,
            "papers": [p1],
            "extractions": [ex1],
            "comparative_analysis": ComparativeAnalysis(),
            "vector_store": vs,
            "llm_client": LLMClient(LLMConfig(provider="openai", model="gpt-4o-mini")),
            "emit": emit,
            "agent_timings": {},
        }
    )

    assert out["proposed_gaps"] == []
    assert "do not expose comparative methodology gaps" in out["gap_generation_note"]


@pytest.mark.asyncio
async def test_pipeline_and_api_surface_agent4_parsing_failure(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-e2e-malformed")

    async def fake_discover(queries, **kwargs):
        papers = [
            PaperRecord(
                paper_id=f"P{i}",
                title=f"Study {i}",
                url=f"https://example.org/s{i}",
                abstract="Crop disease classification study on TomatoLeaf.",
                source="openalex",
                sources_merged=["openalex"],
            )
            for i in range(1, 4)
        ]
        if kwargs.get("return_status"):
            return papers, 3, 0, {"openalex": 3}, {"openalex": "ok"}, 0, 3
        return papers, 3, 0, {"openalex": 3}

    async def fake_llm_complete(self, system_prompt, user_prompt, json_mode=False, max_tokens=4096):
        if '"queries"' in user_prompt:
            return '{"queries": ["crop disease"]}'
        if "Analyze paper" in user_prompt:
            return (
                '{"problem_addressed": "Crop disease classification", "research_objectives": ["Classify disease"], '
                '"methodologies": ["CNN"], "models_and_algorithms": ["ResNet"], "datasets_used": ["TomatoLeaf"], '
                '"evaluation_metrics": ["Accuracy"], "own_experimental_results": ["92% accuracy"], '
                '"limitations": [], "future_directions": [], "key_findings": []}'
            )
        if "comparison_matrix" in user_prompt:
            return (
                '{"common_methodologies": ["CNN"], "approach_differences": ["None"], "shared_limitations": [], '
                '"underexplored_areas": ["Field robustness"], "conflicting_or_complementary_findings": [], '
                '"dataset_and_setting_differences": [], "evidence_citations": ["P1"], "suggested_future_directions": [], '
                '"comparison_matrix": [{"dimension": "Datasets", "synthesis": "TomatoLeaf", "paper_notes": {"P1": "TomatoLeaf"}}]}'
            )
        if "proposed_gaps" in user_prompt:
            return "corrupt-non-json-response"
        return '{"gaps": []}'

    import app.agents.discovery as disc_mod

    monkeypatch.setattr(disc_mod, "discover_papers", fake_discover)
    monkeypatch.setattr(LLMClient, "complete", fake_llm_complete)

    async def noop(ev, payload):
        return None

    req = AnalysisRequest(
        topic="Crop Disease Classification",
        fetch_pdfs=False,
        include_ablation=False,
        max_papers=3,
        max_gaps=2,
        llm_config=LLMConfig(provider="openai", model="gpt-4o-mini"),
    )

    with pytest.raises(LLMProviderError) as exc_info:
        await run_egrav_pipeline("test_e2e_a4_fail", req, noop)
    assert "parsing failed" in str(exc_info.value).lower()

    client = TestClient(app)
    resp = client.post(
        "/api/analyze",
        json={
            "topic": "Crop Disease Classification",
            "fetch_pdfs": False,
            "include_ablation": False,
            "max_papers": 3,
            "max_gaps": 2,
            "llm_config": {"provider": "openai", "model": "gpt-4o-mini", "temperature": 0.2},
        },
    )
    assert resp.status_code == 502
    assert "parsing failed" in resp.json()["detail"].lower()
