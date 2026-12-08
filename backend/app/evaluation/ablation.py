from __future__ import annotations

import asyncio
from typing import Any, Dict, List

from app.llm.client import LLMClient, LLMConfigurationError, LLMProviderError
from app.nlp.vector_store import PassageVectorStore
from app.schemas import AblationComparison, BaselineGapItem, PaperRecord, ValidatedGap


async def _basic_llm_baseline(topic: str, llm: LLMClient, max_gaps: int) -> List[BaselineGapItem]:
    try:
        resp = await llm.complete_json(
            system_prompt="You are a helpful AI assistant. Suggest potential research gaps for the given topic.",
            user_prompt=(
                f"Topic: {topic}\n"
                f"Suggest {min(max_gaps, 4)} potential research gaps and assess whether each seems unexplored.\n"
                'Return JSON: {"gaps": [{"title": "string", "description": "string", "self_assessed_status": "Potentially Unexplored | Partially Addressed"}]}'
            ),
            max_tokens=900,
        )
        items = resp.get("gaps") or []
    except (LLMConfigurationError, LLMProviderError):
        raise
    except Exception:
        items = []

    out: List[BaselineGapItem] = []
    for it in items[:max_gaps]:
        if isinstance(it, dict) and it.get("title"):
            out.append(
                BaselineGapItem(
                    title=str(it["title"]).strip(),
                    description=str(it.get("description") or it["title"]).strip(),
                    grounded_citations=[],
                    self_assessed_status=str(it.get("self_assessed_status") or "Potentially Unexplored"),
                )
            )
    return out


async def _rag_only_baseline(
    topic: str,
    papers: List[PaperRecord],
    llm: LLMClient,
    vector_store: PassageVectorStore,
    max_gaps: int,
) -> List[BaselineGapItem]:
    valid_ids = {psg.passage_id for p in papers for psg in p.passages}
    hits = await vector_store.query(f"{topic} limitations future work research gap", top_k=10)
    context = "\n".join(f"[{psg.passage_id}] {psg.text}" for psg, _ in hits)

    try:
        resp = await llm.complete_json(
            system_prompt=(
                "You are a RAG + LLM research assistant. Using ONLY the retrieved passages below, "
                "propose potential research gaps without performing external adversarial counter-evidence search."
            ),
            user_prompt=(
                f"Topic: {topic}\nPassages:\n{context}\n\n"
                f"Propose {min(max_gaps, 4)} research gaps.\n"
                'Return JSON: {"gaps": [{"title": "string", "description": "string", "citations": ["P1_S1"], "self_assessed_status": "Potentially Unexplored"}]}'
            ),
            max_tokens=1000,
        )
        items = resp.get("gaps") or []
    except (LLMConfigurationError, LLMProviderError):
        raise
    except Exception:
        items = []

    out: List[BaselineGapItem] = []
    for it in items[:max_gaps]:
        if isinstance(it, dict) and it.get("title"):
            cites = [str(c) for c in (it.get("citations") or []) if str(c) in valid_ids]
            out.append(
                BaselineGapItem(
                    title=str(it["title"]).strip(),
                    description=str(it.get("description") or it["title"]).strip(),
                    grounded_citations=cites,
                    self_assessed_status=str(it.get("self_assessed_status") or "Potentially Unexplored"),
                )
            )
    return out


async def _single_agent_baseline(
    topic: str,
    papers: List[PaperRecord],
    llm: LLMClient,
    vector_store: PassageVectorStore,
    max_gaps: int,
) -> List[BaselineGapItem]:
    """Single-agent system: identifies gaps AND attempts self-validation within one agent on initial corpus."""
    valid_ids = {psg.passage_id for p in papers for psg in p.passages}
    hits = await vector_store.query(
        f"{topic} methodology datasets limitations future work evaluated", top_k=12
    )
    context = "\n".join(f"[{psg.passage_id}] {psg.text}" for psg, _ in hits)

    try:
        resp = await llm.complete_json(
            system_prompt=(
                "You are a single-agent research analyzer. In a single pass over the provided initial corpus passages, "
                "both identify potential research gaps and self-validate whether the initial corpus already addresses them. "
                "Do not access external databases."
            ),
            user_prompt=(
                f"Topic: {topic}\nInitial Corpus Passages:\n{context}\n\n"
                f"Generate and self-validate {min(max_gaps, 4)} gaps.\n"
                'Return JSON: {"gaps": [{"title": "string", "description": "string", "citations": ["P1_S1"], "self_assessed_status": "Already Addressed | Partially Addressed | Potentially Unexplored | Insufficient Evidence"}]}'
            ),
            max_tokens=1100,
        )
        items = resp.get("gaps") or []
    except (LLMConfigurationError, LLMProviderError):
        raise
    except Exception:
        items = []

    out: List[BaselineGapItem] = []
    for it in items[:max_gaps]:
        if isinstance(it, dict) and it.get("title"):
            cites = [str(c) for c in (it.get("citations") or []) if str(c) in valid_ids]
            out.append(
                BaselineGapItem(
                    title=str(it["title"]).strip(),
                    description=str(it.get("description") or it["title"]).strip(),
                    grounded_citations=cites,
                    self_assessed_status=str(it.get("self_assessed_status") or "Potentially Unexplored"),
                )
            )
    return out


async def run_ablation_comparison(
    topic: str,
    papers: List[PaperRecord],
    validated_gaps: List[ValidatedGap],
    llm: LLMClient,
    vector_store: PassageVectorStore,
    max_gaps: int,
) -> AblationComparison:
    basic_gaps, rag_gaps, single_gaps = await asyncio.gather(
        _basic_llm_baseline(topic, llm, max_gaps),
        _rag_only_baseline(topic, papers, llm, vector_store, max_gaps),
        _single_agent_baseline(topic, papers, llm, vector_store, max_gaps),
    )

    total_vg = len(validated_gaps)
    caught = sum(
        1 for g in validated_gaps if g.status in {"Already Addressed", "Partially Addressed"}
    )
    unexplored = sum(1 for g in validated_gaps if g.status == "Potentially Unexplored")
    insufficient = sum(1 for g in validated_gaps if g.status == "Insufficient Evidence")
    grounded_vg = sum(
        1 for g in validated_gaps if g.evidence_passage_ids or g.evidence_papers
    )
    rag_grounded_count = sum(1 for g in rag_gaps if g.grounded_citations)
    single_grounded_count = sum(1 for g in single_gaps if g.grounded_citations)
    single_caught = sum(
        1
        for g in single_gaps
        if g.self_assessed_status in {"Already Addressed", "Partially Addressed"}
    )

    metrics: Dict[str, Any] = {
        "basic_llm_count": len(basic_gaps),
        "basic_llm_grounding_rate": 0.0,
        "rag_only_count": len(rag_gaps),
        "rag_only_grounding_rate": round(rag_grounded_count / len(rag_gaps), 2) if rag_gaps else 0.0,
        "single_agent_count": len(single_gaps),
        "single_agent_grounding_rate": round(single_grounded_count / len(single_gaps), 2) if single_gaps else 0.0,
        "single_agent_caught_rate": round(single_caught / len(single_gaps), 2) if single_gaps else 0.0,
        "egrav_total_validated": total_vg,
        "egrav_flagged_already_or_partially_addressed": caught,
        "egrav_potentially_unexplored": unexplored,
        "egrav_insufficient_evidence": insufficient,
        "egrav_grounding_rate": round(grounded_vg / total_vg, 2) if total_vg else 0.0,
        "adversarial_filter_rate": round(caught / total_vg, 2) if total_vg else 0.0,
    }

    return AblationComparison(
        basic_llm_gaps=basic_gaps,
        rag_only_gaps=rag_gaps,
        single_agent_gaps=single_gaps,
        summary_metrics=metrics,
    )
