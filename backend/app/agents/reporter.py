from __future__ import annotations

import time
from typing import List

from app.agents.state import EGRAVState
from app.evaluation.ablation import run_ablation_comparison
from app.schemas import AblationComparison


def _build_markdown_report(state: EGRAVState, executive_summary: str) -> str:
    req = state["request"]
    stats = state["discovery_stats"]
    papers = state["papers"]
    extractions = state["extractions"]
    comp = state["comparative_analysis"]
    validated_gaps = state["validated_gaps"]

    lines: List[str] = [
        f"# EGRAV Evidence-Grounded Research Gap Report: {req.topic}",
        "",
        "## Executive Summary",
        executive_summary,
        "",
        "## 1. Literature Discovery Summary",
        f"- **Raw records retrieved:** {stats.total_raw_retrieved}",
        f"- **Duplicates removed:** {stats.duplicates_removed}",
        f"- **Selected papers analyzed:** {stats.final_selected} ({stats.full_text_pdfs_parsed} full-text PDF, {stats.abstract_only_papers} abstract-only)",
        f"- **Indexed evidence passages:** {stats.total_passages_indexed}",
        "",
        "## 2. Retrieved & Analyzed Papers",
    ]

    for p in papers:
        authors = ", ".join(p.authors[:4]) + (" et al." if len(p.authors) > 4 else "")
        lines.append(
            f"- **[{p.paper_id}] {p.title}** ({p.year or 'N/A'}) — {authors or 'Unknown authors'} | "
            f"Sources: `{', '.join(p.sources_merged)}` | Access: `{p.access_type}` | [Link]({p.url})"
        )

    lines.extend(["", "## 3. Individual Paper Summaries"])
    for ex in extractions:
        lines.append(f"### [{ex.paper_id}] {ex.title}")
        lines.append(f"- **Problem:** {ex.problem_addressed}")
        if ex.methodologies:
            lines.append(f"- **Methodologies:** {'; '.join(ex.methodologies)}")
        if ex.datasets_used:
            lines.append(f"- **Datasets:** {'; '.join(ex.datasets_used)}")
        if ex.limitations:
            lim_str = "; ".join(
                f"{l.claim} (`{', '.join(l.passage_ids) or 'abstract'}`)" for l in ex.limitations
            )
            lines.append(f"- **Limitations:** {lim_str}")
        if ex.future_directions:
            fut_str = "; ".join(
                f"{f.claim} (`{', '.join(f.passage_ids) or 'abstract'}`)" for f in ex.future_directions
            )
            lines.append(f"- **Future Directions:** {fut_str}")
        lines.append("")

    lines.extend(["## 4. Comparative Literature Analysis"])
    if comp.common_methodologies:
        lines.append("**Common Methodologies:** " + "; ".join(comp.common_methodologies))
    if comp.approach_differences:
        lines.append("**Key Differences:** " + "; ".join(comp.approach_differences))
    if comp.shared_limitations:
        lines.append("\n**Shared Limitations:**")
        for sl in comp.shared_limitations:
            lines.append(f"- **{sl.theme}** ({', '.join(sl.paper_ids)}): {sl.description}")

    lines.extend(["", "## 5. Adversarially Validated Research Gaps"])
    for vg in validated_gaps:
        lines.extend(
            [
                f"### [{vg.gap_id}] {vg.title} — `{vg.status}` (Confidence: {int(vg.confidence_score * 100)}%)",
                f"- **Gap Statement:** {vg.description}",
                f"- **Validation Reasoning:** {vg.synthesis_reasoning}",
                f"- **Uncertainty Notes:** {vg.uncertainty_notes}",
                f"- **Adversarial Queries:** `{'` | `'.join(vg.search_queries_used)}`",
                f"- **Recommended Next Step:** {vg.recommended_next_step}",
            ]
        )
        if vg.evidence_papers:
            lines.append("- **Supporting / Challenging Literature:**")
            for ep in vg.evidence_papers[:4]:
                lines.append(
                    f"  - [{ep.paper_id}] [{ep.title}]({ep.url}) ({ep.year or 'N/A'}) — `{ep.relation}`: {ep.relevance_explanation}"
                )
        lines.append("")

    return "\n".join(lines)


async def run_reporter_agent(state: EGRAVState) -> EGRAVState:
    t0 = time.perf_counter()
    emit = state["emit"]
    llm = state["llm_client"]
    req = state["request"]
    validated_gaps = state["validated_gaps"]

    await emit(
        "agent_started",
        {
            "agent": "reporter",
            "label": "Agent 6: Evidence-Based Report Generation",
            "message": "Compiling final evidence-linked report, confidence notes, and optional ablation benchmark...",
        },
    )

    ablation: AblationComparison | None = None
    if req.include_ablation:
        await emit(
            "agent_progress",
            {
                "agent": "reporter",
                "message": "Running ablation comparison (Basic LLM vs RAG-Only vs Full EGRAV Validation)...",
            },
        )
        ablation = await run_ablation_comparison(
            topic=req.topic,
            papers=state["papers"],
            validated_gaps=validated_gaps,
            llm=llm,
            vector_store=state["vector_store"],
            max_gaps=req.max_gaps,
        )

    gap_digest = "\n".join(
        f"- {vg.gap_id} ({vg.status}, conf={vg.confidence_score}): {vg.title}"
        for vg in validated_gaps
    )
    try:
        exec_summary = await llm.complete(
            system_prompt=(
                "Write a concise, objective 1-paragraph executive summary of an EGRAV research gap "
                "validation report. Emphasize which gaps survived adversarial checking versus which were "
                "already or partially addressed, and avoid overclaiming global novelty."
            ),
            user_prompt=(
                f"Topic: {req.topic}\n"
                f"Papers analyzed: {len(state['papers'])}\n"
                f"Validated gaps:\n{gap_digest}"
            ),
            json_mode=False,
            max_tokens=400,
        )
    except Exception:
        exec_summary = (
            f"EGRAV analyzed {len(state['papers'])} papers on '{req.topic}' and adversarially "
            f"validated {len(validated_gaps)} candidate research gaps across OpenAlex, Semantic Scholar, and arXiv."
        )

    markdown = _build_markdown_report(state, exec_summary.strip())

    elapsed = round(time.perf_counter() - t0, 2)
    timings = dict(state.get("agent_timings", {}))
    timings["reporter"] = elapsed

    await emit(
        "agent_completed",
        {
            "agent": "reporter",
            "duration_s": elapsed,
            "message": "Evidence-grounded report ready.",
        },
    )

    return {
        "ablation": ablation,
        "executive_summary": exec_summary.strip(),
        "markdown_report": markdown,
        "agent_timings": timings,
    }
