from __future__ import annotations

import time
from typing import List

from app.agents.state import EGRAVState
from app.evaluation.ablation import run_ablation_comparison
from app.llm.client import LLMConfigurationError, LLMProviderError, llm_log_context
from app.schemas import AblationComparison


def _passage_category_label(category: str | None, relation: str) -> str:
    cat = (category or "").strip().lower()
    if not cat:
        if relation in {"directly_addresses", "addresses_gap"}:
            cat = "accepted_direct"
        elif relation == "partially_addresses":
            cat = "accepted_partial"
        elif relation == "irrelevant":
            cat = "rejected_irrelevant"
        else:
            cat = "contextual"
    mapping = {
        "accepted_direct": "Accepted direct evidence",
        "accepted_partial": "Accepted partial evidence",
        "contextual": "Contextual evidence",
        "rejected_irrelevant": "Rejected irrelevant evidence",
    }
    return mapping.get(cat, "Contextual evidence")


def _fmt_prov_refs(refs) -> str:
    if not refs:
        return "none"
    parts = []
    for r in refs[:4]:
        if not getattr(r, "valid", True):
            parts.append(f"{r.passage_id or r.paper_id} [INVALID]")
            continue
        segs = [r.passage_id or r.paper_id]
        if r.page_number:
            segs.append(f"p.{r.page_number}")
        if r.section:
            segs.append(r.section)
        if r.block_type and r.block_type != "narrative":
            segs.append(r.block_type)
        parts.append(" | ".join(segs))
    return "; ".join(parts)


def _fmt_claim_summary(c) -> str:
    prov = _fmt_prov_refs(getattr(c, "provenance_refs", []))
    if prov == "none" and getattr(c, "passage_ids", None):
        prov = ", ".join(c.passage_ids)
    status_tag = f" [{c.claim_support_status}]" if getattr(c, "claim_support_status", None) else ""
    attr_tag = f" ({c.attribution})" if getattr(c, "attribution", "unclear") != "unclear" else ""
    quote_txt = ""
    qvs = getattr(c, "quote_verifications", []) or []
    verified_qv = next((q for q in qvs if q.verification_status in {"verified_exact", "verified_normalized"}), None)
    if verified_qv:
        ctx = verified_qv.context_snippet or verified_qv.original_quote
        quote_txt = f' — quote: "{verified_qv.original_quote}" (context: "{ctx[:140]}")'
    elif getattr(c, "evidence_quotes", None):
        quote_txt = f' — quote: "{c.evidence_quotes[0]}"'
    return f"{c.claim}{status_tag}{attr_tag} (`{prov}`){quote_txt}"


def _build_markdown_report(state: EGRAVState, executive_summary: str) -> str:
    req = state["request"]
    stats = state["discovery_stats"]
    papers = state["papers"]
    extractions = state["extractions"]
    failed_papers = state.get("failed_papers") or []
    comp = state["comparative_analysis"]
    proposed_gaps = state["proposed_gaps"]
    gap_note = state.get("gap_generation_note", "")
    validated_gaps = state["validated_gaps"]

    lines: List[str] = [
        f"# EGRAV Evidence-Grounded Research Gap Report: {req.topic}",
        "",
        "## 1. Executive Summary",
        executive_summary,
    ]
    if failed_papers:
        lines.append(
            f"\n> **PARTIAL ANALYSIS WARNING:** Only {len(extractions)} of {len(papers)} selected papers "
            f"completed individual analysis. Failed paper(s): "
            + ", ".join(f"{fp.paper_id} ({fp.error_type}: {fp.reason[:100]})" for fp in failed_papers)
        )
    src_status_parts = []
    for k, v in stats.sources_breakdown.items():
        st_lbl = (stats.sources_detailed_status.get(k) or {}).get("state") or stats.sources_status.get(k, "queried")
        src_status_parts.append(f"{k}: {v} ({st_lbl})")
    lines.extend([
        "",
        "## 2. Literature Discovery Summary",
        f"- **User-selected paper count:** {stats.requested_papers or req.max_papers}",
        f"- **Completed paper analyses / Failed paper analyses:** {len(extractions)} / {len(failed_papers)}",
        f"- **Total raw records retrieved:** {stats.total_raw_retrieved}",
        f"- **Duplicates removed:** {stats.duplicates_removed}",
        f"- **Off-topic / irrelevant candidates rejected:** {stats.rejected_irrelevant_papers}",
        f"- **Eligible relevant papers:** {stats.eligible_papers}",
        f"- **Final papers selected:** {stats.final_selected}",
        f"- **Access coverage:** {stats.full_text_pdfs_parsed} full-text PDF, {stats.partial_text_papers} partial-text PDF, {stats.abstract_only_papers} abstract-only",
        f"- **Indexed evidence passages:** {stats.total_passages_indexed}",
        f"- **Source-wise retrieval status:** {', '.join(src_status_parts)}",
    ])
    if stats.selection_note:
        lines.append(f"- **Selection Note:** {stats.selection_note}")

    lines.extend(["", "## 3. Retrieved Papers"])
    for p in papers:
        authors = ", ".join(p.authors[:4]) + (" et al." if len(p.authors) > 4 else "")
        page_info = ""
        if p.total_pages:
            if p.content_pages_processed is not None:
                ref_excl = p.reference_pages_excluded or 0
                unproc = p.pages_not_processed or 0
                page_info = f" | Pages: {p.content_pages_processed} content + {ref_excl} ref-excluded / {p.total_pages} total ({unproc} unprocessed)"
            else:
                proc = p.pages_processed if p.pages_processed is not None else p.total_pages
                page_info = f" | Pages: {proc}/{p.total_pages}"
            if p.extraction_complete is False:
                page_info += " (incomplete)"
        line = (
            f"- **[{p.paper_id}] {p.title}** ({p.year or 'N/A'}) — {authors or 'Unknown authors'} | "
            f"Sources: `{', '.join(p.sources_merged)}` | Access: `{p.access_type}`{page_info} | [Link]({p.url})"
        )
        if p.truncation_reason:
            line += f" *(Extraction note: {p.truncation_reason})*"
        elif p.full_text_failure_reason:
            line += f" *(Full-text note: {p.full_text_failure_reason})*"
        lines.append(line)

    lines.extend(["", "## 4. Individual Paper Analysis"])
    for ex in extractions:
        lines.append(f"### [{ex.paper_id}] {ex.title}")
        lines.append(f"- **Analysis Scope:** `{ex.analysis_scope}` · **Paper Type:** `{ex.paper_type}`")
        lines.append(f"- **Research Problem:** {ex.problem_addressed}")
        lines.append(f"- **Research Objectives:** {'; '.join(ex.research_objectives)}")
        lines.append(f"- **Methodologies:** {'; '.join(ex.methodologies)}")
        lines.append(f"- **Models & Algorithms:** {'; '.join(ex.models_and_algorithms)}")
        lines.append(f"- **Datasets Used:** {'; '.join(ex.datasets_used)}")
        lines.append(f"- **Evaluation Metrics:** {'; '.join(ex.evaluation_metrics)}")
        if ex.attributed_results:
            own_parts = [
                f"{ar.text} [`{ar.attribution}` | `{_fmt_prov_refs(ar.provenance_refs)}`]"
                for ar in ex.attributed_results
                if ar.attribution != "cited_literature"
            ]
            cited_parts = [
                f"{ar.text} [`{ar.attribution}` | `{_fmt_prov_refs(ar.provenance_refs)}`]"
                for ar in ex.attributed_results
                if ar.attribution == "cited_literature"
            ]
            lines.append(
                f"- **Own Experimental Results:** {'; '.join(own_parts) if own_parts else '; '.join(ex.own_experimental_results)}"
            )
            if cited_parts:
                lines.append(f"- **Cited Literature Results (from other studies):** {'; '.join(cited_parts)}")
            elif ex.quoted_literature_results:
                lines.append(
                    f"- **Quoted Literature Results (from other studies):** {'; '.join(ex.quoted_literature_results)}"
                )
        else:
            lines.append(f"- **Own Experimental Results:** {'; '.join(ex.own_experimental_results)}")
            if ex.quoted_literature_results:
                lines.append(
                    f"- **Quoted Literature Results (from other studies):** {'; '.join(ex.quoted_literature_results)}"
                )
        if ex.missing_info_reasons:
            miss_str = "; ".join(
                f"{fld}: `{ex.field_statuses.get(fld, 'not_reported_in_paper')}` ({rsn})"
                for fld, rsn in ex.missing_info_reasons.items()
            )
            lines.append(f"- **Missing-Information Status:** {miss_str}")
        lim_str = "; ".join(_fmt_claim_summary(l) for l in ex.limitations)
        lines.append(f"- **Limitations:** {lim_str}")
        fut_str = "; ".join(_fmt_claim_summary(f) for f in ex.future_directions)
        lines.append(f"- **Future Research Directions:** {fut_str}")
        if ex.key_findings:
            kf_str = "; ".join(_fmt_claim_summary(kf) for kf in ex.key_findings)
            lines.append(f"- **Key Findings:** {kf_str}")
        if ex.rejected_claims:
            rej_str = "; ".join(
                f"{rc.claim} (`{rc.claim_support_status}`: {rc.support_reason or 'unverified'})"
                for rc in ex.rejected_claims
            )
            lines.append(f"- **Unverified / Audited Claims:** {rej_str}")
        lines.append("")

    if failed_papers:
        lines.append("### Incomplete / Failed Paper Analyses (No Content Fabricated)")
        for fp in failed_papers:
            psgs = ", ".join(fp.passage_ids[:5]) or "none"
            lines.append(
                f"- **[{fp.paper_id}] {fp.title}** — FAILED (`{fp.error_type}` on `{fp.provider}/{fp.model}`): "
                f"{fp.reason} | Preserved Passage IDs: `{psgs}`"
            )
        lines.append("")

    lines.extend(["## 5. Comparative Literature Matrix"])
    if comp.common_methodologies:
        lines.append("- **Similarities / Common Methodologies:** " + "; ".join(comp.common_methodologies))
    if comp.approach_differences:
        lines.append("- **Differences in Methodologies:** " + "; ".join(comp.approach_differences))
    if comp.dataset_and_setting_differences:
        lines.append(
            "- **Dataset & Experimental Setting Differences:** "
            + "; ".join(comp.dataset_and_setting_differences)
        )
    if comp.underexplored_areas:
        lines.append("- **Areas Receiving Limited Attention:** " + "; ".join(comp.underexplored_areas))
    if comp.conflicting_or_complementary_findings:
        lines.append(
            "- **Conflicting or Complementary Findings:** "
            + "; ".join(comp.conflicting_or_complementary_findings)
        )
    if comp.suggested_future_directions:
        lines.append(
            "- **Potential Directions in Literature:** " + "; ".join(comp.suggested_future_directions)
        )
    if comp.evidence_citations:
        lines.append("- **Comparative Evidence Citations:** " + "; ".join(comp.evidence_citations))
    if comp.validated_citations:
        val_str = "; ".join(_fmt_prov_refs([r]) for r in comp.validated_citations if r.valid)
        if val_str:
            lines.append(f"- **Validated Citation Provenance:** {val_str}")
    if comp.invalid_citations:
        lines.append(f"- **Invalid / Unresolved Citations:** {'; '.join(comp.invalid_citations)}")
    if comp.shared_limitations:
        lines.append("\n**Shared Limitations:**")
        for sl in comp.shared_limitations:
            lines.append(f"- **{sl.theme}** ({', '.join(sl.paper_ids)}): {sl.description}")
    if comp.comparison_matrix:
        paper_ids = [p.paper_id for p in papers]
        lines.append("")
        lines.append("| Dimension | Cross-Paper Synthesis | " + " | ".join(paper_ids) + " |")
        lines.append("|---|---|" + "|".join(["---"] * len(paper_ids)) + "|")
        for row in comp.comparison_matrix:
            cells = []
            for pid in paper_ids:
                note = row.paper_notes.get(pid, "Not reported").replace("|", "/")
                miss = (row.paper_missing_status or {}).get(pid)
                provs = (row.paper_provenance or {}).get(pid) or []
                suffix_parts = []
                if miss and miss != "reported":
                    suffix_parts.append(f"`{miss}`")
                if provs:
                    prov_str = _fmt_prov_refs(provs[:2]).replace("|", "/")
                    if prov_str != "none":
                        suffix_parts.append(f"`{prov_str}`")
                if suffix_parts:
                    note = f"{note} ({' · '.join(suffix_parts)})"
                cells.append(note)
            lines.append(
                f"| {row.dimension} | {row.synthesis.replace('|', '/')} | " + " | ".join(cells) + " |"
            )

    lines.extend(["", "## 6. Candidate Research Gaps"])
    if not proposed_gaps:
        lines.append(gap_note or "No candidate research gaps were proposed from the available evidence.")
    else:
        for pg in proposed_gaps:
            lines.extend(
                [
                    f"### [{pg.gap_id}] {pg.title}",
                    f"- **Original Gap Statement:** {pg.description}",
                    f"- **Supporting Papers:** {', '.join(pg.evidence_paper_ids) or 'None cited'}",
                    f"- **Relevant Passages:** {_fmt_prov_refs(pg.provenance_refs) if pg.provenance_refs else (', '.join(pg.evidence_passage_ids) or 'None cited')}",
                    f"- **Comparative Lineage:** {'; '.join(pg.comparative_links) or 'Derived from cross-paper matrix'}",
                    f"- **What Existing Studies Addressed:** {pg.already_addressed_summary or pg.rationale}",
                    f"- **What Remains Insufficiently Investigated:** {pg.insufficiently_investigated_summary or pg.description}",
                    f"- **Potential Research Direction:** {pg.potential_research_direction or 'See validation recommendations'}",
                    f"- **Initial Confidence:** {int(pg.initial_confidence * 100)}% — {pg.uncertainty_notes}",
                    *(
                        [f"- **Invalid / Unverified References:** {'; '.join(pg.invalid_references)}"]
                        if pg.invalid_references
                        else []
                    ),
                    "",
                ]
            )

    lines.extend(["## 7. Adversarial Counter-Evidence"])
    if not validated_gaps:
        lines.append("No adversarial searches executed because 0 candidate gaps were proposed.")
    else:
        for vg in validated_gaps:
            accepted_cnt = sum(
                1 for ep in vg.evidence_papers if ep.relation in {"directly_addresses", "partially_addresses"}
            )
            ctx_cnt = sum(1 for ep in vg.evidence_papers if ep.relation == "contextual_only")
            lines.append(
                f"### [{vg.gap_id}] {vg.title} ({vg.adversarial_papers_checked} relevant passage-backed papers "
                f"[accepted: {accepted_cnt}, contextual: {ctx_cnt}]; "
                f"{vg.excluded_leakage_papers} initial-corpus excluded; {vg.excluded_irrelevant_papers} irrelevant excluded)"
            )
            lines.append(f"- **Adversarial Queries:** `{'` | `'.join(vg.search_queries_used)}`")
            if vg.search_outcome_status:
                lines.append(f"- **Search Outcome Status:** `{vg.search_outcome_status}`")
            if vg.sources_detailed_status:
                src_parts = [
                    f"{k}: {d.get('state', 'unknown')} ({d.get('results_count', 0)} raw)"
                    for k, d in vg.sources_detailed_status.items()
                ]
                lines.append(f"- **Adversarial Source Status:** {', '.join(src_parts)}")
            elif vg.source_statuses:
                degraded = [f"{k}: {v}" for k, v in vg.source_statuses.items() if v != "ok"]
                if degraded:
                    lines.append(
                        f"- **Adversarial Source Status:** {', '.join(degraded)} (continued with available providers)"
                    )
            if vg.contextual_exclusion_notes:
                lines.append(f"- **Contextual Evidence Note:** {vg.contextual_exclusion_notes}")
            if vg.evidence_papers:
                for ep in vg.evidence_papers:
                    audit_tag = " [AUDIT ONLY — EXCLUDED]" if ep.relation == "irrelevant" else ""
                    lines.append(
                        f"- **[{ep.paper_id}] [{ep.title}]({ep.url})** ({ep.year or 'N/A'}, `{ep.source}`, "
                        f"domain=`{ep.domain_relevance}`, impl=`{ep.implementation_status}`) — "
                        f"`{ep.relation}`{audit_tag}: {ep.relevance_explanation}"
                    )
            else:
                lines.append("- No domain-relevant counter-evidence papers retrieved.")
            lines.append("")

    lines.extend(["## 8. Four-Category Validation Results"])
    if not validated_gaps:
        lines.append("No validation results available.")
    else:
        for vg in validated_gaps:
            lines.extend(
                [
                    f"### [{vg.gap_id}] {vg.title}: `{vg.status}` ({vg.evidence_strength_level}, Score: {int(vg.confidence_score * 100)}%)",
                    f"- **Refined Gap Statement:** {vg.refined_gap_statement or vg.description}",
                    f"- **Synthesis:** {vg.synthesis_reasoning}",
                ]
            )
            if vg.consistency_checks:
                lines.append(f"- **Consistency Validation:** {'; '.join(vg.consistency_checks)}")
            if vg.component_assessments:
                lines.append("- **Component-Wise Validation:**")
                for ca in vg.component_assessments:
                    c_refs = ", ".join(ca.supporting_paper_ids) or "none"
                    lines.append(
                        f"  - `[{ca.component_id}]` {ca.component_statement} → **`{ca.status}`** (Accepted supporting papers: {c_refs}) — {ca.explanation}"
                    )
            lines.append("")

    lines.extend(["## 9. Before-and-After Gap Evolution"])
    if not validated_gaps:
        lines.append("No gap evolution entries available.")
    else:
        for vg in validated_gaps:
            ev = vg.evolution
            lines.append(f"### [{vg.gap_id}] Gap Evolution")
            if ev:
                lines.extend(
                    [
                        f"- **BEFORE VALIDATION (Original Statement):** {ev.original_gap_statement}",
                        f"- **Initial Papers / Passages:** {', '.join(ev.initial_supporting_papers) or 'None'} ({', '.join(ev.initial_supporting_passages) or 'None'}) | Initial Confidence: {int(ev.initial_confidence * 100)}%",
                        f"- **COUNTER-EVIDENCE DISCOVERED:** {ev.counter_evidence_summary}",
                        f"- **Components Addressed:** {'; '.join(ev.components_addressed) or 'None'}",
                        f"- **Components Partially Addressed:** {'; '.join(ev.components_partially_addressed) or 'None'}",
                        f"- **Components Insufficiently Investigated:** {'; '.join(ev.components_insufficiently_investigated) or 'None'}",
                        f"- **AFTER VALIDATION ({ev.final_validation_status}):** {ev.refined_gap_statement}",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"- **Original Statement:** {vg.description}",
                        f"- **Refined Statement ({vg.status}):** {vg.refined_gap_statement or vg.description}",
                    ]
                )
            lines.append("")

    lines.extend(["## 10. Evidence Citations"])
    passage_lookup = {psg.passage_id: psg for p in papers for psg in p.passages}
    proposed_map = {pg.gap_id: pg for pg in proposed_gaps}
    for vg in validated_gaps:
        pg = proposed_map.get(vg.gap_id)
        init_pids = pg.evidence_passage_ids if pg else []
        lines.append(f"### [{vg.gap_id}] Passage Classification Breakdown")
        lines.append(f"- **Initial Corpus Supporting Passages:** {', '.join(init_pids) or 'None'}")
        lines.append(
            f"- **Accepted Counter-Evidence Passages ({len(vg.accepted_passage_ids)}):** "
            f"{', '.join(vg.accepted_passage_ids) or 'None'}"
        )
        lines.append(
            f"- **Contextual Passages ({len(vg.contextual_passage_ids)} — background only, not counted as counter-evidence):** "
            f"{', '.join(vg.contextual_passage_ids) or 'None'}"
        )
        lines.append(
            f"- **Rejected Irrelevant Passages ({len(vg.rejected_passage_ids)} — audit only, never counted as supporting or counter-evidence):** "
            f"{', '.join(vg.rejected_passage_ids) or 'None'}"
        )
        for pid in init_pids[:3]:
            if pid in passage_lookup:
                psg = passage_lookup[pid]
                init_loc = [psg.section]
                if psg.page_number:
                    init_loc.append(f"p.{psg.page_number}")
                if psg.block_type and psg.block_type != "narrative":
                    init_loc.append(psg.block_type)
                lines.append(
                    f"  - `[Initial supporting evidence]` `{pid}` (`{' | '.join(init_loc)}`): \"{psg.text[:240]}\""
                )
        for ep in vg.evidence_papers:
            for mp in ep.matched_passages[:2]:
                cat_label = _passage_category_label(mp.evidence_category, ep.relation)
                audit_suffix = " (excluded from accepted evidence)" if cat_label == "Rejected irrelevant evidence" else ""
                loc_parts = [mp.section]
                if mp.page_number:
                    loc_parts.append(f"p.{mp.page_number}")
                if mp.block_type and mp.block_type != "narrative":
                    loc_parts.append(mp.block_type)
                lines.append(
                    f"  - `[{cat_label}]` `{mp.passage_id}` (`{ep.paper_id}`, `{' | '.join(loc_parts)}`, `{mp.nli_label}`, sim={mp.similarity_score:.2f}){audit_suffix}: \"{mp.quote}\""
                )
        lines.append("")

    lines.extend(["", "## 11. Confidence and Uncertainty Notes"])
    lines.append(
        f"- **Corpus Access Coverage:** {stats.full_text_pdfs_parsed} full-text PDF(s), "
        f"{stats.partial_text_papers} partial-text PDF(s), and "
        f"{stats.abstract_only_papers} abstract-only paper(s). Abstract-only studies restrict full experimental verification."
    )
    failed_disc = []
    for k, v in (stats.sources_status or {}).items():
        if v != "ok":
            dstate = (stats.sources_detailed_status.get(k) or {}).get("state")
            failed_disc.append(f"{k}: {dstate or v} ({v})" if dstate else f"{k}: {v}")
    if failed_disc:
        lines.append(
            f"- **Scholarly Source Warnings:** {', '.join(failed_disc)}. Pipeline continued with available scholarly sources without fabricating missing records."
        )
    lines.append(
        "- **Search Limitations:** Findings reflect open scholarly records retrieved from OpenAlex, Semantic Scholar, and arXiv at query time and do not establish global novelty."
    )
    for vg in validated_gaps:
        lines.append(
            f"- **{vg.gap_id} (`{vg.status}` | {vg.evidence_strength_level} | {int(vg.confidence_score * 100)}%):** "
            f"{vg.confidence_explanation} {vg.uncertainty_notes}"
        )
    if gap_note:
        lines.append(f"- **Gap Identification Note:** {gap_note}")

    lines.extend(["", "## 12. Recommended Research Directions"])
    if not validated_gaps:
        lines.append("Broaden corpus retrieval or open-access full-text coverage before prioritizing directions.")
    else:
        for vg in validated_gaps:
            lines.append(f"- **[{vg.gap_id}] ({vg.status}):** {vg.recommended_next_step}")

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
            "message": "Compiling final 12-section evidence-linked report, evolution summary, and ablation benchmark...",
        },
    )

    with llm_log_context(run_id=state.get("run_id", ""), agent="reporter"):
        ablation: AblationComparison | None = None
        if req.include_ablation:
            await emit(
                "agent_progress",
                {
                    "agent": "reporter",
                    "message": "Running 4-way ablation comparison (Basic LLM vs RAG+LLM vs Single-Agent vs EGRAV)...",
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
            f"- {vg.gap_id} ({vg.status}, {vg.evidence_strength_level}, score={vg.confidence_score}): {vg.refined_gap_statement or vg.title}"
            for vg in validated_gaps
        ) or "None (0 candidate gaps proposed)."
        failed_papers = state.get("failed_papers") or []
        partial_clause = (
            f" Partial analysis: {len(state['extractions'])}/{len(state['papers'])} papers extracted; "
            f"failed: {', '.join(fp.paper_id for fp in failed_papers)}."
            if failed_papers
            else ""
        )
        try:
            exec_summary = await llm.complete(
                system_prompt=(
                    "Write a concise, objective 1-paragraph executive summary of an EGRAV research gap "
                    "validation report. Emphasize which gap components were already/partially addressed versus "
                    "what remains potentially unexplored within the retrieved literature, note full-text vs. abstract-only limits, "
                    "explicitly state any failed paper analyses if partial, and never claim global novelty."
                ),
                user_prompt=(
                    f"Topic: {req.topic}\n"
                    f"Papers analyzed: {len(state['extractions'])} of {len(state['papers'])} "
                    f"({state['discovery_stats'].full_text_pdfs_parsed} full-text PDF, "
                    f"{state['discovery_stats'].partial_text_papers} partial-text, "
                    f"{state['discovery_stats'].abstract_only_papers} abstract-only).{partial_clause}\n"
                    f"Validated gaps:\n{gap_digest}"
                ),
                json_mode=False,
                max_tokens=420,
            )
        except (LLMConfigurationError, LLMProviderError):
            raise
        except Exception:
            exec_summary = (
                f"EGRAV analyzed {len(state['extractions'])} of {len(state['papers'])} papers on '{req.topic}' and adversarially "
                f"validated {len(validated_gaps)} candidate research gaps across OpenAlex, Semantic Scholar, and arXiv."
            )
        if failed_papers and "partial" not in exec_summary.lower():
            exec_summary = (
                f"[PARTIAL ANALYSIS: {len(state['extractions'])}/{len(state['papers'])} papers completed; "
                f"failed: {', '.join(fp.paper_id for fp in failed_papers)}] {exec_summary.strip()}"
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
            "message": "Evidence-grounded 12-section report ready.",
        },
    )

    return {
        "ablation": ablation,
        "executive_summary": exec_summary.strip(),
        "markdown_report": markdown,
        "agent_timings": timings,
    }
