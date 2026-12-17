import React, { useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  ExternalLink,
  Info,
  Search,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { EGRAVReport, ValidatedGap, ValidationStatus } from "../types";
import { StatusBadge } from "./StatusBadge";

const RELATION_STYLE: Record<string, { label: string; cls: string }> = {
  directly_addresses: {
    label: "Directly Addresses Gap",
    cls: "bg-rose-50 text-rose-700 border-rose-200",
  },
  addresses_gap: {
    label: "Directly Addresses Gap",
    cls: "bg-rose-50 text-rose-700 border-rose-200",
  },
  partially_addresses: {
    label: "Partially Addresses Gap",
    cls: "bg-amber-50 text-amber-700 border-amber-200",
  },
  contextual_only: {
    label: "Contextual Background Only",
    cls: "bg-slate-100 text-slate-700 border-slate-200",
  },
  contextual: {
    label: "Contextual Background Only",
    cls: "bg-slate-100 text-slate-700 border-slate-200",
  },
  supports_novelty: {
    label: "Contextual Background Only",
    cls: "bg-emerald-50 text-emerald-700 border-emerald-200",
  },
  irrelevant: {
    label: "Irrelevant (Excluded)",
    cls: "bg-slate-100 text-slate-400 border-slate-200",
  },
};

const DOMAIN_TIER_STYLE: Record<string, { label: string; cls: string }> = {
  direct_evidence: { label: "Direct Domain", cls: "bg-indigo-50 text-indigo-700" },
  related_domain: { label: "Related Domain", cls: "bg-blue-50 text-blue-700" },
  irrelevant: { label: "Off-Domain", cls: "bg-slate-100 text-slate-500" },
};

const IMPL_STATUS_STYLE: Record<string, { label: string; cls: string }> = {
  implemented_solution: { label: "Implemented Solution", cls: "bg-emerald-50 text-emerald-700" },
  discusses_only: { label: "Discusses Only", cls: "bg-amber-50 text-amber-700" },
  contextual: { label: "Contextual Task", cls: "bg-slate-100 text-slate-600" },
};

const NLI_STYLE: Record<string, { label: string; cls: string }> = {
  contradicts_novelty: {
    label: "NLI: Contradicts Novelty",
    cls: "bg-rose-100 text-rose-800",
  },
  partially_entails: {
    label: "NLI: Partial Overlap",
    cls: "bg-amber-100 text-amber-800",
  },
  supports_novelty: {
    label: "NLI: Supports Novelty",
    cls: "bg-emerald-100 text-emerald-800",
  },
  neutral: {
    label: "NLI: Neutral",
    cls: "bg-slate-200 text-slate-700",
  },
};

const PASSAGE_CAT_STYLE: Record<string, { label: string; cls: string }> = {
  accepted_direct: {
    label: "Accepted direct evidence",
    cls: "bg-rose-100 text-rose-800 border-rose-200",
  },
  accepted_partial: {
    label: "Accepted partial evidence",
    cls: "bg-amber-100 text-amber-800 border-amber-200",
  },
  contextual: {
    label: "Contextual evidence",
    cls: "bg-slate-200 text-slate-700 border-slate-300",
  },
  rejected_irrelevant: {
    label: "Rejected irrelevant evidence",
    cls: "bg-zinc-200 text-zinc-600 border-zinc-300",
  },
};

function resolvePassageCategory(
  explicitCategory: string | undefined,
  epRelation: string
): "accepted_direct" | "accepted_partial" | "contextual" | "rejected_irrelevant" {
  if (
    explicitCategory === "accepted_direct" ||
    explicitCategory === "accepted_partial" ||
    explicitCategory === "contextual" ||
    explicitCategory === "rejected_irrelevant"
  ) {
    return explicitCategory;
  }
  if (epRelation === "directly_addresses" || epRelation === "addresses_gap") {
    return "accepted_direct";
  }
  if (epRelation === "partially_addresses") {
    return "accepted_partial";
  }
  if (epRelation === "irrelevant") {
    return "rejected_irrelevant";
  }
  return "contextual";
}

export const GapsValidationTab: React.FC<{ report: EGRAVReport }> = ({ report }) => {
  const [filter, setFilter] = useState<ValidationStatus | "ALL">("ALL");
  const [expandedId, setExpandedId] = useState<string>(
    report.validated_gaps[0]?.gap_id || ""
  );

  const filtered =
    filter === "ALL"
      ? report.validated_gaps
      : report.validated_gaps.filter((g) => g.status === filter);

  const proposedMap = new Map(report.proposed_gaps.map((g) => [g.gap_id, g]));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-4 py-3">
        <div className="flex items-center gap-2 text-xs font-medium text-slate-600">
          <ShieldCheck className="h-4 w-4 text-indigo-600" />
          <span>
            Each gap proposed by Agent 4 was adversarially investigated by Agent 5 using targeted
            counter-evidence searches.
          </span>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {(
            [
              "ALL",
              "Potentially Unexplored",
              "Partially Addressed",
              "Already Addressed",
              "Insufficient Evidence",
            ] as const
          ).map((st) => (
            <button
              key={st}
              onClick={() => setFilter(st)}
              className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                filter === st
                  ? "bg-slate-900 text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              {st}
            </button>
          ))}
        </div>
      </div>

      {filtered.length === 0 && (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-600">
          {report.validated_gaps.length === 0
            ? report.gap_generation_note ||
              "No candidate research gaps were identified from the available evidence."
            : "No research gaps match the selected status filter."}
        </div>
      )}

      {filtered.map((gap: ValidatedGap) => {
        const isOpen = expandedId === gap.gap_id;
        const proposed = proposedMap.get(gap.gap_id);

        const acceptedPassageCount =
          gap.accepted_passage_ids !== undefined
            ? gap.accepted_passage_ids.length
            : gap.evidence_papers
                .filter((ep) => ep.relation === "directly_addresses" || ep.relation === "partially_addresses")
                .reduce((acc, ep) => acc + ep.matched_passages.length, 0);
        const contextualPassageCount =
          gap.contextual_passage_ids !== undefined
            ? gap.contextual_passage_ids.length
            : gap.evidence_papers
                .filter((ep) => ep.relation === "contextual_only" || ep.relation === "contextual")
                .reduce((acc, ep) => acc + ep.matched_passages.length, 0);
        const rejectedPassageCount =
          gap.rejected_passage_ids !== undefined
            ? gap.rejected_passage_ids.length
            : gap.evidence_papers
                .filter((ep) => ep.relation === "irrelevant" || ep.domain_relevance === "irrelevant")
                .reduce((acc, ep) => acc + ep.matched_passages.length, 0);

        return (
          <div
            key={gap.gap_id}
            className="overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-xs"
          >
            <button
              onClick={() => setExpandedId(isOpen ? "" : gap.gap_id)}
              className="flex w-full items-start justify-between gap-4 p-5 text-left hover:bg-slate-50/70"
            >
              <div className="space-y-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded bg-slate-900 px-2 py-0.5 font-mono text-xs font-semibold text-white">
                    {gap.gap_id}
                  </span>
                  <StatusBadge status={gap.status} />
                  {gap.evidence_strength_level && (
                    <span className="rounded-full border border-slate-200 bg-slate-50 px-2 py-0.5 text-[11px] font-semibold text-slate-700">
                      {gap.evidence_strength_level}
                    </span>
                  )}
                  <span className="font-mono text-xs text-slate-500">
                    Validation Score: {Math.round(gap.confidence_score * 100)}%
                  </span>
                  <span className="font-mono text-xs text-slate-500">
                    · {gap.adversarial_papers_checked} relevant counter-evidence papers
                    {` · ${acceptedPassageCount} accepted passages`}
                    {contextualPassageCount > 0 ? ` · ${contextualPassageCount} contextual` : ""}
                    {gap.excluded_leakage_papers ? ` · ${gap.excluded_leakage_papers} initial-corpus excluded` : ""}
                    {gap.excluded_irrelevant_papers || rejectedPassageCount
                      ? ` · ${gap.excluded_irrelevant_papers || 0} off-domain papers (${rejectedPassageCount} rejected passages)`
                      : ""}
                  </span>
                </div>
                <h3 className="text-base font-semibold text-slate-900">{gap.title}</h3>
                <p className="text-sm text-slate-600">{gap.description}</p>
              </div>
              <div className="mt-1 shrink-0 text-slate-400">
                {isOpen ? <ChevronDown className="h-5 w-5" /> : <ChevronRight className="h-5 w-5" />}
              </div>
            </button>

            {isOpen && (
              <div className="space-y-5 border-t border-slate-200 bg-slate-50/50 p-5">
                {/* Before Validation -> Counter-Evidence -> After Validation Evolution */}
                {gap.evolution && (
                  <div className="rounded-xl border border-indigo-200 bg-white p-4">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-indigo-700">
                      Gap Evolution: Before Validation &rarr; Counter-Evidence &rarr; After Validation
                    </h4>
                    <div className="mt-3 grid gap-3 md:grid-cols-3">
                      <div className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs">
                        <span className="font-mono text-[10px] font-semibold uppercase text-slate-500">
                          1. Before Validation (Original)
                        </span>
                        <p className="mt-1 font-medium text-slate-900">
                          {gap.evolution.original_gap_statement}
                        </p>
                        <p className="mt-1.5 font-mono text-[10px] text-slate-500">
                          Initial papers: {gap.evolution.initial_supporting_papers.join(", ") || "None"} ·
                          Score: {Math.round(gap.evolution.initial_confidence * 100)}%
                        </p>
                      </div>
                      <div className="rounded-lg border border-amber-200 bg-amber-50/50 p-3 text-xs">
                        <span className="font-mono text-[10px] font-semibold uppercase text-amber-800">
                          2. Counter-Evidence Discovered
                        </span>
                        <p className="mt-1 text-slate-800">{gap.evolution.counter_evidence_summary}</p>
                        {gap.evolution.components_addressed.length > 0 && (
                          <p className="mt-1.5 text-[11px] text-amber-900">
                            <span className="font-semibold">Addressed: </span>
                            {gap.evolution.components_addressed.join("; ")}
                          </p>
                        )}
                        {gap.evolution.components_partially_addressed &&
                          gap.evolution.components_partially_addressed.length > 0 && (
                            <p className="mt-1 text-[11px] text-amber-900">
                              <span className="font-semibold">Partially Addressed: </span>
                              {gap.evolution.components_partially_addressed.join("; ")}
                            </p>
                          )}
                      </div>
                      <div className="rounded-lg border border-indigo-200 bg-indigo-50/40 p-3 text-xs">
                        <span className="font-mono text-[10px] font-semibold uppercase text-indigo-800">
                          3. After Validation ({gap.evolution.final_validation_status})
                        </span>
                        <p className="mt-1 font-medium text-slate-900">
                          {gap.evolution.refined_gap_statement}
                        </p>
                        {gap.evolution.components_insufficiently_investigated.length > 0 && (
                          <p className="mt-1.5 text-[11px] text-indigo-900">
                            <span className="font-semibold">Still Open: </span>
                            {gap.evolution.components_insufficiently_investigated.join("; ")}
                          </p>
                        )}
                      </div>
                    </div>
                  </div>
                )}

                {/* Component-Wise Validation */}
                {gap.component_assessments && gap.component_assessments.length > 0 && (
                  <div className="rounded-xl border border-slate-200 bg-white p-4">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Component-Wise Gap Validation ({gap.component_assessments.length})
                    </h4>
                    <div className="mt-2.5 grid gap-2.5 md:grid-cols-2">
                      {gap.component_assessments.map((ca) => (
                        <div
                          key={ca.component_id}
                          className="rounded-lg border border-slate-200 bg-slate-50 p-3 text-xs"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-1.5">
                            <span className="font-mono text-[11px] font-semibold text-slate-700">
                              {ca.component_id}
                            </span>
                            <span
                              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                                ca.status === "addressed"
                                  ? "bg-rose-100 text-rose-800"
                                  : ca.status === "partially_addressed"
                                  ? "bg-amber-100 text-amber-800"
                                  : "bg-emerald-100 text-emerald-800"
                              }`}
                            >
                              {ca.status.replace(/_/g, " ")}
                            </span>
                          </div>
                          <p className="mt-1 font-semibold text-slate-900">{ca.component_statement}</p>
                          <p className="mt-1 text-slate-600">{ca.explanation}</p>
                          {ca.supporting_paper_ids.length > 0 && (
                            <p className="mt-1 font-mono text-[10px] text-slate-500">
                              Evidence: {ca.supporting_paper_ids.join(", ")}
                              {ca.supporting_passage_ids.length
                                ? ` (${ca.supporting_passage_ids.join(", ")})`
                                : ""}
                            </p>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                {/* Initial Proposal vs Adversarial Verdict */}
                <div className="grid gap-4 lg:grid-cols-2">
                  <div className="rounded-xl border border-slate-200 bg-white p-4">
                    <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
                      <Sparkles className="h-3.5 w-3.5 text-blue-600" />
                      Agent 4 Hypothesis Rationale
                    </h4>
                    <p className="mt-2 text-sm leading-relaxed text-slate-700">
                      {proposed?.rationale || gap.description}
                    </p>
                    {proposed?.already_addressed_summary && (
                      <p className="mt-2 text-xs text-slate-600">
                        <span className="font-semibold text-slate-800">Addressed by analyzed papers: </span>
                        {proposed.already_addressed_summary}
                      </p>
                    )}
                    {proposed?.insufficiently_investigated_summary && (
                      <p className="mt-1.5 text-xs text-slate-600">
                        <span className="font-semibold text-slate-800">Insufficiently investigated: </span>
                        {proposed.insufficiently_investigated_summary}
                      </p>
                    )}
                    {proposed?.potential_research_direction && (
                      <p className="mt-1.5 text-xs text-slate-600">
                        <span className="font-semibold text-slate-800">Potential direction: </span>
                        {proposed.potential_research_direction}
                      </p>
                    )}
                    {proposed?.evidence_quotes && proposed.evidence_quotes.length > 0 && (
                      <div className="mt-3 space-y-1.5">
                        <p className="text-[11px] font-semibold uppercase text-slate-400">
                          Initial Supporting Quotes
                        </p>
                        {proposed.evidence_quotes.map((q, qi) => (
                          <blockquote
                            key={qi}
                            className="border-l-2 border-blue-400 bg-blue-50/40 py-1.5 pl-3 pr-2 text-xs italic text-slate-700"
                          >
                            &ldquo;{q}&rdquo;
                          </blockquote>
                        ))}
                      </div>
                    )}
                    {(() => {
                      const allProv = proposed?.provenance_refs || [];
                      const validProv = allProv.filter((r) => r.valid !== false);
                      const invalidProv = allProv.filter((r) => r.valid === false);
                      const fallbackPids = proposed?.evidence_passage_ids || [];
                      const rejectedQvs = (proposed?.quote_verifications || []).filter(
                        (qv) => qv.verification_status === "unverified_rejected"
                      );
                      return (
                        <>
                          {(validProv.length > 0 || (!allProv.length && fallbackPids.length > 0)) && (
                            <div className="mt-2 flex flex-wrap gap-1.5">
                              {validProv.length > 0
                                ? validProv.map((r, ri) => (
                                    <span
                                      key={ri}
                                      className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-600"
                                    >
                                      {r.passage_id || r.paper_id}
                                      {r.page_number ? ` · p.${r.page_number}` : ""}
                                      {r.section ? ` · ${r.section}` : ""}
                                      {r.block_type && r.block_type !== "narrative" ? ` · ${r.block_type}` : ""}
                                    </span>
                                  ))
                                : fallbackPids.map((pid, pi) => (
                                    <span
                                      key={`${pid}-${pi}`}
                                      className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-600"
                                    >
                                      {pid}
                                    </span>
                                  ))}
                            </div>
                          )}
                          {(invalidProv.length > 0 ||
                            Boolean(proposed?.invalid_references?.length) ||
                            rejectedQvs.length > 0) && (
                            <div className="mt-2 rounded-lg border border-rose-200 bg-rose-50/70 p-2 text-[11px] text-rose-800">
                              <span className="font-semibold">
                                Rejected / Invalid References (not counted as evidence):{" "}
                              </span>
                              {invalidProv.length > 0 && (
                                <span className="inline-flex flex-wrap gap-1 align-middle">
                                  {invalidProv.map((r, ri) => (
                                    <span
                                      key={ri}
                                      className="rounded border border-rose-200 bg-rose-100 px-1.5 py-0.5 font-mono text-[10px] text-rose-800"
                                    >
                                      {r.passage_id || r.paper_id} (invalid)
                                    </span>
                                  ))}
                                </span>
                              )}
                              {proposed?.invalid_references && proposed.invalid_references.length > 0 && (
                                <p className="mt-1 font-mono text-[10px] text-rose-700">
                                  {proposed.invalid_references.join(" · ")}
                                </p>
                              )}
                              {rejectedQvs.length > 0 && (
                                <p className="mt-1 text-[10px] italic text-rose-700">
                                  Rejected quote(s):{" "}
                                  {rejectedQvs.map((qv) => `"${qv.original_quote}"`).join(", ")}
                                </p>
                              )}
                            </div>
                          )}
                        </>
                      );
                    })()}
                    {proposed?.comparative_links && proposed.comparative_links.length > 0 && (
                      <p className="mt-1.5 text-[11px] text-slate-500">
                        <span className="font-semibold text-slate-700">Comparative Lineage: </span>
                        {proposed.comparative_links.join(" · ")}
                      </p>
                    )}
                  </div>

                  <div className="rounded-xl border border-slate-200 bg-white p-4">
                    <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
                      <ShieldCheck className="h-3.5 w-3.5 text-indigo-600" />
                      Agent 5 Adversarial Validation Reasoning
                    </h4>
                    <p className="mt-2 text-sm leading-relaxed text-slate-700">
                      {gap.synthesis_reasoning}
                    </p>

                    {gap.confidence_explanation && (
                      <p className="mt-2 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700">
                        <span className="font-semibold text-slate-900">Confidence Basis: </span>
                        {gap.confidence_explanation}
                      </p>
                    )}

                    {gap.contextual_exclusion_notes && (
                      <p className="mt-2 rounded-lg border border-blue-200 bg-blue-50/50 p-2.5 text-xs text-blue-900">
                        <span className="font-semibold">Contextual Evidence Handling: </span>
                        {gap.contextual_exclusion_notes}
                      </p>
                    )}

                    {gap.consistency_checks && gap.consistency_checks.length > 0 && (
                      <div className="mt-2 rounded-lg border border-indigo-200 bg-indigo-50/40 p-2.5 text-xs text-indigo-900">
                        <span className="font-semibold">Component Consistency Check: </span>
                        {gap.consistency_checks.join(" ")}
                      </div>
                    )}

                    {gap.search_outcome_status && gap.search_outcome_status !== "reported" && (
                      <p className="mt-2 rounded-lg border border-slate-200 bg-slate-50 p-2 text-[11px] text-slate-700">
                        <span className="font-semibold">Search Outcome Status: </span>
                        <span className="font-mono">{gap.search_outcome_status}</span>
                      </p>
                    )}
                    {gap.sources_detailed_status && Object.keys(gap.sources_detailed_status).length > 0 ? (
                      <div className="mt-2 flex flex-wrap items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-[11px]">
                        <span className="font-semibold text-slate-700">Adversarial Source Status:</span>
                        {Object.entries(gap.sources_detailed_status).map(([src, det]) => {
                          const isDeg = !["SUCCESS_WITH_RESULTS", "SUCCESS_ZERO_RESULTS"].includes(det.state);
                          return (
                            <span
                              key={src}
                              className={`rounded px-1.5 py-0.5 font-mono ${
                                isDeg ? "bg-amber-100 text-amber-900" : "bg-white text-slate-700"
                              }`}
                            >
                              {src}: {det.state} ({det.results_count ?? 0} raw
                              {det.retry_after_seconds ? `, retry ${det.retry_after_seconds}s` : ""})
                            </span>
                          );
                        })}
                      </div>
                    ) : (
                      gap.source_statuses &&
                      Object.entries(gap.source_statuses).some(([, s]) => s !== "ok") && (
                        <p className="mt-2 rounded-lg border border-amber-200 bg-amber-50 p-2.5 text-xs text-amber-900">
                          <span className="font-semibold">Adversarial Source Status: </span>
                          {Object.entries(gap.source_statuses)
                            .map(([k, v]) => `${k}: ${v}`)
                            .join(" · ")}{" "}
                          (continued with available providers)
                        </p>
                      )
                    )}

                    <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50/60 p-2.5 text-xs text-amber-900">
                      <div className="flex items-center gap-1.5 font-semibold">
                        <Info className="h-3.5 w-3.5" />
                        Uncertainty & Scope Notes
                      </div>
                      <p className="mt-1">{gap.uncertainty_notes}</p>
                    </div>

                    <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700">
                      <span className="font-semibold text-slate-900">Recommended Next Step: </span>
                      {gap.recommended_next_step}
                    </div>
                  </div>
                </div>

                {/* Targeted Adversarial Queries */}
                <div className="rounded-xl border border-slate-200 bg-white p-4">
                  <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
                    <Search className="h-3.5 w-3.5" />
                    Adversarial Search Queries Executed
                  </div>
                  <div className="mt-2 flex flex-wrap gap-2">
                    {gap.search_queries_used.map((q, i) => (
                      <span
                        key={i}
                        className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-xs text-slate-700"
                      >
                        &ldquo;{q}&rdquo;
                      </span>
                    ))}
                  </div>
                </div>

                {/* Retrieved Counter-Evidence / Supporting Papers */}
                <div className="space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Literature Checked During Validation ({gap.evidence_papers.length})
                    </h4>
                    <div className="flex flex-wrap gap-1.5 text-[10px] font-semibold">
                      <span className="rounded bg-emerald-50 px-2 py-0.5 text-emerald-700">
                        Accepted passages: {acceptedPassageCount}
                      </span>
                      <span className="rounded bg-slate-100 px-2 py-0.5 text-slate-700">
                        Contextual passages: {contextualPassageCount}
                      </span>
                      <span className="rounded bg-zinc-100 px-2 py-0.5 text-zinc-600">
                        Rejected irrelevant passages (audit only): {rejectedPassageCount}
                      </span>
                    </div>
                  </div>
                  {gap.evidence_papers.length === 0 ? (
                    <p className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-500">
                      No additional papers were retrieved for this gap.
                    </p>
                  ) : (
                    <div className="grid gap-3 md:grid-cols-2">
                      {gap.evidence_papers.map((ep, epIdx) => {
                        const rel = RELATION_STYLE[ep.relation] || RELATION_STYLE.contextual_only;
                        const tier = ep.domain_relevance ? DOMAIN_TIER_STYLE[ep.domain_relevance] : undefined;
                        return (
                          <div
                            key={`${ep.paper_id}-${epIdx}`}
                            className={`rounded-xl border p-4 ${
                              ep.relation === "irrelevant"
                                ? "border-slate-200 bg-slate-50/60 opacity-75"
                                : "border-slate-200 bg-white"
                            }`}
                          >
                            <div className="flex items-start justify-between gap-2">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="font-mono text-[11px] font-semibold text-slate-500">
                                  {ep.paper_id}
                                </span>
                                <span
                                  className={`rounded-full border px-2 py-0.5 text-[11px] font-semibold ${rel.cls}`}
                                >
                                  {rel.label}
                                </span>
                                {tier && (
                                  <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${tier.cls}`}>
                                    {tier.label}
                                  </span>
                                )}
                                {ep.implementation_status && IMPL_STATUS_STYLE[ep.implementation_status] && (
                                  <span
                                    className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${IMPL_STATUS_STYLE[ep.implementation_status].cls}`}
                                  >
                                    {IMPL_STATUS_STYLE[ep.implementation_status].label}
                                  </span>
                                )}
                                <span className="font-mono text-[11px] text-slate-400">
                                  {ep.year || "N/A"} · {ep.source}
                                </span>
                              </div>
                              {ep.url && (
                                <a
                                  href={ep.url}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="shrink-0 text-blue-600 hover:text-blue-800"
                                  title="Open paper source"
                                >
                                  <ExternalLink className="h-4 w-4" />
                                </a>
                              )}
                            </div>

                            <h5 className="mt-1.5 text-sm font-semibold text-slate-900">
                              {ep.title}
                            </h5>
                            <p className="mt-1 text-xs leading-relaxed text-slate-600">
                              {ep.relevance_explanation}
                            </p>

                            {(ep.objectives_comparison || ep.methods_comparison || ep.datasets_comparison) && (
                              <div className="mt-2.5 grid gap-1.5 rounded-lg border border-slate-100 bg-slate-50/80 p-2.5 text-[11px] text-slate-600">
                                {ep.overlap_score !== undefined && ep.overlap_score > 0 && (
                                  <div className="font-mono text-[10px] font-semibold text-indigo-700">
                                    Contribution Overlap: {Math.round(ep.overlap_score * 100)}%
                                  </div>
                                )}
                                {ep.objectives_comparison && (
                                  <div>
                                    <span className="font-semibold text-slate-800">Objectives: </span>
                                    {ep.objectives_comparison}
                                  </div>
                                )}
                                {ep.methods_comparison && (
                                  <div>
                                    <span className="font-semibold text-slate-800">Methods: </span>
                                    {ep.methods_comparison}
                                  </div>
                                )}
                                {ep.datasets_comparison && (
                                  <div>
                                    <span className="font-semibold text-slate-800">Datasets: </span>
                                    {ep.datasets_comparison}
                                  </div>
                                )}
                              </div>
                            )}

                            {ep.matched_passages.length > 0 && (
                              <div className="mt-2.5 space-y-1.5 border-t border-slate-100 pt-2">
                                {ep.matched_passages.slice(0, 2).map((mp, mpIdx) => {
                                  const nli = NLI_STYLE[mp.nli_label || "neutral"] || NLI_STYLE.neutral;
                                  const catKey = resolvePassageCategory(mp.evidence_category, ep.relation);
                                  const catStyle = PASSAGE_CAT_STYLE[catKey];
                                  return (
                                    <div
                                      key={`${mp.passage_id}-${mpIdx}`}
                                      className={`rounded-lg p-2 text-[11px] text-slate-600 ${
                                        catKey === "rejected_irrelevant"
                                          ? "border border-dashed border-zinc-300 bg-zinc-50"
                                          : "bg-slate-50"
                                      }`}
                                    >
                                      <div className="mb-1 flex flex-wrap items-center justify-between gap-1 font-mono text-[10px] text-slate-400">
                                        <span>
                                          {mp.passage_id} · {mp.section}
                                          {mp.page_number ? ` · p.${mp.page_number}` : ""}
                                          {mp.block_type && mp.block_type !== "narrative" ? ` · ${mp.block_type}` : ""}
                                        </span>
                                        <div className="flex flex-wrap items-center gap-1.5">
                                          <span
                                            className={`rounded border px-1.5 py-0.5 font-sans text-[10px] font-semibold ${catStyle.cls}`}
                                          >
                                            {catStyle.label}
                                          </span>
                                          <span className={`rounded px-1.5 py-0.5 font-sans text-[10px] font-semibold ${nli.cls}`}>
                                            {nli.label} ({(mp.entailment_score ?? mp.similarity_score).toFixed(2)})
                                          </span>
                                          <span>sim: {mp.similarity_score.toFixed(2)}</span>
                                        </div>
                                      </div>
                                      <p className="line-clamp-3 italic">&ldquo;{mp.quote}&rdquo;</p>
                                    </div>
                                  );
                                })}
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
};
