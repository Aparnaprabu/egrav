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
  addresses_gap: {
    label: "Addresses Gap",
    cls: "bg-rose-50 text-rose-700 border-rose-200",
  },
  partially_addresses: {
    label: "Partially Addresses",
    cls: "bg-amber-50 text-amber-700 border-amber-200",
  },
  supports_novelty: {
    label: "Supports Novelty",
    cls: "bg-emerald-50 text-emerald-700 border-emerald-200",
  },
  contextual: {
    label: "Contextual",
    cls: "bg-slate-100 text-slate-600 border-slate-200",
  },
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
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">
          No research gaps match the selected status filter.
        </div>
      )}

      {filtered.map((gap: ValidatedGap) => {
        const isOpen = expandedId === gap.gap_id;
        const proposed = proposedMap.get(gap.gap_id);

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
                  <span className="font-mono text-xs text-slate-500">
                    Confidence: {Math.round(gap.confidence_score * 100)}%
                  </span>
                  <span className="font-mono text-xs text-slate-500">
                    · {gap.adversarial_papers_checked} disjoint counter-evidence papers
                    {gap.excluded_leakage_papers ? ` (${gap.excluded_leakage_papers} initial-corpus excluded)` : ""}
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
                    {proposed?.evidence_passage_ids && proposed.evidence_passage_ids.length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {proposed.evidence_passage_ids.map((pid) => (
                          <span
                            key={pid}
                            className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] text-slate-600"
                          >
                            {pid}
                          </span>
                        ))}
                      </div>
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
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Literature Checked During Validation ({gap.evidence_papers.length})
                  </h4>
                  {gap.evidence_papers.length === 0 ? (
                    <p className="rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-500">
                      No additional papers were retrieved for this gap.
                    </p>
                  ) : (
                    <div className="grid gap-3 md:grid-cols-2">
                      {gap.evidence_papers.map((ep) => {
                        const rel = RELATION_STYLE[ep.relation] || RELATION_STYLE.contextual;
                        return (
                          <div
                            key={ep.paper_id}
                            className="rounded-xl border border-slate-200 bg-white p-4"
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
                                {ep.matched_passages.slice(0, 2).map((mp) => {
                                  const nli = NLI_STYLE[mp.nli_label || "neutral"] || NLI_STYLE.neutral;
                                  return (
                                    <div
                                      key={mp.passage_id}
                                      className="rounded-lg bg-slate-50 p-2 text-[11px] text-slate-600"
                                    >
                                      <div className="mb-1 flex flex-wrap items-center justify-between gap-1 font-mono text-[10px] text-slate-400">
                                        <span>
                                          {mp.passage_id} · {mp.section}
                                        </span>
                                        <div className="flex items-center gap-1.5">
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
