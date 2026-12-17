import React, { useState } from "react";
import { BookOpen, ExternalLink, FileText, Search } from "lucide-react";
import { EGRAVReport, EvidenceClaim, ProvenanceRef } from "../types";

const ATTR_LABEL: Record<string, { label: string; cls: string }> = {
  own_finding: { label: "Own Finding", cls: "bg-emerald-50 text-emerald-700" },
  comparative_benchmark: { label: "Comparative Benchmark", cls: "bg-blue-50 text-blue-700" },
  cited_literature: { label: "Cited Literature", cls: "bg-slate-100 text-slate-700" },
  unclear: { label: "Attribution Unclear", cls: "bg-slate-100 text-slate-500" },
};

const SUPPORT_LABEL: Record<string, { label: string; cls: string }> = {
  supported: { label: "Supported", cls: "bg-emerald-100 text-emerald-800" },
  quote_verified_claim_unverified: { label: "Quote OK / Claim Unverified", cls: "bg-amber-100 text-amber-800" },
  unverified_rejected: { label: "Unverified", cls: "bg-rose-100 text-rose-800" },
};

const SEMANTIC_OUTCOME_LABEL: Record<string, { label: string; cls: string }> = {
  supported: { label: "Supported", cls: "bg-emerald-100 text-emerald-800" },
  partially_supported: { label: "Partially Supported", cls: "bg-amber-100 text-amber-900 border border-amber-300" },
  contradicted: { label: "Contradicted", cls: "bg-rose-100 text-rose-800 border border-rose-300" },
  unverified_insufficient_evidence: {
    label: "Unverified / Insufficient Evidence",
    cls: "bg-amber-100 text-amber-800",
  },
};

const INVALID_PROV_CLS = "border border-rose-200 bg-rose-100 text-rose-800";

const formatProvTag = (r: ProvenanceRef) => {
  if (r.valid === false) return `${r.passage_id || r.paper_id} (invalid)`;
  const parts = [r.passage_id || r.paper_id];
  if (r.page_number) parts.push(`p.${r.page_number}`);
  if (r.section) parts.push(r.section);
  if (r.block_type && r.block_type !== "narrative") parts.push(r.block_type);
  return parts.join(" · ");
};

const renderClaimMeta = (claim: EvidenceClaim, badgeCls: string) => {
  const verifiedQv = claim.quote_verifications?.find(
    (q) => q.verification_status === "verified_exact" || q.verification_status === "verified_normalized"
  );
  const quoteText = verifiedQv?.original_quote || claim.evidence_quotes?.[0];
  const sup = claim.semantic_outcome
    ? SEMANTIC_OUTCOME_LABEL[claim.semantic_outcome] ||
      (claim.claim_support_status ? SUPPORT_LABEL[claim.claim_support_status] : undefined)
    : claim.claim_support_status
    ? SUPPORT_LABEL[claim.claim_support_status]
    : undefined;
  const attr = claim.attribution && claim.attribution !== "unclear" ? ATTR_LABEL[claim.attribution] : undefined;
  const isAccepted =
    claim.claim_support_status === "supported" || claim.semantic_outcome === "supported";

  return (
    <>
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="font-medium text-slate-900">{claim.claim}</span>
        {sup && (
          <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${sup.cls}`}>
            {sup.label}
          </span>
        )}
        {claim.nli_summary?.conflicting_evidence && (
          <span className="rounded border border-rose-300 bg-rose-50 px-1.5 py-0.5 text-[10px] font-semibold text-rose-800">
            Conflicting Passages
          </span>
        )}
        {claim.nli_summary?.status && claim.nli_summary.status !== "available" && (
          <span className="rounded border border-amber-300 bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
            NLI {claim.nli_summary.status}
          </span>
        )}
        {attr && (
          <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${attr.cls}`}>
            {attr.label}
          </span>
        )}
        {claim.provenance_refs && claim.provenance_refs.length > 0
          ? claim.provenance_refs.map((r, ri) => (
              <span
                key={ri}
                className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${
                  r.valid === false ? INVALID_PROV_CLS : badgeCls
                }`}
              >
                {formatProvTag(r)}
              </span>
            ))
          : (claim.passage_ids || []).map((pid, pi) => (
              <span key={`${pid}-${pi}`} className={`rounded px-1.5 py-0.5 font-mono text-[10px] font-semibold ${badgeCls}`}>
                {pid}
              </span>
            ))}
      </div>
      {quoteText && (
        <p className="italic text-slate-600">
          &ldquo;{quoteText}&rdquo;
          {verifiedQv?.context_snippet && verifiedQv.context_snippet !== quoteText && (
            <span className="ml-1 not-italic text-[11px] text-slate-500">
              (Context: {verifiedQv.context_snippet})
            </span>
          )}
        </p>
      )}
      {claim.rejected_quotes && claim.rejected_quotes.length > 0 && (
        <p className="text-[11px] text-rose-700">
          Rejected quote(s): {claim.rejected_quotes.map((rq) => `"${rq}"`).join(", ")}
        </p>
      )}
      {claim.clause_assessments && claim.clause_assessments.length > 1 && (
        <ul className="space-y-0.5 pl-3 text-[11px] text-slate-600">
          {claim.clause_assessments.map((ca, ci) => (
            <li key={ci} className="flex flex-wrap items-center gap-1.5">
              <span
                className={`rounded px-1 py-0.2 font-mono text-[9px] font-semibold ${
                  ca.outcome === "supported"
                    ? "bg-emerald-50 text-emerald-700"
                    : ca.outcome === "contradicted"
                    ? "bg-rose-100 text-rose-800"
                    : "bg-amber-50 text-amber-800"
                }`}
              >
                {ca.outcome}
              </span>
              <span>{ca.clause_text}</span>
            </li>
          ))}
        </ul>
      )}
      {claim.support_reason && !isAccepted && (
        <p className="text-[11px] text-amber-800">{claim.support_reason}</p>
      )}
    </>
  );
};

export const PapersTab: React.FC<{ report: EGRAVReport }> = ({ report }) => {
  const [selectedId, setSelectedId] = useState<string>(report.papers[0]?.paper_id || "");
  const [query, setQuery] = useState("");

  const extractionMap = new Map(report.extractions.map((e) => [e.paper_id, e]));
  const filteredPapers = report.papers.filter(
    (p) =>
      p.title.toLowerCase().includes(query.toLowerCase()) ||
      p.paper_id.toLowerCase().includes(query.toLowerCase()) ||
      p.abstract.toLowerCase().includes(query.toLowerCase())
  );

  const selectedPaper =
    report.papers.find((p) => p.paper_id === selectedId) || filteredPapers[0];
  const selectedExtraction = selectedPaper
    ? extractionMap.get(selectedPaper.paper_id)
    : undefined;
  const selectedFailure = selectedPaper
    ? report.failed_papers?.find((fp) => fp.paper_id === selectedPaper.paper_id)
    : undefined;

  const renderFieldStatus = (fieldKey: string) => {
    const st = selectedExtraction?.field_statuses?.[fieldKey];
    const rsn = selectedExtraction?.missing_info_reasons?.[fieldKey];
    if (!st || st === "reported") return null;
    return (
      <p className="mt-1.5 font-mono text-[10px] text-amber-800">
        {st}
        {rsn ? ` — ${rsn}` : ""}
      </p>
    );
  };

  return (
    <div className="grid gap-5 lg:grid-cols-12">
      {/* Paper List */}
      <div className="space-y-3 lg:col-span-5">
        <div className="relative">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter retrieved papers..."
            className="w-full rounded-xl border border-slate-200 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 focus:border-blue-600 focus:outline-none"
          />
        </div>

        <div className="max-h-[680px] space-y-2.5 overflow-y-auto pr-1">
          {filteredPapers.map((p) => {
            const active = selectedPaper?.paper_id === p.paper_id;
            return (
              <button
                key={p.paper_id}
                onClick={() => setSelectedId(p.paper_id)}
                className={`w-full rounded-xl border p-3.5 text-left transition ${
                  active
                    ? "border-blue-600 bg-blue-50/50 ring-1 ring-blue-200"
                    : "border-slate-200 bg-white hover:border-slate-300"
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-white">
                      {p.paper_id}
                    </span>
                    <span
                      className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                        p.access_type === "full_text_pdf"
                          ? "bg-emerald-50 text-emerald-700"
                          : p.access_type === "partial_text"
                          ? "bg-amber-50 text-amber-800"
                          : "bg-slate-100 text-slate-600"
                      }`}
                    >
                      {p.access_type === "full_text_pdf"
                        ? "Full-Text PDF"
                        : p.access_type === "partial_text"
                        ? "Partial-Text PDF"
                        : "Abstract Only"}
                    </span>
                    <span className="font-mono text-[11px] text-slate-500">
                      {p.year || "N/A"}
                    </span>
                  </div>
                  <span className="font-mono text-[11px] text-slate-500">
                    {p.citation_count} cites
                  </span>
                </div>
                <h4 className="mt-1.5 text-sm font-semibold text-slate-900 line-clamp-2">
                  {p.title}
                </h4>
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {p.sources_merged.map((s) => (
                    <span
                      key={s}
                      className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600"
                    >
                      {s}
                    </span>
                  ))}
                  <span className="ml-auto font-mono text-[10px] text-slate-400">
                    {p.passages.length} passages
                  </span>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Selected Paper Extraction & Passages */}
      <div className="lg:col-span-7">
        {selectedPaper ? (
          <div className="space-y-4 rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="rounded bg-slate-900 px-2 py-0.5 font-mono text-xs font-semibold text-white">
                    {selectedPaper.paper_id}
                  </span>
                  <span className="font-mono text-xs text-slate-500">
                    {selectedPaper.year || "N/A"} · {selectedPaper.venue || "Scholarly Source"}
                  </span>
                  {selectedPaper.doi && (
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600">
                      DOI: {selectedPaper.doi}
                    </span>
                  )}
                </div>
                <h3 className="mt-2 text-lg font-semibold text-slate-900">
                  {selectedPaper.title}
                </h3>
                <p className="mt-1 text-xs text-slate-500">
                  {selectedPaper.authors.join(", ") || "Authors unavailable"}
                </p>
                {Boolean(selectedPaper.total_pages) && (
                  <p className="mt-1 font-mono text-[11px] text-slate-500">
                    {selectedPaper.content_pages_processed !== undefined &&
                    selectedPaper.content_pages_processed !== null
                      ? `Pages: ${selectedPaper.content_pages_processed} content + ${
                          selectedPaper.reference_pages_excluded || 0
                        } ref-excluded / ${selectedPaper.total_pages} total (${
                          selectedPaper.pages_not_processed || 0
                        } unprocessed)`
                      : `Pages: ${selectedPaper.pages_processed ?? selectedPaper.total_pages}/${
                          selectedPaper.total_pages
                        }`}
                  </p>
                )}
                {(selectedPaper.truncation_reason || selectedPaper.full_text_failure_reason) && (
                  <p className="mt-1.5 rounded-lg border border-amber-200 bg-amber-50/60 px-2.5 py-1 text-[11px] text-amber-900">
                    Access limitation: {selectedPaper.truncation_reason || selectedPaper.full_text_failure_reason}
                  </p>
                )}
              </div>
              <div className="flex shrink-0 gap-2">
                {selectedPaper.pdf_url && (
                  <a
                    href={selectedPaper.pdf_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                  >
                    <FileText className="h-3.5 w-3.5" />
                    PDF
                  </a>
                )}
                {selectedPaper.url && (
                  <a
                    href={selectedPaper.url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-white hover:bg-slate-800"
                  >
                    Source
                    <ExternalLink className="h-3.5 w-3.5" />
                  </a>
                )}
              </div>
            </div>

            {!selectedExtraction && selectedFailure && (
              <div className="rounded-xl border border-rose-200 bg-rose-50/70 p-4 text-xs text-rose-900">
                <p className="font-semibold">
                  Individual Paper Analysis Failed ({selectedFailure.error_type} on {selectedFailure.provider}/{selectedFailure.model})
                </p>
                <p className="mt-1">{selectedFailure.reason}</p>
                <p className="mt-1 font-mono text-[10px] text-rose-700">
                  Status: extraction_failed (no structured fields fabricated)
                </p>
              </div>
            )}

            {selectedExtraction && (
              <div className="space-y-3 border-t border-slate-200 pt-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Research Problem
                  </h4>
                  <span
                    className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
                      selectedExtraction.access_type === "full_text_pdf"
                        ? "bg-emerald-50 text-emerald-700"
                        : "bg-amber-50 text-amber-800"
                    }`}
                  >
                    {selectedExtraction.analysis_scope ||
                      (selectedExtraction.access_type === "full_text_pdf"
                        ? "Full-text PDF analysis"
                        : "Abstract-only analysis (full text unavailable)")}
                  </span>
                </div>
                <p className="text-sm text-slate-700">{selectedExtraction.problem_addressed}</p>

                {Boolean(selectedExtraction.research_objectives?.length) && (
                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Research Objectives
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {(selectedExtraction.research_objectives || []).map((o, i) => (
                        <li key={i}>{o}</li>
                      ))}
                    </ul>
                    {renderFieldStatus("research_objectives")}
                  </div>
                )}

                <div className="grid gap-3 sm:grid-cols-2">
                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Methodologies
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.attributed_methodologies?.length ? (
                        selectedExtraction.attributed_methodologies.map((m, i) => (
                          <li key={i}>
                            <span>{m.text}</span>
                            {m.provenance_refs?.slice(0, 2).map((ref, ri) => (
                              <span
                                key={ri}
                                className={`ml-1 rounded px-1 py-0.5 font-mono text-[10px] ${
                                  ref.valid === false
                                    ? INVALID_PROV_CLS
                                    : "bg-slate-200 text-slate-700"
                                }`}
                              >
                                {formatProvTag(ref)}
                              </span>
                            ))}
                          </li>
                        ))
                      ) : selectedExtraction.methodologies?.length ? (
                        selectedExtraction.methodologies.map((m, i) => <li key={i}>{m}</li>)
                      ) : (
                        <li>Not reported in available text</li>
                      )}
                    </ul>
                    {renderFieldStatus("methodologies")}
                  </div>

                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Models &amp; Algorithms
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.models_and_algorithms?.length ? (
                        selectedExtraction.models_and_algorithms.map((m, i) => <li key={i}>{m}</li>)
                      ) : (
                        <li>Not reported in available text</li>
                      )}
                    </ul>
                    {renderFieldStatus("models_and_algorithms")}
                  </div>

                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Datasets Used
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.attributed_datasets?.length ? (
                        selectedExtraction.attributed_datasets.map((d, i) => (
                          <li key={i}>
                            <span>{d.text}</span>
                            {d.provenance_refs?.slice(0, 2).map((ref, ri) => (
                              <span
                                key={ri}
                                className={`ml-1 rounded px-1 py-0.5 font-mono text-[10px] ${
                                  ref.valid === false
                                    ? INVALID_PROV_CLS
                                    : "bg-slate-200 text-slate-700"
                                }`}
                              >
                                {formatProvTag(ref)}
                              </span>
                            ))}
                          </li>
                        ))
                      ) : selectedExtraction.datasets_used?.length ? (
                        selectedExtraction.datasets_used.map((d, i) => <li key={i}>{d}</li>)
                      ) : (
                        <li>Not reported in available text</li>
                      )}
                    </ul>
                    {renderFieldStatus("datasets_used")}
                  </div>

                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Evaluation Metrics
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.attributed_metrics?.length ? (
                        selectedExtraction.attributed_metrics.map((m, i) => (
                          <li key={i}>
                            <span>{m.text}</span>
                            {m.provenance_refs?.slice(0, 2).map((ref, ri) => (
                              <span
                                key={ri}
                                className={`ml-1 rounded px-1 py-0.5 font-mono text-[10px] ${
                                  ref.valid === false
                                    ? INVALID_PROV_CLS
                                    : "bg-slate-200 text-slate-700"
                                }`}
                              >
                                {formatProvTag(ref)}
                              </span>
                            ))}
                          </li>
                        ))
                      ) : selectedExtraction.evaluation_metrics?.length ? (
                        selectedExtraction.evaluation_metrics.map((m, i) => <li key={i}>{m}</li>)
                      ) : (
                        <li>Not reported in available text</li>
                      )}
                    </ul>
                    {renderFieldStatus("evaluation_metrics")}
                  </div>
                </div>

                {Boolean(
                  selectedExtraction.own_experimental_results?.length ||
                    selectedExtraction.experimental_results?.length
                ) && (() => {
                  const ownAttributed = (selectedExtraction.attributed_results || []).filter(
                    (r) => r.attribution !== "cited_literature"
                  );
                  const fallbackOwn = selectedExtraction.own_experimental_results?.length
                    ? selectedExtraction.own_experimental_results
                    : selectedExtraction.experimental_results || [];
                  return (
                    <div className="rounded-xl bg-slate-50 p-3">
                      <div className="flex items-center justify-between gap-2">
                        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                          Own Experimental Results
                        </h4>
                        {selectedExtraction.paper_type && (
                          <span className="rounded bg-slate-200 px-1.5 py-0.5 font-mono text-[10px] text-slate-700">
                            {selectedExtraction.paper_type}
                          </span>
                        )}
                      </div>
                      <ul className="mt-1.5 list-disc space-y-1.5 pl-4 text-xs text-slate-700">
                        {ownAttributed.length > 0
                          ? ownAttributed.map((r, i) => {
                              const badge = ATTR_LABEL[r.attribution] || ATTR_LABEL.unclear;
                              return (
                                <li key={i} className="space-y-0.5">
                                  <span>{r.text}</span>{" "}
                                  <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${badge.cls}`}>
                                    {badge.label}
                                  </span>
                                  {r.provenance_refs?.map((ref, ri) => (
                                    <span
                                      key={ri}
                                      className={`ml-1 rounded px-1.5 py-0.5 font-mono text-[10px] ${
                                        ref.valid === false
                                          ? INVALID_PROV_CLS
                                          : "bg-slate-200 text-slate-700"
                                      }`}
                                    >
                                      {formatProvTag(ref)}
                                    </span>
                                  ))}
                                </li>
                              );
                            })
                          : fallbackOwn.map((r, i) => <li key={i}>{r}</li>)}
                      </ul>
                      {selectedExtraction.missing_info_reasons?.own_experimental_results && (
                        <p className="mt-1 text-[11px] text-slate-500">
                          Status: {selectedExtraction.field_statuses?.own_experimental_results} —{" "}
                          {selectedExtraction.missing_info_reasons.own_experimental_results}
                        </p>
                      )}
                    </div>
                  );
                })()}

                {selectedExtraction.quoted_literature_results &&
                  selectedExtraction.quoted_literature_results.length > 0 && (
                    <div className="rounded-xl border border-slate-200 bg-white p-3">
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                        Quoted Literature Results (from other studies)
                      </h4>
                      <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-600">
                        {selectedExtraction.quoted_literature_results.map((r, i) => (
                          <li key={i}>{r}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                {Boolean(selectedExtraction.limitations?.length) && (
                  <div className="rounded-xl border border-amber-200 bg-amber-50/40 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-amber-800">
                      Evidence-Linked Limitations
                    </h4>
                    <ul className="mt-2 space-y-2 text-xs text-slate-700">
                      {(selectedExtraction.limitations || []).map((lim, i) => (
                        <li key={i} className="space-y-1">
                          {renderClaimMeta(lim, "bg-amber-100 text-amber-900")}
                        </li>
                      ))}
                    </ul>
                    {renderFieldStatus("limitations")}
                  </div>
                )}

                {Boolean(selectedExtraction.future_directions?.length) && (
                  <div className="rounded-xl border border-blue-200 bg-blue-50/30 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-blue-800">
                      Future Research Directions
                    </h4>
                    <ul className="mt-2 space-y-1.5 text-xs text-slate-700">
                      {(selectedExtraction.future_directions || []).map((fut, i) => (
                        <li key={i} className="space-y-1">
                          {renderClaimMeta(fut, "bg-blue-100 text-blue-900")}
                        </li>
                      ))}
                    </ul>
                    {renderFieldStatus("future_directions")}
                  </div>
                )}

                {Boolean(selectedExtraction.key_findings?.length) && (
                  <div className="rounded-xl border border-emerald-200 bg-emerald-50/30 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-emerald-800">
                      Key Findings
                    </h4>
                    <ul className="mt-2 space-y-1.5 text-xs text-slate-700">
                      {(selectedExtraction.key_findings || []).map((kf, i) => (
                        <li key={i} className="space-y-1">
                          {renderClaimMeta(kf, "bg-emerald-100 text-emerald-900")}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {selectedExtraction.rejected_claims &&
                  selectedExtraction.rejected_claims.length > 0 && (
                    <div className="rounded-xl border border-rose-200 bg-rose-50/40 p-3">
                      <h4 className="text-xs font-semibold uppercase tracking-wider text-rose-800">
                        Unverified / Audited Claims ({selectedExtraction.rejected_claims.length})
                      </h4>
                      <ul className="mt-2 space-y-1.5 text-xs text-slate-700">
                        {selectedExtraction.rejected_claims.map((rc, i) => (
                          <li key={i} className="space-y-1">
                            {renderClaimMeta(rc, "bg-rose-100 text-rose-900")}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
              </div>
            )}

            {/* Indexed Passages */}
            <div className="border-t border-slate-200 pt-4">
              <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
                <BookOpen className="h-3.5 w-3.5" />
                Indexed Evidence Passages ({selectedPaper.passages.length})
              </h4>
              <div className="mt-2 max-h-64 space-y-2 overflow-y-auto pr-1">
                {(selectedPaper.passages || []).map((psg, psgIdx) => (
                  <div
                    key={`${psg.passage_id}-${psgIdx}`}
                    className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700"
                  >
                    <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-slate-500">
                      <span>
                        {psg.passage_id} · {psg.section}
                        {psg.block_type && psg.block_type !== "narrative" ? ` · ${psg.block_type}` : ""}
                        {psg.extraction_source === "ocr" ? " · OCR" : ""}
                      </span>
                      {Boolean(psg.page_number) && (
                        <span>
                          p.{psg.page_number}
                          {psg.page_end && psg.page_end !== psg.page_number ? `-${psg.page_end}` : ""}
                        </span>
                      )}
                    </div>
                    <p className="leading-relaxed">{psg.text}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="rounded-xl border border-slate-200 bg-white p-8 text-center text-sm text-slate-500">
            Select a paper to inspect its structured extraction and indexed passages.
          </div>
        )}
      </div>
    </div>
  );
};
