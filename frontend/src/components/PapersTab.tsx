import React, { useState } from "react";
import { BookOpen, ExternalLink, FileText, Search } from "lucide-react";
import { EGRAVReport } from "../types";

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
                {selectedPaper.full_text_failure_reason && (
                  <p className="mt-1.5 rounded-lg border border-amber-200 bg-amber-50/60 px-2.5 py-1 text-[11px] text-amber-900">
                    Access limitation: {selectedPaper.full_text_failure_reason}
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

                {selectedExtraction.research_objectives.length > 0 && (
                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Research Objectives
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.research_objectives.map((o, i) => (
                        <li key={i}>{o}</li>
                      ))}
                    </ul>
                  </div>
                )}

                <div className="grid gap-3 sm:grid-cols-2">
                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Methodologies
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.methodologies.length ? (
                        selectedExtraction.methodologies.map((m, i) => <li key={i}>{m}</li>)
                      ) : (
                        <li>Not reported in available text</li>
                      )}
                    </ul>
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
                  </div>

                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Datasets Used
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.datasets_used.length ? (
                        selectedExtraction.datasets_used.map((d, i) => <li key={i}>{d}</li>)
                      ) : (
                        <li>Not reported in available text</li>
                      )}
                    </ul>
                  </div>

                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Evaluation Metrics
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.evaluation_metrics?.length ? (
                        selectedExtraction.evaluation_metrics.map((m, i) => <li key={i}>{m}</li>)
                      ) : (
                        <li>Not reported in available text</li>
                      )}
                    </ul>
                  </div>
                </div>

                {(selectedExtraction.own_experimental_results?.length ||
                  selectedExtraction.experimental_results.length > 0) && (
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
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {(selectedExtraction.own_experimental_results?.length
                        ? selectedExtraction.own_experimental_results
                        : selectedExtraction.experimental_results
                      ).map((r, i) => (
                        <li key={i}>{r}</li>
                      ))}
                    </ul>
                  </div>
                )}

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

                {selectedExtraction.limitations.length > 0 && (
                  <div className="rounded-xl border border-amber-200 bg-amber-50/40 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-amber-800">
                      Evidence-Linked Limitations
                    </h4>
                    <ul className="mt-2 space-y-2 text-xs text-slate-700">
                      {selectedExtraction.limitations.map((lim, i) => (
                        <li key={i} className="space-y-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-medium text-slate-900">{lim.claim}</span>
                            {lim.passage_ids.map((pid) => (
                              <span
                                key={pid}
                                className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-amber-900"
                              >
                                {pid}
                              </span>
                            ))}
                          </div>
                          {lim.evidence_quotes[0] && (
                            <p className="italic text-slate-600">&ldquo;{lim.evidence_quotes[0]}&rdquo;</p>
                          )}
                        </li>
                      ))}
                    </ul>
                  </div>
                )}

                {selectedExtraction.future_directions.length > 0 && (
                  <div className="rounded-xl border border-blue-200 bg-blue-50/30 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-blue-800">
                      Future Research Directions
                    </h4>
                    <ul className="mt-2 space-y-1.5 text-xs text-slate-700">
                      {selectedExtraction.future_directions.map((fut, i) => (
                        <li key={i} className="flex flex-wrap items-center gap-1.5">
                          <span>{fut.claim}</span>
                          {fut.passage_ids.map((pid) => (
                            <span
                              key={pid}
                              className="rounded bg-blue-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-blue-900"
                            >
                              {pid}
                            </span>
                          ))}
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
                {selectedPaper.passages.map((psg) => (
                  <div
                    key={psg.passage_id}
                    className="rounded-lg border border-slate-200 bg-slate-50 p-2.5 text-xs text-slate-700"
                  >
                    <div className="mb-1 flex items-center justify-between font-mono text-[10px] text-slate-500">
                      <span>
                        {psg.passage_id} · {psg.section}
                      </span>
                      {psg.page_number && <span>p.{psg.page_number}</span>}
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
