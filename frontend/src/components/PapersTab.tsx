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
                          : "bg-slate-100 text-slate-600"
                      }`}
                    >
                      {p.access_type === "full_text_pdf" ? "Full-Text PDF" : "Abstract Only"}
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
                </div>
                <h3 className="mt-2 text-lg font-semibold text-slate-900">
                  {selectedPaper.title}
                </h3>
                <p className="mt-1 text-xs text-slate-500">
                  {selectedPaper.authors.join(", ") || "Authors unavailable"}
                </p>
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
                <div>
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                    Problem Addressed
                  </h4>
                  <p className="mt-1 text-sm text-slate-700">
                    {selectedExtraction.problem_addressed}
                  </p>
                </div>

                <div className="grid gap-3 sm:grid-cols-2">
                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Methodologies & Algorithms
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.methodologies.length ? (
                        selectedExtraction.methodologies.map((m, i) => <li key={i}>{m}</li>)
                      ) : (
                        <li>Not explicitly detailed in available text</li>
                      )}
                    </ul>
                  </div>

                  <div className="rounded-xl bg-slate-50 p-3">
                    <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Datasets & Benchmarks
                    </h4>
                    <ul className="mt-1.5 list-disc space-y-1 pl-4 text-xs text-slate-700">
                      {selectedExtraction.datasets_used.length ? (
                        selectedExtraction.datasets_used.map((d, i) => <li key={i}>{d}</li>)
                      ) : (
                        <li>Not specified in available text</li>
                      )}
                    </ul>
                  </div>
                </div>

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
