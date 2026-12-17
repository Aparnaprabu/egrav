import React from "react";
import { GitCompare, Layers } from "lucide-react";
import { EGRAVReport } from "../types";

export const ComparisonTab: React.FC<{ report: EGRAVReport }> = ({ report }) => {
  const comp = report.comparative_analysis;
  const paperIds = report.papers.map((p) => p.paper_id);

  return (
    <div className="space-y-6">
      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <Layers className="h-4 w-4 text-blue-600" />
            Common Methodologies
          </h3>
          <ul className="mt-3 list-disc space-y-1.5 pl-4 text-sm text-slate-700">
            {comp.common_methodologies.map((m, i) => (
              <li key={i}>{m}</li>
            ))}
          </ul>
        </div>

        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-slate-900">
            <GitCompare className="h-4 w-4 text-indigo-600" />
            Key Approach Differences
          </h3>
          <ul className="mt-3 list-disc space-y-1.5 pl-4 text-sm text-slate-700">
            {comp.approach_differences.map((d, i) => (
              <li key={i}>{d}</li>
            ))}
          </ul>
        </div>
      </div>

      {/* Underexplored Areas & Conflicting / Complementary Findings */}
      {(comp.underexplored_areas.length > 0 ||
        (comp.conflicting_or_complementary_findings?.length ?? 0) > 0) && (
        <div className="grid gap-4 md:grid-cols-2">
          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="text-sm font-semibold text-slate-900">
              Areas Receiving Limited Attention
            </h3>
            <ul className="mt-3 list-disc space-y-1.5 pl-4 text-sm text-slate-700">
              {comp.underexplored_areas.map((u, i) => (
                <li key={i}>{u}</li>
              ))}
            </ul>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
            <h3 className="text-sm font-semibold text-slate-900">
              Conflicting or Complementary Findings
            </h3>
            <ul className="mt-3 list-disc space-y-1.5 pl-4 text-sm text-slate-700">
              {(comp.conflicting_or_complementary_findings || []).map((f, i) => (
                <li key={i}>{f}</li>
              ))}
            </ul>
          </div>
        </div>
      )}

      {(comp.dataset_and_setting_differences?.length ?? 0) > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-900">
            Differences from Datasets, Experimental Conditions &amp; Evaluation Settings
          </h3>
          <ul className="mt-3 list-disc space-y-1.5 pl-4 text-sm text-slate-700">
            {(comp.dataset_and_setting_differences || []).map((d, i) => (
              <li key={i}>{d}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Shared Limitations */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="text-sm font-semibold text-slate-900">
          Shared Limitation Themes Across Papers
        </h3>
        <div className="mt-3 grid gap-3 md:grid-cols-2">
          {comp.shared_limitations.map((sl, i) => (
            <div key={i} className="rounded-xl border border-slate-200 bg-slate-50 p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-sm font-semibold text-slate-900">{sl.theme}</h4>
                <div className="flex flex-wrap gap-1">
                  {sl.paper_ids.map((pid) => (
                    <span
                      key={pid}
                      className="rounded bg-slate-900 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white"
                    >
                      {pid}
                    </span>
                  ))}
                </div>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-600">{sl.description}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Cross-Paper Comparison Matrix */}
      {comp.comparison_matrix.length > 0 && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-900">Cross-Paper Comparison Matrix</h3>
          <div className="mt-3 overflow-x-auto">
            <table className="min-w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                  <th className="p-3 font-semibold">Dimension</th>
                  <th className="p-3 font-semibold">Cross-Paper Synthesis</th>
                  {paperIds.map((pid) => (
                    <th key={pid} className="p-3 font-mono font-semibold">
                      {pid}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {comp.comparison_matrix.map((row, idx) => (
                  <tr key={idx} className="align-top hover:bg-slate-50/70">
                    <td className="p-3 font-semibold text-slate-900 whitespace-nowrap">
                      {row.dimension}
                    </td>
                    <td className="p-3 min-w-[220px] text-slate-700">{row.synthesis}</td>
                    {paperIds.map((pid) => {
                      const provs = row.paper_provenance?.[pid] || [];
                      const miss = row.paper_missing_status?.[pid];
                      return (
                        <td key={pid} className="p-3 min-w-[160px] text-slate-600">
                          <div>{row.paper_notes[pid] || "—"}</div>
                          {(provs.length > 0 || (miss && miss !== "reported")) && (
                            <div className="mt-1 flex flex-wrap gap-1">
                              {miss && miss !== "reported" && (
                                <span
                                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                                    miss === "extraction_failed"
                                      ? "border border-rose-200 bg-rose-50 text-rose-800"
                                      : "bg-amber-50 text-amber-800"
                                  }`}
                                >
                                  {miss}
                                </span>
                              )}
                              {provs.slice(0, 2).map((r, ri) => (
                                <span
                                  key={ri}
                                  className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                                    r.valid === false
                                      ? "border border-rose-200 bg-rose-100 text-rose-800"
                                      : "bg-slate-100 text-slate-600"
                                  }`}
                                >
                                  {r.passage_id || r.paper_id}
                                  {r.page_number ? ` · p.${r.page_number}` : ""}
                                  {r.valid === false ? " (invalid)" : ""}
                                </span>
                              ))}
                            </div>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Comparative Evidence Citations & Provenance Audit */}
      {((comp.validated_citations?.length ?? 0) > 0 ||
        (comp.invalid_citations?.length ?? 0) > 0 ||
        (comp.evidence_citations?.length ?? 0) > 0) && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-900">
            Comparative Evidence Citations &amp; Provenance
          </h3>
          {comp.validated_citations && comp.validated_citations.length > 0 ? (
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {comp.validated_citations.map((r, ri) => (
                <span
                  key={ri}
                  className={`rounded px-2 py-0.5 font-mono text-[11px] ${
                    r.valid === false
                      ? "bg-rose-100 text-rose-800"
                      : "bg-slate-100 text-slate-700"
                  }`}
                >
                  {r.passage_id || r.paper_id}
                  {r.page_number ? ` · p.${r.page_number}` : ""}
                  {r.section ? ` · ${r.section}` : ""}
                  {r.block_type && r.block_type !== "narrative" ? ` · ${r.block_type}` : ""}
                  {r.valid === false ? " (invalid)" : ""}
                </span>
              ))}
            </div>
          ) : (
            <ul className="mt-2 list-disc space-y-1 pl-4 text-xs text-slate-600">
              {(comp.evidence_citations || []).map((c, i) => (
                <li key={i}>{c}</li>
              ))}
            </ul>
          )}
          {comp.invalid_citations && comp.invalid_citations.length > 0 && (
            <p className="mt-2.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
              <span className="font-semibold">Unresolved Citations: </span>
              {comp.invalid_citations.join("; ")}
            </p>
          )}
        </div>
      )}
    </div>
  );
};
