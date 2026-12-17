import React from "react";
import { BookOpen, Clock, Database, FileCheck2, Layers, ShieldCheck } from "lucide-react";
import { EGRAVReport, ValidationStatus } from "../types";
import { STATUS_META } from "./StatusBadge";

const STATUS_ORDER: ValidationStatus[] = [
  "Potentially Unexplored",
  "Partially Addressed",
  "Already Addressed",
  "Insufficient Evidence",
];

export const OverviewTab: React.FC<{
  report: EGRAVReport;
  onSelectGapsTab: () => void;
}> = ({ report, onSelectGapsTab }) => {
  const { discovery_stats: stats, validated_gaps: gaps } = report;

  const statusCounts: Record<ValidationStatus, number> = {
    "Potentially Unexplored": 0,
    "Partially Addressed": 0,
    "Already Addressed": 0,
    "Insufficient Evidence": 0,
  };
  gaps.forEach((g) => {
    statusCounts[g.status] = (statusCounts[g.status] || 0) + 1;
  });

  const totalTime = Object.values(report.agent_timings || {}).reduce((a, b) => a + b, 0);

  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-blue-50 px-2.5 py-0.5 font-mono text-xs font-medium text-blue-700">
              Run #{report.run_id} · {report.llm_provider}/{report.llm_model}
            </span>
            <h2 className="font-serif-editorial mt-2 text-2xl font-semibold text-slate-900">
              {report.topic}
            </h2>
          </div>
          <button
            onClick={onSelectGapsTab}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-xs font-semibold text-white hover:bg-slate-800"
          >
            <ShieldCheck className="h-4 w-4" />
            Inspect Validated Gaps ({gaps.length})
          </button>
        </div>

        <p className="mt-4 text-sm leading-relaxed text-slate-700">{report.executive_summary}</p>
        {report.failed_papers && report.failed_papers.length > 0 && (
          <div className="mt-3 rounded-lg border border-amber-300 bg-amber-50 p-3 text-xs text-amber-900">
            <span className="font-semibold">
              Partial Analysis Warning ({report.extractions.length} of {report.papers.length} papers analyzed):{" "}
            </span>
            {report.failed_papers.map((fp) => `${fp.paper_id} (${fp.error_type})`).join(", ")} failed extraction after retries and were not fabricated.
          </div>
        )}
        {stats.selection_note && (
          <p className="mt-3 rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs text-slate-600">
            <span className="font-semibold text-slate-700">Selection note: </span>
            {stats.selection_note}
          </p>
        )}
        {stats.sources_breakdown && Object.keys(stats.sources_breakdown).length > 0 && (
          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3 text-xs">
            <span className="font-semibold text-slate-500">Scholarly Sources Queried:</span>
            {Object.entries(stats.sources_breakdown).map(([src, count]) => {
              const det = stats.sources_detailed_status?.[src];
              const st = stats.sources_status?.[src];
              const stateLabel = det?.state || st;
              const isDegraded = det
                ? !["SUCCESS_WITH_RESULTS", "SUCCESS_ZERO_RESULTS"].includes(det.state)
                : Boolean(st && st !== "ok");
              const retryNote = det?.retry_after_seconds
                ? ` · retry-after ${det.retry_after_seconds}s`
                : "";
              const partialNote = det?.partial_results ? " · partial" : "";
              return (
                <span
                  key={src}
                  className={`rounded-md border px-2 py-0.5 font-mono text-[11px] ${
                    isDegraded
                      ? "border-amber-300 bg-amber-50 text-amber-800"
                      : "border-slate-200 bg-slate-50 text-slate-700"
                  }`}
                >
                  {src}: {count}
                  {stateLabel ? ` (${stateLabel}${partialNote}${retryNote})` : ""}
                </span>
              );
            })}
          </div>
        )}
      </div>

      {/* Key Metrics Grid */}
      <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
            <Database className="h-4 w-4 text-blue-600" />
            Raw Retrieved
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-slate-900">
            {stats.total_raw_retrieved}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {stats.duplicates_removed} dupes · {stats.rejected_irrelevant_papers ?? 0} rejected
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
            <BookOpen className="h-4 w-4 text-indigo-600" />
            Papers Analyzed
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-slate-900">
            {stats.final_selected}
            {stats.requested_papers ? (
              <span className="text-sm font-normal text-slate-400">/{stats.requested_papers}</span>
            ) : null}
          </p>
          <p className="mt-1 text-xs text-slate-500">
            {stats.full_text_pdfs_parsed} full · {stats.partial_text_papers ?? 0} partial ·{" "}
            {stats.abstract_only_papers} abstract
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
            <Layers className="h-4 w-4 text-emerald-600" />
            FAISS Passages
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-slate-900">
            {stats.total_passages_indexed}
          </p>
          <p className="mt-1 truncate font-mono text-[11px] text-slate-500">
            {report.embedding_mode}
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
            <FileCheck2 className="h-4 w-4 text-amber-600" />
            Validated Gaps
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-slate-900">{gaps.length}</p>
          <p className="mt-1 text-xs text-slate-500">Adversarially checked</p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-500">
            <Clock className="h-4 w-4 text-slate-600" />
            Pipeline Latency
          </div>
          <p className="mt-2 font-mono text-2xl font-bold text-slate-900">
            {totalTime.toFixed(1)}s
          </p>
          <p className="mt-1 text-xs text-slate-500">6-Agent LangGraph run</p>
        </div>
      </div>

      {/* Gap Validation Breakdown */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-xs">
        <h3 className="text-sm font-semibold text-slate-900">
          Adversarial Gap Validation Distribution
        </h3>
        <p className="mt-1 text-xs text-slate-500">
          Agent 5 actively searched for prior counter-evidence across OpenAlex, Semantic Scholar,
          and arXiv before assigning each status.
        </p>

        <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {STATUS_ORDER.map((status) => {
            const meta = STATUS_META[status];
            const Icon = meta.icon;
            const count = statusCounts[status];
            const pct = gaps.length ? Math.round((count / gaps.length) * 100) : 0;
            return (
              <div
                key={status}
                className={`rounded-xl border p-4 ${meta.bg} ${meta.border}`}
              >
                <div className="flex items-center justify-between">
                  <Icon className={`h-4 w-4 ${meta.text}`} />
                  <span className={`font-mono text-xs font-semibold ${meta.text}`}>{pct}%</span>
                </div>
                <p className={`mt-2 font-mono text-2xl font-bold ${meta.text}`}>{count}</p>
                <p className={`mt-0.5 text-xs font-semibold ${meta.text}`}>{status}</p>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
