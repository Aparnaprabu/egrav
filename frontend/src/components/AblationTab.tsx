import React, { useState } from "react";
import { BarChart3, CheckCircle2, Download, Play, ShieldAlert, User } from "lucide-react";
import { evaluateMetrics, fetchRunBenchmark } from "../api";
import { EGRAVReport, ValidationStatus } from "../types";
import { StatusBadge } from "./StatusBadge";

interface EvalOutput {
  accuracy: number;
  human_agreement: number;
  cohens_kappa: number;
  macro_f1: number;
  false_novelty_claim_rate: number;
  evidence_grounding_rate: number;
  total_samples: number;
  retrieval?: Record<string, number>;
}

export const AblationTab: React.FC<{ report: EGRAVReport }> = ({ report }) => {
  const ablation = report.ablation;
  const metrics = ablation?.summary_metrics || {};

  const [humanLabels, setHumanLabels] = useState<Record<string, ValidationStatus>>(() => {
    const init: Record<string, ValidationStatus> = {};
    report.validated_gaps.forEach((g) => {
      init[g.gap_id] = g.status;
    });
    return init;
  });
  const [relevantIdsInput, setRelevantIdsInput] = useState("P1, P2, P3");
  const [evalResult, setEvalResult] = useState<EvalOutput | null>(null);
  const [evaluating, setEvaluating] = useState(false);

  const handleComputeEval = async () => {
    setEvaluating(true);
    try {
      const samples = report.validated_gaps.map((g) => ({
        gap_claim: g.title,
        predicted_status: g.status,
        ground_truth_status: humanLabels[g.gap_id] || g.status,
        has_evidence_passage:
          g.evidence_passage_ids.length > 0 || g.evidence_papers.length > 0,
      }));
      const relevant = relevantIdsInput
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const ranked = report.papers.map((p) => p.paper_id);

      const res = await evaluateMetrics({
        samples,
        retrieval_relevant_ids: relevant.length ? relevant : undefined,
        retrieval_ranked_ids: relevant.length ? ranked : undefined,
        k: 5,
      });
      setEvalResult(res);
    } finally {
      setEvaluating(false);
    }
  };

  const handleExportBenchmark = async () => {
    const data = await fetchRunBenchmark(report.run_id);
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `egrav-benchmark-${report.run_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {!ablation ? (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center text-sm text-slate-500">
          4-way ablation comparison was disabled for this run. Enable &ldquo;Run Ablation Study&rdquo;
          before launching an analysis to compare Basic LLM vs RAG+LLM vs Single-Agent vs Full EGRAV.
        </div>
      ) : (
        <>
          {/* 4-Way Ablation Summary Bar */}
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <span className="font-mono text-[11px] font-semibold uppercase text-slate-400">
                1 · Basic LLM
              </span>
              <p className="mt-1 text-sm font-semibold text-slate-900">Zero Retrieval</p>
              <p className="mt-2 font-mono text-2xl font-bold text-rose-600">
                {Math.round((metrics.basic_llm_grounding_rate || 0) * 100)}% grounded
              </p>
              <p className="mt-1 text-xs text-slate-500">
                No literature links or validation ({metrics.basic_llm_count || 0} gaps)
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <span className="font-mono text-[11px] font-semibold uppercase text-slate-400">
                2 · RAG + LLM
              </span>
              <p className="mt-1 text-sm font-semibold text-slate-900">No Validation Loop</p>
              <p className="mt-2 font-mono text-2xl font-bold text-amber-600">
                {Math.round((metrics.rag_only_grounding_rate || 0) * 100)}% grounded
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Cites initial passages only ({metrics.rag_only_count || 0} gaps)
              </p>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <span className="font-mono text-[11px] font-semibold uppercase text-slate-400">
                3 · Single-Agent System
              </span>
              <p className="mt-1 text-sm font-semibold text-slate-900">Self-Validation Only</p>
              <p className="mt-2 font-mono text-2xl font-bold text-blue-700">
                {Math.round((metrics.single_agent_grounding_rate || 0) * 100)}% grounded
              </p>
              <p className="mt-1 text-xs text-slate-500">
                Caught {Math.round((metrics.single_agent_caught_rate || 0) * 100)}% internally (no external search)
              </p>
            </div>

            <div className="rounded-2xl border border-indigo-200 bg-indigo-50/40 p-4">
              <span className="font-mono text-[11px] font-semibold uppercase text-indigo-700">
                4 · Proposed EGRAV
              </span>
              <p className="mt-1 text-sm font-semibold text-slate-900">
                Adversarial Validation
              </p>
              <p className="mt-2 font-mono text-2xl font-bold text-emerald-700">
                {Math.round((metrics.egrav_grounding_rate || 0) * 100)}% grounded
              </p>
              <p className="mt-1 text-xs text-indigo-900">
                Caught {metrics.egrav_flagged_already_or_partially_addressed || 0} /{" "}
                {metrics.egrav_total_validated || 0} addressed via disjoint search
              </p>
            </div>
          </div>

          {/* 4-Column Comparison */}
          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-rose-700">
                <ShieldAlert className="h-4 w-4" />
                Basic LLM
              </h4>
              <div className="mt-3 space-y-2.5">
                {ablation.basic_llm_gaps.map((g, i) => (
                  <div key={i} className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <p className="text-xs font-semibold text-slate-900">{g.title}</p>
                    <p className="mt-1 text-xs text-slate-600">{g.description}</p>
                    <span className="mt-2 inline-block rounded bg-rose-100 px-1.5 py-0.5 font-mono text-[10px] text-rose-800">
                      0 citations · {g.self_assessed_status || "Unverified"}
                    </span>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-amber-700">
                <BarChart3 className="h-4 w-4" />
                RAG + LLM
              </h4>
              <div className="mt-3 space-y-2.5">
                {ablation.rag_only_gaps.map((g, i) => (
                  <div key={i} className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <p className="text-xs font-semibold text-slate-900">{g.title}</p>
                    <p className="mt-1 text-xs text-slate-600">{g.description}</p>
                    <div className="mt-2 flex flex-wrap gap-1">
                      {g.grounded_citations.length ? (
                        g.grounded_citations.map((c) => (
                          <span
                            key={c}
                            className="rounded bg-amber-100 px-1.5 py-0.5 font-mono text-[10px] text-amber-900"
                          >
                            {c}
                          </span>
                        ))
                      ) : (
                        <span className="font-mono text-[10px] text-slate-400">No passage IDs</span>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-blue-700">
                <User className="h-4 w-4" />
                Single-Agent System
              </h4>
              <div className="mt-3 space-y-2.5">
                {(ablation.single_agent_gaps || []).map((g, i) => (
                  <div key={i} className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    {g.self_assessed_status && (
                      <span className="mb-1 inline-block rounded bg-blue-100 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-blue-800">
                        {g.self_assessed_status}
                      </span>
                    )}
                    <p className="text-xs font-semibold text-slate-900">{g.title}</p>
                    <p className="mt-1 text-xs text-slate-600">{g.description}</p>
                    <div className="mt-2 flex flex-wrap gap-1">
                      {g.grounded_citations.map((c) => (
                        <span
                          key={c}
                          className="rounded bg-slate-200 px-1.5 py-0.5 font-mono text-[10px] text-slate-700"
                        >
                          {c}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-indigo-200 bg-white p-4">
              <h4 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-indigo-700">
                <CheckCircle2 className="h-4 w-4" />
                Proposed EGRAV
              </h4>
              <div className="mt-3 space-y-2.5">
                {report.validated_gaps.map((g) => (
                  <div key={g.gap_id} className="rounded-xl border border-slate-200 bg-slate-50 p-3">
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span className="font-mono text-[11px] font-semibold text-slate-500">
                        {g.gap_id}
                      </span>
                      <StatusBadge status={g.status} />
                    </div>
                    <p className="mt-1.5 text-xs font-semibold text-slate-900">{g.title}</p>
                    <p className="mt-1 font-mono text-[10px] text-slate-500">
                      {g.adversarial_papers_checked} disjoint papers ·{" "}
                      {g.evidence_passage_ids.length} passages
                    </p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </>
      )}

      {/* Human Evaluation & Benchmark Export (Section 9 & 10) */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Human-Reviewed Benchmark &amp; 5-Metric Evaluation Harness
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Annotate ground-truth validation labels and relevant retrieval IDs to compute
              Precision@K, Recall@K, Macro-F1, False Novelty Claim Rate, Evidence Grounding, and
              Human Agreement (Cohen&apos;s &kappa;).
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              onClick={handleExportBenchmark}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" />
              Export Benchmark (.JSON)
            </button>
            <button
              onClick={handleComputeEval}
              disabled={evaluating || report.validated_gaps.length === 0}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-900 px-3.5 py-2 text-xs font-semibold text-white hover:bg-slate-800 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {evaluating ? "Computing..." : "Compute All 5 Metrics"}
            </button>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-3 rounded-xl border border-slate-200 bg-slate-50 p-3 text-xs">
          <span className="font-semibold text-slate-700">
            Human-Marked Relevant Paper IDs (for Precision@5 / Recall@5):
          </span>
          <input
            type="text"
            value={relevantIdsInput}
            onChange={(e) => setRelevantIdsInput(e.target.value)}
            placeholder="P1, P2, P3"
            className="w-48 rounded-lg border border-slate-300 bg-white px-2.5 py-1 font-mono text-xs"
          />
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="min-w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-200 bg-slate-50 text-slate-600">
                <th className="p-2.5 font-semibold">Gap</th>
                <th className="p-2.5 font-semibold">EGRAV Predicted Status</th>
                <th className="p-2.5 font-semibold">Human Ground Truth</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {report.validated_gaps.map((g) => (
                <tr key={g.gap_id}>
                  <td className="p-2.5 font-medium text-slate-900">
                    <span className="mr-1.5 font-mono text-slate-500">{g.gap_id}</span>
                    {g.title}
                  </td>
                  <td className="p-2.5">
                    <StatusBadge status={g.status} />
                  </td>
                  <td className="p-2.5">
                    <select
                      value={humanLabels[g.gap_id] || g.status}
                      onChange={(e) =>
                        setHumanLabels((prev) => ({
                          ...prev,
                          [g.gap_id]: e.target.value as ValidationStatus,
                        }))
                      }
                      className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs text-slate-800"
                    >
                      <option value="Already Addressed">Already Addressed</option>
                      <option value="Partially Addressed">Partially Addressed</option>
                      <option value="Potentially Unexplored">Potentially Unexplored</option>
                      <option value="Insufficient Evidence">Insufficient Evidence</option>
                    </select>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {evalResult && (
          <div className="mt-4 grid grid-cols-2 gap-3 rounded-xl border border-emerald-200 bg-emerald-50/60 p-4 sm:grid-cols-3 lg:grid-cols-6">
            <div>
              <p className="text-[10px] font-semibold uppercase text-emerald-800">
                Human Agreement
              </p>
              <p className="font-mono text-lg font-bold text-emerald-950">
                {(evalResult.human_agreement * 100).toFixed(1)}%
              </p>
              <p className="font-mono text-[10px] text-emerald-700">
                &kappa; = {evalResult.cohens_kappa.toFixed(2)}
              </p>
            </div>
            <div>
              <p className="text-[10px] font-semibold uppercase text-emerald-800">Macro-F1</p>
              <p className="font-mono text-lg font-bold text-emerald-950">
                {(evalResult.macro_f1 * 100).toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-[10px] font-semibold uppercase text-emerald-800">
                False Novelty Rate
              </p>
              <p className="font-mono text-lg font-bold text-rose-700">
                {(evalResult.false_novelty_claim_rate * 100).toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-[10px] font-semibold uppercase text-emerald-800">
                Grounding Accuracy
              </p>
              <p className="font-mono text-lg font-bold text-emerald-950">
                {(evalResult.evidence_grounding_rate * 100).toFixed(1)}%
              </p>
            </div>
            {evalResult.retrieval && (
              <>
                <div>
                  <p className="text-[10px] font-semibold uppercase text-emerald-800">
                    Precision@5
                  </p>
                  <p className="font-mono text-lg font-bold text-emerald-950">
                    {((evalResult.retrieval["precision@5"] ?? 0) * 100).toFixed(1)}%
                  </p>
                </div>
                <div>
                  <p className="text-[10px] font-semibold uppercase text-emerald-800">
                    Recall@5 / MRR
                  </p>
                  <p className="font-mono text-lg font-bold text-emerald-950">
                    {((evalResult.retrieval["recall@5"] ?? 0) * 100).toFixed(0)}% /{" "}
                    {(evalResult.retrieval.mrr ?? 0).toFixed(2)}
                  </p>
                </div>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
