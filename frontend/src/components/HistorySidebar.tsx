import React from "react";
import { Clock, Trash2 } from "lucide-react";
import { RunSummary } from "../types";

interface Props {
  runs: RunSummary[];
  activeRunId?: string;
  onSelectRun: (runId: string) => void;
  onDeleteRun: (runId: string) => void;
}

export const HistorySidebar: React.FC<Props> = ({
  runs,
  activeRunId,
  onSelectRun,
  onDeleteRun,
}) => {
  return (
    <aside className="no-print w-full shrink-0 space-y-3 lg:w-72">
      <div className="rounded-2xl border border-slate-200 bg-white p-4 shadow-xs">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-500">
            <Clock className="h-3.5 w-3.5" />
            Saved Research Runs
          </h2>
          <span className="rounded-full bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-600">
            {runs.length}
          </span>
        </div>

        {runs.length === 0 ? (
          <p className="py-4 text-xs text-slate-400">
            No saved runs yet. Enter a topic above to launch EGRAV.
          </p>
        ) : (
          <div className="max-h-[540px] space-y-2 overflow-y-auto pr-1">
            {runs.map((run) => {
              const active = run.run_id === activeRunId;
              return (
                <div
                  key={run.run_id}
                  className={`group flex items-start justify-between gap-2 rounded-xl border p-3 transition ${
                    active
                      ? "border-blue-600 bg-blue-50/60"
                      : "border-slate-200 bg-slate-50/50 hover:border-slate-300"
                  }`}
                >
                  <button
                    onClick={() => onSelectRun(run.run_id)}
                    className="min-w-0 flex-1 text-left"
                  >
                    <p className="truncate text-xs font-semibold text-slate-900">{run.topic}</p>
                    <p className="mt-1 font-mono text-[10px] text-slate-500">
                      {run.papers_count} papers · {run.gaps_count} gaps
                    </p>
                    <p className="mt-0.5 font-mono text-[10px] text-slate-400">
                      {new Date(run.created_at).toLocaleDateString()} · {run.llm_provider}
                    </p>
                  </button>
                  <button
                    onClick={() => onDeleteRun(run.run_id)}
                    className="rounded p-1 text-slate-400 opacity-0 transition hover:bg-rose-50 hover:text-rose-600 group-hover:opacity-100"
                    title="Delete run"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </aside>
  );
};
