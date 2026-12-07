import React from "react";
import { Check, Loader2, Sparkles, Terminal } from "lucide-react";
import { AgentStepState, StreamLogItem } from "../types";

interface Props {
  steps: AgentStepState[];
  logs: StreamLogItem[];
  isRunning: boolean;
}

export const PipelineProgress: React.FC<Props> = ({ steps, logs, isRunning }) => {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
      <div className="mb-4 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-blue-700" />
          <h3 className="text-sm font-semibold text-slate-900">
            LangGraph Multi-Agent Orchestration Pipeline
          </h3>
        </div>
        {isRunning && (
          <span className="inline-flex items-center gap-1.5 rounded-full bg-blue-50 px-2.5 py-1 text-xs font-medium text-blue-700">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            Executing Live Agents
          </span>
        )}
      </div>

      <div className="grid grid-cols-2 gap-2.5 md:grid-cols-3 lg:grid-cols-6">
        {steps.map((step, idx) => {
          const active = step.status === "running";
          const done = step.status === "completed";
          const isValidator = step.id === "gap_validator";

          return (
            <div
              key={step.id}
              className={`relative rounded-xl border p-3 transition-all ${
                active
                  ? "border-blue-500 bg-blue-50/70 ring-2 ring-blue-100"
                  : done
                  ? "border-emerald-200 bg-emerald-50/40"
                  : isValidator
                  ? "border-indigo-200 bg-indigo-50/30"
                  : "border-slate-200 bg-slate-50/50"
              }`}
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-[11px] font-semibold text-slate-500">
                  AGENT {idx + 1}
                </span>
                {active ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-600" />
                ) : done ? (
                  <Check className="h-3.5 w-3.5 text-emerald-600" />
                ) : null}
              </div>
              <p className="mt-1 text-xs font-semibold text-slate-900">{step.shortLabel}</p>
              {isValidator && (
                <span className="mt-1 inline-block rounded bg-indigo-100 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-800">
                  Core Optimisation
                </span>
              )}
              {step.duration_s !== undefined && (
                <p className="mt-1 font-mono text-[11px] text-slate-500">{step.duration_s}s</p>
              )}
            </div>
          );
        })}
      </div>

      {logs.length > 0 && (
        <div className="mt-4 rounded-xl border border-slate-200 bg-slate-950 p-3 text-xs text-slate-200">
          <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
            <Terminal className="h-3.5 w-3.5" />
            Live Agent Telemetry
          </div>
          <div className="max-h-36 space-y-1 overflow-y-auto font-mono text-[11px]">
            {logs.map((item, i) => (
              <div key={i} className="flex gap-2">
                <span className="shrink-0 text-slate-500">{item.ts}</span>
                <span className="shrink-0 text-blue-400">[{item.agent}]</span>
                <span className="text-slate-200">{item.message}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
