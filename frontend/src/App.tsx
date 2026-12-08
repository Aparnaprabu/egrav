import React, { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  FileText,
  FlaskConical,
  GitCompare,
  LayoutDashboard,
  Play,
  Settings,
  ShieldCheck,
  Square,
} from "lucide-react";
import {
  deleteRunReport,
  fetchHealth,
  fetchRunReport,
  fetchRuns,
  streamAnalysis,
} from "./api";
import { AblationTab } from "./components/AblationTab";
import { ComparisonTab } from "./components/ComparisonTab";
import { ConfigDrawer } from "./components/ConfigDrawer";
import { GapsValidationTab } from "./components/GapsValidationTab";
import { HistorySidebar } from "./components/HistorySidebar";
import { OverviewTab } from "./components/OverviewTab";
import { PapersTab } from "./components/PapersTab";
import { PipelineProgress } from "./components/PipelineProgress";
import { ReportTab } from "./components/ReportTab";
import {
  AgentStepState,
  EGRAVReport,
  HealthResponse,
  LLMConfig,
  RunSummary,
  StreamLogItem,
} from "./types";

const INITIAL_STEPS: AgentStepState[] = [
  { id: "discovery", label: "Agent 1: Literature Discovery", shortLabel: "Discovery", status: "idle" },
  { id: "analysis", label: "Agent 2: Paper Analysis", shortLabel: "Paper Analysis", status: "idle" },
  { id: "comparative", label: "Agent 3: Comparative Analysis", shortLabel: "Comparison", status: "idle" },
  { id: "gap_identifier", label: "Agent 4: Gap Identification", shortLabel: "Gap Proposal", status: "idle" },
  { id: "gap_validator", label: "Agent 5: Adversarial Validation", shortLabel: "Adversarial Check", status: "idle" },
  { id: "reporter", label: "Agent 6: Report Generation", shortLabel: "Report", status: "idle" },
];

const EXAMPLE_TOPICS = [
  "AI-Based Crop Disease Detection",
  "Federated Learning for Medical Imaging under Non-IID Data",
  "Hallucination Mitigation in Clinical LLM Summarization",
  "Zero-Shot Multilingual Named Entity Recognition for Low-Resource Languages",
];

type TabKey = "overview" | "gaps" | "papers" | "comparison" | "ablation" | "report";

export default function App() {
  const [topic, setTopic] = useState("AI-Based Crop Disease Detection");
  const [domainFilter, setDomainFilter] = useState("");
  const [yearFrom, setYearFrom] = useState(2020);
  const [maxPapers, setMaxPapers] = useState(8);
  const [maxGaps, setMaxGaps] = useState(4);
  const [fetchPdfs, setFetchPdfs] = useState(true);
  const [includeAblation, setIncludeAblation] = useState(true);

  const [llmConfig, setLlmConfig] = useState<LLMConfig>(() => {
    try {
      const saved = localStorage.getItem("egrav_llm_config");
      if (saved) {
        const parsed = JSON.parse(saved) as Record<string, unknown>;
        const provider = (parsed.provider as LLMConfig["provider"]) || "openai";
        let model = typeof parsed.model === "string" && parsed.model ? parsed.model : "gpt-4o-mini";
        if (provider === "gemini" && model === "gemini-2.5-flash") {
          model = "gemini-3.5-flash-lite";
        }
        return {
          provider,
          model,
          base_url: typeof parsed.base_url === "string" ? parsed.base_url : "",
          temperature: typeof parsed.temperature === "number" ? parsed.temperature : 0.2,
          fallback_enabled: Boolean(parsed.fallback_enabled),
          fallback_provider:
            typeof parsed.fallback_provider === "string" && parsed.fallback_provider
              ? (parsed.fallback_provider as LLMConfig["fallback_provider"])
              : undefined,
          fallback_model: typeof parsed.fallback_model === "string" ? parsed.fallback_model : undefined,
        };
      }
    } catch {
      // ignore storage errors
    }
    return {
      provider: "openai",
      model: "gpt-4o-mini",
      base_url: "",
      temperature: 0.2,
      fallback_enabled: false,
    };
  });
  const [embeddingMode, setEmbeddingMode] = useState<string>(() => {
    return localStorage.getItem("egrav_embedding_mode") || "tfidf_faiss";
  });

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [runs, setRuns] = useState<RunSummary[]>([]);
  const [report, setReport] = useState<EGRAVReport | null>(null);
  const [activeTab, setActiveTab] = useState<TabKey>("gaps");

  const [isRunning, setIsRunning] = useState(false);
  const [steps, setSteps] = useState<AgentStepState[]>(INITIAL_STEPS);
  const [logs, setLogs] = useState<StreamLogItem[]>([]);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    const safeConfig: LLMConfig = {
      provider: llmConfig.provider,
      model: llmConfig.model,
      base_url: llmConfig.base_url || "",
      temperature: llmConfig.temperature,
      fallback_enabled: Boolean(llmConfig.fallback_enabled),
      fallback_provider: llmConfig.fallback_provider,
      fallback_model: llmConfig.fallback_model,
    };
    localStorage.setItem("egrav_llm_config", JSON.stringify(safeConfig));
  }, [llmConfig]);

  useEffect(() => {
    localStorage.setItem("egrav_embedding_mode", embeddingMode);
  }, [embeddingMode]);

  const loadSidebarAndHealth = async () => {
    try {
      const [h, r] = await Promise.all([fetchHealth(), fetchRuns()]);
      setHealth(h);
      setRuns(r);
    } catch {
      // backend might still be booting
    }
  };

  useEffect(() => {
    loadSidebarAndHealth();
  }, []);

  const appendLog = (agent: string, message: string) => {
    const ts = new Date().toLocaleTimeString([], {
      hour12: false,
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
    setLogs((prev) => [...prev, { ts, agent, message }]);
  };

  const handleRun = async (e?: React.FormEvent) => {
    e?.preventDefault();
    if (!topic.trim() || isRunning) return;

    setError(null);
    setIsRunning(true);
    setSteps(INITIAL_STEPS.map((s) => ({ ...s, status: "idle", duration_s: undefined })));
    setLogs([]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamAnalysis(
        {
          topic: topic.trim(),
          domain_filter: domainFilter.trim() || undefined,
          year_from: yearFrom || undefined,
          max_papers: maxPapers,
          max_gaps: maxGaps,
          fetch_pdfs: fetchPdfs,
          include_ablation: includeAblation,
          embedding_mode: embeddingMode,
          llm_config: llmConfig,
        },
        (eventType, payload) => {
          const agent = String(payload.agent || "system");
          const msg = String(payload.message || "");

          if (eventType === "run_started") {
            appendLog("orchestrator", `Started run #${payload.run_id} for "${payload.topic}"`);
          } else if (eventType === "agent_started") {
            setSteps((prev) =>
              prev.map((s) => (s.id === agent ? { ...s, status: "running", message: msg } : s))
            );
            if (msg) appendLog(agent, msg);
          } else if (
            eventType === "agent_progress" ||
            eventType === "paper_analysis_started" ||
            eventType === "paper_analysis_completed" ||
            eventType === "paper_analysis_failed" ||
            eventType === "retry_triggered" ||
            eventType === "provider_fallback"
          ) {
            if (msg) appendLog(agent, msg);
          } else if (eventType === "agent_completed") {
            const dur =
              typeof payload.duration_s === "number" ? payload.duration_s : undefined;
            setSteps((prev) =>
              prev.map((s) =>
                s.id === agent ? { ...s, status: "completed", duration_s: dur, message: msg } : s
              )
            );
            if (msg) appendLog(agent, `${msg}${dur !== undefined ? ` (${dur}s)` : ""}`);
          } else if (eventType === "run_completed") {
            const finalReport = payload.report as EGRAVReport;
            setReport(finalReport);
            setActiveTab("gaps");
            appendLog(
              "orchestrator",
              finalReport.status === "partial"
                ? `Pipeline finished with PARTIAL paper analyses (${finalReport.failed_papers?.length || 0} failed); saved to history.`
                : "Pipeline completed and saved to history."
            );
            fetchRuns().then(setRuns).catch(() => {});
          } else if (eventType === "run_error") {
            const errMsg = String(payload.error || "Unknown pipeline error");
            setError(errMsg);
            appendLog("error", errMsg);
            if (payload.code === "LLM_NOT_CONFIGURED") {
              setSettingsOpen(true);
            }
          }
        },
        controller.signal
      );
    } catch (err: unknown) {
      if ((err as Error).name !== "AbortError") {
        setError((err as Error).message || "Failed to connect to EGRAV backend.");
      }
    } finally {
      setIsRunning(false);
      abortRef.current = null;
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
    setIsRunning(false);
    appendLog("system", "Analysis cancelled by user.");
  };

  const handleSelectRun = async (runId: string) => {
    setError(null);
    try {
      const loaded = await fetchRunReport(runId);
      setReport(loaded);
      setTopic(loaded.topic);
      setActiveTab("overview");
    } catch (err: unknown) {
      setError((err as Error).message || "Could not load run.");
    }
  };

  const handleDeleteRun = async (runId: string) => {
    await deleteRunReport(runId);
    setRuns((prev) => prev.filter((r) => r.run_id !== runId));
    if (report?.run_id === runId) {
      setReport(null);
    }
  };

  const hasAnyKey =
    llmConfig.provider === "ollama" ||
    Boolean(health?.configured_providers?.[llmConfig.provider]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Top Header */}
      <header className="no-print sticky top-0 z-30 border-b border-slate-200 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-slate-900 font-mono text-sm font-bold text-white">
              EG
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-bold tracking-tight text-slate-900">EGRAV</h1>
                <span className="rounded-full bg-indigo-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-indigo-700">
                  6-Agent LangGraph
                </span>
              </div>
              <p className="text-xs text-slate-500">
                Evidence-Grounded Multi-Agent Framework for Adversarial Research Gap Validation
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <span
              className={`hidden items-center gap-1.5 rounded-full border px-2.5 py-1 font-mono text-[11px] sm:inline-flex ${
                hasAnyKey
                  ? "border-emerald-200 bg-emerald-50 text-emerald-800"
                  : "border-amber-200 bg-amber-50 text-amber-800"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  hasAnyKey ? "bg-emerald-500" : "bg-amber-500"
                }`}
              />
              {llmConfig.provider}/{llmConfig.model}
            </span>
            <button
              onClick={() => {
                loadSidebarAndHealth();
                setSettingsOpen(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <Settings className="h-4 w-4" />
              LLM Settings
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        <div className="flex flex-col gap-6 lg:flex-row">
          <HistorySidebar
            runs={runs}
            activeRunId={report?.run_id}
            onSelectRun={handleSelectRun}
            onDeleteRun={handleDeleteRun}
          />

          <div className="min-w-0 flex-1 space-y-6">
            {/* Research Query Workbench */}
            <form
              onSubmit={handleRun}
              className="no-print rounded-2xl border border-slate-200 bg-white p-5 shadow-xs"
            >
              <label className="block text-xs font-semibold uppercase tracking-wider text-slate-500">
                Research Topic or Research Question
              </label>
              <div className="mt-2 flex flex-col gap-3 sm:flex-row">
                <input
                  type="text"
                  value={topic}
                  onChange={(e) => setTopic(e.target.value)}
                  placeholder="e.g., AI-Based Crop Disease Detection"
                  className="flex-1 rounded-xl border border-slate-300 px-4 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none"
                />
                {isRunning ? (
                  <button
                    type="button"
                    onClick={handleStop}
                    className="inline-flex items-center justify-center gap-2 rounded-xl bg-rose-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-rose-700"
                  >
                    <Square className="h-4 w-4 fill-current" />
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="inline-flex items-center justify-center gap-2 rounded-xl bg-slate-900 px-5 py-2.5 text-sm font-semibold text-white hover:bg-slate-800"
                  >
                    <Play className="h-4 w-4 fill-current" />
                    Identify &amp; Validate Gaps
                  </button>
                )}
              </div>

              {/* Example Topics */}
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                <span className="text-[11px] font-medium text-slate-400">Examples:</span>
                {EXAMPLE_TOPICS.map((ex) => (
                  <button
                    key={ex}
                    type="button"
                    onClick={() => setTopic(ex)}
                    className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-[11px] text-slate-600 hover:border-slate-300 hover:bg-slate-100"
                  >
                    {ex}
                  </button>
                ))}
              </div>

              {/* Parameters */}
              <div className="mt-4 grid grid-cols-2 gap-3 border-t border-slate-100 pt-4 sm:grid-cols-5">
                <div>
                  <label className="block text-[11px] font-medium text-slate-500">
                    Domain Focus (opt.)
                  </label>
                  <input
                    type="text"
                    value={domainFilter}
                    onChange={(e) => setDomainFilter(e.target.value)}
                    placeholder="Computer Vision"
                    className="mt-1 w-full rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-500">Year From</label>
                  <input
                    type="number"
                    value={yearFrom}
                    onChange={(e) => setYearFrom(Number(e.target.value))}
                    className="mt-1 w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-500">
                    Max Papers ({maxPapers})
                  </label>
                  <input
                    type="range"
                    min={3}
                    max={15}
                    value={maxPapers}
                    onChange={(e) => setMaxPapers(Number(e.target.value))}
                    className="mt-2.5 w-full accent-slate-900"
                  />
                </div>
                <div>
                  <label className="block text-[11px] font-medium text-slate-500">
                    Candidate Gaps ({maxGaps})
                  </label>
                  <input
                    type="range"
                    min={2}
                    max={7}
                    value={maxGaps}
                    onChange={(e) => setMaxGaps(Number(e.target.value))}
                    className="mt-2.5 w-full accent-slate-900"
                  />
                </div>
                <div className="flex flex-col justify-center gap-1.5 text-xs text-slate-700">
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={fetchPdfs}
                      onChange={(e) => setFetchPdfs(e.target.checked)}
                      className="rounded accent-slate-900"
                    />
                    Parse Open PDFs
                  </label>
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={includeAblation}
                      onChange={(e) => setIncludeAblation(e.target.checked)}
                      className="rounded accent-slate-900"
                    />
                    Run Ablation Study
                  </label>
                </div>
              </div>
            </form>

            {error && (
              <div className="flex items-start justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-sm text-rose-800">
                <div className="flex items-start gap-2.5">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{error}</span>
                </div>
                <button
                  onClick={() => setSettingsOpen(true)}
                  className="shrink-0 rounded-lg bg-rose-700 px-3 py-1 text-xs font-semibold text-white hover:bg-rose-800"
                >
                  Configure LLM
                </button>
              </div>
            )}

            {(isRunning || logs.length > 0) && (
              <div className="no-print">
                <PipelineProgress steps={steps} logs={logs} isRunning={isRunning} />
              </div>
            )}

            {/* Report Workspace */}
            {report && (
              <div className="space-y-4">
                <div className="no-print flex flex-wrap gap-1.5 rounded-xl border border-slate-200 bg-white p-1.5">
                  {(
                    [
                      { key: "overview", label: "Overview", icon: LayoutDashboard },
                      {
                        key: "gaps",
                        label: `Validated Gaps (${report.validated_gaps.length})`,
                        icon: ShieldCheck,
                      },
                      {
                        key: "papers",
                        label: `Papers & Passages (${report.papers.length})`,
                        icon: BookOpen,
                      },
                      { key: "comparison", label: "Comparative Matrix", icon: GitCompare },
                      { key: "ablation", label: "Ablation & Eval", icon: FlaskConical },
                      { key: "report", label: "Full Report", icon: FileText },
                    ] as const
                  ).map((tab) => {
                    const Icon = tab.icon;
                    const active = activeTab === tab.key;
                    return (
                      <button
                        key={tab.key}
                        onClick={() => setActiveTab(tab.key)}
                        className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-2 text-xs font-semibold transition ${
                          active
                            ? "bg-slate-900 text-white"
                            : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                        }`}
                      >
                        <Icon className="h-3.5 w-3.5" />
                        {tab.label}
                      </button>
                    );
                  })}
                </div>

                {activeTab === "overview" && (
                  <OverviewTab report={report} onSelectGapsTab={() => setActiveTab("gaps")} />
                )}
                {activeTab === "gaps" && <GapsValidationTab report={report} />}
                {activeTab === "papers" && <PapersTab report={report} />}
                {activeTab === "comparison" && <ComparisonTab report={report} />}
                {activeTab === "ablation" && <AblationTab report={report} />}
                {activeTab === "report" && <ReportTab report={report} />}
              </div>
            )}
          </div>
        </div>
      </main>

      <ConfigDrawer
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        llmConfig={llmConfig}
        onChangeLlmConfig={setLlmConfig}
        embeddingMode={embeddingMode}
        onChangeEmbeddingMode={setEmbeddingMode}
        health={health}
        onRefreshHealth={loadSidebarAndHealth}
      />
    </div>
  );
}
