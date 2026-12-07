import { AnalysisRequest, EGRAVReport, HealthResponse, RunSummary } from "./types";

function resolveApiBase(): string {
  const raw = (import.meta.env.VITE_API_BASE_URL || "").trim().replace(/\/$/, "");
  if (!raw) return "";
  if (raw.startsWith("http://") || raw.startsWith("https://")) return raw;
  return `https://${raw}`;
}

export const API_BASE = resolveApiBase();

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(apiUrl("/api/health"));
  if (!res.ok) throw new Error("Backend API unreachable");
  return res.json();
}

export async function fetchRuns(): Promise<RunSummary[]> {
  const res = await fetch(apiUrl("/api/runs"));
  if (!res.ok) throw new Error("Failed to load run history");
  const data = await res.json();
  return data.runs || [];
}

export async function fetchRunReport(runId: string): Promise<EGRAVReport> {
  const res = await fetch(apiUrl(`/api/runs/${runId}`));
  if (!res.ok) throw new Error("Report not found");
  return res.json();
}

export async function fetchRunBenchmark(runId: string): Promise<Record<string, unknown>> {
  const res = await fetch(apiUrl(`/api/runs/${runId}/benchmark`));
  if (!res.ok) throw new Error("Failed to export benchmark");
  return res.json();
}

export async function deleteRunReport(runId: string): Promise<void> {
  const res = await fetch(apiUrl(`/api/runs/${runId}`), { method: "DELETE" });
  if (!res.ok) throw new Error("Failed to delete run");
}

export async function evaluateMetrics(payload: {
  samples: Array<{
    gap_claim: string;
    predicted_status: string;
    ground_truth_status: string;
    has_evidence_passage: boolean;
  }>;
  retrieval_relevant_ids?: string[];
  retrieval_ranked_ids?: string[];
  k: number;
}) {
  const res = await fetch(apiUrl("/api/evaluate"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error("Evaluation failed");
  return res.json();
}

export async function streamAnalysis(
  request: AnalysisRequest,
  onEvent: (eventType: string, payload: Record<string, unknown>) => void,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(apiUrl("/api/analyze/stream"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    signal,
  });

  if (!res.ok || !res.body) {
    throw new Error(`Analysis request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const blocks = buffer.split(/\r?\n\r?\n/);
    buffer = blocks.pop() || "";

    for (const block of blocks) {
      if (!block.trim()) continue;
      let eventType = "message";
      const dataLines: string[] = [];

      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataLines.push(line.slice(5).trim());
        }
      }

      if (dataLines.length > 0) {
        try {
          const parsed = JSON.parse(dataLines.join("\n"));
          onEvent(eventType, parsed);
        } catch {
          // Ignore malformed keepalive chunks
        }
      }
    }
  }
}
