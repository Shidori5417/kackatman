import type {
  AnalysisResult,
  GpuPreset,
  MetaRow,
  Plan,
  PlanInput,
} from "./types";

export type WorkerRequest =
  | { id: number; type: "init" }
  | { id: number; type: "analyzeFile"; file: File }
  | { id: number; type: "analyzeHf"; repo: string; revision: string; path: string }
  | { id: number; type: "sample" }
  | { id: number; type: "plan"; input: PlanInput };

export type WorkerResponse =
  | { id: number; type: "ready"; presets: GpuPreset[]; defaults: PlanInput; version: string }
  | { id: number; type: "progress"; bytesRead: number; requests: number }
  | { id: number; type: "analysis"; result: AnalysisResult }
  | { id: number; type: "plan"; plan: Plan; command: string }
  | { id: number; type: "error"; message: string };

export type { MetaRow };
