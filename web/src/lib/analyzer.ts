// Worker'a promise tabanlı ince bir sarmalayıcı.

import type { WorkerRequest, WorkerResponse } from "./protocol";
import type { AnalysisResult, GpuPreset, Plan, PlanInput } from "./types";

type Distribute<T> = T extends unknown ? Omit<T, "id"> : never;
type Request = Distribute<WorkerRequest>;

interface Pending {
  resolve: (r: WorkerResponse) => void;
  reject: (e: Error) => void;
  onProgress?: (bytesRead: number, requests: number) => void;
}

export class Analyzer {
  private worker: Worker;
  private nextId = 1;
  private pending = new Map<number, Pending>();

  constructor() {
    this.worker = new Worker(new URL("../workers/gguf.worker.ts", import.meta.url), {
      type: "module",
    });
    this.worker.onmessage = (ev: MessageEvent<WorkerResponse>) => {
      const msg = ev.data;
      const p = this.pending.get(msg.id);
      if (!p) return;
      if (msg.type === "progress") {
        p.onProgress?.(msg.bytesRead, msg.requests);
        return;
      }
      this.pending.delete(msg.id);
      if (msg.type === "error") p.reject(new Error(msg.message));
      else p.resolve(msg);
    };
    this.worker.onerror = (ev) => {
      const err = new Error(ev.message || "Worker hatası");
      for (const p of this.pending.values()) p.reject(err);
      this.pending.clear();
    };
  }

  private call(req: Request, onProgress?: Pending["onProgress"]): Promise<WorkerResponse> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress });
      this.worker.postMessage({ ...req, id } as WorkerRequest);
    });
  }

  async init(): Promise<{ presets: GpuPreset[]; defaults: PlanInput; version: string }> {
    const r = await this.call({ type: "init" });
    if (r.type !== "ready") throw new Error("Beklenmeyen yanıt");
    return { presets: r.presets, defaults: r.defaults, version: r.version };
  }

  private async analysis(
    req: Request,
    onProgress?: Pending["onProgress"],
  ): Promise<AnalysisResult> {
    const r = await this.call(req, onProgress);
    if (r.type !== "analysis") throw new Error("Beklenmeyen yanıt");
    return r.result;
  }

  analyzeFile(file: File, onProgress?: Pending["onProgress"]) {
    return this.analysis({ type: "analyzeFile", file }, onProgress);
  }

  analyzeHf(repo: string, revision: string, path: string, onProgress?: Pending["onProgress"]) {
    return this.analysis({ type: "analyzeHf", repo, revision, path }, onProgress);
  }

  analyzeSample() {
    return this.analysis({ type: "sample" });
  }

  async plan(input: PlanInput): Promise<{ plan: Plan; command: string }> {
    const r = await this.call({ type: "plan", input });
    if (r.type !== "plan") throw new Error("Beklenmeyen yanıt");
    return { plan: r.plan, command: r.command };
  }

  terminate() {
    this.worker.terminate();
  }
}
