/// <reference lib="webworker" />
// WASM'i Web Worker içinde çalıştırır: ana iş parçacığı hiç bloke olmaz ve dosya
// yalnızca `Blob.slice` ile başlık kadar okunur.

import init, {
  GgufSession,
  default_plan_input_json,
  gpu_presets_json,
  sample_gguf_file_size,
  sample_gguf_header,
  version,
} from "../wasm/kackatman_wasm";
import { openHfReader, type RangeReader } from "../lib/hf";
import type { WorkerRequest, WorkerResponse } from "../lib/protocol";
import type { AnalysisResult, MetaRow, ModelSummary, PlanInput, TensorInfo } from "../lib/types";

const MIB = 1024 * 1024;
const MAX_CHUNK = 8 * MIB;

const ctx = self as unknown as {
  postMessage(msg: WorkerResponse): void;
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
};

let ready: Promise<unknown> | null = null;
let session: GgufSession | null = null;
let modelPath = "model.gguf";
let analysisGen = 0;
let activeAbort: AbortController | null = null;

function ensureReady() {
  ready ??= init();
  return ready;
}

class SupersededError extends Error {
  constructor() {
    super("Analiz daha yeni bir istek tarafından iptal edildi.");
  }
}

interface Reader extends RangeReader {
  kind: "file" | "huggingface" | "sample";
}

/** Ayrıştırıcı sürücüsü: ihtiyaç duyulan aralıkları okuyup `advance`'a besler. */
async function drive(
  id: number,
  gen: number,
  reader: Reader,
  baseChunk: number,
): Promise<{ s: GgufSession; bytesRead: number; requests: number }> {
  const s = new GgufSession(reader.size);
  let start = 0;
  let win: Uint8Array = new Uint8Array(0);
  let bytesRead = 0;
  let requests = 0;
  let chunk = baseChunk;
  try {
    for (;;) {
      if (gen !== analysisGen) throw new SupersededError();
      const r = JSON.parse(s.advance(start, win)) as
        | { status: "done" }
        | { status: "need"; offset: number; len: number };
      if (r.status === "done") break;
      const want = Math.min(reader.size - r.offset, Math.max(r.len, chunk));
      win = await reader.read(r.offset, want);
      if (gen !== analysisGen) throw new SupersededError();
      if (win.length < r.len) throw new Error("Beklenenden kısa veri okundu; dosya okunamıyor.");
      start = r.offset;
      bytesRead += win.length;
      requests += 1;
      chunk = Math.min(chunk * 2, MAX_CHUNK);
      ctx.postMessage({ id, type: "progress", bytesRead, requests });
    }
    return { s, bytesRead, requests };
  } catch (e) {
    s.free();
    throw e;
  }
}

async function finish(
  id: number,
  gen: number,
  reader: Reader,
  baseChunk: number,
  path: string,
  t0: number,
): Promise<void> {
  const { s, bytesRead, requests } = await drive(id, gen, reader, baseChunk);
  if (gen !== analysisGen) {
    s.free();
    throw new SupersededError();
  }
  session?.free();
  session = s;
  modelPath = path;
  const result: AnalysisResult = {
    summary: JSON.parse(s.summary_json()) as ModelSummary,
    tensors: JSON.parse(s.tensors_json()) as TensorInfo[],
    metadata: JSON.parse(s.metadata_json()) as MetaRow[],
    stats: { bytesRead, requests, ms: performance.now() - t0 },
    modelPath: path,
    source: reader.kind,
  };
  ctx.postMessage({ id, type: "analysis", result });
}

ctx.onmessage = async (ev) => {
  const msg = ev.data;
  const isAnalysis = msg.type === "analyzeFile" || msg.type === "analyzeHf" || msg.type === "sample";
  let gen = 0;
  let controller: AbortController | null = null;
  if (isAnalysis) {
    // Yeni analiz geldiğinde eskisini hemen geçersiz kıl ve ağ isteğini iptal et.
    gen = ++analysisGen;
    activeAbort?.abort();
    controller = new AbortController();
    activeAbort = controller;
  }
  try {
    await ensureReady();
    if (isAnalysis && gen !== analysisGen) {
      throw new SupersededError();
    }
    switch (msg.type) {
      case "init": {
        ctx.postMessage({
          id: msg.id,
          type: "ready",
          presets: JSON.parse(gpu_presets_json()),
          defaults: JSON.parse(default_plan_input_json()) as PlanInput,
          version: version(),
        });
        break;
      }
      case "analyzeFile": {
        const t0 = performance.now();
        const file = msg.file;
        const reader: Reader = {
          kind: "file",
          size: file.size,
          read: async (offset, len) =>
            new Uint8Array(await file.slice(offset, offset + len).arrayBuffer()),
        };
        await finish(msg.id, gen, reader, MIB, file.name, t0);
        break;
      }
      case "analyzeHf": {
        const t0 = performance.now();
        const hf = await openHfReader(
          { repo: msg.repo, revision: msg.revision, path: msg.path },
          2 * MIB,
          controller?.signal,
        );
        if (gen !== analysisGen) throw new SupersededError();
        const name = msg.path.split("/").pop() ?? msg.path;
        await finish(msg.id, gen, { ...hf, kind: "huggingface" }, 2 * MIB, name, t0);
        break;
      }
      case "sample": {
        const t0 = performance.now();
        const bytes = sample_gguf_header();
        const size = sample_gguf_file_size();
        const reader: Reader = {
          kind: "sample",
          size,
          // Örnek: yalnızca başlık bellekte var; veri bölgesi hiç istenmez.
          read: async (offset, len) => bytes.slice(offset, Math.min(offset + len, bytes.length)),
        };
        await finish(msg.id, gen, reader, MIB, "ornek-llama-8b-q4_k_m.gguf", t0);
        break;
      }
      case "plan": {
        if (!session) throw new Error("Önce bir GGUF dosyası çözümleyin.");
        const out = JSON.parse(session.plan_json(JSON.stringify(msg.input), modelPath)) as {
          plan: import("../lib/types").Plan;
          command: string;
        };
        ctx.postMessage({ id: msg.id, type: "plan", plan: out.plan, command: out.command });
        break;
      }
    }
  } catch (e) {
    const message = e instanceof Error ? e.message : String(e);
    ctx.postMessage({ id: msg.id, type: "error", message });
  } finally {
    if (controller && activeAbort === controller) {
      activeAbort = null;
    }
  }
};
