"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Analyzer } from "@/lib/analyzer";
import type { AnalysisResult, GpuPreset, Plan, PlanInput } from "@/lib/types";
import { formatBytes } from "@/lib/format";
import { LatestRequestGate } from "@/lib/requestOrder";
import { formatPlanQuery, parsePlanQuery } from "@/lib/urlState";
import { Dropzone } from "@/components/Dropzone";
import { LayerChart } from "@/components/LayerChart";
import { Overview } from "@/components/Overview";
import { Planner } from "@/components/Planner";
import { MetadataTable, TensorTable } from "@/components/Tables";
import { Notice } from "@/components/ui";

const DEFAULT_PRESET = "arc-a750-8";

export default function Home() {
  const analyzerRef = useRef<Analyzer | null>(null);
  const gateRef = useRef<LatestRequestGate | null>(null);
  const defaultsRef = useRef<PlanInput | null>(null);
  const defaultPresetRef = useRef(DEFAULT_PRESET);
  const [presets, setPresets] = useState<GpuPreset[]>([]);
  const [presetId, setPresetId] = useState(DEFAULT_PRESET);
  const [input, setInput] = useState<PlanInput | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [plan, setPlan] = useState<Plan | null>(null);
  const [command, setCommand] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [engineError, setEngineError] = useState<string | null>(null);
  const [tab, setTab] = useState<"tensors" | "meta">("tensors");

  useEffect(() => {
    const a = new Analyzer();
    analyzerRef.current = a;
    a.init()
      .then(({ presets, defaults }) => {
        setPresets(presets);
        const p = presets.find((x) => x.id === DEFAULT_PRESET) ?? presets[0];
        const fallbackId = p ? p.id : DEFAULT_PRESET;
        defaultsRef.current = defaults;
        defaultPresetRef.current = fallbackId;
        const initial = parsePlanQuery(window.location.search, presets, defaults, fallbackId);
        setPresetId(initial.presetId);
        setInput(initial.input);
      })
      .catch((e: Error) => setEngineError(`WASM motoru başlatılamadı: ${e.message}`));
    return () => {
      a.terminate();
      analyzerRef.current = null;
    };
  }, []);

  // Seçilen GPU/bağlam/KV ayarlarını paylaşılabilir bağlantı için URL'e yansıt.
  useEffect(() => {
    const defaults = defaultsRef.current;
    if (!input || !defaults) return;
    const nextSearch = formatPlanQuery(presetId, input, defaults, defaultPresetRef.current);
    if (nextSearch === window.location.search) return;
    const nextUrl = `${window.location.pathname}${nextSearch}${window.location.hash}`;
    window.history.replaceState(null, "", nextUrl);
  }, [presetId, input]);

  // Girdi veya model değişince planı yeniden hesapla (WASM'de mikrosaniyeler sürer).
  useEffect(() => {
    const a = analyzerRef.current;
    if (!a || !result || !input) return;
    let cancelled = false;
    a.plan(input)
      .then((r) => {
        if (cancelled) return;
        setPlan(r.plan);
        setCommand(r.command);
      })
      .catch((e: Error) => {
        if (!cancelled) setError(e.message);
      });
    return () => {
      cancelled = true;
    };
  }, [result, input]);

  const run = useCallback(
    async (task: (a: Analyzer, onProgress: (bytes: number, requests: number) => void) => Promise<AnalysisResult>) => {
      const a = analyzerRef.current;
      if (!a) return;
      gateRef.current ??= new LatestRequestGate();
      await gateRef.current.run(
        (isCurrent) =>
          task(a, (bytes, requests) => {
            if (isCurrent()) {
              setProgress(`Başlık okunuyor… ${formatBytes(bytes)} (${requests} okuma)`);
            }
          }),
        {
          onStart: () => {
            setBusy(true);
            setError(null);
            setProgress("Başlık okunuyor…");
          },
          onSuccess: (r) => {
            setPlan(null);
            setCommand(null);
            setResult(r);
          },
          onError: (e) => {
            setResult(null);
            setPlan(null);
            setCommand(null);
            setError(e instanceof Error ? e.message : String(e));
          },
          onFinish: () => {
            setBusy(false);
            setProgress(null);
          },
        },
      );
    },
    [],
  );

  const patchInput = (patch: Partial<PlanInput>) => setInput((cur) => (cur ? { ...cur, ...patch } : cur));

  function onPreset(id: string) {
    setPresetId(id);
    const p = presets.find((x) => x.id === id);
    if (p) patchInput({ vram_mib: p.vram_mib });
  }

  return (
    <div className="mx-auto flex w-full max-w-6xl flex-1 flex-col gap-4 px-4 py-6 sm:px-6 sm:py-10">
      <header className="flex flex-col gap-1">
        <h1 className="text-3xl font-bold tracking-tight">
          Kaç<span className="text-accent">Katman</span>
        </h1>
        <p className="text-lg text-muted">Bu model benim GPU&apos;ma sığar mı?</p>
        <p className="text-sm text-muted">
          GGUF başlığı tarayıcında WebAssembly ile çözülür. <b className="text-fg">Dosya hiçbir sunucuya yüklenmez.</b>
        </p>
      </header>

      {engineError ? <Notice kind="bad">{engineError}</Notice> : null}

      <Dropzone
        busy={busy || !input}
        onFile={(f) => run((a, onProgress) => a.analyzeFile(f, onProgress))}
        onSample={() => run((a) => a.analyzeSample())}
        onHf={(repo, rev, path) => run((a, onProgress) => a.analyzeHf(repo, rev, path, onProgress))}
      />

      {busy ? <Notice kind="info">{progress}</Notice> : null}
      {error ? <Notice kind="bad">{error}</Notice> : null}

      {result && input ? (
        <>
          {result.source === "sample" ? (
            <Notice kind="info">
              Bu bir <b>sentetik örnek</b>: Llama-3 8B boyutlarında, kodla üretilmiş bir başlık. Gerçek bir modelin sonucu değildir.
            </Notice>
          ) : null}
          <Overview result={result} />
          <Planner
            presets={presets}
            presetId={presetId}
            onPreset={onPreset}
            input={input}
            onInput={patchInput}
            plan={plan}
            command={command}
            summary={result.summary}
          />
          {plan ? <LayerChart plan={plan} /> : null}
          <div className="flex gap-1" role="tablist">
            {(
              [
                ["tensors", "Tensörler"],
                ["meta", "Üstveri"],
              ] as const
            ).map(([k, label]) => (
              <button
                key={k}
                role="tab"
                aria-selected={tab === k}
                onClick={() => setTab(k)}
                className={`rounded-md px-3 py-1.5 text-sm font-medium ${tab === k ? "bg-accent text-accentfg" : "text-muted hover:text-fg"}`}
              >
                {label}
              </button>
            ))}
          </div>
          {tab === "tensors" ? <TensorTable tensors={result.tensors} /> : <MetadataTable rows={result.metadata} />}
        </>
      ) : null}

      <footer className="mt-6 border-t border-line pt-4 text-xs text-muted">
        KaçKatman, llama.cpp&apos;nin katman offload kurallarını (çıkış katmanı + <code className="font-mono">n_layer</code>{" "}
        blok = <code className="font-mono">n_layer + 1</code>) ve GGUF v2/v3 biçimini uygular. Sonuçlar tahmindir.
      </footer>
    </div>
  );
}
