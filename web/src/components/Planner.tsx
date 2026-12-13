"use client";

import { useState } from "react";
import type { FitStatus, GpuPreset, KvType, ModelSummary, Plan, PlanInput } from "@/lib/types";
import { formatCtx, formatMib } from "@/lib/format";
import { Legend } from "./LayerChart";
import { Card, Notice } from "./ui";

const CTX_CHOICES = [2048, 4096, 8192, 16384, 32768, 65536, 131072];
const KV_LABEL: Record<KvType, string> = {
  f16: "f16 (varsayılan)",
  q8_0: "q8_0 (yarı boyut)",
  q4_0: "q4_0 (~%28 boyut)",
};
const CUSTOM = "custom";

interface Props {
  presets: GpuPreset[];
  presetId: string;
  onPreset: (id: string) => void;
  input: PlanInput;
  onInput: (patch: Partial<PlanInput>) => void;
  plan: Plan | null;
  command: string | null;
  summary: ModelSummary;
}

const STATUS: Record<FitStatus, { label: string; cls: string }> = {
  full: { label: "Tam offload", cls: "bg-goodbg text-good" },
  partial: { label: "Kısmi offload", cls: "bg-warnbg text-warn" },
  cpu_only: { label: "GPU'ya sığmıyor", cls: "bg-badbg text-bad" },
  unknown: { label: "Plan yapılamadı", cls: "bg-panel2 text-muted" },
};

export function Planner({ presets, presetId, onPreset, input, onInput, plan, command, summary }: Props) {
  const [copied, setCopied] = useState(false);
  const vendors = [...new Set(presets.map((p) => p.vendor))];

  async function copy() {
    if (!command) return;
    try {
      await navigator.clipboard.writeText(command);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = command;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  const fieldCls = "rounded-md border border-line bg-bg px-3 py-2 text-sm";
  const quantKv = input.kv_type !== "f16";

  return (
    <Card title="GPU planlayıcı">
      <div className="grid gap-5 lg:grid-cols-[minmax(0,20rem)_minmax(0,1fr)]">
        <div className="grid content-start gap-4">
          <label className="grid gap-1 text-sm">
            GPU
            <select value={presetId} onChange={(e) => onPreset(e.target.value)} className={fieldCls}>
              {vendors.map((v) => (
                <optgroup key={v} label={v}>
                  {presets
                    .filter((p) => p.vendor === v)
                    .map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                </optgroup>
              ))}
              <option value={CUSTOM}>Özel değer…</option>
            </select>
          </label>

          {presetId === CUSTOM ? (
            <label className="grid gap-1 text-sm">
              VRAM (GB)
              <input
                type="number"
                min={1}
                max={512}
                step={0.5}
                value={Number((input.vram_mib / 1024).toFixed(2))}
                onChange={(e) => {
                  const gb = Number(e.target.value);
                  if (Number.isFinite(gb) && gb > 0) onInput({ vram_mib: Math.round(gb * 1024) });
                }}
                className={fieldCls}
              />
            </label>
          ) : null}

          <div className="grid gap-1 text-sm">
            <label htmlFor="ctx">Bağlam uzunluğu (--ctx-size)</label>
            <div className="flex flex-wrap gap-1.5">
              {CTX_CHOICES.map((c) => (
                <button
                  key={c}
                  onClick={() => onInput({ ctx: c })}
                  aria-pressed={input.ctx === c}
                  className={`rounded-md border px-2.5 py-1 text-xs font-medium ${
                    input.ctx === c ? "border-accent bg-accent text-accentfg" : "border-line text-muted hover:text-fg"
                  }`}
                >
                  {formatCtx(c)}
                </button>
              ))}
            </div>
            <input
              id="ctx"
              type="number"
              min={256}
              step={256}
              value={input.ctx}
              onChange={(e) => {
                const n = Math.round(Number(e.target.value));
                if (Number.isFinite(n) && n >= 1) onInput({ ctx: Math.min(n, 4_194_304) });
              }}
              className={fieldCls}
            />
            {summary.context_length ? (
              <span className="text-xs text-muted">Modelin eğitim bağlamı: {formatCtx(summary.context_length)}</span>
            ) : null}
          </div>

          <label className="grid gap-1 text-sm">
            KV önbelleği tipi
            <select value={input.kv_type} onChange={(e) => onInput({ kv_type: e.target.value as KvType })} className={fieldCls}>
              {(Object.keys(KV_LABEL) as KvType[]).map((k) => (
                <option key={k} value={k}>
                  {KV_LABEL[k]}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={input.flash_attn || quantKv}
              disabled={quantKv}
              onChange={(e) => onInput({ flash_attn: e.target.checked })}
            />
            Flash attention (--flash-attn on)
            {quantKv ? <span className="text-xs text-muted">(nicemli KV için zorunlu)</span> : null}
          </label>

          <label className="grid gap-1 text-sm">
            Sistem rezervi (MiB)
            <input
              type="number"
              min={0}
              step={64}
              value={input.reserve_mib}
              onChange={(e) => {
                const n = Math.round(Number(e.target.value));
                if (Number.isFinite(n) && n >= 0) onInput({ reserve_mib: n });
              }}
              className={fieldCls}
            />
            <span className="text-xs text-muted">Masaüstü/sürücü için ayrılan VRAM. Ekran çıkışı bu GPU&apos;daysa artırın.</span>
          </label>
        </div>

        <div className="grid min-w-0 content-start gap-4" aria-live="polite">
          {plan ? (
            <>
              <div className="flex flex-wrap items-center gap-3">
                <span className={`rounded-full px-3 py-1 text-sm font-semibold ${STATUS[plan.status].cls}`}>
                  {STATUS[plan.status].label}
                </span>
                {plan.status === "partial" ? (
                  <span className="text-sm text-muted">
                    {plan.gpu_blocks} / {summary.block_count} blok GPU&apos;da
                  </span>
                ) : null}
                {plan.status === "full" ? (
                  <span className="text-sm text-muted">
                    {summary.block_count} blok + çıkış katmanı = {plan.max_ngl} katman
                  </span>
                ) : null}
              </div>

              <div>
                <div className="text-xs text-muted">Önerilen</div>
                <div className="font-mono text-3xl font-bold">
                  --n-gpu-layers <span className="text-accent">{plan.recommended_ngl}</span>
                </div>
                {plan.status !== "unknown" && plan.conservative_ngl !== plan.recommended_ngl ? (
                  <div className="text-sm text-muted">
                    OOM alırsan (%{plan.error_margin_pct.toFixed(0)} pay): <code className="font-mono">{plan.conservative_ngl}</code>
                  </div>
                ) : null}
              </div>

              {command ? (
                <div className="rounded-lg border border-line bg-bg">
                  <div className="flex items-center justify-between border-b border-line px-3 py-1.5 text-xs text-muted">
                    <span>llama-server komutu</span>
                    <button onClick={copy} className="rounded-md border border-line px-2 py-0.5 hover:text-fg">
                      {copied ? "Kopyalandı ✓" : "Kopyala"}
                    </button>
                  </div>
                  <pre className="overflow-x-auto p-3 font-mono text-sm whitespace-pre-wrap break-all">{command}</pre>
                </div>
              ) : null}

              <MemoryBar plan={plan} />

              <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm sm:grid-cols-3">
                <Row k="Ağırlıklar (GPU)" v={formatMib(plan.weights_gpu_mib)} />
                <Row k="KV önbelleği (GPU)" v={formatMib(plan.kv_gpu_mib)} />
                <Row k="Hesaplama tamponu*" v={formatMib(plan.compute_mib)} />
                <Row k="Çıkış katmanı" v={formatMib(plan.head_mib + plan.other_mib)} />
                <Row k="GPU toplam" v={formatMib(plan.total_gpu_mib)} />
                <Row k="Kalan" v={formatMib(plan.free_mib)} />
                <Row k="RAM: ağırlık" v={formatMib(plan.ram_weights_mib)} />
                <Row k="RAM: KV" v={formatMib(plan.ram_kv_mib)} />
                {plan.max_ctx_full_offload ? (
                  <Row k="Tam offload için en çok ctx" v={formatCtx(plan.max_ctx_full_offload)} />
                ) : null}
              </dl>

              <div className="grid gap-2">
                {plan.warnings.map((w) => (
                  <Notice key={w} kind="warn">
                    {w}
                  </Notice>
                ))}
                <Notice kind="info">
                  <b className="text-fg">Hata payı uyarısı:</b> Bu bir tahmindir; gerçek VRAM kullanımı sürücüye, backend&apos;e
                  (CUDA / Vulkan / SYCL), llama.cpp sürümüne ve <code className="font-mono">--ubatch-size</code> değerine göre
                  yaklaşık ±%{plan.error_margin_pct.toFixed(0)} sapabilir. *Hesaplama tamponu ve backend ek yükü sezgiseldir; ağırlık
                  ve KV boyutları ise dosya başlığından hesaplanır. Sınıra yakın sonuçlarda bir kademe düşük{" "}
                  <code className="font-mono">--n-gpu-layers</code> deneyin.
                </Notice>
              </div>
            </>
          ) : (
            <p className="text-sm text-muted">Hesaplanıyor…</p>
          )}
        </div>
      </div>
    </Card>
  );
}

function Row({ k, v }: { k: string; v: string }) {
  return (
    <div className="flex items-baseline justify-between gap-2 border-b border-line py-1">
      <dt className="text-muted">{k}</dt>
      <dd className="font-mono tabular-nums">{v}</dd>
    </div>
  );
}

function MemoryBar({ plan }: { plan: Plan }) {
  const total = plan.input.vram_mib;
  const reserve = Math.min(plan.input.reserve_mib, total);
  const seg = (mib: number) => `${Math.max(0, (mib / total) * 100)}%`;
  const used = plan.total_gpu_mib;
  return (
    <div>
      <div className="mb-1 flex justify-between text-xs text-muted">
        <span>VRAM kullanımı</span>
        <span>
          {formatMib(used)} / {formatMib(total)} (rezerv {formatMib(reserve)})
        </span>
      </div>
      <div className="flex h-5 w-full overflow-hidden rounded-md bg-panel2" role="img" aria-label="VRAM dağılımı">
        <div style={{ width: seg(plan.weights_gpu_mib), background: "var(--c-weights)" }} title="Ağırlıklar" />
        <div style={{ width: seg(plan.kv_gpu_mib), background: "var(--c-kv)" }} title="KV önbelleği" />
        <div style={{ width: seg(plan.compute_mib), background: "var(--c-compute)" }} title="Hesaplama tamponu" />
        <div style={{ width: seg(plan.head_mib + plan.other_mib), background: "var(--c-head)" }} title="Çıkış katmanı" />
        <div className="flex-1" />
        <div className="hatched" style={{ width: seg(reserve) }} title="Sistem rezervi" />
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
        <Legend color="var(--c-weights)" label="Ağırlıklar" />
        <Legend color="var(--c-kv)" label="KV" />
        <Legend color="var(--c-compute)" label="Hesaplama" />
        <Legend color="var(--c-head)" label="Çıkış katmanı" />
        <span className="inline-flex items-center gap-1.5">
          <span className="hatched inline-block h-2.5 w-2.5 rounded-sm border border-line" /> Rezerv
        </span>
      </div>
    </div>
  );
}
