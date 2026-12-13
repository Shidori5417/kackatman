import type { Plan } from "@/lib/types";
import { formatMib } from "@/lib/format";
import { Card } from "./ui";

export function LayerChart({ plan }: { plan: Plan }) {
  const layers = plan.layers;
  if (layers.length === 0) return null;
  const max = Math.max(...layers.map((l) => l.total_mib), 1);
  return (
    <Card title="Katman başına bellek dökümü">
      <p className="mb-3 text-sm text-muted">
        Her sütun bir blok (soldan sağa: 0 → {layers.length - 1}). Parlak renk GPU&apos;ya alınan bloklar; llama.cpp son
        blokları GPU&apos;ya verir. Alt kısım ağırlık, üst kısım KV önbelleği.
      </p>
      <div className="flex h-40 items-end gap-px" role="img" aria-label="Katman başına bellek">
        {layers.map((l) => {
          const h = (l.total_mib / max) * 100;
          const wPct = l.total_mib > 0 ? (l.weights_mib / l.total_mib) * 100 : 0;
          return (
            <div
              key={l.index}
              className="flex min-w-[3px] flex-1 flex-col-reverse overflow-hidden rounded-sm"
              style={{ height: `${h}%` }}
              title={`Blok ${l.index} — ${l.on_gpu ? "GPU" : "CPU"}\nAğırlık: ${formatMib(l.weights_mib)}\nKV: ${formatMib(l.kv_mib)}`}
            >
              <div style={{ height: `${wPct}%`, background: l.on_gpu ? "var(--c-weights)" : "var(--c-cpu)" }} />
              <div
                style={{ height: `${100 - wPct}%`, background: l.on_gpu ? "var(--c-kv)" : "var(--c-cpu)", opacity: l.on_gpu ? 1 : 0.55 }}
              />
            </div>
          );
        })}
      </div>
      <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
        <Legend color="var(--c-weights)" label="GPU ağırlık" />
        <Legend color="var(--c-kv)" label="GPU KV" />
        <Legend color="var(--c-cpu)" label="CPU / RAM" />
      </div>
    </Card>
  );
}

export function Legend({ color, label }: { color: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: color }} />
      {label}
    </span>
  );
}
