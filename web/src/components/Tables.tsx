"use client";

import { useMemo, useState } from "react";
import type { MetaRow, MetaValue, TensorInfo } from "@/lib/types";
import { formatBytes, formatInt } from "@/lib/format";
import { Card } from "./ui";

const PAGE = 200;

function FilterBox({ value, onChange, placeholder }: { value: string; onChange: (v: string) => void; placeholder: string }) {
  return (
    <input
      value={value}
      onChange={(e) => onChange(e.target.value)}
      placeholder={placeholder}
      aria-label={placeholder}
      className="w-full max-w-xs rounded-md border border-line bg-bg px-3 py-1.5 font-mono text-sm"
      spellCheck={false}
    />
  );
}

export function TensorTable({ tensors }: { tensors: TensorInfo[] }) {
  const [q, setQ] = useState("");
  const [limit, setLimit] = useState(PAGE);
  const rows = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return needle ? tensors.filter((t) => t.name.toLowerCase().includes(needle) || t.type_name.toLowerCase() === needle) : tensors;
  }, [tensors, q]);

  return (
    <Card title={`Tensör tablosu (${formatInt(tensors.length)})`} right={<FilterBox value={q} onChange={(v) => { setQ(v); setLimit(PAGE); }} placeholder="ada veya tipe göre filtrele" />}>
      <div className="max-h-[28rem] overflow-auto">
        <table className="w-full text-left text-sm">
          <thead className="sticky top-0 bg-panel text-xs text-muted">
            <tr>
              <th className="py-1 pr-3 font-medium">Ad</th>
              <th className="py-1 pr-3 font-medium">Şekil</th>
              <th className="py-1 pr-3 font-medium">Tip</th>
              <th className="py-1 text-right font-medium">Boyut</th>
            </tr>
          </thead>
          <tbody>
            {rows.slice(0, limit).map((t) => (
              <tr key={t.name} className="border-t border-line">
                <td className="py-1 pr-3 font-mono break-all">{t.name}</td>
                <td className="py-1 pr-3 font-mono whitespace-nowrap text-muted">{t.dims.join(" × ")}</td>
                <td className="py-1 pr-3 font-mono">{t.type_name}</td>
                <td className="py-1 text-right whitespace-nowrap tabular-nums" title={t.size_estimated ? "Tahmini (bilinmeyen tip)" : undefined}>
                  {t.size_estimated ? "~" : ""}
                  {formatBytes(t.n_bytes)}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-2 flex items-center justify-between text-xs text-muted">
        <span>
          {formatInt(Math.min(limit, rows.length))} / {formatInt(rows.length)} satır
        </span>
        {limit < rows.length ? (
          <button className="rounded-md border border-line px-2 py-1 hover:text-fg" onClick={() => setLimit((l) => l + PAGE)}>
            Daha fazla göster
          </button>
        ) : null}
      </div>
    </Card>
  );
}

function renderValue(v: MetaValue): string {
  switch (v.type) {
    case "Array":
      return `[${(v.value as MetaValue[]).map(renderValue).join(", ")}]`;
    case "ArraySummary": {
      const s = v.value as { len: number };
      return `${formatInt(s.len)} öğe (okunmadı)`;
    }
    case "String":
      return v.value as string;
    default:
      return String(v.value);
  }
}

export function MetadataTable({ rows }: { rows: MetaRow[] }) {
  const [q, setQ] = useState("");
  const shown = useMemo(() => {
    const needle = q.trim().toLowerCase();
    return needle ? rows.filter((r) => r.key.toLowerCase().includes(needle)) : rows;
  }, [rows, q]);

  return (
    <Card title={`Üstveri (${formatInt(rows.length)})`} right={<FilterBox value={q} onChange={setQ} placeholder="anahtara göre filtrele" />}>
      <div className="max-h-[28rem] overflow-auto">
        <table className="w-full text-left text-sm">
          <thead className="sticky top-0 bg-panel text-xs text-muted">
            <tr>
              <th className="py-1 pr-3 font-medium">Anahtar</th>
              <th className="py-1 pr-3 font-medium">Tip</th>
              <th className="py-1 font-medium">Değer</th>
            </tr>
          </thead>
          <tbody>
            {shown.map((r) => {
              const text = renderValue(r.value);
              return (
                <tr key={r.key} className="border-t border-line align-top">
                  <td className="py-1 pr-3 font-mono break-all">{r.key}</td>
                  <td className="py-1 pr-3 font-mono whitespace-nowrap text-muted">{r.type}</td>
                  <td className="py-1 font-mono break-all" title={text.length > 240 ? text : undefined}>
                    {text.length > 240 ? `${text.slice(0, 240)}…` : text}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
