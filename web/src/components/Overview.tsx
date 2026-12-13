import type { AnalysisResult } from "@/lib/types";
import { formatBytes, formatCtx, formatInt, formatParams } from "@/lib/format";
import { Card, Notice, Stat } from "./ui";

const QUANT_COLORS = ["#2dd4bf", "#818cf8", "#f5b73d", "#f472b6", "#60a5fa", "#a3e635", "#fb923c", "#c084fc"];

const SOURCE_LABEL = {
  file: "yerel dosya",
  huggingface: "Hugging Face (HTTP Range)",
  sample: "örnek (sentetik) başlık",
} as const;

export function Overview({ result }: { result: AnalysisResult }) {
  const s = result.summary;
  const st = result.stats;
  const title = s.name || result.modelPath;
  const qd = s.quant_distribution;

  return (
    <Card
      title="Model"
      right={<span className="text-xs text-muted">kaynak: {SOURCE_LABEL[result.source]}</span>}
    >
      <div className="mb-3">
        <div className="text-xl font-semibold break-words">{title}</div>
        <div className="font-mono text-xs text-muted break-all">{result.modelPath}</div>
      </div>

      <p className="mb-4 text-sm text-muted">
        Dosyanın {formatBytes(s.file_size)} boyutundan yalnızca{" "}
        <b className="text-fg">{formatBytes(st.bytesRead)}</b> okundu ({st.requests} okuma, {st.ms.toFixed(0)} ms). Başlık +
        tensör tablosu: {formatBytes(s.header_bytes)}.
      </p>

      <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
        <Stat label="Mimari" value={s.architecture} hint={`GGUF v${s.gguf_version}`} />
        <Stat
          label="Parametre"
          value={formatParams(s.parameter_count)}
          hint={s.size_label ? `etiket: ${s.size_label}` : undefined}
        />
        <Stat label="Kuantizasyon" value={s.quantization} hint={`${s.bits_per_weight.toFixed(2)} bit/ağırlık`} />
        <Stat label="Katman (blok)" value={s.block_count ? formatInt(s.block_count) : "—"} hint="tam offload: ngl = katman + 1" />
        <Stat label="Eğitim bağlamı" value={s.context_length ? formatCtx(s.context_length) : "—"} />
        <Stat label="Gömme boyutu" value={s.embedding_length ? formatInt(s.embedding_length) : "—"} />
        <Stat
          label="Dikkat / KV başlığı"
          value={`${s.head_count ?? "—"} / ${s.head_count_kv ?? "—"}`}
          hint={s.head_count_kv_per_layer ? "KV başlığı katmana göre değişiyor" : undefined}
        />
        <Stat label="Sözlük" value={s.vocab_size ? formatInt(s.vocab_size) : "—"} hint={s.tokenizer_model ?? undefined} />
        <Stat label="Dosya boyutu" value={formatBytes(s.file_size)} />
        <Stat label="Tensör" value={formatInt(s.tensor_count)} hint={`${formatInt(s.metadata_kv_count)} üstveri girdisi`} />
        {s.expert_count ? (
          <Stat label="MoE" value={`${s.expert_used_count ?? "?"} / ${s.expert_count} uzman`} />
        ) : null}
        {s.sliding_window ? <Stat label="Kayan pencere" value={formatInt(s.sliding_window)} /> : null}
      </div>

      {s.warnings.length > 0 ? (
        <div className="mt-4 grid gap-2">
          {s.warnings.map((w) => (
            <Notice key={w} kind="warn">
              {w}
            </Notice>
          ))}
        </div>
      ) : null}

      <h3 className="mt-5 mb-2 text-sm font-semibold text-muted uppercase">Kuantizasyon dağılımı (bayta göre)</h3>
      <div className="flex h-4 w-full overflow-hidden rounded-full bg-panel2" role="img" aria-label="Kuantizasyon dağılımı">
        {qd.map((q, i) => (
          <div
            key={q.type_name}
            style={{ width: `${q.percent_bytes}%`, background: QUANT_COLORS[i % QUANT_COLORS.length] }}
            title={`${q.type_name}: ${q.percent_bytes.toFixed(1)}%`}
          />
        ))}
      </div>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full text-left text-sm">
          <thead className="text-xs text-muted">
            <tr>
              <th className="py-1 pr-3 font-medium">Tip</th>
              <th className="py-1 pr-3 text-right font-medium">Tensör</th>
              <th className="py-1 pr-3 text-right font-medium">Parametre</th>
              <th className="py-1 pr-3 text-right font-medium">Boyut</th>
              <th className="py-1 pr-3 text-right font-medium">Pay</th>
              <th className="py-1 text-right font-medium">bit/ağırlık</th>
            </tr>
          </thead>
          <tbody>
            {qd.map((q, i) => (
              <tr key={q.type_name} className="border-t border-line">
                <td className="py-1 pr-3 font-mono">
                  <span
                    className="mr-2 inline-block h-2.5 w-2.5 rounded-sm"
                    style={{ background: QUANT_COLORS[i % QUANT_COLORS.length] }}
                  />
                  {q.type_name}
                </td>
                <td className="py-1 pr-3 text-right tabular-nums">{formatInt(q.tensors)}</td>
                <td className="py-1 pr-3 text-right tabular-nums">{formatParams(q.params)}</td>
                <td className="py-1 pr-3 text-right tabular-nums">{formatBytes(q.bytes)}</td>
                <td className="py-1 pr-3 text-right tabular-nums">{q.percent_bytes.toFixed(1)}%</td>
                <td className="py-1 text-right tabular-nums">{q.bits_per_weight?.toFixed(2) ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
