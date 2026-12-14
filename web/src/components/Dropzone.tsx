"use client";

import { useRef, useState } from "react";
import { listGgufFiles, parseHfInput } from "@/lib/hf";

interface Props {
  busy: boolean;
  onFile: (file: File) => void;
  onSample: () => void;
  onHf: (repo: string, revision: string, path: string) => void;
}

export function Dropzone({ busy, onFile, onSample, onHf }: Props) {
  const [tab, setTab] = useState<"file" | "hf">("file");
  const [over, setOver] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const [repo, setRepo] = useState("");
  const [path, setPath] = useState("");
  const [hfError, setHfError] = useState<string | null>(null);
  const [files, setFiles] = useState<string[] | null>(null);

  const tabCls = (active: boolean) =>
    `rounded-md px-3 py-1.5 text-sm font-medium ${active ? "bg-accent text-accentfg" : "text-muted hover:text-fg"}`;

  async function listFiles() {
    if (busy) return;
    const parsed = parseHfInput(repo, "x.gguf");
    if (typeof parsed === "string") {
      setHfError(parsed);
      return;
    }
    const found = await listGgufFiles(parsed.repo);
    setHfError(found.length ? null : "Bu depoda .gguf dosyası listelenemedi (gizli olabilir); dosya adını elle yazın.");
    setFiles(found);
  }

  function submitHf(e: React.FormEvent) {
    e.preventDefault();
    if (busy) return;
    const parsed = parseHfInput(repo, path);
    if (typeof parsed === "string") {
      setHfError(parsed);
      return;
    }
    setHfError(null);
    onHf(parsed.repo, parsed.revision, parsed.path);
  }

  return (
    <div className="rounded-xl border border-line bg-panel p-4 sm:p-5">
      <div className="mb-4 flex items-center gap-1" role="tablist" aria-label="Kaynak">
        <button role="tab" aria-selected={tab === "file"} className={tabCls(tab === "file")} onClick={() => setTab("file")}>
          Yerel dosya
        </button>
        <button role="tab" aria-selected={tab === "hf"} className={tabCls(tab === "hf")} onClick={() => setTab("hf")}>
          Hugging Face
        </button>
        <button
          className="ml-auto rounded-md border border-line px-3 py-1.5 text-sm text-muted hover:text-fg disabled:opacity-50"
          onClick={onSample}
          disabled={busy}
          title="Dosya gerekmeden denemek için sentetik bir Llama-3 8B başlığı üretir"
        >
          Örnek model dene
        </button>
      </div>

      {tab === "file" ? (
        <div
          onDragOver={(e) => {
            e.preventDefault();
            if (!busy) setOver(true);
          }}
          onDragLeave={() => setOver(false)}
          onDrop={(e) => {
            e.preventDefault();
            setOver(false);
            if (busy) return;
            const f = e.dataTransfer.files?.[0];
            if (f) onFile(f);
          }}
          className={`flex flex-col items-center justify-center gap-2 rounded-lg border-2 border-dashed px-4 py-10 text-center transition-colors ${
            over ? "border-accent bg-panel2" : "border-line"
          }`}
        >
          <p className="text-lg font-semibold">GGUF dosyanı buraya bırak</p>
          <p className="max-w-xl text-sm text-muted">
            Dosya hiçbir sunucuya yüklenmez. Tarayıcı yalnızca başlığı ve tensör tablosunu okur (genellikle birkaç MiB) —
            40 GB&apos;lık bir modelde bile anında.
          </p>
          <button
            className="mt-2 rounded-md bg-accent px-4 py-2 text-sm font-semibold text-accentfg disabled:opacity-50"
            onClick={() => inputRef.current?.click()}
            disabled={busy}
          >
            Dosya seç
          </button>
          <input
            ref={inputRef}
            type="file"
            accept=".gguf"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (!busy && f) onFile(f);
              e.target.value = "";
            }}
          />
        </div>
      ) : (
        <form onSubmit={submitHf} className="grid gap-3">
          <p className="text-sm text-muted">
            Yalnızca başlık, HTTP <code className="font-mono">Range</code> isteğiyle birkaç MiB indirilir; model dosyasının tamamı
            indirilmez. Açık (gizli olmayan) depolar çalışır.
          </p>
          <label className="grid gap-1 text-sm">
            Depo (URL veya sahip/ad)
            <input
              value={repo}
              onChange={(e) => {
                setRepo(e.target.value);
                setFiles(null);
              }}
              placeholder="bartowski/Llama-3.2-3B-Instruct-GGUF"
              className="rounded-md border border-line bg-bg px-3 py-2 font-mono text-sm"
              spellCheck={false}
            />
          </label>
          <label className="grid gap-1 text-sm">
            Dosya adı
            <input
              value={path}
              onChange={(e) => setPath(e.target.value)}
              placeholder="Llama-3.2-3B-Instruct-Q4_K_M.gguf"
              className="rounded-md border border-line bg-bg px-3 py-2 font-mono text-sm"
              spellCheck={false}
            />
          </label>
          {files && files.length > 0 ? (
            <div className="flex max-h-32 flex-wrap gap-1.5 overflow-auto">
              {files.map((f) => (
                <button
                  type="button"
                  key={f}
                  onClick={() => setPath(f)}
                  className="rounded-md border border-line px-2 py-1 font-mono text-xs text-muted hover:text-fg"
                >
                  {f}
                </button>
              ))}
            </div>
          ) : null}
          {hfError ? <p className="text-sm text-bad">{hfError}</p> : null}
          <div className="flex gap-2">
            <button
              type="submit"
              disabled={busy}
              className="rounded-md bg-accent px-4 py-2 text-sm font-semibold text-accentfg disabled:opacity-50"
            >
              Başlığı çek ve analiz et
            </button>
            <button
              type="button"
              onClick={listFiles}
              disabled={busy || !repo.trim()}
              className="rounded-md border border-line px-3 py-2 text-sm text-muted hover:text-fg disabled:opacity-50"
            >
              .gguf dosyalarını listele
            </button>
          </div>
        </form>
      )}
    </div>
  );
}
