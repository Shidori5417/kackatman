// Hugging Face yardımcıları: URL ayrıştırma ve başlık için HTTP Range okuyucu.
// Yalnızca ilk birkaç MiB indirilir; model dosyasının tamamı asla indirilmez.

export interface HfRef {
  repo: string; // "sahip/ad"
  revision: string; // varsayılan "main"
  path: string; // depodaki dosya yolu, örn. "model-Q4_K_M.gguf"
}

const HF_HOSTS = new Set(["huggingface.co", "www.huggingface.co", "hf.co"]);

/** Depo girdisi (URL veya `sahip/ad`) + isteğe bağlı dosya adından bir `HfRef` üretir. */
export function parseHfInput(repoInput: string, fileInput: string): HfRef | string {
  let repoText = repoInput.trim();
  let revision = "main";
  let path = fileInput.trim();

  if (/^https?:\/\//i.test(repoText)) {
    let url: URL;
    try {
      url = new URL(repoText);
    } catch {
      return "Geçersiz URL.";
    }
    if (!HF_HOSTS.has(url.hostname)) {
      return "Yalnızca huggingface.co adresleri desteklenir.";
    }
    let parts: string[];
    try {
      parts = url.pathname.split("/").filter(Boolean).map(decodeURIComponent);
    } catch {
      return "Geçersiz URL.";
    }
    if (parts.length < 2) return "URL'de sahip/depo adı bulunamadı.";
    repoText = `${parts[0]}/${parts[1]}`;
    if ((parts[2] === "blob" || parts[2] === "resolve") && parts.length >= 5) {
      revision = parts[3];
      if (!path) path = parts.slice(4).join("/");
    }
  }

  const segs = repoText.split("/").filter(Boolean);
  if (segs.length !== 2 || segs.some((s) => !/^[\w.-]+$/.test(s))) {
    return "Depo adı `sahip/ad` biçiminde olmalı (örn. bartowski/Llama-3.2-3B-Instruct-GGUF).";
  }
  if (!path) return "Dosya adını girin (örn. Llama-3.2-3B-Instruct-Q4_K_M.gguf).";
  if (!path.toLowerCase().endsWith(".gguf")) return "Dosya adı .gguf ile bitmeli.";
  if (path.includes("..") || path.startsWith("/")) return "Geçersiz dosya yolu.";
  return { repo: segs.join("/"), revision, path };
}

function encodePath(p: string): string {
  return p.split("/").map(encodeURIComponent).join("/");
}

export function hfResolveUrl(ref: HfRef): string {
  return `https://huggingface.co/${ref.repo}/resolve/${encodeURIComponent(ref.revision)}/${encodePath(ref.path)}`;
}

/** Depodaki .gguf dosyalarını listeler (başarısız olursa boş dizi). */
export async function listGgufFiles(repo: string, signal?: AbortSignal): Promise<string[]> {
  try {
    const res = await fetch(`https://huggingface.co/api/models/${repo}`, { signal });
    if (!res.ok) return [];
    const json = (await res.json()) as { siblings?: { rfilename: string }[] };
    return (json.siblings ?? [])
      .map((s) => s.rfilename)
      .filter((n) => n.toLowerCase().endsWith(".gguf"))
      .sort();
  } catch {
    return [];
  }
}

export interface RangeReader {
  size: number;
  read(offset: number, len: number): Promise<Uint8Array>;
}

function explain(status: number): string {
  if (status === 401 || status === 403) {
    return "Bu depo gizli veya erişim onayı gerektiriyor (giriş yapılmadan okunamaz).";
  }
  if (status === 404) return "Dosya bulunamadı (depo, revizyon veya dosya adı yanlış olabilir).";
  return `Hugging Face ${status} döndürdü.`;
}

/** `Range` istekleriyle okuyan bir okuyucu açar; toplam boyutu `Content-Range`'den alır. */
export async function openHfReader(
  ref: HfRef,
  firstChunk: number,
  signal?: AbortSignal,
): Promise<RangeReader> {
  const url = hfResolveUrl(ref);
  const first = await fetchRange(url, 0, firstChunk, signal);
  if (first.total === null) {
    throw new Error(
      "Dosya boyutu okunamadı (tarayıcı Content-Range başlığını göstermiyor olabilir; CORS).",
    );
  }
  const cached = first.bytes;
  return {
    size: first.total,
    async read(offset, len) {
      if (offset === 0 && len <= cached.length) return cached.subarray(0, len);
      const r = await fetchRange(url, offset, len, signal);
      return r.bytes;
    },
  };
}

async function fetchRange(
  url: string,
  offset: number,
  len: number,
  signal?: AbortSignal,
): Promise<{ bytes: Uint8Array; total: number | null }> {
  const res = await fetch(url, {
    headers: { Range: `bytes=${offset}-${offset + len - 1}` },
    signal,
  });
  if (!res.ok) throw new Error(explain(res.status));
  if (res.status !== 206) {
    // Sunucu Range'i yok saydı: tüm dosyayı indirmeyelim.
    await res.body?.cancel();
    throw new Error("Sunucu HTTP Range desteklemiyor; dosyanın tamamı indirilmediği için iptal edildi.");
  }
  const cr = res.headers.get("content-range"); // "bytes 0-1048575/4683073184"
  const m = cr?.match(/\/(\d+)$/);
  const bytes = new Uint8Array(await res.arrayBuffer());
  return { bytes, total: m ? Number(m[1]) : null };
}
