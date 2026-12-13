# KaçKatman — ayrıntılı belge

*Can this GGUF model fit my GPU? A browser-only GGUF analyzer and local-LLM VRAM / layer-offload calculator.*
*The file is never uploaded: a Rust → WebAssembly parser reads only the header (a few MiB) via `Blob.slice`.*

**KaçKatman** ("kaç katman" = "kaç layer"), bir GGUF dosyasının başlığını tarayıcıda çözüp seçtiğin GPU için
önerilen `--n-gpu-layers` değerini ve kopyalanabilir bir `llama-server` komutunu üretir. Dosya hiçbir sunucuya
yüklenmez; 40 GB'lık bir modelde bile yalnızca birkaç MiB okunur.

> Durum: ilk çalışan dilim (MVP). Ayrıntı için [Durum](#durum) ve [`docs/DURUM.md`](DURUM.md).

## Özellikler

- **GGUF v2/v3 çözümleme** (saf Rust, G/Ç yok): üstveri, tensör tablosu, tensör boyutları ggml tipine göre hesaplanır.
- **Sürükle-bırak, tam okuma yok**: yalnızca başlık + tensör tablosu okunur; büyük tokenizer dizileri okunmadan atlanır.
  Gerçek 41.9 GiB'lık (seyrek) bir test dosyasında **3.0 MiB / 2 okuma / ~10–30 ms** ölçüldü (aşağıda "Doğrulama").
- **Model özeti**: mimari, parametre sayısı, kuantizasyon (+ tip dağılımı), katman sayısı, bağlam, KV başlıkları, sözlük,
  tensör tablosu ve ham üstveri.
- **GPU planlayıcı**: GPU hazır ayarları (Intel Arc A750/A770/B570/B580, RTX 3060/4060/…, RX 7600/…) veya özel VRAM,
  bağlam uzunluğu, KV tipi (f16/q8_0/q4_0), flash attention, sistem rezervi → önerilen `-ngl`, katman başına bellek dökümü,
  RAM'e taşan kısım, tam offload için en büyük bağlam ve `llama-server` komutu.
- **Hugging Face (HTTP Range)**: depo + dosya adıyla yalnızca başlık çekilir; dosya indirilmez. Açık depolar çalışır.
- **Hata payı uyarısı**: tahmin ±%10 sapabilir; "OOM alırsan" için muhafazakâr bir `-ngl` ayrıca gösterilir.

## Nasıl hesaplıyor?

`vram-plan`, llama.cpp'nin katman yerleşim kurallarını izler:

- `-ngl N` (N ≥ 1): önce **çıkış katmanı** (`output.weight` + `output_norm`) GPU'ya alınır, kalan `N-1` slot **son** bloklara gider.
  Tam offload için `N = n_layer + 1`.
- Giriş gömmesi (`token_embd.weight`) CPU'da kalır; ayrı `output.weight` yoksa (bağlı/tied çıkış) `token_embd` kopyası çıkış katmanı
  olarak GPU'ya sayılır.
- GPU'daki bellek = blok başına **gerçek** ağırlık baytı (tensör tablosundan) + yalnızca GPU'ya alınan bloklar için KV
  (`ctx × kv_başlığı × (K+V boyutu) × tip baytı`, bağlam 256'ya yuvarlanır; katman başına KV başlığı dizisi desteklenir) +
  hesaplama tamponu + çıkış başı. `reserve` (varsayılan 512 MiB) ayrıca düşülür.
- **Sezgisel kısımlar**: hesaplama tamponu (taban 128 MiB + ubatch aktivasyonları + flash attention kapalıysa dikkat skorları)
  ve backend ek yükü gerçek ölçüm değil, yaklaşık modeldir. SWA/MLA/SSM/MoE gibi mimarilerde KV ve tampon için uyarı verilir.

Bu mantığın ilk hali kendi [arclm](https://github.com/Shidori5417/arclm) projemdeki 8 GB tahmincisinden esinlenmiştir;
burada bağımsız bir crate'e (katman başına bayt, farklı KV tipleri, tam bağlam araması ile) yeniden yazıldı.

## Mimari

```
crates/
  gguf-meta/       saf Rust, G/Ç yok: artımlı GGUF v2/v3 ayrıştırıcı (Parser::advance → NeedMore{offset,len} | Done),
                   ggml tip boyutları, model özeti, sentetik fixture üreticisi
  vram-plan/       GPU VRAM + ctx + KV tipi + rezerv → önerilen ngl, katman dökümü, llama-server komutu, GPU hazır ayarları
  kackatman-wasm/  wasm-bindgen API (JSON dizgeleri): GgufSession, plan_json, gpu_presets_json, örnek model
web/               Next.js (App Router, TS strict, Tailwind) statik export; WASM bir Web Worker'da çalışır
scripts/build-wasm.sh   Rust → wasm → web/src/wasm
```

Akış: sürücü (Worker) dosyadan `Blob.slice` ile bir pencere okur → `GgufSession.advance(start, bytes)` ya `done` ya da
"şu aralığı da oku" der → özet + tensör tablosu JSON olarak ana iş parçacığına döner → plan her girdi değişiminde WASM'de
mikrosaniyelerde yeniden hesaplanır.

## Kurulum ve geliştirme

Gereksinimler: Rust (stable, ≥ 1.90), `wasm32-unknown-unknown` hedefi, Node.js 24 + pnpm.

```bash
# Rust testleri
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# WASM derleme (wasm-bindgen CLI sürümü crate ile AYNI olmalı)
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
bash scripts/build-wasm.sh          # veya: cd web && pnpm wasm

# Web
cd web
pnpm install
pnpm dev                             # geliştirme sunucusu
pnpm lint && pnpm build              # statik çıktı: web/out
```

**wasm-pack ile alternatif:** `wasm-pack build crates/kackatman-wasm --release --target web --out-dir ../../web/src/wasm --out-name kackatman_wasm`
aynı sonucu verir; CI ve `scripts/build-wasm.sh` doğrudan `wasm-bindgen` CLI kullanır (daha az bağımlılık).
`web/src/wasm/` üretilmiş çıktıdır ve depoya dahildir; bu sayede Rust kurulu olmayan bir ortamda (örn. statik barındırma
derlemesi) `pnpm build` yine çalışır. Rust kodunu değiştirdiysen `bash scripts/build-wasm.sh` ile yenile.

CI (`.github/workflows/ci.yml`): Rust işi (fmt + clippy + test) ve WASM + web işi (wasm-bindgen CLI kurulumu →
`scripts/build-wasm.sh` → `pnpm lint` → `pnpm build`).

Alt dizinde yayınlamak için: `NEXT_PUBLIC_BASE_PATH=/kackatman pnpm build`.

### Native örnek: büyük sentetik dosya

```bash
cargo run -p gguf-meta --example write_fixture -- ornek.gguf 70b   # ~42 GB, seyrek dosya (disk kaplamaz)
```

Başlık gerçek bayt, veri bölgesi yalnızca dosya boyutu uzatılarak ayrılır; tarayıcıda "büyük dosyada anında" iddiasını sınamak içindir.

## Doğrulama

Aşağıdakiler bu depoda çalıştırılıp doğrulandı (Windows 11, Rust 1.100, Node 24):

| Ne | Sonuç |
| --- | --- |
| `cargo test --workspace` | 54 test + 2 doctest geçti (gguf-meta 31, vram-plan 20, wasm 3) |
| `cargo clippy --workspace --all-targets -- -D warnings` | temiz |
| `pnpm lint`, `pnpm build` | geçti (statik export) |
| Uçtan uca (headless Edge + CDP) | 41.9 GiB seyrek GGUF seçildi → **3.0 MiB okundu, 2 okuma, ~10–30 ms**; GPU değişince komut güncellendi; bozuk dosya Türkçe hata verdi |
| Hugging Face | `ggml-org/gemma-3-270m-GGUF` / `gemma-3-270m-Q8_0.gguf`: 278 MiB dosyadan 14 MiB okundu (3 Range isteği) |

> Not: Ölçümler tek makinede ve sentetik/küçük örneklerle yapıldı; bir benchmark değildir.

## Durum

**Çalışan:** GGUF v2/v3 başlık çözümleme (artımlı, kesik/bozuk dosya hataları), tensör boyutları (32 ggml tipi), model özeti,
VRAM planı, komut üretimi, web arayüzü (yerel dosya, Hugging Face, örnek model), statik export.

**Henüz yok / sınırlar:**

- VRAM tahmini **gerçek llama.cpp ölçümleriyle karşılaştırılmadı**; hesaplama tamponu ve ek yük sezgiseldir (±%10 uyarısı bu yüzden).
- SWA (kayan pencere) KV tasarrufu, MLA (DeepSeek), SSM/Mamba durum belleği ve MoE uzman yerleşimi modellenmiyor (yalnızca uyarı).
- Çoklu GPU, `--tensor-split`, `--no-kv-offload`, mmproj (görsel model) yok.
- Bölünmüş GGUF (`-00001-of-0000N`): yalnızca verilen parça analiz edilir (uyarı gösterilir).
- Bilinmeyen/yeni ggml tipleri tensör ofsetlerinden tahmin edilir (uyarıyla); `NVFP4` gibi çok yeni tipler tanınmayabilir.
- Hugging Face: yalnızca açık depolar; gizli/onaylı (gated) depolar için kimlik doğrulama yok. Uzak CDN'de ilk istek yavaş olabilir.
- Tarayıcı testi elle/CDP betiğiyle yapıldı; depoda otomatik tarayıcı testi (Playwright) yok. CI iş akışı GitHub'da henüz koşturulmadı.

## Yol haritası

1. Gerçek llama.cpp çıktılarıyla (`llama_context` "compute buffer size" / KV logları) kalibrasyon ve test vektörleri.
2. SWA/MLA/SSM için doğru KV modeli; MoE için `--n-cpu-moe` önerisi hesabı.
3. Bölünmüş GGUF'ta tüm parçaların başlığını otomatik çekme (Hugging Face), URL paylaşımı (`?gpu=…&ctx=…`), Playwright testleri.

## Lisans

[MIT](../LICENSE-MIT) veya [Apache-2.0](../LICENSE-APACHE), tercihine göre.
