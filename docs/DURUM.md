# KaçKatman — Durum raporu (ilk çalışan dilim)

- Repo: https://github.com/Shidori5417/kackatman (PRIVATE)
- Son kod commit'i: `36a4f9f` (bu rapor ondan sonraki commit'te eklendi)

## Ne çalışıyor (nasıl doğrulandı)

| Parça | Doğrulama |
| --- | --- |
| `gguf-meta`: artımlı GGUF v2/v3 ayrıştırıcı, tensör boyutları, özet, fixture üreticisi | `cargo test --workspace` → 31 entegrasyon testi + doctest (v2/v3, tüm skaler tipler, diziler, kesik/bozuk dosyalar, 1–4096 baytlık pencerelerle aynı sonuç) |
| `vram-plan`: ngl önerisi, katman dökümü, komut, GPU hazır ayarları | 20 deterministik test + doctest |
| `kackatman-wasm`: wasm-bindgen API | 3 test; `cargo build --target wasm32-unknown-unknown` + `wasm-bindgen 0.2.130` ile `web/src/wasm/` üretildi (~300 KB .wasm) |
| Web (Next.js 16, statik export) | `pnpm lint`, `pnpm typecheck`, `pnpm build` geçti |
| Uçtan uca | Headless Edge + CDP betiği: 41.9 GiB seyrek GGUF seçildi → 3.0 MiB okundu, 2 okuma, ~10–30 ms; GPU seçimi komutu güncelledi; bozuk dosya Türkçe hata verdi; örnek model çalıştı; konsol hatası yok |
| Hugging Face | `ggml-org/gemma-3-270m-GGUF` / `gemma-3-270m-Q8_0.gguf`: 278 MiB dosyadan 14 MiB (3 Range isteği); CORS'ta `Content-Range` açıkta (curl ile doğrulandı). Ağ yavaş olduğunda uzun sürebilir (bir denemede ~42 sn) |
| `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --check` | temiz |

## Eksikler / bilinen sınırlar

- VRAM tahmini gerçek llama.cpp ölçümleriyle **kalibre edilmedi**; hesaplama tamponu ve ek yük sezgisel (±%10 uyarısı arayüzde).
- SWA/MLA/SSM/MoE için KV/tampon modeli yok (yalnızca uyarı); çoklu GPU, `--tensor-split`, mmproj yok.
- Bölünmüş GGUF'ta yalnızca verilen parça analiz edilir. Çok yeni ggml tipleri (örn. NVFP4) ofset farkından tahmin edilir.
- Hugging Face: gizli/gated depolar yok; ilk istek yavaş olabilir; chunk büyütme stratejisi basit (2→8 MiB).
- Otomatik tarayıcı testi (Playwright) depoda yok; uçtan uca test elle yazılmış CDP betiğiyle, repo dışında yapıldı.
- `web/src/wasm/` üretilmiş çıktı olarak commit'li (Rust'sız `pnpm build` için); Rust değişince `scripts/build-wasm.sh` ile yenilenmeli.
- GitHub Actions CI: `36a4f9f` üzerinde iki iş de yeşil (Rust: fmt+clippy+test; WASM+web: wasm-bindgen CLI kurulumu → build-wasm → lint → build).

## Sonraki 3 adım

1. Gerçek llama.cpp günlükleriyle (compute buffer / KV boyutu) kalibrasyon ve regresyon test vektörleri.
2. SWA/MLA/SSM için doğru KV modeli, MoE için `--n-cpu-moe` önerisi.
3. Playwright testleri, paylaşılabilir URL (`?gpu=&ctx=`), bölünmüş GGUF'ta tüm parçaları otomatik çekme.
