# KaçKatman

**Bu GGUF modeli benim GPU'ma sığar mı?** Tarayıcıda çalışan GGUF çözümleyici ve llama.cpp `--n-gpu-layers` hesaplayıcısı.

*A browser-only GGUF analyzer and VRAM / layer-offload calculator for local LLMs. The model file is never uploaded.*

![KaçKatman ekran görüntüsü](docs/ekran.png)

## Ne yapar?

- GGUF dosyasının yalnızca başlığını okur (40 GB'lık modelde bile birkaç MiB). Ayrıştırıcı Rust ile yazıldı, WebAssembly olarak çalışıyor.
- Mimariyi, parametre sayısını, kuantizasyonu, katman ve bağlam bilgisini ve tensör tablosunu gösterir.
- Seçtiğin GPU, bağlam uzunluğu ve KV tipine göre önerilen `-ngl` değerini, katman başına bellek dökümünü ve kopyalanabilir bir `llama-server` komutunu verir.
- Hugging Face'teki açık depolardan dosyayı indirmeden yalnızca başlığı çeker.

## Kullanım

En kolayı [Releases](../../releases) sayfasından `kackatman-web-*.zip` dosyasını indirmek. Zip'i açtıktan sonra klasörü herhangi bir statik sunucuyla açabilirsin (WebAssembly `file://` ile çalışmaz):

```bash
npx serve kackatman-web
```

Kaynaktan çalıştırmak için:

```bash
cd web && pnpm install && pnpm dev
```

## Durum

İlk çalışan sürüm (v0.1). VRAM tahmini gerçek llama.cpp ölçümleriyle henüz karşılaştırılmadı, sapma ±%10 olabilir. SWA, MLA, MoE ve çoklu GPU modellenmiyor.

Hesaplama yöntemi, mimari, geliştirme ve doğrulama: [docs/AYRINTILAR.md](docs/AYRINTILAR.md) · [docs/DURUM.md](docs/DURUM.md)

## Lisans

[MIT](LICENSE-MIT) veya [Apache-2.0](LICENSE-APACHE).
