# KaçKatman — web

Next.js (App Router, TypeScript, Tailwind) statik export. Ayrıntılar için kök dizindeki `README.md`.

```bash
pnpm install
pnpm wasm      # Rust → WASM (src/wasm/ altını yeniler; gerekli araçlar için kök README)
pnpm dev
pnpm build     # statik çıktı: out/
```

`src/wasm/` üretilmiş dosyalardır (wasm-bindgen çıktısı); depoya dahildir, böylece Rust kurulu olmadan da `pnpm build` çalışır.
