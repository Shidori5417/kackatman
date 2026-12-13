#!/usr/bin/env bash
# kackatman-wasm'ı derler ve web/src/wasm altına JS bağlayıcısını + .wasm dosyasını üretir.
#
# Gereksinimler:
#   rustup target add wasm32-unknown-unknown
#   wasm-bindgen CLI (crate sürümüyle AYNI olmalı):
#     cargo install wasm-bindgen-cli --version 0.2.130 --locked
#   (isteğe bağlı) binaryen'in wasm-opt'u: varsa .wasm küçültülür.
set -euo pipefail
cd "$(dirname "$0")/.."

WBG_VERSION="0.2.130"
if ! command -v wasm-bindgen >/dev/null 2>&1; then
  echo "wasm-bindgen bulunamadı: cargo install wasm-bindgen-cli --version ${WBG_VERSION} --locked" >&2
  exit 1
fi
have="$(wasm-bindgen --version | awk '{print $2}')"
if [ "$have" != "$WBG_VERSION" ]; then
  echo "wasm-bindgen sürümü uyumsuz: $have (beklenen $WBG_VERSION)" >&2
  exit 1
fi

cargo build -p kackatman-wasm --release --target wasm32-unknown-unknown
OUT=web/src/wasm
rm -rf "$OUT" && mkdir -p "$OUT"
wasm-bindgen --target web --typescript --out-dir "$OUT" --out-name kackatman_wasm \
  target/wasm32-unknown-unknown/release/kackatman_wasm.wasm
if command -v wasm-opt >/dev/null 2>&1; then
  wasm-opt -Oz --enable-bulk-memory --enable-nontrapping-float-to-int -o "$OUT/kackatman_wasm_bg.wasm" "$OUT/kackatman_wasm_bg.wasm"
fi
ls -l "$OUT"
