import test from "node:test";
import assert from "node:assert/strict";
import { hfResolveUrl, parseHfInput } from "./hf.ts";

test("parseHfInput geçerli sahip/depo ve HF URL biçimlerini ayrıştırır", () => {
  assert.deepEqual(
    parseHfInput("bartowski/Llama-3.2-3B-Instruct-GGUF", "model-Q4_K_M.gguf"),
    {
      repo: "bartowski/Llama-3.2-3B-Instruct-GGUF",
      revision: "main",
      path: "model-Q4_K_M.gguf",
    },
  );

  assert.deepEqual(
    parseHfInput(
      "https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/blob/v1.0/alt/model%201.gguf",
      "",
    ),
    {
      repo: "bartowski/Llama-3.2-3B-Instruct-GGUF",
      revision: "v1.0",
      path: "alt/model 1.gguf",
    },
  );

  assert.deepEqual(
    parseHfInput("https://hf.co/org/repo/resolve/main/x.gguf", ""),
    {
      repo: "org/repo",
      revision: "main",
      path: "x.gguf",
    },
  );
});

test("parseHfInput bozuk yüzde kodlamasında URIError atmaz, Türkçe hata döner", () => {
  assert.equal(parseHfInput("https://huggingface.co/a/b%", "m.gguf"), "Geçersiz URL.");
  assert.equal(
    parseHfInput("https://huggingface.co/a/b/resolve/main/bad%ZZ.gguf", ""),
    "Geçersiz URL.",
  );
  assert.equal(parseHfInput("https://huggingface.co/%E0%A4%A/repo", "m.gguf"), "Geçersiz URL.");
});

test("parseHfInput desteklenmeyen alan adı ve geçersiz yolları reddeder", () => {
  assert.equal(
    parseHfInput("https://example.com/a/b", "m.gguf"),
    "Yalnızca huggingface.co adresleri desteklenir.",
  );
  assert.equal(parseHfInput("org/repo", "../gizli.gguf"), "Geçersiz dosya yolu.");
  assert.equal(parseHfInput("org/repo", "model.bin"), "Dosya adı .gguf ile bitmeli.");
});

test("hfResolveUrl yol parçalarını ve revizyonu güvenli biçimde kodlar", () => {
  assert.equal(
    hfResolveUrl({ repo: "org/repo", revision: "feat/1", path: "alt dizin/model #1.gguf" }),
    "https://huggingface.co/org/repo/resolve/feat%2F1/alt%20dizin/model%20%231.gguf",
  );
});
