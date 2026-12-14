import test from "node:test";
import assert from "node:assert/strict";
import { formatPlanQuery, parsePlanQuery } from "./urlState.ts";

const PRESETS = [
  { id: "arc-a750-8", name: "Intel Arc A750", vendor: "Intel", vram_mib: 8192 },
  { id: "rtx-4090-24", name: "RTX 4090", vendor: "NVIDIA", vram_mib: 24576 },
];

const DEFAULTS = {
  vram_mib: 8192,
  reserve_mib: 512,
  ctx: 4096,
  kv_type: "f16",
  flash_attn: false,
  ubatch: 512,
};

test("formatPlanQuery ve parsePlanQuery varsayılan ayarlarda boş sorgu üretir ve gidiş-dönüş korunur", () => {
  assert.equal(formatPlanQuery("arc-a750-8", DEFAULTS, DEFAULTS, "arc-a750-8"), "");

  const customInput = {
    ...DEFAULTS,
    vram_mib: 24576,
    ctx: 16384,
    kv_type: "q8_0",
    flash_attn: true,
    reserve_mib: 1024,
  };
  const q = formatPlanQuery("rtx-4090-24", customInput, DEFAULTS, "arc-a750-8");
  assert.equal(q, "?gpu=rtx-4090-24&ctx=16384&kv=q8_0&fa=1&reserve=1024");
  assert.deepEqual(parsePlanQuery(q, PRESETS, DEFAULTS, "arc-a750-8"), {
    presetId: "rtx-4090-24",
    input: customInput,
  });
});

test("parsePlanQuery özel VRAM ve geçersiz parametreleri güvenli işler", () => {
  const parsed = parsePlanQuery("?gpu=custom&vram=12288&ctx=8192&kv=q4_0", PRESETS, DEFAULTS, "arc-a750-8");
  assert.equal(parsed.presetId, "custom");
  assert.equal(parsed.input.vram_mib, 12288);
  assert.equal(parsed.input.ctx, 8192);
  assert.equal(parsed.input.kv_type, "q4_0");

  const invalid = parsePlanQuery("?gpu=yok&ctx=-5&kv=bad&reserve=abc&fa=maybe", PRESETS, DEFAULTS, "arc-a750-8");
  assert.deepEqual(invalid, { presetId: "arc-a750-8", input: DEFAULTS });
});
