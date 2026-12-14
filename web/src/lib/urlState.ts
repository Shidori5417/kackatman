// GPU/bağlam/KV ayarlarını URL sorgu parametreleriyle senkronize etme (paylaşılabilir bağlantı).

import type { GpuPreset, KvType, PlanInput } from "./types";

const KV_TYPES = new Set<KvType>(["f16", "q8_0", "q4_0"]);
const MAX_CTX = 4_194_304;
const MAX_VRAM_MIB = 512 * 1024;
const CUSTOM_PRESET = "custom";

function parsePositiveInt(raw: string | null, min: number, max: number): number | null {
  if (raw === null || !/^\d+$/.test(raw)) return null;
  const n = Number(raw);
  if (!Number.isSafeInteger(n) || n < min || n > max) return null;
  return n;
}

export function parsePlanQuery(
  search: string,
  presets: GpuPreset[],
  defaults: PlanInput,
  defaultPresetId: string,
): { presetId: string; input: PlanInput } {
  const params = new URLSearchParams(search);
  const fallbackPreset = presets.find((p) => p.id === defaultPresetId) ?? presets[0];
  let presetId = fallbackPreset ? fallbackPreset.id : CUSTOM_PRESET;
  let vramMib = fallbackPreset ? fallbackPreset.vram_mib : defaults.vram_mib;

  const gpuParam = params.get("gpu");
  if (gpuParam === CUSTOM_PRESET) {
    presetId = CUSTOM_PRESET;
    const customVram = parsePositiveInt(params.get("vram"), 512, MAX_VRAM_MIB);
    if (customVram !== null) vramMib = customVram;
  } else if (gpuParam) {
    const matched = presets.find((p) => p.id === gpuParam);
    if (matched) {
      presetId = matched.id;
      vramMib = matched.vram_mib;
    }
  }

  const ctx = parsePositiveInt(params.get("ctx"), 1, MAX_CTX) ?? defaults.ctx;
  const reserveMib = parsePositiveInt(params.get("reserve"), 0, MAX_VRAM_MIB) ?? defaults.reserve_mib;
  const kvRaw = params.get("kv");
  const kvType: KvType = kvRaw && KV_TYPES.has(kvRaw as KvType) ? (kvRaw as KvType) : defaults.kv_type;
  const faRaw = params.get("fa");
  const flashAttn = faRaw === "1" || faRaw === "true" ? true : faRaw === "0" || faRaw === "false" ? false : defaults.flash_attn;

  return {
    presetId,
    input: {
      ...defaults,
      vram_mib: vramMib,
      reserve_mib: reserveMib,
      ctx,
      kv_type: kvType,
      flash_attn: flashAttn,
    },
  };
}

export function formatPlanQuery(
  presetId: string,
  input: PlanInput,
  defaults: PlanInput,
  defaultPresetId: string,
): string {
  const params = new URLSearchParams();
  if (presetId !== defaultPresetId) {
    params.set("gpu", presetId);
  }
  if (presetId === CUSTOM_PRESET) {
    params.set("vram", String(input.vram_mib));
  }
  if (input.ctx !== defaults.ctx) {
    params.set("ctx", String(input.ctx));
  }
  if (input.kv_type !== defaults.kv_type) {
    params.set("kv", input.kv_type);
  }
  if (input.flash_attn !== defaults.flash_attn) {
    params.set("fa", input.flash_attn ? "1" : "0");
  }
  if (input.reserve_mib !== defaults.reserve_mib) {
    params.set("reserve", String(input.reserve_mib));
  }
  const s = params.toString();
  return s ? `?${s}` : "";
}
