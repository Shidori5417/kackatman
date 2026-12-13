/* tslint:disable */
/* eslint-disable */

/**
 * Artımlı ayrıştırma oturumu.
 */
export class GgufSession {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * `window`, dosyanın `window_start` konumundan başlayan baytlarıdır.
     *
     * Dönüş: `{"status":"need","offset":N,"len":M}` (en az `M` bayt oku) veya
     * `{"status":"done"}`. Bozuk dosyada hata fırlatır (Türkçe mesaj).
     */
    advance(window_start: number, window: Uint8Array | number[]): string;
    /**
     * Üstveri girdileri JSON'u (anahtar, tip adı, değer).
     */
    metadata_json(): string;
    /**
     * `file_size`: dosyanın tam boyutu (bayt).
     */
    constructor(file_size: number);
    /**
     * `PlanInput` JSON'undan `{plan, command}` JSON'u üretir. `model_path`, komuttaki model yolu.
     */
    plan_json(input_json: string, model_path: string): string;
    /**
     * Model özeti (`ModelSummary`) JSON'u.
     */
    summary_json(): string;
    /**
     * Tensör tablosu JSON'u.
     */
    tensors_json(): string;
}

/**
 * Varsayılan `PlanInput` JSON'u.
 */
export function default_plan_input_json(): string;

/**
 * Hazır GPU listesi JSON'u.
 */
export function gpu_presets_json(): string;

/**
 * [`sample_gguf_header`] için "gerçek dosya" boyutu (veri bölgesi dahil, bayt).
 */
export function sample_gguf_file_size(): number;

/**
 * Dosya yüklemeden denemek için sentetik, Llama-3 8B boyutlarında bir GGUF **başlığı**.
 */
export function sample_gguf_header(): Uint8Array;

/**
 * Paket sürümü.
 */
export function version(): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_ggufsession_free: (a: number, b: number) => void;
    readonly default_plan_input_json: () => [number, number];
    readonly ggufsession_advance: (a: number, b: number, c: number, d: number) => [number, number, number, number];
    readonly ggufsession_metadata_json: (a: number) => [number, number, number, number];
    readonly ggufsession_new: (a: number) => [number, number, number];
    readonly ggufsession_plan_json: (a: number, b: number, c: number, d: number, e: number) => [number, number, number, number];
    readonly ggufsession_summary_json: (a: number) => [number, number, number, number];
    readonly ggufsession_tensors_json: (a: number) => [number, number, number, number];
    readonly gpu_presets_json: () => [number, number];
    readonly sample_gguf_file_size: () => number;
    readonly sample_gguf_header: () => [number, number];
    readonly version: () => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
