// Rust (gguf-meta / vram-plan) JSON çıktılarının TypeScript karşılıkları.

export interface QuantShare {
  type_name: string;
  tensors: number;
  params: number;
  bytes: number;
  percent_bytes: number;
  bits_per_weight: number | null;
}

export interface WeightBreakdown {
  layer_bytes: number[];
  input_embd_bytes: number;
  token_embd_bytes: number;
  output_bytes: number;
  has_output_weight: boolean;
  other_bytes: number;
}

export interface ModelSummary {
  name: string;
  architecture: string;
  size_label: string | null;
  gguf_version: number;
  tensor_count: number;
  metadata_kv_count: number;
  file_size: number;
  header_bytes: number;
  file_type_id: number | null;
  quantization: string;
  parameter_count: number;
  tensor_bytes_total: number;
  bits_per_weight: number;
  block_count: number;
  context_length: number | null;
  embedding_length: number | null;
  feed_forward_length: number | null;
  head_count: number | null;
  head_count_kv: number | null;
  head_count_kv_per_layer: number[] | null;
  key_length: number | null;
  value_length: number | null;
  vocab_size: number | null;
  expert_count: number | null;
  expert_used_count: number | null;
  sliding_window: number | null;
  has_ssm: boolean;
  tokenizer_model: string | null;
  split: [number, number] | null;
  weights: WeightBreakdown;
  quant_distribution: QuantShare[];
  warnings: string[];
}

export interface TensorInfo {
  name: string;
  dims: number[];
  type_id: number;
  type_name: string;
  offset: number;
  n_elements: number;
  n_bytes: number;
  size_estimated: boolean;
}

export type MetaValue =
  | { type: "Array"; value: MetaValue[] }
  | { type: "ArraySummary"; value: { elem_type: number; len: number } }
  | { type: "String"; value: string }
  | { type: "Bool"; value: boolean }
  | { type: string; value: number };

export interface MetaRow {
  key: string;
  type: string;
  value: MetaValue;
}

export type KvType = "f16" | "q8_0" | "q4_0";
export type FitStatus = "full" | "partial" | "cpu_only" | "unknown";

export interface PlanInput {
  vram_mib: number;
  reserve_mib: number;
  ctx: number;
  kv_type: KvType;
  flash_attn: boolean;
  ubatch: number;
}

export interface LayerPlan {
  index: number;
  weights_mib: number;
  kv_mib: number;
  total_mib: number;
  on_gpu: boolean;
}

export interface Plan {
  input: PlanInput;
  flash_attn: boolean;
  usable_mib: number;
  status: FitStatus;
  recommended_ngl: number;
  conservative_ngl: number;
  max_ngl: number;
  gpu_blocks: number;
  weights_gpu_mib: number;
  head_mib: number;
  other_mib: number;
  kv_gpu_mib: number;
  compute_mib: number;
  total_gpu_mib: number;
  free_mib: number;
  kv_total_mib: number;
  ram_weights_mib: number;
  ram_kv_mib: number;
  max_ctx_full_offload: number | null;
  ctx_padded: number;
  layers: LayerPlan[];
  error_margin_pct: number;
  warnings: string[];
}

export interface GpuPreset {
  id: string;
  name: string;
  vendor: string;
  vram_mib: number;
}

export interface ReadStats {
  /** Dosyadan fiilen okunan bayt. */
  bytesRead: number;
  /** Okuma isteği (slice / Range) sayısı. */
  requests: number;
  /** Toplam süre (ms). */
  ms: number;
}

export interface AnalysisResult {
  summary: ModelSummary;
  tensors: TensorInfo[];
  metadata: MetaRow[];
  stats: ReadStats;
  /** Komutta kullanılacak model yolu (dosya adı). */
  modelPath: string;
  /** Kaynak etiketi: yerel dosya, Hugging Face veya örnek. */
  source: "file" | "huggingface" | "sample";
}
