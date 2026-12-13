//! # vram-plan
//!
//! "Bu model benim GPU'ma sığar mı?" hesabı: bir [`gguf_meta::ModelSummary`],
//! GPU VRAM'i, bağlam uzunluğu ve KV tipi verildiğinde önerilen
//! `--n-gpu-layers` değerini, katman başına bellek dökümünü ve kopyalanabilir
//! bir `llama-server` komutunu üretir.
//!
//! Hesap deterministiktir ve G/Ç yapmaz. Ayrıntılı model için bkz. [`plan`].
//!
//! ```
//! use gguf_meta::{fixture::Fixture, parse_bytes, summarize};
//! use vram_plan::{FitStatus, PlanInput, llama_server_command, plan};
//!
//! let bytes = Fixture::llama_like(4, 256, 512, 8, 4, 300).build();
//! let summary = summarize(&parse_bytes(&bytes).unwrap());
//! let p = plan(&summary, &PlanInput::default());
//! assert_eq!(p.status, FitStatus::Full);
//! assert_eq!(p.recommended_ngl, 5); // n_layer + 1
//! assert!(llama_server_command(&p, "model.gguf").contains("--n-gpu-layers 5"));
//! ```

mod command;
mod plan;
mod presets;

pub use command::llama_server_command;
pub use plan::{
    DEFAULT_RESERVE_MIB, DEFAULT_UBATCH, ERROR_MARGIN, FitStatus, KvType, LayerPlan, Plan,
    PlanInput, plan,
};
pub use presets::{GPU_PRESETS, GpuPreset, preset_by_id};
