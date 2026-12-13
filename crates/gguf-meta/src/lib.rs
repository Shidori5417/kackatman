//! # gguf-meta
//!
//! Saf Rust, G/Ç içermeyen, artımlı GGUF (v2/v3) başlık ayrıştırıcısı.
//!
//! * [`Parser`]: dosyanın pencerelerini besleyerek ilerleyen durum makinesi
//!   ([`Progress::NeedMore`] ile bir sonraki okunacak aralığı söyler). Tarayıcıda
//!   `Blob.slice`, HTTP'de `Range` isteği, testte bellek dilimi sürebilir.
//! * [`GgufFile`]: üstveri girdileri + tensör tablosu (boyutlar ggml tipine göre hesaplanır).
//! * [`summarize`]: mimari, katman başına bayt, kuantizasyon dağılımı gibi türetilmiş özet.
//! * [`fixture`]: sentetik GGUF üreticisi (testler ve örnek model için).
//!
//! ```
//! use gguf_meta::{fixture::Fixture, parse_bytes, summarize};
//!
//! let bytes = Fixture::llama_like(2, 256, 512, 8, 4, 1024).build();
//! let file = parse_bytes(&bytes).unwrap();
//! let summary = summarize(&file);
//! assert_eq!(summary.architecture, "llama");
//! assert_eq!(summary.block_count, 2);
//! ```

mod error;
pub mod fixture;
mod ggml;
mod parser;
mod summary;
mod value;

pub use error::ParseError;
pub use ggml::{GgmlType, file_type_name, type_name_for_id};
pub use parser::{
    DEFAULT_ALIGNMENT, GGUF_MAGIC, GgufFile, MetaEntry, Parser, Progress, ReadRequest, TensorInfo,
    parse_bytes, parse_prefix, parse_with,
};
pub use summary::{ModelSummary, QuantShare, WeightBreakdown, summarize};
pub use value::{MAX_STORED_STRING, Value, elem_type_name, vtype};
