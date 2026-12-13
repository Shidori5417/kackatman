//! Ayrıştırılmış başlıktan model özeti (mimari, katman başına bayt, kuantizasyon dağılımı).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::ggml::{GgmlType, file_type_name};
use crate::parser::GgufFile;
use crate::value::Value;

/// Bir kuantizasyon (ggml tipi) için toplam pay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantShare {
    /// Tip adı (örn. `Q4_K`).
    pub type_name: String,
    /// Bu tipteki tensör sayısı.
    pub tensors: u64,
    /// Bu tipteki toplam eleman (parametre) sayısı.
    pub params: u64,
    /// Toplam bayt.
    pub bytes: u64,
    /// Toplam tensör baytı içindeki yüzde.
    pub percent_bytes: f64,
    /// Eleman başına bit (bilinmiyorsa `None`).
    pub bits_per_weight: Option<f64>,
}

/// Ağırlıkların GPU/CPU yerleşimi açısından gruplanmış boyutları.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WeightBreakdown {
    /// `blk.N.*` tensörlerinin blok başına toplam baytı (`block_count` uzunluğunda).
    pub layer_bytes: Vec<u64>,
    /// Giriş gömmesi (`token_embd*`, `per_layer_token_embd*`): llama.cpp'de CPU'da kalır.
    pub input_embd_bytes: u64,
    /// `token_embd.weight` tek başına (bağlı çıkış olarak kopyalanırsa kullanılır).
    pub token_embd_bytes: u64,
    /// `output.weight` + `output.bias` + `output_norm.*` (çıkış katmanı).
    pub output_bytes: u64,
    /// Ayrı bir `output.weight` var mı? Yoksa çıkış `token_embd` ile bağlıdır (tied).
    pub has_output_weight: bool,
    /// Diğer blok dışı tensörler (`rope_freqs.weight` vb.) ve blok sayısını aşan indeksler.
    pub other_bytes: u64,
}

impl WeightBreakdown {
    /// Çıkış katmanının GPU'daki boyutu: ayrı `output.weight` yoksa llama.cpp
    /// `token_embd.weight`'i çıkış katmanına kopyalar.
    pub fn gpu_head_bytes(&self) -> u64 {
        if self.has_output_weight {
            self.output_bytes
        } else {
            self.output_bytes.saturating_add(self.token_embd_bytes)
        }
    }

    /// Blokların toplam baytı.
    pub fn layers_total(&self) -> u64 {
        self.layer_bytes.iter().sum()
    }
}

/// Model özeti.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelSummary {
    /// `general.name` (yoksa boş).
    pub name: String,
    /// `general.architecture` (yoksa `bilinmiyor`).
    pub architecture: String,
    /// `general.size_label` (örn. `8B`).
    pub size_label: Option<String>,
    /// GGUF sürümü.
    pub gguf_version: u32,
    /// Tensör sayısı.
    pub tensor_count: u64,
    /// Üstveri girdi sayısı.
    pub metadata_kv_count: u64,
    /// Dosya boyutu (bayt).
    pub file_size: u64,
    /// Başlığın (üstveri + tensör tablosu) bittiği konum.
    pub header_bytes: u64,
    /// `general.file_type` kimliği.
    pub file_type_id: Option<u32>,
    /// Kuantizasyon etiketi (`Q4_K_M`; `general.file_type` yoksa baskın tipten türetilir).
    pub quantization: String,
    /// Tensör boyutlarından hesaplanan toplam parametre sayısı.
    pub parameter_count: u64,
    /// Tüm tensörlerin toplam baytı.
    pub tensor_bytes_total: u64,
    /// Ağırlık başına ortalama bit (toplam bayt / parametre).
    pub bits_per_weight: f64,
    /// Blok (transformer katmanı) sayısı.
    pub block_count: u32,
    /// Eğitim bağlam uzunluğu.
    pub context_length: Option<u64>,
    /// Gömme boyutu.
    pub embedding_length: Option<u32>,
    /// FFN ara boyutu (dizi ise en büyük değer).
    pub feed_forward_length: Option<u32>,
    /// Dikkat başlığı sayısı (dizi ise en büyük değer).
    pub head_count: Option<u32>,
    /// KV başlığı sayısı (dizi ise en büyük değer).
    pub head_count_kv: Option<u32>,
    /// Katman başına KV başlığı sayıları (üstveri dizi ise; 0 = KV tutmayan katman).
    pub head_count_kv_per_layer: Option<Vec<u32>>,
    /// Anahtar başlık boyutu.
    pub key_length: Option<u32>,
    /// Değer başlık boyutu.
    pub value_length: Option<u32>,
    /// Sözlük boyutu.
    pub vocab_size: Option<u64>,
    /// MoE uzman sayısı.
    pub expert_count: Option<u32>,
    /// Token başına etkin uzman sayısı.
    pub expert_used_count: Option<u32>,
    /// Kayan pencere dikkati (SWA) pencere boyutu.
    pub sliding_window: Option<u64>,
    /// SSM / durum-uzayı (Mamba benzeri) katmanları içeriyor mu.
    pub has_ssm: bool,
    /// Tokenizer modeli (`tokenizer.ggml.model`).
    pub tokenizer_model: Option<String>,
    /// Bölünmüş GGUF: `(bu parçanın numarası, toplam parça)`.
    pub split: Option<(u32, u32)>,
    /// Ağırlık dağılımı.
    pub weights: WeightBreakdown,
    /// Kuantizasyon dağılımı (bayta göre azalan).
    pub quant_distribution: Vec<QuantShare>,
    /// Ayrıştırıcı ve özet uyarıları.
    pub warnings: Vec<String>,
}

fn layer_index(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn u32_or_max(v: Option<&Value>) -> (Option<u32>, Option<Vec<u32>>) {
    match v {
        Some(Value::Array(items)) => {
            let nums: Option<Vec<u32>> = items
                .iter()
                .map(|x| x.as_u64().and_then(|n| u32::try_from(n).ok()))
                .collect();
            match nums {
                Some(n) if !n.is_empty() => {
                    let max = n.iter().copied().max();
                    (max, Some(n))
                }
                _ => (None, None),
            }
        }
        Some(other) => (other.as_u64().and_then(|n| u32::try_from(n).ok()), None),
        None => (None, None),
    }
}

/// Başlıktan [`ModelSummary`] üretir.
pub fn summarize(file: &GgufFile) -> ModelSummary {
    let mut warnings = file.warnings.clone();
    let architecture = file
        .architecture()
        .map_or_else(|| "bilinmiyor".to_owned(), str::to_owned);
    let arch = |suffix: &str| file.arch_meta(suffix);

    // Katman sayısı: üstveri, yoksa tensör adlarından.
    let max_layer = file
        .tensors
        .iter()
        .filter_map(|t| layer_index(&t.name))
        .max();
    let meta_blocks = arch("block_count")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok());
    let block_count = match (meta_blocks, max_layer) {
        (Some(n), _) => n,
        (None, Some(m)) => {
            warnings.push(format!(
                "block_count üstverisi yok; tensör adlarından {} olarak çıkarıldı",
                m + 1
            ));
            u32::try_from(m + 1).unwrap_or(0)
        }
        (None, None) => 0,
    };

    // Tensör gruplama.
    let mut weights = WeightBreakdown {
        layer_bytes: vec![0; block_count as usize],
        ..WeightBreakdown::default()
    };
    let mut quant: BTreeMap<u32, (u64, u64, u64, String)> = BTreeMap::new();
    let mut parameter_count = 0u64;
    let mut tensor_bytes_total = 0u64;
    let mut overflow_layers = 0u64;
    let mut vocab_from_tensor: Option<u64> = None;
    for t in &file.tensors {
        parameter_count = parameter_count.saturating_add(t.n_elements);
        tensor_bytes_total = tensor_bytes_total.saturating_add(t.n_bytes);
        let q = quant
            .entry(t.type_id)
            .or_insert((0, 0, 0, t.type_name.clone()));
        q.0 += 1;
        q.1 = q.1.saturating_add(t.n_elements);
        q.2 = q.2.saturating_add(t.n_bytes);

        if let Some(i) = layer_index(&t.name) {
            match weights.layer_bytes.get_mut(i) {
                Some(slot) => *slot = slot.saturating_add(t.n_bytes),
                None => {
                    overflow_layers += 1;
                    weights.other_bytes = weights.other_bytes.saturating_add(t.n_bytes);
                }
            }
        } else if t.name.starts_with("token_embd") || t.name.starts_with("per_layer_token_embd") {
            weights.input_embd_bytes = weights.input_embd_bytes.saturating_add(t.n_bytes);
            if t.name == "token_embd.weight" {
                weights.token_embd_bytes = t.n_bytes;
                vocab_from_tensor = t.dims.get(1).copied();
            }
        } else if t.name.starts_with("output") {
            weights.output_bytes = weights.output_bytes.saturating_add(t.n_bytes);
            if t.name == "output.weight" {
                weights.has_output_weight = true;
            }
        } else {
            weights.other_bytes = weights.other_bytes.saturating_add(t.n_bytes);
        }
    }
    if overflow_layers > 0 {
        warnings.push(format!(
            "{overflow_layers} tensör block_count ({block_count}) dışındaki katman indekslerine ait (örn. MTP/nextn katmanları); 'diğer' olarak sayıldı"
        ));
    }

    let mut quant_distribution: Vec<QuantShare> = quant
        .into_iter()
        .map(|(id, (tensors, params, bytes, name))| QuantShare {
            bits_per_weight: GgmlType::from_id(id).map(GgmlType::bits_per_weight),
            percent_bytes: if tensor_bytes_total > 0 {
                bytes as f64 * 100.0 / tensor_bytes_total as f64
            } else {
                0.0
            },
            type_name: name,
            tensors,
            params,
            bytes,
        })
        .collect();
    quant_distribution.sort_by_key(|q| std::cmp::Reverse(q.bytes));

    let file_type_id = file
        .meta("general.file_type")
        .and_then(Value::as_u64)
        .and_then(|n| u32::try_from(n).ok());
    let quantization = file_type_id
        .and_then(file_type_name)
        .map(str::to_owned)
        .or_else(|| {
            // Norm vektörleri (F32) baskın görünmesin diye matris tiplerine bak.
            quant_distribution
                .iter()
                .find(|q| q.type_name != "F32")
                .or_else(|| quant_distribution.first())
                .map(|q| q.type_name.clone())
        })
        .unwrap_or_else(|| "bilinmiyor".to_owned());

    let (head_count, _) = u32_or_max(arch("attention.head_count"));
    let (head_count_kv, head_count_kv_per_layer) = u32_or_max(arch("attention.head_count_kv"));
    let (feed_forward_length, _) = u32_or_max(arch("feed_forward_length"));
    let as_u32 = |v: Option<&Value>| {
        v.and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
    };

    let vocab_size = arch("vocab_size")
        .and_then(Value::as_u64)
        .or_else(|| match file.meta("tokenizer.ggml.tokens") {
            Some(Value::ArraySummary { len, .. }) => Some(*len),
            Some(Value::Array(items)) => Some(items.len() as u64),
            _ => None,
        })
        .or(vocab_from_tensor);

    let split_no = file
        .meta_u64("split.no")
        .and_then(|n| u32::try_from(n).ok());
    let split_count = file
        .meta_u64("split.count")
        .and_then(|n| u32::try_from(n).ok());
    let split = match (split_no, split_count) {
        (Some(no), Some(count)) if count > 1 => {
            warnings.push(format!(
                "Bölünmüş GGUF ({}/{count}): yalnızca bu parça analiz edildi; parametre sayısı ve boyutlar eksik görünür, toplam bellek tüm parçalara bağlıdır",
                no + 1
            ));
            Some((no + 1, count))
        }
        _ => None,
    };

    let has_ssm = file
        .metadata
        .iter()
        .any(|e| e.key.contains(".ssm.") || e.key.contains(".wkv."));

    ModelSummary {
        name: file.meta_str("general.name").unwrap_or("").to_owned(),
        architecture,
        size_label: file.meta_str("general.size_label").map(str::to_owned),
        gguf_version: file.version,
        tensor_count: file.tensor_count,
        metadata_kv_count: file.metadata_kv_count,
        file_size: file.file_size,
        header_bytes: file.header_end,
        file_type_id,
        quantization,
        parameter_count,
        tensor_bytes_total,
        bits_per_weight: if parameter_count > 0 {
            tensor_bytes_total as f64 * 8.0 / parameter_count as f64
        } else {
            0.0
        },
        block_count,
        context_length: arch("context_length").and_then(Value::as_u64),
        embedding_length: as_u32(arch("embedding_length")),
        feed_forward_length,
        head_count,
        head_count_kv,
        head_count_kv_per_layer,
        key_length: as_u32(arch("attention.key_length")),
        value_length: as_u32(arch("attention.value_length")),
        vocab_size,
        expert_count: as_u32(arch("expert_count")),
        expert_used_count: as_u32(arch("expert_used_count")),
        sliding_window: arch("attention.sliding_window").and_then(Value::as_u64),
        has_ssm,
        tokenizer_model: file.meta_str("tokenizer.ggml.model").map(str::to_owned),
        split,
        weights,
        quant_distribution,
        warnings,
    }
}
