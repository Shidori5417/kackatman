//! Elle üretilmiş sentetik GGUF dosyaları.
//!
//! Gerçek model indirmeden ayrıştırıcıyı ve bellek planlayıcısını sınamak için.
//! Üretilen bayt dizisi yalnızca **başlıktır** (üstveri + tensör tablosu +
//! hizalama dolgusu); tensör verisi yazılmaz. Dosya boyutu gerekirse
//! [`Fixture::total_file_size`] ile ayrıca verilir.

use crate::ggml::GgmlType;
use crate::parser::DEFAULT_ALIGNMENT;
use crate::value::vtype;

/// Sentetik GGUF üreticisi.
#[derive(Debug, Clone)]
pub struct Fixture {
    version: u32,
    alignment: u64,
    kvs: Vec<Vec<u8>>,
    tensors: Vec<(String, Vec<u64>, u32, u64)>,
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn kv_header(key: &str, ty: u32) -> Vec<u8> {
    let mut b = Vec::new();
    push_str(&mut b, key);
    b.extend_from_slice(&ty.to_le_bytes());
    b
}

impl Fixture {
    /// Boş bir v3 dosyası.
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: DEFAULT_ALIGNMENT,
            kvs: Vec::new(),
            tensors: Vec::new(),
        }
    }

    /// GGUF sürümü (2 veya 3; diğerleri hata durumlarını sınamak içindir).
    pub fn version(mut self, v: u32) -> Self {
        self.version = v;
        self
    }

    /// `general.alignment` üstverisini yazar ve hizalamayı değiştirir.
    pub fn alignment(mut self, a: u32) -> Self {
        self.alignment = u64::from(a);
        self.kv_u32("general.alignment", a)
    }

    /// `uint8` değer.
    pub fn kv_u8(mut self, key: &str, v: u8) -> Self {
        let mut b = kv_header(key, vtype::U8);
        b.push(v);
        self.kvs.push(b);
        self
    }

    /// `int8` değer.
    pub fn kv_i8(mut self, key: &str, v: i8) -> Self {
        let mut b = kv_header(key, vtype::I8);
        b.push(v as u8);
        self.kvs.push(b);
        self
    }

    /// `uint16` değer.
    pub fn kv_u16(mut self, key: &str, v: u16) -> Self {
        let mut b = kv_header(key, vtype::U16);
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push(b);
        self
    }

    /// `int16` değer.
    pub fn kv_i16(mut self, key: &str, v: i16) -> Self {
        let mut b = kv_header(key, vtype::I16);
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push(b);
        self
    }

    /// `uint32` değer.
    pub fn kv_u32(mut self, key: &str, v: u32) -> Self {
        let mut b = kv_header(key, vtype::U32);
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push(b);
        self
    }

    /// `int32` değer.
    pub fn kv_i32(mut self, key: &str, v: i32) -> Self {
        let mut b = kv_header(key, vtype::I32);
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push(b);
        self
    }

    /// `uint64` değer.
    pub fn kv_u64(mut self, key: &str, v: u64) -> Self {
        let mut b = kv_header(key, vtype::U64);
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push(b);
        self
    }

    /// `int64` değer.
    pub fn kv_i64(mut self, key: &str, v: i64) -> Self {
        let mut b = kv_header(key, vtype::I64);
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push(b);
        self
    }

    /// `float32` değer.
    pub fn kv_f32(mut self, key: &str, v: f32) -> Self {
        let mut b = kv_header(key, vtype::F32);
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push(b);
        self
    }

    /// `float64` değer.
    pub fn kv_f64(mut self, key: &str, v: f64) -> Self {
        let mut b = kv_header(key, vtype::F64);
        b.extend_from_slice(&v.to_le_bytes());
        self.kvs.push(b);
        self
    }

    /// `bool` değer.
    pub fn kv_bool(mut self, key: &str, v: bool) -> Self {
        let mut b = kv_header(key, vtype::BOOL);
        b.push(u8::from(v));
        self.kvs.push(b);
        self
    }

    /// Dizge değer.
    pub fn kv_str(mut self, key: &str, v: &str) -> Self {
        let mut b = kv_header(key, vtype::STRING);
        push_str(&mut b, v);
        self.kvs.push(b);
        self
    }

    /// `uint32` dizisi.
    pub fn kv_array_u32(mut self, key: &str, items: &[u32]) -> Self {
        let mut b = kv_header(key, vtype::ARRAY);
        b.extend_from_slice(&vtype::U32.to_le_bytes());
        b.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for i in items {
            b.extend_from_slice(&i.to_le_bytes());
        }
        self.kvs.push(b);
        self
    }

    /// Dizge dizisi.
    pub fn kv_array_str(mut self, key: &str, items: &[&str]) -> Self {
        let mut b = kv_header(key, vtype::ARRAY);
        b.extend_from_slice(&vtype::STRING.to_le_bytes());
        b.extend_from_slice(&(items.len() as u64).to_le_bytes());
        for i in items {
            push_str(&mut b, i);
        }
        self.kvs.push(b);
        self
    }

    /// `n` elemanlı `tok_<i>` dizge dizisi (tokenizer sözlüğü benzeri).
    pub fn kv_token_array(mut self, key: &str, n: u64) -> Self {
        let mut b = kv_header(key, vtype::ARRAY);
        b.extend_from_slice(&vtype::STRING.to_le_bytes());
        b.extend_from_slice(&n.to_le_bytes());
        for i in 0..n {
            push_str(&mut b, &format!("tok_{i}"));
        }
        self.kvs.push(b);
        self
    }

    /// `len` elemanlı, sıfır dolu sabit boyutlu dizi (örn. `token_type`).
    pub fn kv_zero_array(mut self, key: &str, elem_type: u32, elem_size: u64, len: u64) -> Self {
        let mut b = kv_header(key, vtype::ARRAY);
        b.extend_from_slice(&elem_type.to_le_bytes());
        b.extend_from_slice(&len.to_le_bytes());
        b.resize(b.len() + (len * elem_size) as usize, 0);
        self.kvs.push(b);
        self
    }

    /// İç içe dizi: `outer` adet, her biri `inner` elemanlı `uint32` dizisi.
    pub fn kv_nested_array(mut self, key: &str, outer: u64, inner: u64) -> Self {
        let mut b = kv_header(key, vtype::ARRAY);
        b.extend_from_slice(&vtype::ARRAY.to_le_bytes());
        b.extend_from_slice(&outer.to_le_bytes());
        for _ in 0..outer {
            b.extend_from_slice(&vtype::U32.to_le_bytes());
            b.extend_from_slice(&inner.to_le_bytes());
            b.resize(b.len() + (inner * 4) as usize, 0);
        }
        self.kvs.push(b);
        self
    }

    /// Ham bir üstveri girdisi (bozuk dosya senaryoları için).
    pub fn kv_raw(mut self, bytes: Vec<u8>) -> Self {
        self.kvs.push(bytes);
        self
    }

    /// Tensör ekler; bayt boyutu ggml tipinden hesaplanır.
    ///
    /// # Panics
    ///
    /// İlk boyut blok boyutuna bölünmüyorsa.
    pub fn tensor(self, name: &str, dims: &[u64], ty: GgmlType) -> Self {
        let n: u64 = dims.iter().product();
        let size = ty
            .tensor_bytes(dims[0], n)
            .expect("fixture: ilk boyut blok boyutuna bölünmeli");
        self.tensor_raw(name, dims, ty.id(), size)
    }

    /// Ham tip kimliği ve açık bayt boyutuyla tensör ekler (bilinmeyen tipler için).
    pub fn tensor_raw(mut self, name: &str, dims: &[u64], type_id: u32, size: u64) -> Self {
        self.tensors
            .push((name.to_owned(), dims.to_vec(), type_id, size));
        self
    }

    /// Tensör verisinin toplam (hizalı) boyutu.
    pub fn data_len(&self) -> u64 {
        let a = self.alignment;
        self.tensors
            .iter()
            .map(|t| t.3.div_ceil(a) * a)
            .sum::<u64>()
    }

    /// Başlığı üretir (dolgu dahil).
    pub fn build(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&self.version.to_le_bytes());
        buf.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());
        for kv in &self.kvs {
            buf.extend_from_slice(kv);
        }
        let mut offset = 0u64;
        for (name, dims, ty, size) in &self.tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&ty.to_le_bytes());
            buf.extend_from_slice(&offset.to_le_bytes());
            offset += size.div_ceil(self.alignment) * self.alignment;
        }
        let padded = (buf.len() as u64).div_ceil(self.alignment) * self.alignment;
        buf.resize(padded as usize, 0);
        buf
    }

    /// Veri bölgesi dahil, gerçek bir dosyanın olacağı boyut.
    pub fn total_file_size(&self) -> u64 {
        self.build().len() as u64 + self.data_len()
    }

    /// Llama benzeri, Q4_K_M'e benzeyen karışık kuantizasyonlu sentetik model.
    ///
    /// `emb` ve `ffn` 256'nın katı olmalıdır (K-quant satır kuralı).
    pub fn llama_like(
        n_layer: u32,
        emb: u32,
        ffn: u32,
        heads: u32,
        kv_heads: u32,
        vocab: u32,
    ) -> Self {
        let e = u64::from(emb);
        let f = u64::from(ffn);
        let v = u64::from(vocab);
        let kv_dim = u64::from(emb / heads) * u64::from(kv_heads);
        let mut fx = Self::new()
            .kv_str("general.architecture", "llama")
            .kv_str("general.name", "Sentetik Llama")
            .kv_str("general.size_label", "sentetik")
            .kv_u32("general.file_type", 15)
            .kv_u32("llama.block_count", n_layer)
            .kv_u32("llama.context_length", 8192)
            .kv_u32("llama.embedding_length", emb)
            .kv_u32("llama.feed_forward_length", ffn)
            .kv_u32("llama.attention.head_count", heads)
            .kv_u32("llama.attention.head_count_kv", kv_heads)
            .kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-5)
            .kv_str("tokenizer.ggml.model", "gpt2")
            .kv_token_array("tokenizer.ggml.tokens", v)
            .kv_zero_array("tokenizer.ggml.token_type", vtype::I32, 4, v)
            .tensor("token_embd.weight", &[e, v], GgmlType::Q4_K);
        for i in 0..n_layer {
            fx = fx
                .tensor(&format!("blk.{i}.attn_norm.weight"), &[e], GgmlType::F32)
                .tensor(&format!("blk.{i}.attn_q.weight"), &[e, e], GgmlType::Q4_K)
                .tensor(
                    &format!("blk.{i}.attn_k.weight"),
                    &[e, kv_dim],
                    GgmlType::Q4_K,
                )
                .tensor(
                    &format!("blk.{i}.attn_v.weight"),
                    &[e, kv_dim],
                    GgmlType::Q6_K,
                )
                .tensor(
                    &format!("blk.{i}.attn_output.weight"),
                    &[e, e],
                    GgmlType::Q4_K,
                )
                .tensor(&format!("blk.{i}.ffn_norm.weight"), &[e], GgmlType::F32)
                .tensor(&format!("blk.{i}.ffn_gate.weight"), &[e, f], GgmlType::Q4_K)
                .tensor(&format!("blk.{i}.ffn_up.weight"), &[e, f], GgmlType::Q4_K)
                .tensor(&format!("blk.{i}.ffn_down.weight"), &[f, e], GgmlType::Q6_K);
        }
        fx.tensor("output_norm.weight", &[e], GgmlType::F32).tensor(
            "output.weight",
            &[e, v],
            GgmlType::Q6_K,
        )
    }
}

impl Default for Fixture {
    fn default() -> Self {
        Self::new()
    }
}
