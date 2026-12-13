//! VRAM planı: önerilen `--n-gpu-layers`, katman başına bellek dökümü.
//!
//! # Model
//!
//! llama.cpp'de `-ngl = N` verildiğinde (N ≥ 1) çıkış katmanı (`output.weight` +
//! `output_norm`) ilk olarak GPU'ya alınır; kalan `N - 1` slot **son** tekrar eden
//! bloklara (`n_layer - (N-1) .. n_layer`) gider. Tam offload için `N = n_layer + 1`
//! gerekir. Giriş gömmesi (`token_embd.weight`) CPU'da kalır; ayrı `output.weight`
//! yoksa (bağlı/tied çıkış) `token_embd` çıkış katmanı için GPU'ya kopyalanır.
//!
//! GPU'daki bellek = ağırlıklar (blok başına gerçek bayt) + KV önbelleği
//! (yalnızca GPU'ya alınan bloklar için) + hesaplama tamponu (sezgisel) + çıkış başı.
//! Sürücü/backend ek yükü `reserve_mib` ile (varsayılan 512 MiB) ayrıca düşülür.
//!
//! Hesaplama tamponu ve backend ek yükü **sezgiseldir**; gerçek kullanım llama.cpp
//! sürümüne, backend'e (CUDA/Vulkan/SYCL) ve `--ubatch-size` değerine göre
//! [`ERROR_MARGIN`] kadar (≈ ±%10) sapabilir. Bu yüzden ayrıca bir
//! "muhafazakâr" öneri de verilir.

use gguf_meta::ModelSummary;
use serde::{Deserialize, Serialize};

const MIB: f64 = 1024.0 * 1024.0;

/// Tahminin tipik hata payı (oran). Muhafazakâr öneri bununla hesaplanır.
pub const ERROR_MARGIN: f64 = 0.10;
/// Varsayılan sürücü/masaüstü rezervi (MiB).
pub const DEFAULT_RESERVE_MIB: u64 = 512;
/// llama.cpp varsayılan mikro-batch boyutu.
pub const DEFAULT_UBATCH: u32 = 512;
/// llama.cpp KV bağlamını bu değerin katına yuvarlar.
const CTX_PAD: u32 = 256;
/// Hesaplama tamponunun sabit tabanı (MiB).
const COMPUTE_BASE_MIB: f64 = 128.0;

/// KV önbelleği veri tipi (`--cache-type-k/v`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum KvType {
    /// 16 bit kayan nokta (varsayılan, 2 bayt/eleman).
    #[default]
    #[serde(rename = "f16")]
    F16,
    /// 8 bit blok nicemleme (34/32 bayt/eleman). Flash attention gerektirir.
    #[serde(rename = "q8_0")]
    Q8_0,
    /// 4 bit blok nicemleme (18/32 bayt/eleman). Flash attention gerektirir.
    #[serde(rename = "q4_0")]
    Q4_0,
}

impl KvType {
    /// Eleman başına bayt.
    pub fn bytes_per_element(self) -> f64 {
        match self {
            Self::F16 => 2.0,
            Self::Q8_0 => 34.0 / 32.0,
            Self::Q4_0 => 18.0 / 32.0,
        }
    }

    /// llama.cpp komut satırı adı.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

/// Plan girdileri.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PlanInput {
    /// Toplam GPU VRAM (MiB).
    pub vram_mib: u64,
    /// Masaüstü/sürücü için ayrılan pay (MiB).
    pub reserve_mib: u64,
    /// Bağlam uzunluğu (`--ctx-size`).
    pub ctx: u32,
    /// KV önbelleği tipi (K ve V için aynı).
    pub kv_type: KvType,
    /// Flash attention açık mı (`--flash-attn on`). Nicemlenmiş KV için zorunlu sayılır.
    pub flash_attn: bool,
    /// Mikro-batch boyutu (`--ubatch-size`).
    pub ubatch: u32,
}

impl Default for PlanInput {
    fn default() -> Self {
        Self {
            vram_mib: 8192,
            reserve_mib: DEFAULT_RESERVE_MIB,
            ctx: 4096,
            kv_type: KvType::F16,
            flash_attn: false,
            ubatch: DEFAULT_UBATCH,
        }
    }
}

/// Sığma durumu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitStatus {
    /// Tüm bloklar + çıkış katmanı VRAM'e sığıyor.
    Full,
    /// Bir kısım GPU'da, kalanı CPU'da.
    Partial,
    /// Tek bir blok bile sığmıyor.
    CpuOnly,
    /// Katman bilgisi yok; plan yapılamadı.
    Unknown,
}

/// Bir bloğun bellek dökümü.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayerPlan {
    /// Blok indeksi.
    pub index: u32,
    /// Ağırlık (MiB).
    pub weights_mib: f64,
    /// KV önbelleği (MiB).
    pub kv_mib: f64,
    /// `weights_mib + kv_mib`.
    pub total_mib: f64,
    /// Önerilen `ngl` ile GPU'ya alınıyor mu.
    pub on_gpu: bool,
}

/// Plan sonucu.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plan {
    /// Kullanılan girdiler.
    pub input: PlanInput,
    /// Flash attention fiilen açık mı (nicemlenmiş KV açtırır).
    pub flash_attn: bool,
    /// Rezerv düşüldükten sonra kullanılabilir VRAM (MiB).
    pub usable_mib: f64,
    /// Sığma durumu.
    pub status: FitStatus,
    /// Önerilen `--n-gpu-layers` (nominal tahmin).
    pub recommended_ngl: u32,
    /// Tahmin %10 fazla çıksa bile sığan `--n-gpu-layers` (OOM alırsanız bunu deneyin).
    pub conservative_ngl: u32,
    /// Tam offload değeri (`n_layer + 1`); katman bilgisi yoksa 0.
    pub max_ngl: u32,
    /// GPU'ya alınan tekrar eden blok sayısı.
    pub gpu_blocks: u32,
    /// GPU'daki ağırlıklar, çıkış başı dahil değil (MiB).
    pub weights_gpu_mib: f64,
    /// Çıkış katmanı (+ bağlıysa `token_embd` kopyası) (MiB).
    pub head_mib: f64,
    /// Diğer blok dışı küçük tensörler (MiB).
    pub other_mib: f64,
    /// GPU'daki KV önbelleği (MiB).
    pub kv_gpu_mib: f64,
    /// Hesaplama tamponu tahmini (MiB).
    pub compute_mib: f64,
    /// GPU'da toplam tahmini kullanım (MiB).
    pub total_gpu_mib: f64,
    /// Kullanılabilir VRAM'den kalan (MiB).
    pub free_mib: f64,
    /// Tüm blokların KV önbelleği (MiB).
    pub kv_total_mib: f64,
    /// Sistem RAM'inde kalacak ağırlıklar, giriş gömmesi dahil (MiB).
    pub ram_weights_mib: f64,
    /// Sistem RAM'inde kalacak KV önbelleği (MiB).
    pub ram_kv_mib: f64,
    /// Bu VRAM ile tam offload edilebilecek en büyük bağlam (modelin bağlamıyla sınırlı).
    pub max_ctx_full_offload: Option<u32>,
    /// Bağlam uzunluğunun 256'ya yuvarlanmış hali (KV hesabında kullanılan).
    pub ctx_padded: u32,
    /// Katman katman döküm.
    pub layers: Vec<LayerPlan>,
    /// Tipik tahmin hata payı (yüzde).
    pub error_margin_pct: f64,
    /// Uyarılar.
    pub warnings: Vec<String>,
}

struct Costs {
    /// Blok başına ağırlık (MiB).
    w: Vec<f64>,
    /// Blok başına KV (MiB).
    kv: Vec<f64>,
    head: f64,
    other: f64,
    compute: f64,
}

impl Costs {
    /// `[n-k, n)` bloklarının toplamı.
    fn suffix_sums(&self) -> Vec<f64> {
        let n = self.w.len();
        let mut out = vec![0.0; n + 1];
        for k in 1..=n {
            out[k] = out[k - 1] + self.w[n - k] + self.kv[n - k];
        }
        out
    }

    fn fixed(&self) -> f64 {
        self.head + self.other + self.compute
    }
}

fn ctx_padded(ctx: u32) -> u32 {
    ctx.max(1).div_ceil(CTX_PAD).saturating_mul(CTX_PAD)
}

fn effective_flash_attn(input: &PlanInput) -> bool {
    input.flash_attn || input.kv_type != KvType::F16
}

/// Hesaplama tamponu tahmini (MiB): sabit taban + ubatch aktivasyonları (+ flash attention kapalıysa
/// `ctx × ubatch × head × 4` dikkat skorları).
fn compute_buffer_mib(summary: &ModelSummary, ctx: u32, ubatch: u32, flash_attn: bool) -> f64 {
    let emb = f64::from(summary.embedding_length.unwrap_or(4096));
    let ffn = f64::from(summary.feed_forward_length.unwrap_or(0));
    let ffn = if ffn > 0.0 { ffn } else { emb * 3.5 };
    let heads = f64::from(summary.head_count.unwrap_or(32).max(1));
    let ub = f64::from(ubatch.max(1));
    let act = ub * (emb * 6.0 + ffn * 2.0) * 4.0 / MIB;
    let scores = if flash_attn {
        0.0
    } else {
        f64::from(ctx_padded(ctx)) * ub * heads * 4.0 / MIB
    };
    COMPUTE_BASE_MIB + act + scores
}

fn costs(summary: &ModelSummary, ctx: u32, input: &PlanInput, fa: bool) -> Costs {
    let n = summary.block_count as usize;
    let w: Vec<f64> = (0..n)
        .map(|i| summary.weights.layer_bytes.get(i).copied().unwrap_or(0) as f64 / MIB)
        .collect();

    let heads = summary.head_count.filter(|&h| h > 0);
    let emb = summary.embedding_length.filter(|&e| e > 0);
    let k_dim = summary
        .key_length
        .filter(|&k| k > 0)
        .or_else(|| emb.zip(heads).map(|(e, h)| e / h))
        .unwrap_or(128);
    let v_dim = summary.value_length.filter(|&v| v > 0).unwrap_or(k_dim);
    let default_kv_heads = summary
        .head_count_kv
        .filter(|&h| h > 0)
        .or(heads)
        .unwrap_or(8);
    let bpe = input.kv_type.bytes_per_element();
    let ctx_p = f64::from(ctx_padded(ctx));
    let kv: Vec<f64> = (0..n)
        .map(|i| {
            let h = summary
                .head_count_kv_per_layer
                .as_ref()
                .map_or(default_kv_heads, |per| per.get(i).copied().unwrap_or(0));
            ctx_p * f64::from(h) * f64::from(k_dim + v_dim) * bpe / MIB
        })
        .collect();

    Costs {
        w,
        kv,
        head: summary.weights.gpu_head_bytes() as f64 / MIB,
        other: summary.weights.other_bytes as f64 / MIB,
        compute: compute_buffer_mib(summary, ctx, input.ubatch, fa),
    }
}

/// `usable` bütçesine `factor` çarpanıyla sığan en büyük blok sayısı (≥ 1 değilse 0).
fn best_blocks(c: &Costs, suffix: &[f64], usable: f64, factor: f64) -> u32 {
    let n = c.w.len();
    for k in (1..=n).rev() {
        if (c.fixed() + suffix[k]) * factor <= usable {
            return k as u32;
        }
    }
    0
}

fn full_fits(summary: &ModelSummary, ctx: u32, input: &PlanInput, fa: bool, usable: f64) -> bool {
    let c = costs(summary, ctx, input, fa);
    let total: f64 = c.fixed() + c.w.iter().sum::<f64>() + c.kv.iter().sum::<f64>();
    total <= usable
}

/// Tam offload için en büyük bağlam (256'nın katı); 256 bile sığmıyorsa `None`.
fn max_ctx_full(summary: &ModelSummary, input: &PlanInput, fa: bool, usable: f64) -> Option<u32> {
    const LO: u32 = CTX_PAD;
    let hi_cap = summary
        .context_length
        .and_then(|c| u32::try_from(c).ok())
        .filter(|&c| c >= LO)
        .unwrap_or(1 << 20)
        .min(1 << 22);
    let hi_cap = (hi_cap / CTX_PAD) * CTX_PAD;
    if !full_fits(summary, LO, input, fa, usable) {
        return None;
    }
    if full_fits(summary, hi_cap, input, fa, usable) {
        return Some(hi_cap);
    }
    let (mut lo, mut hi) = (LO, hi_cap); // lo sığar, hi sığmaz
    while hi - lo > CTX_PAD {
        let mid = lo + ((hi - lo) / 2 / CTX_PAD).max(1) * CTX_PAD;
        if full_fits(summary, mid, input, fa, usable) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Some(lo)
}

const MLA_ARCHS: &[&str] = &["deepseek2", "deepseek3", "kimi-k2", "minicpm3"];

fn push_arch_warnings(summary: &ModelSummary, input: &PlanInput, w: &mut Vec<String>) {
    if summary.head_count_kv.is_none() && summary.head_count.is_none() {
        w.push(
            "Dikkat/KV başlık sayısı üstveride yok; KV boyutu varsayımla (8 başlık) hesaplandı."
                .into(),
        );
    }
    if input.kv_type != KvType::F16 && !input.flash_attn {
        w.push(format!(
            "KV tipi {} nicemlenmiş olduğu için flash attention zorunlu; komuta --flash-attn on eklendi.",
            input.kv_type.as_str()
        ));
    }
    if let Some(model_ctx) = summary.context_length
        && u64::from(input.ctx) > model_ctx
    {
        w.push(format!(
            "İstenen bağlam ({}) modelin eğitim bağlamını ({model_ctx}) aşıyor; kalite düşebilir.",
            input.ctx
        ));
    }
    if summary.sliding_window.is_some() {
        w.push("Model kayan pencere dikkati (SWA) kullanıyor: llama.cpp SWA katmanları için daha az KV ayırabilir, gösterilen KV üst sınırdır.".into());
    }
    if MLA_ARCHS.contains(&summary.architecture.as_str()) {
        w.push("MLA tabanlı mimari: KV önbelleği bu hesaptan farklı (genellikle çok daha küçük) olabilir.".into());
    }
    if summary.has_ssm {
        w.push("Durum-uzayı (SSM/Mamba) katmanları var: bunlar KV yerine sabit boyutlu durum tutar; tahmin yaklaşıktır.".into());
    }
    if summary.expert_count.unwrap_or(0) > 1 {
        w.push("MoE modeli: hesaplama tamponu hafife alınmış olabilir. Uzman ağırlıklarını CPU'da tutmak için llama.cpp'nin --n-cpu-moe seçeneğine bakın.".into());
    }
    if summary.split.is_some() {
        w.push("Bölünmüş GGUF: yalnızca bir parça analiz edildi, ağırlık boyutları eksik.".into());
    }
}

/// Bir model özeti için VRAM planı üretir.
pub fn plan(summary: &ModelSummary, input: &PlanInput) -> Plan {
    let fa = effective_flash_attn(input);
    let usable = input.vram_mib.saturating_sub(input.reserve_mib) as f64;
    let n = summary.block_count;
    let ctx_p = ctx_padded(input.ctx);
    let mut warnings = Vec::new();
    push_arch_warnings(summary, input, &mut warnings);

    let layers_known = n > 0 && summary.weights.layers_total() > 0;
    if !layers_known {
        warnings.push("Katman sayısı veya blok tensörleri bulunamadı; plan yapılamadı.".into());
        return Plan {
            input: *input,
            flash_attn: fa,
            usable_mib: usable,
            status: FitStatus::Unknown,
            recommended_ngl: 0,
            conservative_ngl: 0,
            max_ngl: 0,
            gpu_blocks: 0,
            weights_gpu_mib: 0.0,
            head_mib: 0.0,
            other_mib: 0.0,
            kv_gpu_mib: 0.0,
            compute_mib: 0.0,
            total_gpu_mib: 0.0,
            free_mib: usable,
            kv_total_mib: 0.0,
            ram_weights_mib: summary.tensor_bytes_total as f64 / MIB,
            ram_kv_mib: 0.0,
            max_ctx_full_offload: None,
            ctx_padded: ctx_p,
            layers: Vec::new(),
            error_margin_pct: ERROR_MARGIN * 100.0,
            warnings,
        };
    }

    let c = costs(summary, input.ctx, input, fa);
    let suffix = c.suffix_sums();
    let n_us = n as usize;

    let k = best_blocks(&c, &suffix, usable, 1.0);
    let k_cons = best_blocks(&c, &suffix, usable, 1.0 + ERROR_MARGIN);
    let to_ngl = |k: u32| if k == 0 { 0 } else { k + 1 };

    let status = if k == n {
        FitStatus::Full
    } else if k > 0 {
        FitStatus::Partial
    } else {
        FitStatus::CpuOnly
    };

    let kv_total: f64 = c.kv.iter().sum();
    let gpu_start = n_us - k as usize;
    let (weights_gpu, kv_gpu): (f64, f64) = if k > 0 {
        (
            c.w[gpu_start..].iter().sum(),
            c.kv[gpu_start..].iter().sum(),
        )
    } else {
        (0.0, 0.0)
    };
    let (head, other, compute) = if k > 0 {
        (c.head, c.other, c.compute)
    } else {
        (0.0, 0.0, 0.0)
    };
    let total_gpu = weights_gpu + kv_gpu + head + other + compute;

    let layers = (0..n_us)
        .map(|i| LayerPlan {
            index: i as u32,
            weights_mib: c.w[i],
            kv_mib: c.kv[i],
            total_mib: c.w[i] + c.kv[i],
            on_gpu: k > 0 && i >= gpu_start,
        })
        .collect();

    let tensor_mib = summary.tensor_bytes_total as f64 / MIB;
    if status == FitStatus::CpuOnly {
        warnings.push(
            "Seçilen VRAM'e tek bir blok bile sığmıyor (çıkış katmanı + hesaplama tamponu bütçeyi dolduruyor); --n-gpu-layers 0 önerilir. Bağlamı veya KV tipini küçültmeyi deneyin.".into(),
        );
    }
    if status == FitStatus::Partial && to_ngl(k_cons) != to_ngl(k) {
        warnings.push(format!(
            "Tahmin %{:.0} fazla çıkarsa bu değer taşabilir: OOM alırsanız --n-gpu-layers {} deneyin.",
            ERROR_MARGIN * 100.0,
            to_ngl(k_cons)
        ));
    }
    if status == FitStatus::Full && (total_gpu * (1.0 + ERROR_MARGIN)) > usable {
        warnings.push(format!(
            "Tam offload sınırda sığıyor (%{:.0} hata payıyla taşar); OOM alırsanız bağlamı küçültün veya --n-gpu-layers {} deneyin.",
            ERROR_MARGIN * 100.0,
            to_ngl(k_cons)
        ));
    }

    Plan {
        input: *input,
        flash_attn: fa,
        usable_mib: usable,
        status,
        recommended_ngl: to_ngl(k),
        conservative_ngl: to_ngl(k_cons),
        max_ngl: n + 1,
        gpu_blocks: k,
        weights_gpu_mib: weights_gpu,
        head_mib: head,
        other_mib: other,
        kv_gpu_mib: kv_gpu,
        compute_mib: compute,
        total_gpu_mib: total_gpu,
        free_mib: usable - total_gpu,
        kv_total_mib: kv_total,
        ram_weights_mib: (tensor_mib - weights_gpu - head - other).max(0.0),
        ram_kv_mib: (kv_total - kv_gpu).max(0.0),
        max_ctx_full_offload: max_ctx_full(summary, input, fa, usable),
        ctx_padded: ctx_p,
        layers,
        error_margin_pct: ERROR_MARGIN * 100.0,
        warnings,
    }
}
