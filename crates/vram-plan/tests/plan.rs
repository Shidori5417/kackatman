//! vram-plan deterministik testleri (sentetik GGUF fixture'ları üzerinden).

use gguf_meta::fixture::Fixture;
use gguf_meta::{GgmlType, ModelSummary, Progress, parse_prefix, summarize};
use vram_plan::{
    FitStatus, GPU_PRESETS, KvType, PlanInput, llama_server_command, plan, preset_by_id,
};

const MIB: f64 = 1024.0 * 1024.0;

fn summary_of(fx: &Fixture) -> ModelSummary {
    let bytes = fx.build();
    match parse_prefix(&bytes, fx.total_file_size()).unwrap() {
        Progress::Done(f) => summarize(&f),
        Progress::NeedMore(_) => panic!("başlık eksik"),
    }
}

fn tiny() -> ModelSummary {
    summary_of(&Fixture::llama_like(4, 256, 512, 8, 4, 300))
}

/// Llama-3 8B boyutlarında (32 blok, 4096 gömme, 8 KV başlığı, 128k sözlük) sentetik model.
fn llama8b() -> ModelSummary {
    summary_of(&Fixture::llama_like(32, 4096, 14336, 32, 8, 128_256))
}

fn input(vram_gib: u64, ctx: u32) -> PlanInput {
    PlanInput {
        vram_mib: vram_gib * 1024,
        ctx,
        ..PlanInput::default()
    }
}

#[test]
fn kucuk_model_tam_offload_n_plus_1() {
    let p = plan(&tiny(), &PlanInput::default());
    assert_eq!(p.status, FitStatus::Full);
    assert_eq!(p.recommended_ngl, 5);
    assert_eq!(p.max_ngl, 5);
    assert_eq!(p.gpu_blocks, 4);
    assert!(p.layers.iter().all(|l| l.on_gpu));
    assert!(p.free_mib > 0.0);
    assert_eq!(p.layers.len(), 4);
}

#[test]
fn bellek_dokumu_toplami_tutarli() {
    let s = tiny();
    let p = plan(&s, &PlanInput::default());
    let sum_w: f64 = p.layers.iter().map(|l| l.weights_mib).sum();
    let sum_kv: f64 = p.layers.iter().map(|l| l.kv_mib).sum();
    assert!((p.weights_gpu_mib - sum_w).abs() < 1e-9);
    assert!((p.kv_gpu_mib - sum_kv).abs() < 1e-9);
    let total = p.weights_gpu_mib + p.kv_gpu_mib + p.head_mib + p.other_mib + p.compute_mib;
    assert!((p.total_gpu_mib - total).abs() < 1e-9);
    assert!((p.free_mib - (p.usable_mib - p.total_gpu_mib)).abs() < 1e-9);
    // Tam offload'da RAM'de yalnızca giriş gömmesi kalır.
    let embd = s.weights.token_embd_bytes as f64 / MIB;
    assert!(
        (p.ram_weights_mib - embd).abs() < 1e-6,
        "{}",
        p.ram_weights_mib
    );
    assert_eq!(p.ram_kv_mib, 0.0);
}

#[test]
fn kv_boyutu_formulle_ayni() {
    // ctx 4096 (256'nın katı), 4 KV başlığı, key=value=256/8=32 → 4096*4*64 eleman/blok.
    let s = tiny();
    let elems = 4096.0 * 4.0 * 64.0;
    for (kv, bpe) in [
        (KvType::F16, 2.0),
        (KvType::Q8_0, 34.0 / 32.0),
        (KvType::Q4_0, 18.0 / 32.0),
    ] {
        let p = plan(
            &s,
            &PlanInput {
                kv_type: kv,
                ..PlanInput::default()
            },
        );
        for l in &p.layers {
            assert!((l.kv_mib - elems * bpe / MIB).abs() < 1e-9, "{kv:?}");
        }
    }
}

#[test]
fn baglam_256ya_yuvarlanir() {
    let s = tiny();
    let a = plan(&s, &input(8, 4097));
    let b = plan(&s, &input(8, 4352));
    assert_eq!(a.ctx_padded, 4352);
    assert_eq!(a.layers[0].kv_mib, b.layers[0].kv_mib);
}

#[test]
fn llama_8b_8gb_kartta_makul_sonuc() {
    let s = llama8b();
    assert_eq!(s.block_count, 32);
    assert!(s.parameter_count > 7_500_000_000 && s.parameter_count < 8_500_000_000);
    let p = plan(&s, &input(8, 4096));
    // ~4.9 GB ağırlık + 0.5 GB KV + ~0.3 GB tampon: 7.5 GiB'e sığar.
    assert_eq!(p.status, FitStatus::Full, "{p:#?}");
    assert_eq!(p.recommended_ngl, 33);
    // 16k bağlamda KV 2 GiB'e çıkar → artık sığmamalı veya sınırda olmalı; ngl azalmaz-artmaz tutarlı.
    let p16 = plan(&s, &input(8, 16384));
    assert!(p16.recommended_ngl <= p.recommended_ngl);
}

#[test]
fn kismi_offload_maksimal_ve_butceyi_asmaz() {
    let s = llama8b();
    let p = plan(&s, &input(4, 4096)); // 4 GiB kart
    assert_eq!(p.status, FitStatus::Partial, "{p:#?}");
    assert!(p.recommended_ngl >= 2 && p.recommended_ngl <= 32);
    assert_eq!(p.recommended_ngl, p.gpu_blocks + 1);
    assert!(p.total_gpu_mib <= p.usable_mib);
    // GPU'ya son bloklar alınır.
    let first_gpu = p.layers.iter().position(|l| l.on_gpu).unwrap();
    assert_eq!(first_gpu, 32 - p.gpu_blocks as usize);
    assert!(p.layers[first_gpu..].iter().all(|l| l.on_gpu));
    assert!(p.layers[..first_gpu].iter().all(|l| !l.on_gpu));
    // Bir blok daha eklense bütçe aşılırdı (maksimallik).
    let next = &p.layers[first_gpu - 1];
    assert!(p.total_gpu_mib + next.total_mib > p.usable_mib);
    // RAM tarafı: kalan bloklar + giriş gömmesi.
    assert!(p.ram_weights_mib > 0.0 && p.ram_kv_mib > 0.0);
    assert!(p.conservative_ngl <= p.recommended_ngl);
}

#[test]
fn cok_kucuk_vram_cpu_only() {
    let s = llama8b();
    let p = plan(
        &s,
        &PlanInput {
            vram_mib: 1024,
            reserve_mib: 512,
            ..PlanInput::default()
        },
    );
    assert_eq!(p.status, FitStatus::CpuOnly);
    assert_eq!(p.recommended_ngl, 0);
    assert_eq!(p.gpu_blocks, 0);
    assert_eq!(p.total_gpu_mib, 0.0);
    assert!(p.layers.iter().all(|l| !l.on_gpu));
    assert!(p.warnings.iter().any(|w| w.contains("tek bir blok")));
    assert!(p.max_ctx_full_offload.is_none());
}

#[test]
fn rezerv_butceden_dusulur() {
    let s = llama8b();
    let a = plan(&s, &input(6, 4096));
    let b = plan(
        &s,
        &PlanInput {
            reserve_mib: 2048,
            ..input(6, 4096)
        },
    );
    assert_eq!(a.usable_mib, 6.0 * 1024.0 - 512.0);
    assert_eq!(b.usable_mib, 6.0 * 1024.0 - 2048.0);
    assert!(b.recommended_ngl <= a.recommended_ngl);
}

#[test]
fn baglam_arttikca_ngl_azalir_monoton() {
    let s = llama8b();
    let mut prev = u32::MAX;
    for ctx in [2048, 4096, 8192, 16384, 32768, 65536] {
        let p = plan(&s, &input(8, ctx));
        assert!(p.recommended_ngl <= prev, "ctx={ctx}");
        prev = p.recommended_ngl;
    }
    assert!(prev < 33, "64k bağlam 8 GB'a tam sığmamalı");
}

#[test]
fn nicemlenmis_kv_daha_az_yer_kaplar_ve_flash_attention_acar() {
    let s = llama8b();
    let f16 = plan(&s, &input(8, 16384));
    let q8 = plan(
        &s,
        &PlanInput {
            kv_type: KvType::Q8_0,
            ..input(8, 16384)
        },
    );
    let q4 = plan(
        &s,
        &PlanInput {
            kv_type: KvType::Q4_0,
            ..input(8, 16384)
        },
    );
    assert!(q8.kv_total_mib < f16.kv_total_mib);
    assert!(q4.kv_total_mib < q8.kv_total_mib);
    assert!(!f16.flash_attn);
    assert!(q8.flash_attn && q4.flash_attn);
    assert!(q8.recommended_ngl >= f16.recommended_ngl);
}

#[test]
fn flash_attention_hesaplama_tamponunu_kucultur() {
    let s = llama8b();
    let off = plan(&s, &input(8, 8192));
    let on = plan(
        &s,
        &PlanInput {
            flash_attn: true,
            ..input(8, 8192)
        },
    );
    assert!(on.compute_mib < off.compute_mib);
    // Fark tam olarak dikkat skorları: ctx * ubatch * head * 4 bayt.
    let scores = 8192.0 * 512.0 * 32.0 * 4.0 / MIB;
    assert!((off.compute_mib - on.compute_mib - scores).abs() < 1e-9);
}

#[test]
fn bagli_cikis_token_embd_kopyasi_gpu_ya_sayilir() {
    let fx = Fixture::new()
        .kv_str("general.architecture", "qwen2")
        .kv_u32("qwen2.block_count", 2)
        .kv_u32("qwen2.embedding_length", 256)
        .kv_u32("qwen2.attention.head_count", 8)
        .kv_u32("qwen2.attention.head_count_kv", 2)
        .tensor("token_embd.weight", &[256, 1000], GgmlType::Q4_K)
        .tensor("blk.0.attn_q.weight", &[256, 256], GgmlType::Q4_K)
        .tensor("blk.1.attn_q.weight", &[256, 256], GgmlType::Q4_K)
        .tensor("output_norm.weight", &[256], GgmlType::F32);
    let p = plan(&summary_of(&fx), &PlanInput::default());
    let embd = GgmlType::Q4_K.tensor_bytes(256, 256_000).unwrap() as f64;
    let norm = 256.0 * 4.0;
    assert!((p.head_mib - (embd + norm) / MIB).abs() < 1e-9);
    assert_eq!(p.recommended_ngl, 3);
}

#[test]
fn katman_basina_kv_basligi_dizisi_sifir_katmanlar_kv_tutmaz() {
    let fx = Fixture::new()
        .kv_str("general.architecture", "lfm2")
        .kv_u32("lfm2.block_count", 4)
        .kv_u32("lfm2.embedding_length", 256)
        .kv_u32("lfm2.attention.head_count", 8)
        .kv_array_u32("lfm2.attention.head_count_kv", &[0, 4, 0, 4])
        .tensor("blk.0.a.weight", &[256, 256], GgmlType::Q8_0)
        .tensor("blk.1.a.weight", &[256, 256], GgmlType::Q8_0)
        .tensor("blk.2.a.weight", &[256, 256], GgmlType::Q8_0)
        .tensor("blk.3.a.weight", &[256, 256], GgmlType::Q8_0)
        .tensor("output.weight", &[256, 100], GgmlType::Q8_0);
    let p = plan(&summary_of(&fx), &PlanInput::default());
    assert_eq!(p.layers[0].kv_mib, 0.0);
    assert_eq!(p.layers[2].kv_mib, 0.0);
    assert!(p.layers[1].kv_mib > 0.0);
    assert_eq!(p.layers[1].kv_mib, p.layers[3].kv_mib);
}

#[test]
fn tam_offload_icin_en_buyuk_baglam_dogru() {
    let s = llama8b();
    let t256 = plan(&s, &input(64, 256)).total_gpu_mib;
    let vram = (t256 + 400.0 + 512.0).ceil() as u64;
    let base = PlanInput {
        vram_mib: vram,
        ..PlanInput::default()
    };
    let p = plan(&s, &base);
    let max = p.max_ctx_full_offload.expect("256 bağlam sığmalı");
    assert!(
        max >= 256 && max.is_multiple_of(256) && max < 8192,
        "max={max}"
    );
    let at = plan(&s, &PlanInput { ctx: max, ..base });
    let over = plan(
        &s,
        &PlanInput {
            ctx: max + 256,
            ..base
        },
    );
    assert_eq!(at.status, FitStatus::Full);
    assert_ne!(over.status, FitStatus::Full);
}

#[test]
fn max_baglam_model_baglamiyla_sinirlanir() {
    let p = plan(&tiny(), &input(24, 4096));
    assert_eq!(p.max_ctx_full_offload, Some(8192)); // fixture context_length = 8192
}

#[test]
fn katman_bilgisi_yoksa_unknown() {
    let fx = Fixture::new().kv_str("general.architecture", "llama");
    let p = plan(&summary_of(&fx), &PlanInput::default());
    assert_eq!(p.status, FitStatus::Unknown);
    assert_eq!(p.recommended_ngl, 0);
    assert!(p.layers.is_empty());
    assert!(!p.warnings.is_empty());
}

#[test]
fn bellek_uyarilari() {
    let s = tiny();
    let p = plan(&s, &input(8, 32768)); // model ctx 8192
    assert!(p.warnings.iter().any(|w| w.contains("eğitim bağlamını")));
    let q = plan(
        &s,
        &PlanInput {
            kv_type: KvType::Q8_0,
            ..PlanInput::default()
        },
    );
    assert!(q.warnings.iter().any(|w| w.contains("flash attention")));
}

#[test]
fn plan_deterministik_ve_json_uyumlu() {
    let s = llama8b();
    let a = plan(&s, &input(8, 8192));
    let b = plan(&s, &input(8, 8192));
    assert_eq!(a, b);
    let json = serde_json::to_string(&a).unwrap();
    let back: vram_plan::Plan = serde_json::from_str(&json).unwrap();
    assert_eq!(back, a);
    // Eksik alanlar varsayılanla tamamlanır.
    let inp: PlanInput = serde_json::from_str(r#"{"vram_mib":12288,"kv_type":"q8_0"}"#).unwrap();
    assert_eq!(inp.vram_mib, 12288);
    assert_eq!(inp.kv_type, KvType::Q8_0);
    assert_eq!(inp.ctx, PlanInput::default().ctx);
}

#[test]
fn komut_uretimi() {
    let s = llama8b();
    let p = plan(&s, &input(8, 4096));
    let cmd = llama_server_command(&p, "Llama-3.1-8B-Q4_K_M.gguf");
    assert_eq!(
        cmd,
        "llama-server --model Llama-3.1-8B-Q4_K_M.gguf --n-gpu-layers 33 --ctx-size 4096 --host 127.0.0.1 --port 8080"
    );

    let q = plan(
        &s,
        &PlanInput {
            kv_type: KvType::Q8_0,
            ..input(8, 8192)
        },
    );
    let cmd = llama_server_command(&q, "C:\\modeller\\benim model.gguf");
    assert!(cmd.contains("--model \"C:\\modeller\\benim model.gguf\""));
    assert!(cmd.contains("--cache-type-k q8_0 --cache-type-v q8_0"));
    assert!(cmd.contains("--flash-attn on"));
    assert!(cmd.contains(&format!("--n-gpu-layers {}", q.recommended_ngl)));
    assert!(cmd.contains("--ctx-size 8192"));
}

#[test]
fn gpu_hazir_ayarlari() {
    let mut ids: Vec<&str> = GPU_PRESETS.iter().map(|p| p.id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), GPU_PRESETS.len(), "kimlikler benzersiz olmalı");
    for id in [
        "arc-a750-8",
        "arc-a770-8",
        "arc-a770-16",
        "arc-b580-12",
        "rtx-3060-12",
        "rtx-4060-8",
        "rx-7600-8",
    ] {
        assert!(preset_by_id(id).is_some(), "{id} eksik");
    }
    assert_eq!(preset_by_id("arc-b580-12").unwrap().vram_mib, 12 * 1024);
    assert!(preset_by_id("yok").is_none());
}
