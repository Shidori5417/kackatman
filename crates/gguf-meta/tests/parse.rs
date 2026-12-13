//! gguf-meta entegrasyon testleri: elle üretilmiş sentetik GGUF fixture'ları.

use gguf_meta::fixture::Fixture;
use gguf_meta::{
    GgmlType, ParseError, Parser, Progress, Value, parse_bytes, parse_prefix, parse_with,
    summarize, vtype,
};

fn small_llama() -> Fixture {
    Fixture::llama_like(4, 256, 512, 8, 4, 300)
}

// ---------- Başarılı ayrıştırma ----------

#[test]
fn v3_llama_ayristirilir() {
    let fx = small_llama();
    let bytes = fx.build();
    let file = parse_bytes(&bytes).unwrap();
    assert_eq!(file.version, 3);
    assert_eq!(file.architecture(), Some("llama"));
    assert_eq!(file.meta_u64("llama.block_count"), Some(4));
    assert_eq!(file.tensors.len(), 1 + 4 * 9 + 2);
    assert_eq!(
        file.data_offset as usize,
        bytes.len(),
        "veri, dolgulu başlığın hemen ardından başlar"
    );
    assert!(file.header_end <= file.data_offset && file.data_offset.is_multiple_of(32));
    // Veri bölgesi yazılmadığı için "dosya eksik" uyarısı beklenir.
    assert!(file.warnings.iter().any(|w| w.contains("dosya sınırının")));
}

#[test]
fn v2_ayni_icerikle_ayristirilir() {
    let v3 = parse_bytes(&small_llama().build()).unwrap();
    let v2 = parse_bytes(&small_llama().version(2).build()).unwrap();
    assert_eq!(v2.version, 2);
    assert_eq!(v2.metadata, v3.metadata);
    assert_eq!(v2.tensors, v3.tensors);
}

#[test]
fn tam_dosya_boyutuyla_uyari_yok() {
    let fx = small_llama();
    let header = fx.build();
    let total = fx.total_file_size();
    match parse_prefix(&header, total).unwrap() {
        Progress::Done(f) => {
            assert!(f.warnings.is_empty(), "{:?}", f.warnings);
            assert_eq!(f.file_size, total);
        }
        Progress::NeedMore(_) => panic!("başlık eksiksiz olmalı"),
    }
}

#[test]
fn tum_skaler_tipler_okunur() {
    let bytes = Fixture::new()
        .kv_u8("t.u8", 200)
        .kv_i8("t.i8", -5)
        .kv_u16("t.u16", 60000)
        .kv_i16("t.i16", -300)
        .kv_u32("t.u32", 4_000_000_000)
        .kv_i32("t.i32", -70_000)
        .kv_u64("t.u64", u64::MAX - 1)
        .kv_i64("t.i64", -(1 << 40))
        .kv_f32("t.f32", 1.5)
        .kv_f64("t.f64", -2.25)
        .kv_bool("t.bool", true)
        .kv_str("t.str", "merhaba ğüşiöç")
        .build();
    let f = parse_bytes(&bytes).unwrap();
    assert_eq!(f.meta("t.u8"), Some(&Value::U8(200)));
    assert_eq!(f.meta("t.i8"), Some(&Value::I8(-5)));
    assert_eq!(f.meta("t.u16"), Some(&Value::U16(60000)));
    assert_eq!(f.meta("t.i16"), Some(&Value::I16(-300)));
    assert_eq!(f.meta("t.u32"), Some(&Value::U32(4_000_000_000)));
    assert_eq!(f.meta("t.i32"), Some(&Value::I32(-70_000)));
    assert_eq!(f.meta("t.u64"), Some(&Value::U64(u64::MAX - 1)));
    assert_eq!(f.meta("t.i64"), Some(&Value::I64(-(1 << 40))));
    assert_eq!(f.meta("t.f32"), Some(&Value::F32(1.5)));
    assert_eq!(f.meta("t.f64"), Some(&Value::F64(-2.25)));
    assert_eq!(f.meta("t.bool"), Some(&Value::Bool(true)));
    assert_eq!(f.meta_str("t.str"), Some("merhaba ğüşiöç"));
    // Negatif tamsayı `as_u64` olarak okunamaz.
    assert_eq!(f.meta("t.i32").and_then(Value::as_u64), None);
    assert_eq!(f.meta_u64("t.u16"), Some(60000));
}

#[test]
fn diziler_kucuk_tutulur_buyuk_atlanir() {
    let bytes = Fixture::new()
        .kv_array_u32("t.small", &[1, 2, 3])
        .kv_array_str("t.tags", &["a", "bb"])
        .kv_token_array("t.tokens", 5000)
        .kv_zero_array("t.types", vtype::I32, 4, 5000)
        .kv_nested_array("t.nested", 3, 7)
        .kv_u32("t.after", 42)
        .build();
    let f = parse_bytes(&bytes).unwrap();
    assert_eq!(
        f.meta("t.small").unwrap().as_u64_array(),
        Some(vec![1, 2, 3])
    );
    assert_eq!(
        f.meta("t.tags"),
        Some(&Value::Array(vec![
            Value::String("a".into()),
            Value::String("bb".into())
        ]))
    );
    assert_eq!(
        f.meta("t.tokens"),
        Some(&Value::ArraySummary {
            elem_type: vtype::STRING,
            len: 5000
        })
    );
    assert_eq!(
        f.meta("t.types"),
        Some(&Value::ArraySummary {
            elem_type: vtype::I32,
            len: 5000
        })
    );
    assert_eq!(
        f.meta("t.nested"),
        Some(&Value::ArraySummary {
            elem_type: vtype::ARRAY,
            len: 3
        })
    );
    // Dizilerden sonraki girdi doğru konumdan okunmalı.
    assert_eq!(f.meta_u64("t.after"), Some(42));
    assert_eq!(f.metadata.len(), 6);
}

#[test]
fn cok_uzun_dizge_saklanirken_kesilir() {
    let long = "ç".repeat(10_000);
    let bytes = Fixture::new().kv_str("t.long", &long).build();
    let f = parse_bytes(&bytes).unwrap();
    let s = f.meta_str("t.long").unwrap();
    assert!(s.len() <= gguf_meta::MAX_STORED_STRING + 4);
    assert!(s.ends_with('…'));
}

#[test]
fn ozel_hizalama_kullanilir() {
    let fx = Fixture::new()
        .alignment(64)
        .tensor("a.weight", &[32], GgmlType::F32)
        .tensor("b.weight", &[32], GgmlType::F32);
    let bytes = fx.build();
    let f = parse_prefix(&bytes, fx.total_file_size()).unwrap();
    let Progress::Done(f) = f else { panic!() };
    assert_eq!(f.alignment, 64);
    assert_eq!(f.data_offset % 64, 0);
    assert_eq!(f.tensors[1].offset, 128); // 32 x f32 = 128 bayt, 64 hizalı
    assert!(f.warnings.is_empty(), "{:?}", f.warnings);
}

#[test]
fn gecersiz_hizalama_uyari_verir() {
    let bytes = Fixture::new().kv_u32("general.alignment", 48).build();
    let f = parse_bytes(&bytes).unwrap();
    assert_eq!(f.alignment, 32);
    assert!(f.warnings.iter().any(|w| w.contains("general.alignment")));
}

// ---------- Tensör boyutları ----------

#[test]
fn tensor_boyutlari_ggml_tipine_gore() {
    let bytes = Fixture::new()
        .tensor("f32", &[100], GgmlType::F32)
        .tensor("q4_0", &[64, 3], GgmlType::Q4_0)
        .tensor("q4_k", &[512, 2], GgmlType::Q4_K)
        .tensor("q6_k", &[256], GgmlType::Q6_K)
        .tensor("q8_0", &[32, 4], GgmlType::Q8_0)
        .tensor("iq4_xs", &[256], GgmlType::IQ4_XS)
        .tensor("bf16", &[10, 10], GgmlType::BF16)
        .build();
    let f = parse_bytes(&bytes).unwrap();
    let by = |n: &str| f.tensors.iter().find(|t| t.name == n).unwrap();
    assert_eq!(by("f32").n_bytes, 400);
    assert_eq!(by("q4_0").n_bytes, 6 * 18);
    assert_eq!(by("q4_k").n_bytes, 4 * 144);
    assert_eq!(by("q6_k").n_bytes, 210);
    assert_eq!(by("q8_0").n_bytes, 4 * 34);
    assert_eq!(by("iq4_xs").n_bytes, 136);
    assert_eq!(by("bf16").n_bytes, 200);
    assert_eq!(by("q4_k").n_elements, 1024);
    assert_eq!(by("q4_0").type_name, "Q4_0");
}

#[test]
fn bilinmeyen_tip_ofset_farkindan_tahmin_edilir() {
    let fx = Fixture::new()
        .tensor("a", &[64], GgmlType::F32)
        .tensor_raw("b", &[64], 99, 320)
        .tensor("c", &[64], GgmlType::F32);
    let bytes = fx.build();
    let Progress::Done(f) = parse_prefix(&bytes, fx.total_file_size()).unwrap() else {
        panic!()
    };
    let b = &f.tensors[1];
    assert!(b.size_estimated);
    assert_eq!(b.type_name, "type#99");
    assert_eq!(b.n_bytes, 320); // 320 zaten 32'nin katı
    assert!(f.warnings.iter().any(|w| w.contains("type#99")));
}

#[test]
fn ozet_katman_ve_kuantizasyon_dagilimi() {
    let fx = Fixture::llama_like(4, 256, 512, 8, 4, 300);
    let bytes = fx.build();
    let Progress::Done(f) = parse_prefix(&bytes, fx.total_file_size()).unwrap() else {
        panic!()
    };
    let s = summarize(&f);
    assert_eq!(s.architecture, "llama");
    assert_eq!(s.quantization, "Q4_K_M");
    assert_eq!(s.block_count, 4);
    assert_eq!(s.weights.layer_bytes.len(), 4);
    assert!(s.weights.layer_bytes.windows(2).all(|w| w[0] == w[1]));
    assert!(s.weights.has_output_weight);
    // output.weight Q6_K [256, 300] + output_norm F32 [256]
    let out = GgmlType::Q6_K.tensor_bytes(256, 256 * 300).unwrap() + 256 * 4;
    assert_eq!(s.weights.output_bytes, out);
    assert_eq!(s.weights.gpu_head_bytes(), out);
    assert_eq!(
        s.weights.token_embd_bytes,
        GgmlType::Q4_K.tensor_bytes(256, 256 * 300).unwrap()
    );
    assert_eq!(s.vocab_size, Some(300));
    assert_eq!(s.head_count, Some(8));
    assert_eq!(s.head_count_kv, Some(4));
    assert_eq!(s.context_length, Some(8192));
    let total: u64 = s.quant_distribution.iter().map(|q| q.bytes).sum();
    assert_eq!(total, s.tensor_bytes_total);
    let pct: f64 = s.quant_distribution.iter().map(|q| q.percent_bytes).sum();
    assert!((pct - 100.0).abs() < 1e-6);
    // Bayta göre azalan sıralama.
    assert!(
        s.quant_distribution
            .windows(2)
            .all(|w| w[0].bytes >= w[1].bytes)
    );
    assert_eq!(s.quant_distribution[0].type_name, "Q4_K");
    assert!(s.bits_per_weight > 4.0 && s.bits_per_weight < 6.0);
}

#[test]
fn bagli_cikis_token_embd_kopyasi_sayilir() {
    let fx = Fixture::new()
        .kv_str("general.architecture", "qwen2")
        .kv_u32("qwen2.block_count", 1)
        .tensor("token_embd.weight", &[256, 1000], GgmlType::Q4_K)
        .tensor("blk.0.attn_q.weight", &[256, 256], GgmlType::Q4_K)
        .tensor("output_norm.weight", &[256], GgmlType::F32);
    let bytes = fx.build();
    let s = summarize(&parse_bytes(&bytes).unwrap());
    assert!(!s.weights.has_output_weight);
    let embd = GgmlType::Q4_K.tensor_bytes(256, 256_000).unwrap();
    assert_eq!(s.weights.token_embd_bytes, embd);
    assert_eq!(s.weights.gpu_head_bytes(), embd + 256 * 4);
}

#[test]
fn katman_basina_kv_basligi_dizisi() {
    let bytes = Fixture::new()
        .kv_str("general.architecture", "lfm2")
        .kv_u32("lfm2.block_count", 4)
        .kv_array_u32("lfm2.attention.head_count_kv", &[0, 8, 0, 8])
        .build();
    let s = summarize(&parse_bytes(&bytes).unwrap());
    assert_eq!(s.head_count_kv, Some(8));
    assert_eq!(s.head_count_kv_per_layer, Some(vec![0, 8, 0, 8]));
}

#[test]
fn bolunmus_gguf_uyari_verir() {
    let bytes = Fixture::new()
        .kv_str("general.architecture", "llama")
        .kv_u32("split.no", 0)
        .kv_u32("split.count", 5)
        .build();
    let s = summarize(&parse_bytes(&bytes).unwrap());
    assert_eq!(s.split, Some((1, 5)));
    assert!(s.warnings.iter().any(|w| w.contains("Bölünmüş")));
}

#[test]
fn block_count_yoksa_tensor_adlarindan_cikarilir() {
    let bytes = Fixture::new()
        .kv_str("general.architecture", "llama")
        .tensor("blk.0.attn_q.weight", &[256, 256], GgmlType::Q4_K)
        .tensor("blk.2.attn_q.weight", &[256, 256], GgmlType::Q4_K)
        .build();
    let s = summarize(&parse_bytes(&bytes).unwrap());
    assert_eq!(s.block_count, 3);
    assert!(s.warnings.iter().any(|w| w.contains("block_count")));
}

// ---------- Artımlı okuma ----------

#[test]
fn kucuk_pencerelerle_ayni_sonuc() {
    let fx = Fixture::llama_like(3, 256, 512, 8, 4, 700);
    let bytes = fx.build();
    let size = fx.total_file_size();
    let reference = match parse_prefix(&bytes, size).unwrap() {
        Progress::Done(f) => *f,
        Progress::NeedMore(_) => panic!(),
    };
    for chunk in [1u64, 7, 64, 1000, 4096] {
        let mut reads = 0usize;
        let got = parse_with(size, chunk, |off, len| {
            reads += 1;
            let start = (off as usize).min(bytes.len());
            let end = ((off + len) as usize).min(bytes.len());
            bytes[start..end].to_vec()
        })
        .unwrap();
        assert_eq!(got, reference, "chunk={chunk}");
        assert!(reads >= 1);
    }
}

#[test]
fn buyuk_diziler_okunmadan_atlanir() {
    // 100k elemanlı f32 dizisi (400 KB) atlanırken pencere bunu kapsamamalı.
    let fx = Fixture::new()
        .kv_str("general.architecture", "llama")
        .kv_zero_array("t.big", vtype::F32, 4, 100_000)
        .kv_u32("t.after", 7)
        .tensor("token_embd.weight", &[256, 4], GgmlType::Q4_K);
    let bytes = fx.build();
    let size = fx.total_file_size();
    let mut max_read = 0u64;
    let f = parse_with(size, 64, |off, len| {
        max_read = max_read.max(len);
        let start = (off as usize).min(bytes.len());
        let end = ((off + len) as usize).min(bytes.len());
        bytes[start..end].to_vec()
    })
    .unwrap();
    assert_eq!(f.meta_u64("t.after"), Some(7));
    assert!(max_read < 10_000, "dizi atlanmadı: {max_read}");
}

#[test]
fn need_more_istegi_ilerler_ve_dosya_icinde_kalir() {
    let fx = small_llama();
    let bytes = fx.build();
    let size = fx.total_file_size();
    let mut parser = Parser::new(size);
    let mut last_offset = 0;
    let mut window: &[u8] = &[];
    let mut start = 0u64;
    loop {
        match parser.advance(start, window).unwrap() {
            Progress::Done(_) => break,
            Progress::NeedMore(req) => {
                assert!(req.offset >= last_offset);
                assert!(req.offset + req.len <= size);
                last_offset = req.offset;
                start = req.offset;
                let end = ((req.offset + req.len.max(256)) as usize).min(bytes.len());
                window = &bytes[req.offset as usize..end];
            }
        }
    }
}

// ---------- Bozuk dosyalar ----------

#[test]
fn gecersiz_imza() {
    assert_eq!(
        parse_bytes(b"NOTGGUF_AT_ALL_NOTGGUF_AT_ALL").unwrap_err(),
        ParseError::BadMagic
    );
}

#[test]
fn bos_ve_cok_kisa_dosya() {
    assert!(matches!(
        parse_bytes(b"").unwrap_err(),
        ParseError::Truncated { .. }
    ));
    assert!(matches!(
        parse_bytes(b"GGU").unwrap_err(),
        ParseError::Truncated { .. }
    ));
    // İmza tamam, sürüm yok.
    assert!(matches!(
        parse_bytes(b"GGUF").unwrap_err(),
        ParseError::Truncated { .. }
    ));
}

#[test]
fn desteklenmeyen_surumler() {
    for v in [0u32, 1, 4, 99] {
        let bytes = Fixture::new().version(v).build();
        assert_eq!(
            parse_bytes(&bytes).unwrap_err(),
            ParseError::UnsupportedVersion(v)
        );
    }
}

#[test]
fn big_endian_algilanir() {
    let mut bytes = Fixture::new().build();
    bytes[4..8].copy_from_slice(&3u32.to_be_bytes());
    assert_eq!(parse_bytes(&bytes).unwrap_err(), ParseError::BigEndian);
}

#[test]
fn kesik_dosya_her_noktada_hata_verir() {
    let fx = small_llama();
    let bytes = fx.build();
    // Başlığın her önekinde (dosya boyutu = önek boyutu) hata dönmeli, panik olmamalı.
    let mut step = 1;
    let mut n = 0;
    while n < bytes.len() {
        let r = parse_bytes(&bytes[..n]);
        assert!(r.is_err(), "n={n} için hata bekleniyordu");
        n += step;
        if n > 200 {
            step = 97;
        }
    }
}

#[test]
fn mantiksiz_sayaclar_reddedilir() {
    let mut bytes = Fixture::new().kv_u32("a", 1).build();
    bytes[16..24].copy_from_slice(&u64::MAX.to_le_bytes()); // kv_count
    assert!(matches!(
        parse_bytes(&bytes).unwrap_err(),
        ParseError::AbsurdCount { .. }
    ));
    let mut bytes = Fixture::new().kv_u32("a", 1).build();
    bytes[8..16].copy_from_slice(&(1u64 << 50).to_le_bytes()); // tensor_count
    assert!(matches!(
        parse_bytes(&bytes).unwrap_err(),
        ParseError::AbsurdCount { .. }
    ));
}

#[test]
fn bilinmeyen_deger_tipi() {
    let mut raw = Vec::new();
    raw.extend_from_slice(&1u64.to_le_bytes());
    raw.push(b'k');
    raw.extend_from_slice(&77u32.to_le_bytes()); // geçersiz tip
    raw.extend_from_slice(&[0; 8]);
    let bytes = Fixture::new().kv_raw(raw).build();
    assert_eq!(
        parse_bytes(&bytes).unwrap_err(),
        ParseError::UnknownValueType(77)
    );
}

#[test]
fn bilinmeyen_dizi_eleman_tipi() {
    let mut raw = Vec::new();
    raw.extend_from_slice(&1u64.to_le_bytes());
    raw.push(b'k');
    raw.extend_from_slice(&vtype::ARRAY.to_le_bytes());
    raw.extend_from_slice(&55u32.to_le_bytes());
    raw.extend_from_slice(&3u64.to_le_bytes());
    let bytes = Fixture::new().kv_raw(raw).build();
    assert_eq!(
        parse_bytes(&bytes).unwrap_err(),
        ParseError::UnknownValueType(55)
    );
}

#[test]
fn asiri_dizge_uzunlugu() {
    let mut raw = Vec::new();
    raw.extend_from_slice(&(1u64 << 40).to_le_bytes());
    let bytes = Fixture::new().kv_raw(raw).build();
    assert!(matches!(
        parse_bytes(&bytes).unwrap_err(),
        ParseError::StringTooLong(_)
    ));
}

#[test]
fn dizi_boyutu_tasmasi() {
    let mut raw = Vec::new();
    raw.extend_from_slice(&1u64.to_le_bytes());
    raw.push(b'k');
    raw.extend_from_slice(&vtype::ARRAY.to_le_bytes());
    raw.extend_from_slice(&vtype::U64.to_le_bytes());
    raw.extend_from_slice(&u64::MAX.to_le_bytes());
    let bytes = Fixture::new().kv_raw(raw).build();
    assert!(matches!(
        parse_bytes(&bytes).unwrap_err(),
        ParseError::ArrayOverflow { .. }
    ));
}

#[test]
fn dosyadan_buyuk_dizi_kesik_sayilir() {
    // 1M elemanlı dizi bildirilmiş ama dosya küçük.
    let mut raw = Vec::new();
    raw.extend_from_slice(&1u64.to_le_bytes());
    raw.push(b'k');
    raw.extend_from_slice(&vtype::ARRAY.to_le_bytes());
    raw.extend_from_slice(&vtype::U32.to_le_bytes());
    raw.extend_from_slice(&1_000_000u64.to_le_bytes());
    let bytes = Fixture::new().kv_raw(raw).build();
    assert!(matches!(
        parse_bytes(&bytes).unwrap_err(),
        ParseError::Truncated { .. }
    ));
}

fn bad_tensor(dims: &[u64], ty: u32) -> Vec<u8> {
    Fixture::new().tensor_raw("t.weight", dims, ty, 0).build()
}

#[test]
fn gecersiz_tensorler() {
    // Blok boyutuna bölünmeyen satır (Q4_K → 256).
    assert!(matches!(
        parse_bytes(&bad_tensor(&[100, 2], GgmlType::Q4_K.id())).unwrap_err(),
        ParseError::InvalidTensor { .. }
    ));
    // 5 boyut.
    assert!(matches!(
        parse_bytes(&bad_tensor(&[1, 1, 1, 1, 1], 0)).unwrap_err(),
        ParseError::InvalidTensor { .. }
    ));
    // 0 boyut sayısı.
    assert!(matches!(
        parse_bytes(&bad_tensor(&[], 0)).unwrap_err(),
        ParseError::InvalidTensor { .. }
    ));
    // Sıfır uzunluklu boyut.
    assert!(matches!(
        parse_bytes(&bad_tensor(&[0, 4], 0)).unwrap_err(),
        ParseError::InvalidTensor { .. }
    ));
    // Eleman sayısı taşması.
    assert!(matches!(
        parse_bytes(&bad_tensor(&[1 << 40, 1 << 40], 0)).unwrap_err(),
        ParseError::InvalidTensor { .. }
    ));
}

#[test]
fn json_serilestirme_calisir() {
    let fx = small_llama();
    let bytes = fx.build();
    let Progress::Done(f) = parse_prefix(&bytes, fx.total_file_size()).unwrap() else {
        panic!()
    };
    let s = summarize(&f);
    let json = serde_json::to_string(&s).unwrap();
    let back: gguf_meta::ModelSummary = serde_json::from_str(&json).unwrap();
    assert_eq!(back, s);
    // Dosya JSON'u da üretilebilir.
    assert!(
        serde_json::to_string(&*f)
            .unwrap()
            .contains("blk.0.attn_q.weight")
    );
}
