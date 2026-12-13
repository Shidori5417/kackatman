//! Kopyalanabilir `llama-server` komutu.

use crate::plan::{KvType, Plan};

/// Boşluk/özel karakter içeren yolu çift tırnağa alır (bash, PowerShell ve cmd için ortak).
fn quote(arg: &str) -> String {
    let safe = !arg.is_empty()
        && arg.chars().all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(c, '.' | '_' | '-' | '/' | '\\' | ':' | '+' | '=' | ',')
        });
    if safe {
        arg.to_owned()
    } else {
        format!("\"{}\"", arg.replace('"', "\\\""))
    }
}

/// Plan için tek satırlık `llama-server` komutu üretir.
///
/// * `--n-gpu-layers`: planın önerdiği değer (tam offload'da `n_layer + 1`).
/// * Nicemlenmiş KV önbelleği için `--cache-type-k/v` ve gerekli `--flash-attn on`.
pub fn llama_server_command(plan: &Plan, model_path: &str) -> String {
    let mut parts: Vec<String> = vec![
        "llama-server".into(),
        "--model".into(),
        quote(model_path),
        "--n-gpu-layers".into(),
        plan.recommended_ngl.to_string(),
        "--ctx-size".into(),
        plan.input.ctx.to_string(),
    ];
    if plan.input.kv_type != KvType::F16 {
        let t = plan.input.kv_type.as_str();
        parts.extend([
            "--cache-type-k".into(),
            t.into(),
            "--cache-type-v".into(),
            t.into(),
        ]);
    }
    if plan.flash_attn {
        parts.extend(["--flash-attn".into(), "on".into()]);
    }
    parts.extend([
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        "8080".into(),
    ]);
    parts.join(" ")
}
