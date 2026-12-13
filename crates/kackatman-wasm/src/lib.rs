//! # kackatman-wasm
//!
//! `gguf-meta` ve `vram-plan` için `wasm-bindgen` bağlayıcıları. Tüm yapılandırılmış
//! çıktılar JSON dizgesi olarak döner (`JSON.parse` ile okunur); bu, `u64`/`BigInt`
//! karmaşasından kaçınır ve çıktıyı tarayıcıda hata ayıklamayı kolaylaştırır.
//!
//! Tipik akış (Web Worker içinde):
//!
//! ```text
//! const s = new GgufSession(file.size);
//! let win = new Uint8Array(0), start = 0;
//! for (;;) {
//!   const r = JSON.parse(s.advance(start, win));
//!   if (r.status === "done") break;
//!   start = r.offset;
//!   win = new Uint8Array(await file.slice(r.offset, r.offset + Math.max(r.len, 1 << 20)).arrayBuffer());
//! }
//! const summary = JSON.parse(s.summary_json());
//! const { plan, command } = JSON.parse(s.plan_json(JSON.stringify(input), file.name));
//! ```

use gguf_meta::{GgufFile, ModelSummary, Parser, Progress, fixture::Fixture, summarize};
use vram_plan::{GPU_PRESETS, PlanInput, llama_server_command, plan};
use wasm_bindgen::prelude::*;

/// JS'ten gelen `f64` ofset/boyutu `u64`'e çevirir (negatif, NaN ve 2^53 üstü reddedilir).
fn to_u64(v: f64, what: &str) -> Result<u64, String> {
    if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= 9_007_199_254_740_991.0 {
        Ok(v as u64)
    } else {
        Err(format!("{what} geçersiz: {v}"))
    }
}

fn json<T: serde::Serialize>(v: &T) -> Result<String, String> {
    serde_json::to_string(v).map_err(|e| format!("JSON üretilemedi: {e}"))
}

/// Artımlı ayrıştırma oturumu.
#[wasm_bindgen]
pub struct GgufSession {
    parser: Parser,
    file: Option<GgufFile>,
    summary: Option<ModelSummary>,
}

impl GgufSession {
    fn advance_inner(&mut self, window_start: f64, window: &[u8]) -> Result<String, String> {
        if self.file.is_some() {
            return Ok(r#"{"status":"done"}"#.to_owned());
        }
        let start = to_u64(window_start, "pencere başlangıcı")?;
        match self
            .parser
            .advance(start, window)
            .map_err(|e| e.to_string())?
        {
            Progress::NeedMore(req) => Ok(format!(
                r#"{{"status":"need","offset":{},"len":{}}}"#,
                req.offset, req.len
            )),
            Progress::Done(file) => {
                self.summary = Some(summarize(&file));
                self.file = Some(*file);
                Ok(r#"{"status":"done"}"#.to_owned())
            }
        }
    }

    fn summary_ref(&self) -> Result<&ModelSummary, String> {
        self.summary
            .as_ref()
            .ok_or_else(|| "ayrıştırma henüz bitmedi".to_owned())
    }

    fn plan_inner(&self, input_json: &str, model_path: &str) -> Result<String, String> {
        let summary = self.summary_ref()?;
        let input: PlanInput =
            serde_json::from_str(input_json).map_err(|e| format!("geçersiz plan girdisi: {e}"))?;
        let p = plan(summary, &input);
        let command = llama_server_command(&p, model_path);
        json(&serde_json::json!({ "plan": p, "command": command }))
    }
}

#[wasm_bindgen]
impl GgufSession {
    /// `file_size`: dosyanın tam boyutu (bayt).
    #[wasm_bindgen(constructor)]
    pub fn new(file_size: f64) -> Result<GgufSession, JsError> {
        let size = to_u64(file_size, "dosya boyutu").map_err(|e| JsError::new(&e))?;
        Ok(Self {
            parser: Parser::new(size),
            file: None,
            summary: None,
        })
    }

    /// `window`, dosyanın `window_start` konumundan başlayan baytlarıdır.
    ///
    /// Dönüş: `{"status":"need","offset":N,"len":M}` (en az `M` bayt oku) veya
    /// `{"status":"done"}`. Bozuk dosyada hata fırlatır (Türkçe mesaj).
    pub fn advance(&mut self, window_start: f64, window: &[u8]) -> Result<String, JsError> {
        self.advance_inner(window_start, window)
            .map_err(|e| JsError::new(&e))
    }

    /// Model özeti (`ModelSummary`) JSON'u.
    pub fn summary_json(&self) -> Result<String, JsError> {
        self.summary_ref()
            .and_then(json)
            .map_err(|e| JsError::new(&e))
    }

    /// Tensör tablosu JSON'u.
    pub fn tensors_json(&self) -> Result<String, JsError> {
        self.file
            .as_ref()
            .ok_or_else(|| "ayrıştırma henüz bitmedi".to_owned())
            .and_then(|f| json(&f.tensors))
            .map_err(|e| JsError::new(&e))
    }

    /// Üstveri girdileri JSON'u (anahtar, tip adı, değer).
    pub fn metadata_json(&self) -> Result<String, JsError> {
        self.file
            .as_ref()
            .ok_or_else(|| "ayrıştırma henüz bitmedi".to_owned())
            .and_then(|f| {
                let rows: Vec<_> = f
                    .metadata
                    .iter()
                    .map(|e| {
                        serde_json::json!({
                            "key": e.key,
                            "type": e.value.type_name(),
                            "value": e.value,
                        })
                    })
                    .collect();
                json(&rows)
            })
            .map_err(|e| JsError::new(&e))
    }

    /// `PlanInput` JSON'undan `{plan, command}` JSON'u üretir. `model_path`, komuttaki model yolu.
    pub fn plan_json(&self, input_json: &str, model_path: &str) -> Result<String, JsError> {
        self.plan_inner(input_json, model_path)
            .map_err(|e| JsError::new(&e))
    }
}

/// Hazır GPU listesi JSON'u.
#[wasm_bindgen]
pub fn gpu_presets_json() -> String {
    serde_json::to_string(GPU_PRESETS).unwrap_or_else(|_| "[]".to_owned())
}

/// Varsayılan `PlanInput` JSON'u.
#[wasm_bindgen]
pub fn default_plan_input_json() -> String {
    serde_json::to_string(&PlanInput::default()).unwrap_or_else(|_| "{}".to_owned())
}

fn sample_fixture() -> Fixture {
    Fixture::llama_like(32, 4096, 14336, 32, 8, 128_256)
}

/// Dosya yüklemeden denemek için sentetik, Llama-3 8B boyutlarında bir GGUF **başlığı**.
#[wasm_bindgen]
pub fn sample_gguf_header() -> Vec<u8> {
    sample_fixture().build()
}

/// [`sample_gguf_header`] için "gerçek dosya" boyutu (veri bölgesi dahil, bayt).
#[wasm_bindgen]
pub fn sample_gguf_file_size() -> f64 {
    sample_fixture().total_file_size() as f64
}

/// Paket sürümü.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(bytes: &[u8], size: u64) -> GgufSession {
        let mut s = GgufSession {
            parser: Parser::new(size),
            file: None,
            summary: None,
        };
        let mut start = 0u64;
        let mut win: &[u8] = &[];
        loop {
            let r: serde_json::Value =
                serde_json::from_str(&s.advance_inner(start as f64, win).unwrap()).unwrap();
            if r["status"] == "done" {
                return s;
            }
            start = r["offset"].as_u64().unwrap();
            let len = r["len"].as_u64().unwrap().max(1 << 16);
            let end = ((start + len) as usize).min(bytes.len());
            win = &bytes[start as usize..end];
        }
    }

    #[test]
    fn ornek_model_uctan_uca() {
        let bytes = sample_gguf_header();
        let s = run(&bytes, sample_gguf_file_size() as u64);
        let summary: serde_json::Value =
            serde_json::from_str(&json(s.summary_ref().unwrap()).unwrap()).unwrap();
        assert_eq!(summary["architecture"], "llama");
        assert_eq!(summary["block_count"], 32);

        let out = s
            .plan_inner(r#"{"vram_mib":8192,"ctx":4096}"#, "ornek.gguf")
            .unwrap();
        let v: serde_json::Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["plan"]["status"], "full");
        assert_eq!(v["plan"]["recommended_ngl"], 33);
        assert!(v["command"].as_str().unwrap().contains("--n-gpu-layers 33"));
    }

    #[test]
    fn hatali_girdiler() {
        assert!(to_u64(-1.0, "x").is_err());
        assert!(to_u64(f64::NAN, "x").is_err());
        assert!(to_u64(1.5, "x").is_err());
        assert!(to_u64(1e300, "x").is_err());
        assert_eq!(to_u64(42.0, "x"), Ok(42));
        let mut s = GgufSession {
            parser: Parser::new(100),
            file: None,
            summary: None,
        };
        assert!(s.advance_inner(0.0, b"NOTGGUF_NOTGGUF").is_err());
        assert!(
            s.plan_inner("{}", "m.gguf").is_err(),
            "bitmeden plan istenemez"
        );
    }

    #[test]
    fn presetler_json() {
        let v: serde_json::Value = serde_json::from_str(&gpu_presets_json()).unwrap();
        assert!(v.as_array().unwrap().len() >= 10);
    }
}
