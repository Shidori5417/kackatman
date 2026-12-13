//! Artımlı (resumable) GGUF başlık ayrıştırıcısı.
//!
//! Ayrıştırıcı hiçbir G/Ç yapmaz: sürücü (tarayıcıda `Blob.slice`, HTTP `Range`,
//! testlerde bir bellek dilimi) dosyanın bir penceresini verir; ayrıştırıcı ya
//! sonucu döndürür ya da bir sonraki okunması gereken aralığı ister
//! ([`Progress::NeedMore`]). Büyük diziler (tokenizer sözlüğü) belleğe alınmadan
//! atlanır; böylece 40 GB'lık bir dosyada bile yalnızca başlık okunur.

use serde::Serialize;

use crate::error::ParseError;
use crate::ggml::{GgmlType, type_name_for_id};
use crate::value::{MAX_STORED_STRING, Value, fixed_size, vtype};

/// GGUF imzası.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Varsayılan veri hizalaması (`general.alignment` yoksa).
pub const DEFAULT_ALIGNMENT: u64 = 32;

/// Tek bir dizge için üst sınır (16 MiB).
const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
/// Tensör adı için üst sınır.
const MAX_TENSOR_NAME_LEN: u64 = 64 * 1024;
/// Bu uzunluğa kadar olan sayısal diziler tüm elemanlarıyla saklanır.
const SMALL_ARRAY_MAX: u64 = 1024;
/// Bu uzunluğa kadar olan dizge dizileri tüm elemanlarıyla saklanır.
const SMALL_STRING_ARRAY_MAX: u64 = 64;
/// ggml en fazla 4 boyutlu tensör kullanır.
const MAX_TENSOR_DIMS: u32 = 4;
/// İç içe dizi derinlik sınırı.
const MAX_ARRAY_DEPTH: u32 = 4;
/// Bir üstveri girdisinin dosyada kapladığı asgari bayt (anahtar uzunluğu + tip + en az 1 bayt).
const MIN_KV_BYTES: u64 = 8 + 4 + 1;
/// Bir tensör tanımının asgari bayt boyutu.
const MIN_TENSOR_BYTES: u64 = 8 + 4 + 8 + 4 + 8;

/// Bir üstveri anahtar-değer çifti.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MetaEntry {
    /// Anahtar (örn. `llama.block_count`).
    pub key: String,
    /// Değer.
    pub value: Value,
}

/// Bir tensörün başlık kaydı.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TensorInfo {
    /// Tensör adı (örn. `blk.0.attn_q.weight`).
    pub name: String,
    /// Boyutlar (`ne[0]` önce).
    pub dims: Vec<u64>,
    /// Ham `ggml_type` kimliği.
    pub type_id: u32,
    /// Tip adı (bilinmiyorsa `type#N`).
    pub type_name: String,
    /// Tensör veri bölgesine göre bayt ofseti.
    pub offset: u64,
    /// Eleman sayısı.
    pub n_elements: u64,
    /// Bayt boyutu.
    pub n_bytes: u64,
    /// `true` ise boyut tip bilinmediği için ofset farklarından tahmin edildi.
    pub size_estimated: bool,
}

/// Ayrıştırılmış GGUF başlığı.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GgufFile {
    /// GGUF sürümü (2 veya 3).
    pub version: u32,
    /// Başlıktaki tensör sayısı.
    pub tensor_count: u64,
    /// Başlıktaki üstveri girdi sayısı.
    pub metadata_kv_count: u64,
    /// Dosya boyutu (bayt).
    pub file_size: u64,
    /// Tensör tablosunun bittiği konum (başlık boyutu).
    pub header_end: u64,
    /// Veri hizalaması.
    pub alignment: u64,
    /// Tensör verisinin başladığı (hizalanmış) dosya konumu.
    pub data_offset: u64,
    /// Üstveri girdileri (dosyadaki sırayla).
    pub metadata: Vec<MetaEntry>,
    /// Tensör tanımları (dosyadaki sırayla).
    pub tensors: Vec<TensorInfo>,
    /// Ölümcül olmayan uyarılar.
    pub warnings: Vec<String>,
}

impl GgufFile {
    /// Anahtara göre ilk üstveri değeri.
    pub fn meta(&self, key: &str) -> Option<&Value> {
        self.metadata
            .iter()
            .find(|e| e.key == key)
            .map(|e| &e.value)
    }

    /// Dizge üstverisi.
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        self.meta(key).and_then(Value::as_str)
    }

    /// Tamsayı üstverisi.
    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        self.meta(key).and_then(Value::as_u64)
    }

    /// `general.architecture` (yoksa `None`).
    pub fn architecture(&self) -> Option<&str> {
        self.meta_str("general.architecture")
    }

    /// `<arch>.<suffix>` üstveri değeri.
    pub fn arch_meta(&self, suffix: &str) -> Option<&Value> {
        let arch = self.architecture()?;
        self.meta(&format!("{arch}.{suffix}"))
    }
}

/// Sürücüden istenen dosya aralığı.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ReadRequest {
    /// Okunacak ilk bayt.
    pub offset: u64,
    /// Ayrıştırıcının ilerlemesi için okunması gereken en az bayt sayısı.
    pub len: u64,
}

/// [`Parser::advance`] sonucu.
#[derive(Debug, Clone, PartialEq)]
pub enum Progress {
    /// Ayrıştırma bitti.
    Done(Box<GgufFile>),
    /// Verilen aralığı (en az bu kadarını) okuyup tekrar `advance` çağırın.
    NeedMore(ReadRequest),
}

/// Pencere sınırı veya hata.
enum Fail {
    /// `end` konumuna kadar veri gerekiyor.
    Need(u64),
    Err(ParseError),
}

impl From<ParseError> for Fail {
    fn from(e: ParseError) -> Self {
        Fail::Err(e)
    }
}

type R<T> = Result<T, Fail>;

/// Dosyanın bir penceresi üzerinde okuma imleci.
struct Cur<'a> {
    start: u64,
    buf: &'a [u8],
    pos: u64,
    size: u64,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: u64) -> R<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(ParseError::Truncated {
            needed_end: u64::MAX,
            file_size: self.size,
        })?;
        if end > self.size {
            return Err(ParseError::Truncated {
                needed_end: end,
                file_size: self.size,
            }
            .into());
        }
        if self.pos < self.start || end - self.start > self.buf.len() as u64 {
            return Err(Fail::Need(end));
        }
        let from = (self.pos - self.start) as usize;
        let slice = &self.buf[from..from + n as usize];
        self.pos = end;
        Ok(slice)
    }

    /// Pencereye ihtiyaç duymadan `n` bayt ilerler (dosya sınırını denetler).
    fn skip(&mut self, n: u64) -> R<()> {
        let end = self.pos.checked_add(n).ok_or(ParseError::Truncated {
            needed_end: u64::MAX,
            file_size: self.size,
        })?;
        if end > self.size {
            return Err(ParseError::Truncated {
                needed_end: end,
                file_size: self.size,
            }
            .into());
        }
        self.pos = end;
        Ok(())
    }

    fn u8(&mut self) -> R<u8> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> R<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> R<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn string(&mut self, max_len: u64) -> R<String> {
        let len = self.u64()?;
        if len > max_len {
            return Err(ParseError::StringTooLong(len).into());
        }
        let bytes = self.take(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }
}

fn truncate_string(mut s: String) -> String {
    if s.len() > MAX_STORED_STRING {
        let mut cut = MAX_STORED_STRING;
        while !s.is_char_boundary(cut) {
            cut -= 1;
        }
        s.truncate(cut);
        s.push('…');
    }
    s
}

/// Tek bir skaler değeri okur.
fn read_scalar(cur: &mut Cur<'_>, ty: u32) -> R<Value> {
    Ok(match ty {
        vtype::U8 => Value::U8(cur.u8()?),
        vtype::I8 => Value::I8(cur.u8()? as i8),
        vtype::U16 => {
            let b = cur.take(2)?;
            Value::U16(u16::from_le_bytes([b[0], b[1]]))
        }
        vtype::I16 => {
            let b = cur.take(2)?;
            Value::I16(i16::from_le_bytes([b[0], b[1]]))
        }
        vtype::U32 => Value::U32(cur.u32()?),
        vtype::I32 => Value::I32(cur.u32()? as i32),
        vtype::F32 => Value::F32(f32::from_bits(cur.u32()?)),
        vtype::BOOL => Value::Bool(cur.u8()? != 0),
        vtype::STRING => Value::String(truncate_string(cur.string(MAX_STRING_LEN)?)),
        vtype::U64 => Value::U64(cur.u64()?),
        vtype::I64 => Value::I64(cur.u64()? as i64),
        vtype::F64 => Value::F64(f64::from_bits(cur.u64()?)),
        other => return Err(ParseError::UnknownValueType(other).into()),
    })
}

/// İç içe dizileri belleğe almadan atlar (gerektiğinde pencereyi büyüttürür).
fn skip_nested(cur: &mut Cur<'_>, key: &str, depth: u32) -> R<u64> {
    if depth > MAX_ARRAY_DEPTH {
        return Err(ParseError::ArrayOverflow { key: key.into() }.into());
    }
    let elem = cur.u32()?;
    let len = cur.u64()?;
    if let Some(sz) = fixed_size(elem) {
        let total = len
            .checked_mul(sz)
            .ok_or_else(|| ParseError::ArrayOverflow { key: key.into() })?;
        cur.skip(total)?;
    } else if elem == vtype::STRING {
        for _ in 0..len {
            let l = cur.u64()?;
            if l > MAX_STRING_LEN {
                return Err(ParseError::StringTooLong(l).into());
            }
            cur.skip(l)?;
        }
    } else if elem == vtype::ARRAY {
        for _ in 0..len {
            skip_nested(cur, key, depth + 1)?;
        }
    } else {
        return Err(ParseError::UnknownValueType(elem).into());
    }
    Ok(len)
}

fn decode_fixed_array(elem: u32, bytes: &[u8]) -> Vec<Value> {
    let sz = fixed_size(elem).unwrap_or(1) as usize;
    bytes
        .chunks_exact(sz)
        .map(|c| match elem {
            vtype::U8 => Value::U8(c[0]),
            vtype::I8 => Value::I8(c[0] as i8),
            vtype::BOOL => Value::Bool(c[0] != 0),
            vtype::U16 => Value::U16(u16::from_le_bytes([c[0], c[1]])),
            vtype::I16 => Value::I16(i16::from_le_bytes([c[0], c[1]])),
            vtype::U32 => Value::U32(u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            vtype::I32 => Value::I32(i32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            vtype::F32 => Value::F32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
            vtype::U64 => Value::U64(u64::from_le_bytes(c.try_into().unwrap_or([0; 8]))),
            vtype::I64 => Value::I64(i64::from_le_bytes(c.try_into().unwrap_or([0; 8]))),
            _ => Value::F64(f64::from_le_bytes(c.try_into().unwrap_or([0; 8]))),
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Header,
    Metadata,
    Tensors,
    Finished,
}

/// Uzun bir dizge dizisinin (tokenizer sözlüğü) adım adım atlanması.
#[derive(Debug, Clone)]
struct StringArrayWalk {
    key: String,
    total: u64,
    remaining: u64,
}

/// Artımlı GGUF ayrıştırıcısı. Bkz. modül belgeleri.
#[derive(Debug)]
pub struct Parser {
    file_size: u64,
    pos: u64,
    stage: Stage,
    version: u32,
    tensor_count: u64,
    kv_count: u64,
    kv_done: u64,
    tensors_done: u64,
    metadata: Vec<MetaEntry>,
    tensors: Vec<TensorInfo>,
    walk: Option<StringArrayWalk>,
}

impl Parser {
    /// `file_size`: dosyanın tam boyutu (Blob boyutu veya HTTP `Content-Range` toplamı).
    pub fn new(file_size: u64) -> Self {
        Self {
            file_size,
            pos: 0,
            stage: Stage::Header,
            version: 0,
            tensor_count: 0,
            kv_count: 0,
            kv_done: 0,
            tensors_done: 0,
            metadata: Vec::new(),
            tensors: Vec::new(),
            walk: None,
        }
    }

    /// Şu ana kadar işlenen konum.
    pub fn position(&self) -> u64 {
        self.pos
    }

    /// `window`, dosyanın `window_start` konumundan başlayan baytlarıdır.
    ///
    /// Başarılı adımlar kalıcıdır; `NeedMore` dönerse istenen aralığı okuyup
    /// (en az `len` bayt, isterseniz daha fazla) yeniden çağırın.
    pub fn advance(&mut self, window_start: u64, window: &[u8]) -> Result<Progress, ParseError> {
        loop {
            if self.stage == Stage::Finished {
                return Ok(Progress::Done(Box::new(self.finish())));
            }
            let mut cur = Cur {
                start: window_start,
                buf: window,
                pos: self.pos,
                size: self.file_size,
            };
            match self.step(&mut cur) {
                Ok(()) => self.pos = cur.pos,
                Err(Fail::Need(end)) => {
                    return Ok(Progress::NeedMore(ReadRequest {
                        offset: self.pos,
                        len: end.saturating_sub(self.pos).max(1),
                    }));
                }
                Err(Fail::Err(e)) => return Err(e),
            }
        }
    }

    fn step(&mut self, cur: &mut Cur<'_>) -> R<()> {
        match self.stage {
            Stage::Header => self.step_header(cur),
            Stage::Metadata => self.step_metadata(cur),
            Stage::Tensors => self.step_tensor(cur),
            Stage::Finished => Ok(()),
        }
    }

    fn step_header(&mut self, cur: &mut Cur<'_>) -> R<()> {
        let magic = cur.take(4)?;
        if magic != GGUF_MAGIC {
            return Err(ParseError::BadMagic.into());
        }
        let version = cur.u32()?;
        if !(2..=3).contains(&version) {
            if (2..=3).contains(&version.swap_bytes()) {
                return Err(ParseError::BigEndian.into());
            }
            return Err(ParseError::UnsupportedVersion(version).into());
        }
        let tensor_count = cur.u64()?;
        let kv_count = cur.u64()?;
        if kv_count.saturating_mul(MIN_KV_BYTES) > self.file_size {
            return Err(ParseError::AbsurdCount {
                what: "üstveri girdisi",
                count: kv_count,
            }
            .into());
        }
        if tensor_count.saturating_mul(MIN_TENSOR_BYTES) > self.file_size {
            return Err(ParseError::AbsurdCount {
                what: "tensör",
                count: tensor_count,
            }
            .into());
        }
        self.version = version;
        self.tensor_count = tensor_count;
        self.kv_count = kv_count;
        self.stage = Stage::Metadata;
        self.after_counts();
        Ok(())
    }

    /// Sayaçlar bittiyse bir sonraki aşamaya geçer.
    fn after_counts(&mut self) {
        if self.stage == Stage::Metadata && self.kv_done >= self.kv_count {
            self.stage = Stage::Tensors;
        }
        if self.stage == Stage::Tensors && self.tensors_done >= self.tensor_count {
            self.stage = Stage::Finished;
        }
    }

    fn step_metadata(&mut self, cur: &mut Cur<'_>) -> R<()> {
        if self.walk.is_some() {
            // Uzun dizge dizisi: her adımda bir eleman uzunluğu okunup atlanır.
            let len = cur.u64()?;
            if len > MAX_STRING_LEN {
                return Err(ParseError::StringTooLong(len).into());
            }
            cur.skip(len)?;
            if let Some(w) = self.walk.as_mut() {
                w.remaining -= 1;
            }
            if self.walk.as_ref().is_some_and(|w| w.remaining == 0)
                && let Some(w) = self.walk.take()
            {
                self.metadata.push(MetaEntry {
                    key: w.key,
                    value: Value::ArraySummary {
                        elem_type: vtype::STRING,
                        len: w.total,
                    },
                });
                self.kv_done += 1;
                self.after_counts();
            }
            return Ok(());
        }

        let key = cur.string(MAX_TENSOR_NAME_LEN)?;
        let ty = cur.u32()?;
        let value = if ty == vtype::ARRAY {
            let elem = cur.u32()?;
            let len = cur.u64()?;
            if let Some(sz) = fixed_size(elem) {
                let total = len
                    .checked_mul(sz)
                    .ok_or_else(|| ParseError::ArrayOverflow { key: key.clone() })?;
                if len <= SMALL_ARRAY_MAX {
                    Value::Array(decode_fixed_array(elem, cur.take(total)?))
                } else {
                    cur.skip(total)?;
                    Value::ArraySummary {
                        elem_type: elem,
                        len,
                    }
                }
            } else if elem == vtype::STRING {
                if len <= SMALL_STRING_ARRAY_MAX {
                    let mut items = Vec::with_capacity(len as usize);
                    for _ in 0..len {
                        let s = cur.string(MAX_STRING_LEN)?;
                        items.push(Value::String(truncate_string(s)));
                    }
                    Value::Array(items)
                } else {
                    // Uzun dizi: başlığı kalıcılaştır, elemanları adım adım atla.
                    self.walk = Some(StringArrayWalk {
                        key,
                        total: len,
                        remaining: len,
                    });
                    return Ok(());
                }
            } else if elem == vtype::ARRAY {
                for _ in 0..len {
                    skip_nested(cur, &key, 1)?;
                }
                Value::ArraySummary {
                    elem_type: vtype::ARRAY,
                    len,
                }
            } else {
                return Err(ParseError::UnknownValueType(elem).into());
            }
        } else {
            read_scalar(cur, ty)?
        };
        self.metadata.push(MetaEntry { key, value });
        self.kv_done += 1;
        self.after_counts();
        Ok(())
    }

    fn step_tensor(&mut self, cur: &mut Cur<'_>) -> R<()> {
        let name = cur.string(MAX_TENSOR_NAME_LEN)?;
        let invalid = |reason: &str| ParseError::InvalidTensor {
            name: name.clone(),
            reason: reason.to_owned(),
        };
        let n_dims = cur.u32()?;
        if n_dims == 0 || n_dims > MAX_TENSOR_DIMS {
            return Err(invalid(&format!("geçersiz boyut sayısı: {n_dims}")).into());
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        let mut n_elements: u64 = 1;
        for _ in 0..n_dims {
            let d = cur.u64()?;
            if d == 0 {
                return Err(invalid("boyut 0 olamaz").into());
            }
            n_elements = n_elements
                .checked_mul(d)
                .ok_or_else(|| invalid("eleman sayısı taşıyor"))?;
            dims.push(d);
        }
        let type_id = cur.u32()?;
        let offset = cur.u64()?;

        let (n_bytes, size_estimated) = match GgmlType::from_id(type_id) {
            Some(t) => match t.tensor_bytes(dims[0], n_elements) {
                Some(b) => (b, false),
                None => {
                    return Err(invalid(&format!(
                        "ilk boyut ({}) {} blok boyutuna bölünmüyor",
                        dims[0],
                        t.block_layout().0
                    ))
                    .into());
                }
            },
            None => (0, true),
        };
        self.tensors.push(TensorInfo {
            type_name: type_name_for_id(type_id),
            name,
            dims,
            type_id,
            offset,
            n_elements,
            n_bytes,
            size_estimated,
        });
        self.tensors_done += 1;
        self.after_counts();
        Ok(())
    }

    fn finish(&mut self) -> GgufFile {
        let mut warnings = Vec::new();
        let header_end = self.pos;

        let mut alignment = DEFAULT_ALIGNMENT;
        if let Some(a) = self
            .metadata
            .iter()
            .find(|e| e.key == "general.alignment")
            .and_then(|e| e.value.as_u64())
        {
            if a > 0 && a.is_power_of_two() {
                alignment = a;
            } else {
                warnings.push(format!(
                    "general.alignment geçersiz ({a}); varsayılan {DEFAULT_ALIGNMENT} kullanıldı"
                ));
            }
        }
        let data_offset = header_end.div_ceil(alignment).saturating_mul(alignment);

        // Bilinmeyen tiplerin boyutunu ofset farklarından tahmin et.
        if self.tensors.iter().any(|t| t.size_estimated) {
            let data_len = self.file_size.saturating_sub(data_offset);
            let mut order: Vec<usize> = (0..self.tensors.len()).collect();
            order.sort_by_key(|&i| self.tensors[i].offset);
            for (k, &i) in order.iter().enumerate() {
                if !self.tensors[i].size_estimated {
                    continue;
                }
                let next = order
                    .get(k + 1)
                    .map_or(data_len, |&j| self.tensors[j].offset);
                self.tensors[i].n_bytes = next.saturating_sub(self.tensors[i].offset);
            }
            let unknown: Vec<String> = {
                let mut ids: Vec<u32> = self
                    .tensors
                    .iter()
                    .filter(|t| t.size_estimated)
                    .map(|t| t.type_id)
                    .collect();
                ids.sort_unstable();
                ids.dedup();
                ids.iter().map(|id| format!("type#{id}")).collect()
            };
            warnings.push(format!(
                "bilinmeyen ggml tensör tipi ({}): bu tensörlerin boyutu ofset farklarından tahmin edildi",
                unknown.join(", ")
            ));
        }

        let misaligned = self
            .tensors
            .iter()
            .filter(|t| !t.offset.is_multiple_of(alignment))
            .count();
        if misaligned > 0 {
            warnings.push(format!(
                "{misaligned} tensörün ofseti {alignment} baytlık hizalamaya uymuyor (bozuk dosya olabilir)"
            ));
        }

        let out_of_bounds = self
            .tensors
            .iter()
            .filter(|t| {
                data_offset
                    .saturating_add(t.offset)
                    .saturating_add(t.n_bytes)
                    > self.file_size
            })
            .count();
        if out_of_bounds > 0 {
            warnings.push(format!(
                "{out_of_bounds} tensör dosya sınırının dışına taşıyor: dosya eksik indirilmiş veya kesilmiş olabilir"
            ));
        }

        GgufFile {
            version: self.version,
            tensor_count: self.tensor_count,
            metadata_kv_count: self.kv_count,
            file_size: self.file_size,
            header_end,
            alignment,
            data_offset,
            metadata: std::mem::take(&mut self.metadata),
            tensors: std::mem::take(&mut self.tensors),
            warnings,
        }
    }
}

/// Dosyanın baştan bir önekini (`prefix`) ve tam boyutunu vererek tek seferde ayrıştırır.
///
/// Önek yetmezse [`Progress::NeedMore`] döner.
pub fn parse_prefix(prefix: &[u8], file_size: u64) -> Result<Progress, ParseError> {
    Parser::new(file_size).advance(0, prefix)
}

/// Dosyanın tamamı bellekteyken ayrıştırır.
pub fn parse_bytes(bytes: &[u8]) -> Result<GgufFile, ParseError> {
    let size = bytes.len() as u64;
    match parse_prefix(bytes, size)? {
        Progress::Done(f) => Ok(*f),
        // Dosyanın tamamı verildiği için ulaşılamaz; yine de güvenli tarafta kal.
        Progress::NeedMore(req) => Err(ParseError::Truncated {
            needed_end: req.offset + req.len,
            file_size: size,
        }),
    }
}

/// Senkron bir `read_at(offset, len)` geri çağrısıyla sürer (native araçlar ve testler için).
///
/// `chunk` her okumanın asgari boyutudur; geri çağrı dosya sonuna kadar
/// kırpılmış bayt dizisi döndürmelidir.
pub fn parse_with<F>(file_size: u64, chunk: u64, mut read_at: F) -> Result<GgufFile, ParseError>
where
    F: FnMut(u64, u64) -> Vec<u8>,
{
    let mut parser = Parser::new(file_size);
    let mut window: Vec<u8> = Vec::new();
    let mut window_start = 0u64;
    loop {
        match parser.advance(window_start, &window)? {
            Progress::Done(f) => return Ok(*f),
            Progress::NeedMore(req) => {
                window_start = req.offset;
                window = read_at(req.offset, req.len.max(chunk));
            }
        }
    }
}
