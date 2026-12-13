//! GGUF üstveri değerleri.

use serde::Serialize;

/// GGUF üstveri değer tipi kimlikleri.
pub mod vtype {
    /// `uint8`
    pub const U8: u32 = 0;
    /// `int8`
    pub const I8: u32 = 1;
    /// `uint16`
    pub const U16: u32 = 2;
    /// `int16`
    pub const I16: u32 = 3;
    /// `uint32`
    pub const U32: u32 = 4;
    /// `int32`
    pub const I32: u32 = 5;
    /// `float32`
    pub const F32: u32 = 6;
    /// `bool`
    pub const BOOL: u32 = 7;
    /// `string`
    pub const STRING: u32 = 8;
    /// `array`
    pub const ARRAY: u32 = 9;
    /// `uint64`
    pub const U64: u32 = 10;
    /// `int64`
    pub const I64: u32 = 11;
    /// `float64`
    pub const F64: u32 = 12;
}

/// Bir üstveri değeri. Büyük diziler (tokenizer sözlüğü gibi) belleğe alınmaz;
/// yalnızca eleman tipi ve uzunluğu tutulur.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", content = "value")]
#[allow(missing_docs)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    /// Dizge (çok uzunsa [`MAX_STORED_STRING`] baytta kesilir).
    String(String),
    /// Küçük dizi: tüm elemanlar tutulur.
    Array(Vec<Value>),
    /// Büyük dizi: yalnızca özet.
    ArraySummary {
        /// Eleman tipi (GGUF değer tipi kimliği).
        elem_type: u32,
        /// Eleman sayısı.
        len: u64,
    },
}

/// Saklanan bir dizgenin en fazla bayt uzunluğu (fazlası kesilir).
pub const MAX_STORED_STRING: usize = 4096;

impl Value {
    /// Tamsayı (işaretsiz veya pozitif işaretli) ise `u64`.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Sayısal ise `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(f64::from(v)),
            Self::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    /// Dizge ise `&str`.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// Bool ise `bool`.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Tamamen tutulan bir tamsayı dizisi ise `Vec<u64>` (negatif/başka tip varsa `None`).
    pub fn as_u64_array(&self) -> Option<Vec<u64>> {
        match self {
            Self::Array(items) => items.iter().map(Self::as_u64).collect(),
            _ => None,
        }
    }

    /// Okunabilir tip adı (arayüz için).
    pub fn type_name(&self) -> String {
        match self {
            Self::U8(_) => "u8".into(),
            Self::I8(_) => "i8".into(),
            Self::U16(_) => "u16".into(),
            Self::I16(_) => "i16".into(),
            Self::U32(_) => "u32".into(),
            Self::I32(_) => "i32".into(),
            Self::U64(_) => "u64".into(),
            Self::I64(_) => "i64".into(),
            Self::F32(_) => "f32".into(),
            Self::F64(_) => "f64".into(),
            Self::Bool(_) => "bool".into(),
            Self::String(_) => "string".into(),
            Self::Array(items) => match items.first() {
                Some(first) => format!("{}[{}]", first.type_name(), items.len()),
                None => "array[0]".into(),
            },
            Self::ArraySummary { elem_type, len } => {
                format!("{}[{len}]", elem_type_name(*elem_type))
            }
        }
    }
}

/// GGUF değer tipi kimliğinin adı.
pub fn elem_type_name(t: u32) -> &'static str {
    match t {
        vtype::U8 => "u8",
        vtype::I8 => "i8",
        vtype::U16 => "u16",
        vtype::I16 => "i16",
        vtype::U32 => "u32",
        vtype::I32 => "i32",
        vtype::F32 => "f32",
        vtype::BOOL => "bool",
        vtype::STRING => "string",
        vtype::ARRAY => "array",
        vtype::U64 => "u64",
        vtype::I64 => "i64",
        vtype::F64 => "f64",
        _ => "?",
    }
}

/// Sabit boyutlu skaler tiplerin bayt uzunluğu.
pub(crate) fn fixed_size(t: u32) -> Option<u64> {
    match t {
        vtype::U8 | vtype::I8 | vtype::BOOL => Some(1),
        vtype::U16 | vtype::I16 => Some(2),
        vtype::U32 | vtype::I32 | vtype::F32 => Some(4),
        vtype::U64 | vtype::I64 | vtype::F64 => Some(8),
        _ => None,
    }
}
