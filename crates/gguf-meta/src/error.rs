//! Ayrıştırma hataları.

use thiserror::Error;

/// GGUF ayrıştırılırken oluşabilecek hatalar.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ParseError {
    /// Dosya `GGUF` imzasıyla başlamıyor.
    #[error("geçersiz GGUF imzası (dosya `GGUF` ile başlamıyor)")]
    BadMagic,
    /// GGUF sürümü desteklenmiyor (yalnızca v2 ve v3 desteklenir).
    #[error("desteklenmeyen GGUF sürümü: {0} (yalnızca v2 ve v3 desteklenir)")]
    UnsupportedVersion(u32),
    /// Dosya big-endian (örn. bazı eski PowerPC/s390x dökümleri) yazılmış.
    #[error("big-endian GGUF dosyaları desteklenmiyor")]
    BigEndian,
    /// Başlık, dosyanın bittiği yerde yarıda kalıyor.
    #[error(
        "dosya beklenenden erken bitiyor: {needed_end} baytlık veri gerekiyor ama dosya {file_size} bayt"
    )]
    Truncated {
        /// Ayrıştırıcının ihtiyaç duyduğu (dosya içi) bitiş konumu.
        needed_end: u64,
        /// Dosyanın gerçek boyutu.
        file_size: u64,
    },
    /// Başlıktaki sayaçlar mantıksız (bozuk dosya).
    #[error("{what} sayısı mantıksız büyük: {count}")]
    AbsurdCount {
        /// Hangi sayaç.
        what: &'static str,
        /// Okunan değer.
        count: u64,
    },
    /// Bir dizge (anahtar/değer/tensör adı) uzunluk sınırını aşıyor.
    #[error("dizge uzunluğu mantıksız büyük: {0} bayt")]
    StringTooLong(u64),
    /// Bir dizge geçerli UTF-8 değil.
    #[error("dizge geçerli UTF-8 değil (konum {pos})")]
    InvalidUtf8 {
        /// Dizgenin dosyadaki konumu.
        pos: u64,
    },
    /// Bilinmeyen üstveri değer tipi.
    #[error("bilinmeyen GGUF üstveri değer tipi: {0}")]
    UnknownValueType(u32),
    /// Dizi boyutu hesaplanırken taşma.
    #[error("dizi boyutu taşıyor ({key})")]
    ArrayOverflow {
        /// İlgili üstveri anahtarı.
        key: String,
    },
    /// Tensör tanımı geçersiz.
    #[error("geçersiz tensör `{name}`: {reason}")]
    InvalidTensor {
        /// Tensör adı.
        name: String,
        /// Neden geçersiz.
        reason: String,
    },
    /// `general.alignment` geçersiz (2'nin kuvveti olmalı).
    #[error("geçersiz general.alignment değeri: {0}")]
    BadAlignment(u64),
}
