//! Gerçek dosya sistemi üzerinde (seyrek) büyük bir sentetik GGUF yazar.
//!
//! Kullanım: `cargo run -p gguf-meta --example write_fixture -- <çıktı.gguf> [70b|8b|tiny]`
//!
//! Başlık gerçek bayt olarak yazılır; tensör veri bölgesi yalnızca dosya boyutu
//! uzatılarak ayrılır (seyrek dosya desteği olan dosya sistemlerinde disk
//! kaplamaz). Tarayıcıda "40 GB'lık dosyada başlık anında okunur" iddiasını
//! uçtan uca sınamak için kullanılır.

use std::fs::OpenOptions;
use std::io::Write;

use gguf_meta::fixture::Fixture;

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("çıktı yolu gerekli");
    let fx = match args.next().as_deref() {
        Some("8b") => Fixture::llama_like(32, 4096, 14336, 32, 8, 128_256),
        Some("tiny") => Fixture::llama_like(4, 256, 512, 8, 4, 300),
        _ => Fixture::llama_like(80, 8192, 28672, 64, 8, 128_256),
    };
    let header = fx.build();
    let total = fx.total_file_size();
    let mut f = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&out)
        .expect("dosya açılamadı");
    f.write_all(&header).expect("başlık yazılamadı");
    f.set_len(total).expect("boyut ayarlanamadı");
    println!("{out}: başlık {} bayt, toplam {} bayt", header.len(), total);
}
