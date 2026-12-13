//! Hazır GPU VRAM değerleri.

use serde::{Deserialize, Serialize};

/// Hazır bir GPU girdisi.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuPreset {
    /// Kararlı kimlik (URL/yerel depolama için).
    pub id: &'static str,
    /// Görünen ad.
    pub name: &'static str,
    /// Üretici.
    pub vendor: &'static str,
    /// Toplam VRAM (MiB).
    pub vram_mib: u64,
}

macro_rules! gpu {
    ($id:literal, $name:literal, $vendor:literal, $gb:literal) => {
        GpuPreset {
            id: $id,
            name: $name,
            vendor: $vendor,
            vram_mib: $gb * 1024,
        }
    };
}

/// Hazır GPU listesi (üreticiye göre gruplu).
pub const GPU_PRESETS: &[GpuPreset] = &[
    gpu!("arc-a750-8", "Intel Arc A750 8 GB", "Intel", 8),
    gpu!("arc-a770-8", "Intel Arc A770 8 GB", "Intel", 8),
    gpu!("arc-a770-16", "Intel Arc A770 16 GB", "Intel", 16),
    gpu!("arc-b570-10", "Intel Arc B570 10 GB", "Intel", 10),
    gpu!("arc-b580-12", "Intel Arc B580 12 GB", "Intel", 12),
    gpu!("rtx-3060-12", "NVIDIA RTX 3060 12 GB", "NVIDIA", 12),
    gpu!("rtx-4060-8", "NVIDIA RTX 4060 8 GB", "NVIDIA", 8),
    gpu!("rtx-4060ti-16", "NVIDIA RTX 4060 Ti 16 GB", "NVIDIA", 16),
    gpu!("rtx-3090-24", "NVIDIA RTX 3090 24 GB", "NVIDIA", 24),
    gpu!("rtx-4090-24", "NVIDIA RTX 4090 24 GB", "NVIDIA", 24),
    gpu!("rx-7600-8", "AMD RX 7600 8 GB", "AMD", 8),
    gpu!("rx-7600xt-16", "AMD RX 7600 XT 16 GB", "AMD", 16),
];

/// Kimliğe göre hazır GPU.
pub fn preset_by_id(id: &str) -> Option<&'static GpuPreset> {
    GPU_PRESETS.iter().find(|p| p.id == id)
}
