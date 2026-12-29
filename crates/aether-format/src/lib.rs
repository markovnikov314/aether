//! Memory-safe, bounds-checked model format loaders (MLX Affine Safetensors, GGUF v3)
//! and Tiered NVMe SSD + Hot RAM LRU engine for Qwen4 PLE N-gram tables.

pub mod gguf;
pub mod ple;
pub mod safetensors;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum FormatError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid header or magic bytes: {0}")]
    InvalidHeader(String),
    #[error("bounds/overflow violation: {0}")]
    BoundsViolation(String),
    #[error("unsupported format feature: {0}")]
    Unsupported(String),
}

pub type Result<T> = std::result::Result<T, FormatError>;

/// Audited read-only memory map helper isolated from `#![forbid(unsafe_code)]` parsers.
pub(crate) fn mmap_read_only(file: &std::fs::File) -> Result<memmap2::Mmap> {
    // SAFETY: Caller only exposes immutable `&[u8]` slices over read-only model weights.
    #[allow(unsafe_code)]
    unsafe {
        Ok(memmap2::MmapOptions::new().map(file)?)
    }
}
