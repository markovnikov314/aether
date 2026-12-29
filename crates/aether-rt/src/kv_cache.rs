//! Zero-Snapshot Rotating & Linear KV Cache Layers (BF16 & Affine-8 Q8).
//!
//! For sliding-window layers, allocating `ring_cap = sliding_window + 32` guarantees
//! speculative tree writes `(offset .. offset + 16) % ring_cap` NEVER alias active
//! prefix tokens `[offset - window .. offset) % ring_cap`, eliminating all ring snapshots!

use crate::{GpuBuffer, MetalContext, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct KvCopySlotParams {
    src_slot: u32,
    dst_slot: u32,
    num_kv_heads: u32,
    head_dim: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvMode {
    /// Rotating ring buffer of capacity `sliding_window + 32` in BF16 (exact, tiny footprint).
    RotatingBf16 { sliding_window: usize, ring_cap: usize },
    /// Linear grow-up-to-max_seq BF16 KV cache (exact, fast for contexts <= 32K).
    LinearBf16 { max_seq: usize },
}

pub struct KvCacheLayer {
    pub k: GpuBuffer,
    pub v: GpuBuffer,
    pub mode: KvMode,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Logical token count currently committed in this cache.
    pub offset: usize,
}

impl KvCacheLayer {
    pub fn new(
        ctx: &MetalContext,
        mode: KvMode,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let cap = match mode {
            KvMode::RotatingBf16 { ring_cap, .. } => ring_cap,
            KvMode::LinearBf16 { max_seq } => max_seq,
        };
        let bytes = cap * num_kv_heads * head_dim * 2;
        let k = ctx.alloc_buffer(bytes)?;
        let v = ctx.alloc_buffer(bytes)?;
        Ok(Self { k, v, mode, num_kv_heads, head_dim, offset: 0 })
    }

    pub fn ring_cap(&self) -> u32 {
        match self.mode {
            KvMode::RotatingBf16 { ring_cap, .. } => ring_cap as u32,
            KvMode::LinearBf16 { .. } => 0,
        }
    }

    pub fn sliding_window(&self) -> u32 {
        match self.mode {
            KvMode::RotatingBf16 { sliding_window, .. } => sliding_window as u32,
            KvMode::LinearBf16 { .. } => 0,
        }
    }

    pub fn capacity(&self) -> usize {
        match self.mode {
            KvMode::RotatingBf16 { ring_cap, .. } => ring_cap,
            KvMode::LinearBf16 { max_seq } => max_seq,
        }
    }

    pub fn reset(&mut self) {
        self.offset = 0;
    }

    /// Commit speculative tree verification result in O(1) with ZERO snapshots!
    ///
    /// During tree verify, nodes `0..15` were written at logical slots `offset + 0 .. offset + 15`.
    /// - Main chain nodes `0..m_final-1` are ALREADY in place!
    /// - If `sib_node` is `Some(u)` with `u != m_final`, copy just ONE slot `offset + u -> offset + m_final`.
    /// - Advance `offset += m_final + 1`.
    pub fn commit_tree_in_pass(
        &mut self,
        ctx: &MetalContext,
        m_final: usize,
        sib_node: Option<usize>,
    ) -> Result<()> {
        if let Some(u) = sib_node {
            if u != m_final {
                let rcap = self.ring_cap() as usize;
                let src = if rcap > 0 { (self.offset + u) % rcap } else { self.offset + u };
                let dst = if rcap > 0 { (self.offset + m_final) % rcap } else { self.offset + m_final };
                let cp = KvCopySlotParams {
                    src_slot: src as u32,
                    dst_slot: dst as u32,
                    num_kv_heads: self.num_kv_heads as u32,
                    head_dim: self.head_dim as u32,
                };
                let total = (self.num_kv_heads * self.head_dim) as u32;
                ctx.dispatch(
                    "kv_copy_slot_bf16",
                    &[self.k.arg(0), self.v.arg(1)],
                    Some((&cp, 2)),
                    ((total + 255) / 256, 1, 1),
                    (256, 1, 1),
                    0,
                    false,
                )?;
            }
        }
        self.offset += m_final + 1;
        Ok(())
    }
}
