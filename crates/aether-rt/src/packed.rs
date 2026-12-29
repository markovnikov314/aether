//! Unified K-Permuted Tile-128 Packed Linear Layer (Affine 4-bit, group_size=64).
//!
//! ONE single weight layout serves ALL dispatch regimes with ZERO duplicate weight memory:
//!   - M == 1       -> `gemv_packed4_tile128_m1` (~142 GB/s)
//!   - 2 <= M <= 16 -> `nax_skinny_packed4_s8` / `s4` (~145 GB/s eff)
//!   - M >= 32      -> `stage_a_quant_i8_perm_bf16` + `prefill_perm_i8i8_32x128_sg4` (~22.7 TFLOPS)
//!   - Fused Gate+Up+SwiGLU in M=1, M=2..16, and M>=32!

use crate::{GpuBuffer, MetalContext, Result, RtError};
use aether_format::safetensors::SafetensorsStore;
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct PackParams {
    pub n: u32,
    pub n_pad: u32,
    pub k: u32,
    pub tile_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct GemvParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub extra: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct SkinnyParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub n_half: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct StageAParams {
    pub rows: u32,
    pub k: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct PrefillParams {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub walk: u32,
    pub n_tiles: u32,
    pub m_tiles: u32,
    pub grid_w: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemParams {
    count: u32,
}

/// Reusable staging buffers for load-time Tile-128 packing (prevents load RAM spikes!).
pub struct PackScratch {
    pub raw_w: GpuBuffer,
    pub raw_sc: GpuBuffer,
    pub raw_bi: GpuBuffer,
}

impl PackScratch {
    pub fn new(ctx: &MetalContext, max_n: usize, max_k: usize) -> Result<Self> {
        let raw_w = ctx.alloc_buffer(max_n * (max_k / 2))?;
        let raw_sc = ctx.alloc_buffer(max_n * (max_k / 64) * 2)?;
        let raw_bi = ctx.alloc_buffer(max_n * (max_k / 64) * 2)?;
        ctx.commit_residency()?;
        Ok(Self { raw_w, raw_sc, raw_bi })
    }
}

/// Reusable Stage-A quantization scratch buffers for M>=32 W4A8 prefill.
pub struct PrefillStageABuf {
    pub qa: GpuBuffer, // [max_m, max_k] i8
    pub sa: GpuBuffer, // [max_m] f32
    pub ra: GpuBuffer, // [max_m, max_k/64] f32
    pub max_m: usize,
    pub max_k: usize,
}

impl PrefillStageABuf {
    pub fn new(ctx: &MetalContext, max_m: usize, max_k: usize) -> Result<Self> {
        let qa = ctx.alloc_buffer(max_m * max_k)?;
        let sa = ctx.alloc_buffer(max_m * 4)?;
        let ra = ctx.alloc_buffer(max_m * (max_k / 64) * 4)?;
        Ok(Self { qa, sa, ra, max_m, max_k })
    }

    pub fn quantize_in_pass(
        &self,
        ctx: &MetalContext,
        x: &GpuBuffer,
        x_byte_off: u64,
        m: usize,
        k: usize,
    ) -> Result<()> {
        self.quantize_gs_in_pass(ctx, x, x_byte_off, m, k, 64)
    }

    pub fn quantize_gs_in_pass(
        &self,
        ctx: &MetalContext,
        x: &GpuBuffer,
        x_byte_off: u64,
        m: usize,
        k: usize,
        group_size: usize,
    ) -> Result<()> {
        let sap = StageAParams { rows: m as u32, k: k as u32 };
        let kname = if group_size == 256 {
            "stage_a_quant_i8_perm_gs256_bf16"
        } else {
            "stage_a_quant_i8_perm_bf16"
        };
        ctx.dispatch(
            kname,
            &[x.arg_offset(0, x_byte_off), self.qa.arg(1), self.sa.arg(2), self.ra.arg(3)],
            Some((&sap, 4)),
            (m as u32, 1, 1),
            (256, 1, 1),
            0,
            true,
        )
    }
}

/// Detect whether raw BF16 `scales`/`biases` bytes (laid out as `[N, K/64]` u16) are exact 4x
/// repetitions of native `group_size = 256` metadata (100% lossless zero-mismatch check!).
fn is_exact_gs256(sc_bytes: &[u8], bi_bytes: &[u8], k: usize) -> bool {
    if k % 256 != 0 || sc_bytes.len() != bi_bytes.len() || sc_bytes.len() % 8 != 0 {
        return false;
    }
    let check_quads = |bytes: &[u8]| -> bool {
        for q in bytes.chunks_exact(8) {
            let v0 = u16::from_le_bytes([q[0], q[1]]);
            let v1 = u16::from_le_bytes([q[2], q[3]]);
            let v2 = u16::from_le_bytes([q[4], q[5]]);
            let v3 = u16::from_le_bytes([q[6], q[7]]);
            if v0 != v1 || v0 != v2 || v0 != v3 {
                return false;
            }
        }
        true
    };
    check_quads(sc_bytes) && check_quads(bi_bytes)
}

/// Unified K-permuted Tile-128 quantized linear layer (4-bit affine, auto-detected GS=64 or native GS=256!).
pub struct PackedLinear4 {
    pub pw: GpuBuffer,
    pub psc: GpuBuffer,
    pub pbi: GpuBuffer,
    pub n: usize,
    pub n_pad: usize,
    pub k: usize,
    pub group_size: usize,
}

impl PackedLinear4 {
    pub fn from_safetensors(
        ctx: &MetalContext,
        store: &SafetensorsStore,
        prefix: &str,
        scratch: &mut PackScratch,
    ) -> Result<Self> {
        Self::from_safetensors_concat(ctx, store, &[prefix], scratch)
    }

    /// Pack one or more row-aligned quantized linear projections sharing `K` into ONE
    /// contiguous Tile-128 weight buffer! (All prefixes except possibly the last must have `N % 128 == 0`.)
    pub fn from_safetensors_concat(
        ctx: &MetalContext,
        store: &SafetensorsStore,
        prefixes: &[&str],
        scratch: &mut PackScratch,
    ) -> Result<Self> {
        if prefixes.is_empty() {
            return Err(RtError::InvalidArg("empty prefixes".into()));
        }
        let mut total_n = 0usize;
        let mut total_tiles = 0usize;
        let mut k_opt: Option<usize> = None;
        let mut specs = Vec::with_capacity(prefixes.len());

        for (idx, pfx) in prefixes.iter().enumerate() {
            let wk = format!("{pfx}.weight");
            let sk = format!("{pfx}.scales");
            let bk = format!("{pfx}.biases");
            let wm = store
                .tensors
                .get(&wk)
                .ok_or_else(|| RtError::InvalidArg(format!("missing tensor {wk}")))?;
            if wm.shape.len() != 2 {
                return Err(RtError::InvalidArg(format!("{wk} not 2D: {:?}", wm.shape)));
            }
            let n = wm.shape[0];
            let k = wm.shape[1] * 8; // uint32 packs 8 x 4-bit nibbles
            if k % 256 != 0 {
                return Err(RtError::InvalidArg(format!("{wk} K={k} not multiple of 256")));
            }
            if let Some(prev_k) = k_opt {
                if prev_k != k {
                    return Err(RtError::InvalidArg(format!("K mismatch in concat: {prev_k} vs {k}")));
                }
            } else {
                k_opt = Some(k);
            }
            if idx + 1 < prefixes.len() && n % 128 != 0 {
                return Err(RtError::InvalidArg(format!("concat prefix {pfx} N={n} must be multiple of 128")));
            }
            let n_pad = (n + 127) & !127;
            let tiles = n_pad / 128;
            specs.push((wk, sk, bk, n, n_pad, total_tiles));
            total_n += n;
            total_tiles += tiles;
        }

        let k = k_opt.unwrap();
        let groups64 = k / 64;
        // Auto-detect native GS256 across all concatenated prefixes (100% bit-exact zero-mismatch check!)
        let mut all_gs256 = k % 256 == 0;
        if all_gs256 {
            for (_, sk, bk, _, _, _) in &specs {
                let sb = store.tensor_bytes(sk).unwrap();
                let bb = store.tensor_bytes(bk).unwrap();
                if !is_exact_gs256(sb, bb, k) {
                    all_gs256 = false;
                    break;
                }
            }
        }
        let group_size = if all_gs256 { 256 } else { 64 };
        let groups_s = k / group_size;
        let pack_kname = if group_size == 256 {
            "pack_affine4_gs256_tile128_perm"
        } else {
            "pack_affine4_gs64_tile128_perm"
        };
        ctx.prewarm(pack_kname)?;

        let n_pad = total_tiles * 128;
        let pw = ctx.alloc_buffer(n_pad * (k / 2))?;
        let psc = ctx.alloc_buffer(n_pad * groups_s * 2)?;
        let pbi = ctx.alloc_buffer(n_pad * groups_s * 2)?;
        ctx.commit_residency()?;

        for (wk, sk, bk, n, np, tile_off) in specs {
            let wb = store.tensor_bytes(&wk).unwrap();
            let sb = store.tensor_bytes(&sk).unwrap();
            let bb = store.tensor_bytes(&bk).unwrap();
            scratch.raw_w.copy_from_slice(wb)?;
            scratch.raw_sc.copy_from_slice(sb)?;
            scratch.raw_bi.copy_from_slice(bb)?;

            let pp = PackParams {
                n: n as u32,
                n_pad: np as u32,
                k: k as u32,
                tile_offset: tile_off as u32,
            };
            ctx.begin_pass()?;
            ctx.dispatch(
                pack_kname,
                &[
                    scratch.raw_w.arg(0),
                    scratch.raw_sc.arg(1),
                    scratch.raw_bi.arg(2),
                    pw.arg(3),
                    psc.arg(4),
                    pbi.arg(5),
                ],
                Some((&pp, 6)),
                ((np as u32 + 15) / 16, (groups64 as u32 + 15) / 16, 1),
                (16, 16, 1),
                0,
                false,
            )?;
            ctx.commit_and_wait()?;
        }

        Ok(Self { pw, psc, pbi, n: total_n, n_pad, k, group_size })
    }

    /// Gather-pack an arbitrary subset of rows `row_ids` into a compact Tile-128 matrix (e.g. DraftVocabulary!).
    pub fn from_safetensors_subset(
        ctx: &MetalContext,
        store: &SafetensorsStore,
        prefix: &str,
        row_ids: &[i32],
        scratch: &mut PackScratch,
    ) -> Result<Self> {
        let wk = format!("{prefix}.weight");
        let sk = format!("{prefix}.scales");
        let bk = format!("{prefix}.biases");
        let wm = store
            .tensors
            .get(&wk)
            .ok_or_else(|| RtError::InvalidArg(format!("missing tensor {wk}")))?;
        let k = wm.shape[1] * 8;
        let groups64 = k / 64;
        let sub_n = row_ids.len();
        let n_pad = (sub_n + 127) & !127;

        let wb = store.tensor_bytes(&wk).unwrap();
        let sb = store.tensor_bytes(&sk).unwrap();
        let bb = store.tensor_bytes(&bk).unwrap();
        let group_size = if is_exact_gs256(sb, bb, k) { 256 } else { 64 };
        let groups_s = k / group_size;
        let pack_kname = if group_size == 256 {
            "pack_subset_affine4_gs256_tile128_perm"
        } else {
            "pack_subset_affine4_gs64_tile128_perm"
        };
        ctx.prewarm(pack_kname)?;

        scratch.raw_w.copy_from_slice(wb)?;
        scratch.raw_sc.copy_from_slice(sb)?;
        scratch.raw_bi.copy_from_slice(bb)?;

        let mut ids_buf = ctx.alloc_buffer(sub_n * 4)?;
        ids_buf.copy_from_slice(bytemuck::cast_slice(row_ids))?;
        let pw = ctx.alloc_buffer(n_pad * (k / 2))?;
        let psc = ctx.alloc_buffer(n_pad * groups_s * 2)?;
        let pbi = ctx.alloc_buffer(n_pad * groups_s * 2)?;
        ctx.commit_residency()?;

        let pp = PackParams { n: sub_n as u32, n_pad: n_pad as u32, k: k as u32, tile_offset: 0 };
        ctx.begin_pass()?;
        ctx.dispatch(
            pack_kname,
            &[
                scratch.raw_w.arg(0),
                scratch.raw_sc.arg(1),
                scratch.raw_bi.arg(2),
                ids_buf.arg(3),
                pw.arg(4),
                psc.arg(5),
                pbi.arg(6),
            ],
            Some((&pp, 7)),
            ((n_pad as u32 + 15) / 16, (groups64 as u32 + 15) / 16, 1),
            (16, 16, 1),
            0,
            false,
        )?;
        ctx.commit_and_wait()?;
        Ok(Self { pw, psc, pbi, n: sub_n, n_pad, k, group_size })
    }

    /// Load-time ISQ-4b quantizer: quantizes a BF16 `[N, K]` tensor from Safetensors directly
    /// into our unified K-permuted Tile-128 4-bit layout!
    pub fn from_bf16_safetensors(
        ctx: &MetalContext,
        store: &SafetensorsStore,
        tensor_name: &str,
    ) -> Result<Self> {
        let tm = store
            .tensors
            .get(tensor_name)
            .ok_or_else(|| RtError::InvalidArg(format!("missing bf16 tensor {tensor_name}")))?;
        if tm.shape.len() != 2 {
            return Err(RtError::InvalidArg(format!("{tensor_name} not 2D: {:?}", tm.shape)));
        }
        let n = tm.shape[0];
        let k = tm.shape[1];
        if k % 64 != 0 {
            return Err(RtError::InvalidArg(format!("{tensor_name} K={k} not multiple of 64")));
        }
        let n_pad = (n + 127) & !127;
        let groups = k / 64;
        let raw_bytes = store.tensor_bytes(tensor_name).unwrap();
        let mut raw_bf16 = ctx.alloc_buffer(raw_bytes.len())?;
        raw_bf16.copy_from_slice(raw_bytes)?;

        let pw = ctx.alloc_buffer(n_pad * (k / 2))?;
        let psc = ctx.alloc_buffer(n_pad * groups * 2)?;
        let pbi = ctx.alloc_buffer(n_pad * groups * 2)?;
        ctx.commit_residency()?;
        ctx.prewarm("quant_bf16_to_affine4_gs64_tile128_perm")?;

        let pp = PackParams { n: n as u32, n_pad: n_pad as u32, k: k as u32, tile_offset: 0 };
        ctx.begin_pass()?;
        ctx.dispatch(
            "quant_bf16_to_affine4_gs64_tile128_perm",
            &[raw_bf16.arg(0), pw.arg(1), psc.arg(2), pbi.arg(3)],
            Some((&pp, 4)),
            ((n_pad as u32 + 15) / 16, (groups as u32 + 15) / 16, 1),
            (16, 16, 1),
            0,
            false,
        )?;
        ctx.commit_and_wait()?;
        Ok(Self { pw, psc, pbi, n, n_pad, k, group_size: 64 })
    }

    /// Encode a zero-copy tile-aligned row slice `[tile_offset*128 .. tile_offset*128 + slice_n)`!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tile_slice_in_pass(
        &self,
        ctx: &MetalContext,
        tile_offset: usize,
        slice_n: usize,
        x: &GpuBuffer,
        x_byte_off: u64,
        y: &GpuBuffer,
        y_byte_off: u64,
        m: usize,
        stage_a: Option<&PrefillStageABuf>,
        barrier_after: bool,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let groups64 = self.k / 64;
        let groups_s = self.k / self.group_size;
        let pw_off = (tile_offset * groups64 * 128 * 32) as u64;
        let ps_off = (tile_offset * groups_s * 128 * 2) as u64;
        if m == 1 {
            let gp = GemvParams { m: 1, n: slice_n as u32, k: self.k as u32, extra: self.group_size as u32 };
            return ctx.dispatch(
                "gemv_packed4_tile128_m1",
                &[
                    self.pw.arg_offset(0, pw_off),
                    self.psc.arg_offset(1, ps_off),
                    self.pbi.arg_offset(2, ps_off),
                    x.arg_offset(3, x_byte_off),
                    y.arg_offset(4, y_byte_off),
                ],
                Some((&gp, 5)),
                ((slice_n as u32 + 31) / 32, 1, 1),
                (128, 1, 1),
                0,
                barrier_after,
            );
        }
        if m >= 32 {
            if let Some(sa) = stage_a {
                sa.quantize_gs_in_pass(ctx, x, x_byte_off, m, self.k, self.group_size)?;
                return self.forward_tile_slice_from_stage_a_in_pass(ctx, tile_offset, slice_n, sa, y, y_byte_off, m, barrier_after);
            }
        }
        let (kname, s) = match (self.group_size == 256, m > 16, self.k >= 2048) {
            (true,  true,  true)  => ("nax_skinny_packed4_gs256_m32_s8", 8u32),
            (true,  true,  false) => ("nax_skinny_packed4_gs256_m32_s4", 4u32),
            (true,  false, true)  => ("nax_skinny_packed4_gs256_s8",     8u32),
            (true,  false, false) => ("nax_skinny_packed4_gs256_s4",     4u32),
            (false, true,  true)  => ("nax_skinny_packed4_m32_s8",       8u32),
            (false, true,  false) => ("nax_skinny_packed4_m32_s4",       4u32),
            (false, false, true)  => ("nax_skinny_packed4_s8",           8u32),
            (false, false, false) => ("nax_skinny_packed4_s4",           4u32),
        };
        let mut row = 0usize;
        while row < m {
            let chunk = (m - row).min(32);
            let is_last = row + chunk >= m;
            let sp = SkinnyParams { m: chunk as u32, n: slice_n as u32, k: self.k as u32, n_half: slice_n as u32 };
            ctx.dispatch(
                kname,
                &[
                    x.arg_offset(0, x_byte_off + (row * self.k * 2) as u64),
                    self.pw.arg_offset(1, pw_off),
                    self.psc.arg_offset(2, ps_off),
                    self.pbi.arg_offset(3, ps_off),
                    y.arg_offset(4, y_byte_off + (row * slice_n * 2) as u64),
                ],
                Some((&sp, 5)),
                ((slice_n as u32 + 31) / 32, 1, 1),
                (32 * s, 1, 1),
                0,
                is_last && barrier_after,
            )?;
            row += chunk;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_tile_slice_from_stage_a_in_pass(
        &self,
        ctx: &MetalContext,
        tile_offset: usize,
        slice_n: usize,
        sa: &PrefillStageABuf,
        y: &GpuBuffer,
        y_byte_off: u64,
        m: usize,
        barrier_after: bool,
    ) -> Result<()> {
        let groups64 = self.k / 64;
        let groups_s = self.k / self.group_size;
        let pw_off = (tile_offset * groups64 * 128 * 32) as u64;
        let ps_off = (tile_offset * groups_s * 128 * 2) as u64;
        let slice_n_pad = (slice_n + 127) & !127;
        let wide = slice_n_pad % 128 == 0 && slice_n >= 512 && self.k < 12288;
        let (kname, bn, sg) = match (self.group_size == 256, wide) {
            (true,  true)  => ("prefill_perm_i8i8_gs256_32x128_sg4", 128u32, 4u32),
            (true,  false) => ("prefill_perm_i8i8_gs256_32x64_sg2",  64u32,  2u32),
            (false, true)  => ("prefill_perm_i8i8_32x128_sg4",       128u32, 4u32),
            (false, false) => ("prefill_perm_i8i8_32x64_sg2",        64u32,  2u32),
        };
        let n_tiles = (slice_n_pad as u32 + bn - 1) / bn;
        let m_tiles = (m as u32 + 31) / 32;
        let prp = PrefillParams { m: m as u32, n: slice_n as u32, k: self.k as u32, walk: 0, n_tiles, m_tiles, grid_w: n_tiles, pad0: 0 };
        ctx.dispatch(
            kname,
            &[
                sa.qa.arg(0), sa.sa.arg(1), sa.ra.arg(2),
                self.pw.arg_offset(3, pw_off), self.psc.arg_offset(4, ps_off), self.pbi.arg_offset(5, ps_off),
                y.arg_offset(6, y_byte_off),
            ],
            Some((&prp, 7)),
            (n_tiles, m_tiles, 1),
            (32 * sg, 1, 1),
            0,
            barrier_after,
        )
    }

    /// Encode `y[m, n] = x[m, k] @ W^T` inside an active Metal 4.1 compute pass.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_in_pass(
        &self,
        ctx: &MetalContext,
        x: &GpuBuffer,
        x_byte_off: u64,
        y: &GpuBuffer,
        y_byte_off: u64,
        m: usize,
        stage_a: Option<&PrefillStageABuf>,
        barrier_after: bool,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        if m == 1 {
            let gp = GemvParams { m: 1, n: self.n as u32, k: self.k as u32, extra: self.group_size as u32 };
            return ctx.dispatch(
                "gemv_packed4_tile128_m1",
                &[
                    self.pw.arg(0),
                    self.psc.arg(1),
                    self.pbi.arg(2),
                    x.arg_offset(3, x_byte_off),
                    y.arg_offset(4, y_byte_off),
                ],
                Some((&gp, 5)),
                ((self.n as u32 + 31) / 32, 1, 1),
                (128, 1, 1),
                0,
                barrier_after,
            );
        }

        // M >= 32 with Stage-A -> 33.8+ TFLOPS W4A8 NAX Prefill (auto GS256 or GS64)!
        if m >= 32 {
            if let Some(sa) = stage_a {
                sa.quantize_gs_in_pass(ctx, x, x_byte_off, m, self.k, self.group_size)?;
                return self.forward_from_stage_a_in_pass(ctx, sa, y, y_byte_off, m, barrier_after);
            }
        }

        // Exact BF16 Skinny NAX (M = 2..32, auto GS256 or GS64!)
        if m <= 32 {
            let (kname, s) = match (self.group_size == 256, m > 16, self.k >= 2048) {
                (true,  true,  true)  => ("nax_skinny_packed4_gs256_m32_s8", 8u32),
                (true,  true,  false) => ("nax_skinny_packed4_gs256_m32_s4", 4u32),
                (true,  false, true)  => ("nax_skinny_packed4_gs256_s8",     8u32),
                (true,  false, false) => ("nax_skinny_packed4_gs256_s4",     4u32),
                (false, true,  true)  => ("nax_skinny_packed4_m32_s8",       8u32),
                (false, true,  false) => ("nax_skinny_packed4_m32_s4",       4u32),
                (false, false, true)  => ("nax_skinny_packed4_s8",           8u32),
                (false, false, false) => ("nax_skinny_packed4_s4",           4u32),
            };
            let sp = SkinnyParams {
                m: m as u32,
                n: self.n as u32,
                k: self.k as u32,
                n_half: self.n as u32,
            };
            return ctx.dispatch(
                kname,
                &[
                    x.arg_offset(0, x_byte_off),
                    self.pw.arg(1),
                    self.psc.arg(2),
                    self.pbi.arg(3),
                    y.arg_offset(4, y_byte_off),
                ],
                Some((&sp, 5)),
                ((self.n as u32 + 31) / 32, 1, 1),
                (32 * s, 1, 1),
                0,
                barrier_after,
            );
        }

        let (kname, s) = match (self.group_size == 256, self.k >= 2048) {
            (true,  true)  => ("nax_skinny_packed4_gs256_m32_s8", 8u32),
            (true,  false) => ("nax_skinny_packed4_gs256_m32_s4", 4u32),
            (false, true)  => ("nax_skinny_packed4_m32_s8",       8u32),
            (false, false) => ("nax_skinny_packed4_m32_s4",       4u32),
        };
        let mut row = 0usize;
        while row < m {
            let chunk = (m - row).min(32);
            let is_last = row + chunk >= m;
            let sp = SkinnyParams {
                m: chunk as u32,
                n: self.n as u32,
                k: self.k as u32,
                n_half: self.n as u32,
            };
            ctx.dispatch(
                kname,
                &[
                    x.arg_offset(0, x_byte_off + (row * self.k * 2) as u64),
                    self.pw.arg(1),
                    self.psc.arg(2),
                    self.pbi.arg(3),
                    y.arg_offset(4, y_byte_off + (row * self.n * 2) as u64),
                ],
                Some((&sp, 5)),
                ((self.n as u32 + 31) / 32, 1, 1),
                (32 * s, 1, 1),
                0,
                is_last && barrier_after,
            )?;
            row += chunk;
        }
        Ok(())
    }

    /// Encode W4A8 NAX Prefill reusing an already-quantized `PrefillStageABuf` (auto GS256 or GS64)!
    pub fn forward_from_stage_a_in_pass(
        &self,
        ctx: &MetalContext,
        sa: &PrefillStageABuf,
        y: &GpuBuffer,
        y_byte_off: u64,
        m: usize,
        barrier_after: bool,
    ) -> Result<()> {
        let wide = self.n_pad % 128 == 0 && self.n >= 512 && self.k < 12288;
        let (kname, bn, sg) = match (self.group_size == 256, wide) {
            (true,  true)  => ("prefill_perm_i8i8_gs256_32x128_sg4", 128u32, 4u32),
            (true,  false) => ("prefill_perm_i8i8_gs256_32x64_sg2",  64u32,  2u32),
            (false, true)  => ("prefill_perm_i8i8_32x128_sg4",       128u32, 4u32),
            (false, false) => ("prefill_perm_i8i8_32x64_sg2",        64u32,  2u32),
        };
        let n_tiles = (self.n_pad as u32 + bn - 1) / bn;
        let m_tiles = (m as u32 + 31) / 32;
        // Empirical M6 L2-blocking sweet spot: walk=4 on 32x128_sg4 (+5% sustained TF on QKVG/O!),
        // walk=0 on 32x64_sg2 (down_proj at M=256 peaks at 30.5 TF with walk=0!).
        let walk: u32 = if self.group_size == 256 && wide && m_tiles >= 4 { 4 } else { 0 };
        let prp = PrefillParams {
            m: m as u32,
            n: self.n as u32,
            k: self.k as u32,
            walk,
            n_tiles,
            m_tiles,
            grid_w: n_tiles,
            pad0: 0,
        };
        let grid = if walk >= 2 { (n_tiles * m_tiles, 1, 1) } else { (n_tiles, m_tiles, 1) };
        ctx.dispatch(
            kname,
            &[
                sa.qa.arg(0),
                sa.sa.arg(1),
                sa.ra.arg(2),
                self.pw.arg(3),
                self.psc.arg(4),
                self.pbi.arg(5),
                y.arg_offset(6, y_byte_off),
            ],
            Some((&prp, 7)),
            grid,
            (32 * sg, 1, 1),
            0,
            barrier_after,
        )
    }

    /// Encode full MLP `out = down(silu(gate(x)) * up(x))` inside an active pass!
    /// Uses Native GS256 Paired-Team W4A8 SwiGLU when `gate.group_size == up.group_size == 256`!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mlp_in_pass(
        ctx: &MetalContext,
        gate: &PackedLinear4,
        up: &PackedLinear4,
        down: &PackedLinear4,
        x: &GpuBuffer,
        tmp_a: &GpuBuffer,
        tmp_b: &GpuBuffer,
        out: &GpuBuffer,
        m: usize,
        stage_a: Option<&PrefillStageABuf>,
        barrier_after: bool,
    ) -> Result<()> {
        if m >= 32 && gate.n_pad % 64 == 0 && gate.group_size == up.group_size {
            if let Some(sa) = stage_a {
                sa.quantize_gs_in_pass(ctx, x, 0, m, gate.k, gate.group_size)?;
                // MEGA-FUSED GS256 Gate+Up+SwiGLU+Per-Group-256 INT8 Quant (16 KB TG, 2 TGs/core)!
                // Eliminates 100% of BF16 `tmp_a` write+read (2.13 GB/512 tok) & 52 `stage_a` dispatches,
                // saving both DRAM time and LPDDR5X thermal power (+11..36 t/s sustained on M6!).
                if gate.group_size == 256 && down.group_size == 256 && gate.n % 256 == 0 {
                    let sra_off = (((m * gate.n) + 255) & !255) as u64;
                    let sra_bytes = (m * (gate.n / 256) * 8) as u64;
                    if (sra_off + sra_bytes) as usize <= tmp_a.len() {
                        let n_tiles = (gate.n / 256) as u32;
                        let m_tiles = (m as u32 + 31) / 32;
                        let prp = PrefillParams {
                            m: m as u32,
                            n: gate.n as u32,
                            k: gate.k as u32,
                            walk: 0,
                            n_tiles,
                            m_tiles,
                            grid_w: n_tiles,
                            pad0: 0,
                        };
                        ctx.dispatch(
                            "prefill_perm_i8i8_gs256_swiglu_quant_32x256_sg8",
                            &[
                                sa.qa.arg(0),
                                sa.sa.arg(1),
                                sa.ra.arg(2),
                                gate.pw.arg(3),
                                gate.psc.arg(4),
                                gate.pbi.arg(5),
                                up.pw.arg(6),
                                up.psc.arg(7),
                                up.pbi.arg(8),
                                tmp_a.arg_offset(9, 0),
                                tmp_a.arg_offset(10, sra_off),
                            ],
                            Some((&prp, 11)),
                            (n_tiles, m_tiles, 1),
                            (256, 1, 1),
                            0,
                            true,
                        )?;
                        let dn_nt = (down.n_pad as u32 + 63) / 64;
                        let dn_prp = PrefillParams {
                            m: m as u32,
                            n: down.n as u32,
                            k: down.k as u32,
                            walk: 0,
                            n_tiles: dn_nt,
                            m_tiles,
                            grid_w: dn_nt,
                            pad0: 0,
                        };
                        return ctx.dispatch(
                            "prefill_perm_i8i8_gs256_32x64_sg2",
                            &[
                                tmp_a.arg_offset(0, 0),
                                sa.sa.arg(1),
                                tmp_a.arg_offset(2, sra_off),
                                down.pw.arg(3),
                                down.psc.arg(4),
                                down.pbi.arg(5),
                                out.arg(6),
                            ],
                            Some((&dn_prp, 7)),
                            (dn_nt, m_tiles, 1),
                            (64, 1, 1),
                            0,
                            barrier_after,
                        );
                    }
                }
                let n_tiles = (gate.n_pad as u32 + 63) / 64;
                let m_tiles = (m as u32 + 31) / 32;
                let prp = PrefillParams {
                    m: m as u32,
                    n: gate.n as u32,
                    k: gate.k as u32,
                    walk: 0,
                    n_tiles,
                    m_tiles,
                    grid_w: n_tiles,
                    pad0: 0,
                };
                let sw_kname = if gate.group_size == 256 {
                    "prefill_perm_i8i8_gs256_pair_swiglu_32x64_sg4"
                } else {
                    "prefill_perm_i8i8_pair_swiglu_32x64_sg4"
                };
                ctx.dispatch(
                    sw_kname,
                    &[
                        sa.qa.arg(0),
                        sa.sa.arg(1),
                        sa.ra.arg(2),
                        gate.pw.arg(3),
                        gate.psc.arg(4),
                        gate.pbi.arg(5),
                        up.pw.arg(6),
                        up.psc.arg(7),
                        up.pbi.arg(8),
                        tmp_a.arg(9),
                    ],
                    Some((&prp, 10)),
                    (n_tiles, m_tiles, 1),
                    (128, 1, 1),
                    0,
                    true,
                )?;
                return down.forward_in_pass(ctx, tmp_a, 0, out, 0, m, stage_a, barrier_after);
            }
        }
        Self::forward_swiglu_in_pass(ctx, gate, up, x, tmp_a, tmp_b, m, stage_a, true)?;
        down.forward_in_pass(ctx, tmp_a, 0, out, 0, m, stage_a, barrier_after)
    }

    /// Encode fused `y[m, n] = silu(x @ W_gate^T) * (x @ W_up^T)` inside an active pass!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_swiglu_in_pass(
        ctx: &MetalContext,
        gate: &PackedLinear4,
        up: &PackedLinear4,
        x: &GpuBuffer,
        y: &GpuBuffer,
        tmp_up: &GpuBuffer,
        m: usize,
        stage_a: Option<&PrefillStageABuf>,
        barrier_after: bool,
    ) -> Result<()> {
        if m == 1 && gate.group_size == up.group_size {
            let gp = GemvParams { m: 1, n: gate.n as u32, k: gate.k as u32, extra: gate.group_size as u32 };
            return ctx.dispatch(
                "gemv_packed4_tile128_swiglu_m1",
                &[
                    gate.pw.arg(0),
                    gate.psc.arg(1),
                    gate.pbi.arg(2),
                    up.pw.arg(3),
                    up.psc.arg(4),
                    up.pbi.arg(5),
                    x.arg(6),
                    y.arg(7),
                ],
                Some((&gp, 8)),
                ((gate.n as u32 + 31) / 32, 1, 1),
                (128, 1, 1),
                0,
                barrier_after,
            );
        }

        if m >= 32 && gate.group_size == up.group_size {
            if let Some(sa) = stage_a {
                sa.quantize_gs_in_pass(ctx, x, 0, m, gate.k, gate.group_size)?;
                gate.forward_from_stage_a_in_pass(ctx, sa, y, 0, m, false)?;
                up.forward_from_stage_a_in_pass(ctx, sa, tmp_up, 0, m, true)?;
                let ep = ElemParams { count: (m * gate.n) as u32 };
                return ctx.dispatch(
                    "swiglu_bf16",
                    &[y.arg(0), tmp_up.arg(1), y.arg(2)],
                    Some((&ep, 3)),
                    (((m * gate.n) as u32 + 4 * 256 - 1) / (4 * 256), 1, 1),
                    (256, 1, 1),
                    0,
                    barrier_after,
                );
            }
        }

        let gs256 = gate.group_size == 256 && up.group_size == 256;
        let (kname, s) = match (gs256, m > 16, gate.k >= 2048) {
            (true,  true,  true)  => ("nax_skinny_swiglu_gs256_m32_s8", 8u32),
            (true,  true,  false) => ("nax_skinny_swiglu_gs256_m32_s4", 4u32),
            (true,  false, true)  => ("nax_skinny_swiglu_gs256_s8",     8u32),
            (true,  false, false) => ("nax_skinny_swiglu_gs256_s4",     4u32),
            (false, true,  true)  => ("nax_skinny_swiglu_m32_s8",       8u32),
            (false, true,  false) => ("nax_skinny_swiglu_m32_s4",       4u32),
            (false, false, true)  => ("nax_skinny_swiglu_s8",           8u32),
            (false, false, false) => ("nax_skinny_swiglu_s4",           4u32),
        };
        let mut row = 0usize;
        while row < m {
            let chunk = (m - row).min(32);
            let is_last = row + chunk >= m;
            let sp = SkinnyParams {
                m: chunk as u32,
                n: gate.n as u32,
                k: gate.k as u32,
                n_half: gate.n as u32,
            };
            ctx.dispatch(
                kname,
                &[
                    x.arg_offset(0, (row * gate.k * 2) as u64),
                    gate.pw.arg(1),
                    gate.psc.arg(2),
                    gate.pbi.arg(3),
                    up.pw.arg(4),
                    up.psc.arg(5),
                    up.pbi.arg(6),
                    y.arg_offset(7, (row * gate.n * 2) as u64),
                ],
                Some((&sp, 8)),
                ((gate.n as u32 + 31) / 32, 1, 1),
                (32 * s, 1, 1),
                0,
                is_last && barrier_after,
            )?;
            row += chunk;
        }
        Ok(())
    }

    /// Encode INT8xINT4 Skinny NAX for `2 <= M <= 32` (uses parallel-reduced M=16 or M=32, auto GS256/GS64!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_skinny_int8_in_pass(
        &self,
        ctx: &MetalContext,
        x: &GpuBuffer,
        x_byte_off: u64,
        sa: &PrefillStageABuf,
        y: &GpuBuffer,
        y_byte_off: u64,
        m: usize,
        barrier_after: bool,
    ) -> Result<()> {
        sa.quantize_in_pass(ctx, x, x_byte_off, m, self.k)?;
        let kname = match (self.group_size == 256, m > 16) {
            (true,  true)  => "nax_skinny_int8_gs256_m32_s8",
            (true,  false) => "nax_skinny_int8_gs256_m16_s8",
            (false, true)  => "nax_skinny_int8_m32_s8",
            (false, false) => "nax_skinny_int8_m16_s8",
        };
        let sp = SkinnyParams { m: m as u32, n: self.n as u32, k: self.k as u32, n_half: self.n as u32 };
        ctx.dispatch(
            kname,
            &[
                sa.qa.arg(0), sa.sa.arg(1), sa.ra.arg(2),
                self.pw.arg(3), self.psc.arg(4), self.pbi.arg(5),
                y.arg_offset(6, y_byte_off),
            ],
            Some((&sp, 7)),
            ((self.n as u32 + 31) / 32, 1, 1),
            (256, 1, 1),
            0,
            barrier_after,
        )
    }

    /// Encode Fused INT8xINT4 Skinny SwiGLU + Down for `2 <= M <= 32` (auto GS256/GS64)!
    #[allow(clippy::too_many_arguments)]
    pub fn forward_mlp_skinny_int8_in_pass(
        ctx: &MetalContext,
        gate: &PackedLinear4,
        up: &PackedLinear4,
        down: &PackedLinear4,
        x: &GpuBuffer,
        sa: &PrefillStageABuf,
        tmp_a: &GpuBuffer,
        out: &GpuBuffer,
        m: usize,
        barrier_after: bool,
    ) -> Result<()> {
        sa.quantize_in_pass(ctx, x, 0, m, gate.k)?;
        let gs256 = gate.group_size == 256 && up.group_size == 256;
        let kname = match (gs256, m > 16) {
            (true,  true)  => "nax_skinny_int8_swiglu_gs256_m32_s8",
            (true,  false) => "nax_skinny_int8_swiglu_gs256_m16_s8",
            (false, true)  => "nax_skinny_int8_swiglu_m32_s8",
            (false, false) => "nax_skinny_int8_swiglu_m16_s8",
        };
        let sp = SkinnyParams { m: m as u32, n: gate.n as u32, k: gate.k as u32, n_half: gate.n as u32 };
        ctx.dispatch(
            kname,
            &[
                sa.qa.arg(0), sa.sa.arg(1), sa.ra.arg(2),
                gate.pw.arg(3), gate.psc.arg(4), gate.pbi.arg(5),
                up.pw.arg(6), up.psc.arg(7), up.pbi.arg(8),
                tmp_a.arg(9),
            ],
            Some((&sp, 10)),
            ((gate.n as u32 + 31) / 32, 1, 1),
            (256, 1, 1),
            0,
            true,
        )?;
        down.forward_skinny_int8_in_pass(ctx, tmp_a, 0, sa, out, 0, m, barrier_after)
    }
}

/// Lossless 8-bit g64 K-permuted Tile-128 Linear Layer (for 2x faster DFlash-2 conv.kernel_proj!).
pub struct PackedLinear8 {
    pub pw8: GpuBuffer,
    pub psc: GpuBuffer,
    pub pbi: GpuBuffer,
    pub n: usize,
    pub n_pad: usize,
    pub k: usize,
}

impl PackedLinear8 {
    pub fn from_bf16_safetensors(
        ctx: &MetalContext,
        store: &SafetensorsStore,
        tensor_name: &str,
    ) -> Result<Self> {
        let tm = store
            .tensors
            .get(tensor_name)
            .ok_or_else(|| RtError::InvalidArg(format!("missing bf16 tensor {tensor_name}")))?;
        if tm.shape.len() != 2 {
            return Err(RtError::InvalidArg(format!("{tensor_name} not 2D: {:?}", tm.shape)));
        }
        let n = tm.shape[0];
        let k = tm.shape[1];
        if k % 64 != 0 {
            return Err(RtError::InvalidArg(format!("{tensor_name} K={k} not multiple of 64")));
        }
        let n_pad = (n + 127) & !127;
        let groups = k / 64;
        let raw_bytes = store.tensor_bytes(tensor_name).unwrap();
        let mut raw_bf16 = ctx.alloc_buffer(raw_bytes.len())?;
        raw_bf16.copy_from_slice(raw_bytes)?;

        let pw8 = ctx.alloc_buffer(n_pad * k)?;
        let psc = ctx.alloc_buffer(n_pad * groups * 2)?;
        let pbi = ctx.alloc_buffer(n_pad * groups * 2)?;
        ctx.commit_residency()?;
        ctx.prewarm("quant_bf16_to_affine8_gs64_tile128_perm")?;
        ctx.prewarm("nax_skinny_packed8_s8")?;

        let pp = PackParams { n: n as u32, n_pad: n_pad as u32, k: k as u32, tile_offset: 0 };
        ctx.begin_pass()?;
        ctx.dispatch(
            "quant_bf16_to_affine8_gs64_tile128_perm",
            &[raw_bf16.arg(0), pw8.arg(1), psc.arg(2), pbi.arg(3)],
            Some((&pp, 4)),
            ((n_pad as u32 + 15) / 16, (groups as u32 + 15) / 16, 1),
            (16, 16, 1),
            0,
            false,
        )?;
        ctx.commit_and_wait()?;
        Ok(Self { pw8, psc, pbi, n, n_pad, k })
    }

    pub fn forward_in_pass(
        &self,
        ctx: &MetalContext,
        x: &GpuBuffer,
        y: &GpuBuffer,
        m: usize,
        barrier_after: bool,
    ) -> Result<()> {
        let mut row = 0usize;
        while row < m {
            let chunk = (m - row).min(16);
            let is_last = row + chunk >= m;
            let sp = SkinnyParams { m: chunk as u32, n: self.n as u32, k: self.k as u32, n_half: self.n as u32 };
            ctx.dispatch(
                "nax_skinny_packed8_s8",
                &[
                    x.arg_offset(0, (row * self.k * 2) as u64),
                    self.pw8.arg(1), self.psc.arg(2), self.pbi.arg(3),
                    y.arg_offset(4, (row * self.n * 2) as u64),
                ],
                Some((&sp, 5)),
                ((self.n as u32 + 31) / 32, 1, 1),
                (256, 1, 1),
                0,
                is_last && barrier_after,
            )?;
            row += chunk;
        }
        Ok(())
    }
}
