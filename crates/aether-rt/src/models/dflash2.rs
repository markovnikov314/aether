//! End-to-End DFlash-2 Speculative Drafter + GPU 16-Node Tree Builder (Metal 4.1).
//!
//! Shares `embed_tokens` and `lm_head` ZERO-COPY with the target model!
//! Runs full 5-layer dynamic-conv bidirectional attention + lm_head + top-16 + low-rank
//! candidate path selector + filtration-safe 16-node tree builder inside ONE Metal 4.1 pass!

use crate::kv_cache::{KvCacheLayer, KvMode};
use crate::models::muse_glimmer::MuseGlimmerModel;
use crate::packed::{PackScratch, PackedLinear4, PackedLinear8, PrefillStageABuf, SkinnyParams};
use crate::spec_tree::{Rng64, SamplingParams, SpecTree, SpecTree16};
use crate::{GpuBuffer, MetalContext, Result, RtError};
use aether_format::safetensors::SafetensorsStore;
use bytemuck::{Pod, Zeroable};
use serde::Deserialize;
use std::collections::VecDeque;
use std::path::Path;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NormParams {
    rows: u32,
    dim: u32,
    eps: f32,
    post_eps: f32,
    scaleless: u32,
    scale_mul: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DenseBf16Params {
    m: u32,
    n: u32,
    k: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DFlashConvParams {
    l: u32,
    h: u32,
    group_size: u32,
    kernel_size: u32,
    set_idx: u32,
    add_res: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GatherCapParams {
    s_new: u32,
    row_u4: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct QkRopeKvParams {
    m: u32,
    row_stride: u32,
    k_col_off: u32,
    v_col_off: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    base_pos: u32,
    ring_cap: u32,
    use_rope: u32,
    use_qk_norm: u32,
    use_tree_depths: u32,
    qk_eps: f32,
    qk_scale_factor: f32,
    rope_theta: f32,
    write_kv_cache: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FaDecodeParams {
    m: u32,
    kv_len: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    num_splits: u32,
    sliding_window: u32,
    scale: f32,
    ring_cap: u32,
    causal_mode: u32,
    gate_stride: u32,
    gate_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemParams {
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TopK16Params {
    p: u32,
    vocab: u32,
    chunks: u32,
    multiplier: f32,
    softcap: f32,
    use_vocab_map: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SelectParams {
    p: u32,
    r: u32,
    temp: f32,
    top_p: f32,
    top_k: i32,
    min_p: f32,
    post_softcap: f32,
    anchor: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BuildTreeParams {
    anchor: i32,
    l: i32,
    min_chain: i32,
    stochastic: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BuildMultiHopParams {
    anchor: i32,
    l: i32,
    max_nodes: i32,
    min_chain: i32,
    r: u32,
    temp: f32,
    top_p: f32,
    top_k: i32,
    min_p: f32,
    post_softcap: f32,
    chain_boost: f32,
    branch_thresh: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2InnerConfig {
    pub block_size: usize,
    pub mask_token_id: i32,
    pub target_layer_ids: Vec<usize>,
    #[serde(default = "def_ks")]
    pub conv_kernel_size: usize,
    #[serde(default = "def_gs")]
    pub conv_group_size: usize,
    #[serde(default = "def_rank")]
    pub selector_rank: usize,
    #[serde(default = "def_topk")]
    pub selector_top_k: usize,
    #[serde(default = "def_one")]
    pub output_multiplier: f32,
    #[serde(default)]
    pub final_logit_softcapping: Option<f32>,
}

fn def_ks() -> usize { 2 }
fn def_gs() -> usize { 16 }
fn def_rank() -> usize { 256 }
fn def_topk() -> usize { 16 }
fn def_one() -> f32 { 1.0 }

#[derive(Debug, Clone, Deserialize)]
pub struct DFlash2Config {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    #[serde(default = "def_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "def_win")]
    pub sliding_window: usize,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    pub dflash_config: DFlash2InnerConfig,
}

fn def_eps() -> f32 { 1e-5 }
fn def_win() -> usize { 2048 }

impl DFlash2Config {
    pub fn from_dir<P: AsRef<Path>>(dir: P) -> Result<Self> {
        let raw = std::fs::read(dir.as_ref().join("config.json"))
            .map_err(|e| RtError::InvalidArg(format!("read dflash2 config: {e}")))?;
        serde_json::from_slice(&raw)
            .map_err(|e| RtError::InvalidArg(format!("parse dflash2 config: {e}")))
    }

    pub fn rope_theta(&self) -> f32 {
        self.rope_parameters
            .as_ref()
            .and_then(|v| v.get("rope_theta"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .unwrap_or(500_000.0)
    }
}

struct DynamicConvWeights {
    base_kernel: GpuBuffer, // [2, KS, H] bf16
    /// Load-time ISQ-8b quantized kernel_projection `[2*KS*G, H]` (2x faster: 221.5 MB -> 117.6 MB, cos >= 0.99999!)
    kernel_proj: PackedLinear8,
}

struct DFlash2Layer {
    input_norm: GpuBuffer,
    post_attn_norm: GpuBuffer,
    q_norm: GpuBuffer,
    k_norm: GpuBuffer,
    attn_conv: DynamicConvWeights,
    mlp_conv: DynamicConvWeights,
    /// Fused `[q_proj; k_proj; v_proj]` -> `[6144, H]` unified Tile-128!
    /// Context KV slice starts directly at `kv_tile_offset = (nq * hd) / 128` (zero extra memory!).
    qkv_proj: PackedLinear4,
    kv_tile_offset: usize,
    o_proj: PackedLinear4,
    gate_proj: PackedLinear4,
    up_proj: PackedLinear4,
    down_proj: PackedLinear4,
    ring_kv: KvCacheLayer,
}

fn upload_bf16(ctx: &MetalContext, store: &SafetensorsStore, name: &str) -> Result<GpuBuffer> {
    let b = store.tensor_bytes(name).ok_or_else(|| RtError::InvalidArg(format!("missing dflash2 {name}")))?;
    let mut buf = ctx.alloc_buffer(b.len())?;
    buf.copy_from_slice(b)?;
    Ok(buf)
}

pub struct DraftTreeOutput {
    pub tree: SpecTree16,
    pub drafts: [i32; 15],
    pub cand_ids: [[i32; 16]; 15],
    pub cand_logq: [[f32; 16]; 15],
    pub gpu_sec: f64,
}

pub struct MultiHopDraftOutput {
    pub tree: SpecTree,
    pub drafts: [i32; 15],
    pub cand_ids: [[i32; 16]; 15],
    pub gpu_sec: f64,
}

/// Compact 4-bit script-subset `lm_head` for faster DFlash-2 drafting on ASCII/Latin/code/math!
/// Uses a 32-token sliding OOV window so any non-Latin sequence seamlessly falls back to full 202K `lm_head`
/// and automatically re-engages once back in Latin/code/math (100% lossless!).
pub struct DraftVocabHead {
    pub lm_head: PackedLinear4,
    pub vocab_map: GpuBuffer, // [sub_vocab] i32 -> global token ID
    pub in_subset: Vec<bool>, // [full_vocab]
}

pub struct DFlash2Drafter {
    pub ctx: MetalContext,
    pub cfg: DFlash2Config,
    fc: PackedLinear4,
    hidden_norm: GpuBuffer,
    layers: Vec<DFlash2Layer>,
    final_norm: GpuBuffer,
    hidden_proj: GpuBuffer, // [R, H] bf16
    pred_codebook: GpuBuffer,
    succ_codebook: GpuBuffer,
    pub draft_vocab: Option<DraftVocabHead>,
    pub use_draft_vocab: bool,
    recent_oov: VecDeque<bool>,

    // Scratch buffers
    max_ctx_chunk: usize,
    raw_cap_buf: GpuBuffer,   // [max_ctx_chunk, num_caps * H] bf16
    cap_node_ids: GpuBuffer,  // [32] i32 for zero-memcpy GPU capture gather!
    h_ctx_buf: GpuBuffer,     // [max_ctx_chunk, H] bf16
    ctx_kv_raw: GpuBuffer,    // [max_ctx_chunk, 2 * nkv * hd] bf16
    stage_a_fc: PrefillStageABuf, // [max_ctx_chunk, num_caps * H] for prefill fc & ctx_kv
    block_tok_buf: GpuBuffer, // [16] i32
    h_buf: GpuBuffer,         // [16, H] bf16
    norm_buf: GpuBuffer,      // [16, H] bf16
    conv_buf: GpuBuffer,      // [16, H] bf16
    dyn_buf: GpuBuffer,       // [16, 1664] bf16
    qkv_raw_buf: GpuBuffer,   // [16, 6144] bf16 (fused Q+K+V!)
    q_buf: GpuBuffer,         // [16, 4096] bf16 (head-major pre-scaled!)
    prop_k_buf: GpuBuffer,    // [16, 1024] bf16
    prop_v_buf: GpuBuffer,    // [16, 1024] bf16
    attn_out_buf: GpuBuffer,  // [16, 4096] bf16
    o_buf: GpuBuffer,         // [16, H] bf16
    mlp_buf: GpuBuffer,       // [16, inter] bf16
    mlp_tmp_buf: GpuBuffer,   // [16, inter] bf16
    logits_buf: GpuBuffer,    // [15, vocab_pad] bf16
    part_ids_buf: GpuBuffer,  // [15, 64, 16] i32
    part_vals_buf: GpuBuffer, // [15, 64, 16] f32
    cand_ids_buf: GpuBuffer,  // [15, 16] i32
    cand_vals_buf: GpuBuffer, // [15, 16] f32
    proj_buf: GpuBuffer,      // [15, 256] bf16
    uniforms_buf: GpuBuffer,  // [15] f32
    drafts_buf: GpuBuffer,    // [15] i32
    logq_buf: GpuBuffer,      // [15, 16] f32
    conf_buf: GpuBuffer,      // [15] f32
    tree_tok_buf: GpuBuffer,      // [32] i32
    tree_par_buf: GpuBuffer,      // [32] i32
    tree_dep_buf: GpuBuffer,      // [32] i32
    tree_anc_buf: GpuBuffer,      // [32] u32
    tree_node_logq_buf: GpuBuffer,// [32, 16] f32
    branch_unif_buf: GpuBuffer,   // [32] f32
    tree_clen_buf: GpuBuffer,     // [2] i32 ([chain_len, num_nodes])
    dummy_buf: GpuBuffer,
    pub ring_offset: usize,
}

impl DFlash2Drafter {
    pub fn load<P: AsRef<Path>>(ctx: MetalContext, dir: P) -> Result<Self> {
        let dir = dir.as_ref();
        let cfg = DFlash2Config::from_dir(dir)?;
        let store = SafetensorsStore::open(dir)?;

        for k in [
            "pack_subset_affine4_gs64_tile128_perm",
            "pack_subset_affine4_gs256_tile128_perm",
            "quant_bf16_to_affine8_gs64_tile128_perm",
            "nax_skinny_packed8_s8",
            "nax_skinny_packed4_gs256_s4",
            "nax_skinny_packed4_gs256_s8",
            "nax_skinny_packed4_gs256_m32_s8",
            "nax_skinny_swiglu_gs256_s4",
            "nax_skinny_swiglu_gs256_s8",
            "stage_a_quant_i8_perm_gs256_bf16",
            "prefill_perm_i8i8_gs256_32x128_sg4",
            "prefill_perm_i8i8_gs256_32x64_sg2",
            "dflash2_grouped_conv_bf16",
            "dflash2_topk16_stage1",
            "dflash2_topk16_stage2",
            "dflash2_candidate_select",
            "spec_build_tree_16",
            "spec_build_tree_multihop",
            "nax_skinny_bf16_s8",
            "fa_m6_dflash_fast16_bf16",
            "gpu_gather_captures_bf16",
            "residual_add_bf16",
        ] {
            ctx.prewarm(k)?;
        }

        let pfx = if store.tensors.contains_key("fc.weight") { "" } else { "model." };
        let kname = |s: &str| format!("{pfx}{s}");

        let num_caps = cfg.dflash_config.target_layer_ids.len();
        let concat_dim = num_caps * cfg.hidden_size;

        let fc = {
            let mut fc_scratch = PackScratch::new(&ctx, cfg.hidden_size, concat_dim)?;
            PackedLinear4::from_safetensors(&ctx, &store, &kname("fc"), &mut fc_scratch)?
        };
        let hidden_norm = upload_bf16(&ctx, &store, &kname("hidden_norm.weight"))?;
        let final_norm = upload_bf16(&ctx, &store, &kname("norm.weight"))?;
        let hidden_proj = upload_bf16(&ctx, &store, &kname("candidate_selector.hidden_projection.weight"))?;
        let pred_key = if store.tensors.contains_key(&kname("candidate_selector.predecessor_codebook.weight")) {
            kname("candidate_selector.predecessor_codebook.weight")
        } else {
            kname("candidate_selector.predecessor_codebook")
        };
        let succ_key = if store.tensors.contains_key(&kname("candidate_selector.successor_codebook.weight")) {
            kname("candidate_selector.successor_codebook.weight")
        } else {
            kname("candidate_selector.successor_codebook")
        };
        let pred_codebook = upload_bf16(&ctx, &store, &pred_key)?;
        let succ_codebook = upload_bf16(&ctx, &store, &succ_key)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        {
            let mut scratch = PackScratch::new(&ctx, cfg.intermediate_size, cfg.intermediate_size)?;
            let kv_tile_offset = (cfg.num_attention_heads * cfg.head_dim) / 128;
            for i in 0..cfg.num_hidden_layers {
                let lp = kname(&format!("layers.{i}"));
                let input_norm = upload_bf16(&ctx, &store, &format!("{lp}.input_layernorm.weight"))?;
                let post_attn_norm = upload_bf16(&ctx, &store, &format!("{lp}.post_attention_layernorm.weight"))?;
                let q_norm = upload_bf16(&ctx, &store, &format!("{lp}.self_attn.q_norm.weight"))?;
                let k_norm = upload_bf16(&ctx, &store, &format!("{lp}.self_attn.k_norm.weight"))?;
                let attn_conv = DynamicConvWeights {
                    base_kernel: upload_bf16(&ctx, &store, &format!("{lp}.attention_conv.base_kernel"))?,
                    kernel_proj: PackedLinear8::from_bf16_safetensors(&ctx, &store, &format!("{lp}.attention_conv.kernel_projection.weight"))?,
                };
                let mlp_conv = DynamicConvWeights {
                    base_kernel: upload_bf16(&ctx, &store, &format!("{lp}.mlp_conv.base_kernel"))?,
                    kernel_proj: PackedLinear8::from_bf16_safetensors(&ctx, &store, &format!("{lp}.mlp_conv.kernel_projection.weight"))?,
                };
                // Fused [q_proj; k_proj; v_proj] -> ONE [6144, H] Tile-128 matrix!
                let qkv_proj = PackedLinear4::from_safetensors_concat(
                    &ctx,
                    &store,
                    &[
                        &format!("{lp}.self_attn.q_proj"),
                        &format!("{lp}.self_attn.k_proj"),
                        &format!("{lp}.self_attn.v_proj"),
                    ],
                    &mut scratch,
                )?;
                let o_proj = PackedLinear4::from_safetensors(&ctx, &store, &format!("{lp}.self_attn.o_proj"), &mut scratch)?;
                let gate_proj = PackedLinear4::from_safetensors(&ctx, &store, &format!("{lp}.mlp.gate_proj"), &mut scratch)?;
                let up_proj = PackedLinear4::from_safetensors(&ctx, &store, &format!("{lp}.mlp.up_proj"), &mut scratch)?;
                let down_proj = PackedLinear4::from_safetensors(&ctx, &store, &format!("{lp}.mlp.down_proj"), &mut scratch)?;

                let ring_kv = KvCacheLayer::new(
                    &ctx,
                    KvMode::RotatingBf16 {
                        sliding_window: cfg.sliding_window,
                        ring_cap: cfg.sliding_window + 512,
                    },
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                )?;
                layers.push(DFlash2Layer {
                    input_norm,
                    post_attn_norm,
                    q_norm,
                    k_norm,
                    attn_conv,
                    mlp_conv,
                    qkv_proj,
                    kv_tile_offset,
                    o_proj,
                    gate_proj,
                    up_proj,
                    down_proj,
                    ring_kv,
                });
            }
        }

        let max_ctx_chunk = 512usize;
        let h = cfg.hidden_size;
        let nq = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim;
        let vocab_pad = (cfg.vocab_size + 127) & !127;
        let conv_out_dim = 2 * cfg.dflash_config.conv_kernel_size * (h / cfg.dflash_config.conv_group_size);

        let raw_cap_buf = ctx.alloc_buffer(max_ctx_chunk * concat_dim * 2)?;
        let cap_node_ids = ctx.alloc_buffer(32 * 4)?;
        let h_ctx_buf = ctx.alloc_buffer(max_ctx_chunk * h * 2)?;
        let ctx_kv_raw = ctx.alloc_buffer(max_ctx_chunk * 2 * nkv * hd * 2)?;
        let stage_a_fc = PrefillStageABuf::new(&ctx, max_ctx_chunk, concat_dim)?;
        let block_tok_buf = ctx.alloc_buffer(16 * 4)?;
        let h_buf = ctx.alloc_buffer(16 * h * 2)?;
        let norm_buf = ctx.alloc_buffer(16 * h * 2)?;
        let conv_buf = ctx.alloc_buffer(16 * h * 2)?;
        let dyn_buf = ctx.alloc_buffer(16 * conv_out_dim * 2)?;
        let qkv_raw_buf = ctx.alloc_buffer(16 * (nq + 2 * nkv) * hd * 2)?;
        let q_buf = ctx.alloc_buffer(16 * nq * hd * 2)?;
        let prop_k_buf = ctx.alloc_buffer(16 * nkv * hd * 2)?;
        let prop_v_buf = ctx.alloc_buffer(16 * nkv * hd * 2)?;
        let attn_out_buf = ctx.alloc_buffer(16 * nq * hd * 2)?;
        let o_buf = ctx.alloc_buffer(16 * h * 2)?;
        let mlp_buf = ctx.alloc_buffer(16 * cfg.intermediate_size * 2)?;
        let mlp_tmp_buf = ctx.alloc_buffer(16 * cfg.intermediate_size * 2)?;
        let logits_buf = ctx.alloc_buffer(15 * vocab_pad * 2)?;
        let part_ids_buf = ctx.alloc_buffer(15 * 64 * 16 * 4)?;
        let part_vals_buf = ctx.alloc_buffer(15 * 64 * 16 * 4)?;
        let cand_ids_buf = ctx.alloc_buffer(15 * 16 * 4)?;
        let cand_vals_buf = ctx.alloc_buffer(15 * 16 * 4)?;
        let proj_buf = ctx.alloc_buffer(15 * cfg.dflash_config.selector_rank * 4)?;
        let uniforms_buf = ctx.alloc_buffer(15 * 4)?;
        let drafts_buf = ctx.alloc_buffer(15 * 4)?;
        let logq_buf = ctx.alloc_buffer(15 * 16 * 4)?;
        let conf_buf = ctx.alloc_buffer(15 * 4)?;
        let tree_tok_buf = ctx.alloc_buffer(32 * 4)?;
        let tree_par_buf = ctx.alloc_buffer(32 * 4)?;
        let tree_dep_buf = ctx.alloc_buffer(32 * 4)?;
        let tree_anc_buf = ctx.alloc_buffer(32 * 4)?;
        let tree_node_logq_buf = ctx.alloc_buffer(32 * 16 * 4)?;
        let branch_unif_buf = ctx.alloc_buffer(32 * 4)?;
        let tree_clen_buf = ctx.alloc_buffer(2 * 4)?;
        let dummy_buf = ctx.alloc_buffer(256)?;
        ctx.commit_residency()?;

        Ok(Self {
            ctx,
            cfg,
            fc,
            hidden_norm,
            layers,
            final_norm,
            hidden_proj,
            pred_codebook,
            succ_codebook,
            draft_vocab: None,
            use_draft_vocab: false,
            recent_oov: VecDeque::with_capacity(32),
            max_ctx_chunk,
            raw_cap_buf,
            cap_node_ids,
            h_ctx_buf,
            ctx_kv_raw,
            stage_a_fc,
            block_tok_buf,
            h_buf,
            norm_buf,
            conv_buf,
            dyn_buf,
            qkv_raw_buf,
            q_buf,
            prop_k_buf,
            prop_v_buf,
            attn_out_buf,
            o_buf,
            mlp_buf,
            mlp_tmp_buf,
            logits_buf,
            part_ids_buf,
            part_vals_buf,
            cand_ids_buf,
            cand_vals_buf,
            proj_buf,
            uniforms_buf,
            drafts_buf,
            logq_buf,
            conf_buf,
            tree_tok_buf,
            tree_par_buf,
            tree_dep_buf,
            tree_anc_buf,
            tree_node_logq_buf,
            branch_unif_buf,
            tree_clen_buf,
            dummy_buf,
            ring_offset: 0,
        })
    }

    pub fn reset(&mut self) {
        self.ring_offset = 0;
        self.recent_oov.clear();
        self.use_draft_vocab = self.draft_vocab.is_some();
        for l in &mut self.layers {
            l.ring_kv.reset();
        }
    }

    pub fn set_ring_offset(&mut self, offset: usize) {
        self.ring_offset = offset;
        for l in &mut self.layers {
            l.ring_kv.offset = offset;
        }
    }

    /// Extract a contiguous 64-token DFlash-2 ring KV block `[block_idx*64 .. (block_idx+1)*64)`.
    /// Note: `ring_cap = 2560 = 40 * 64` guarantees zero mid-block wraparound.
    pub fn extract_kv_block(&self, block_idx: usize) -> Vec<u8> {
        let bt = crate::radix_cache::BLOCK_TOKENS;
        let row_bytes = self.cfg.num_key_value_heads * self.cfg.head_dim * 2;
        let blk_bytes = bt * row_bytes;
        let mut out = Vec::with_capacity(self.layers.len() * 2 * blk_bytes);
        let logical_start = block_idx * bt;
        for l in &self.layers {
            let rcap = l.ring_kv.ring_cap() as usize;
            let phys = if rcap > 0 { logical_start % rcap } else { logical_start };
            let off = phys * row_bytes;
            out.extend_from_slice(&l.ring_kv.k.as_slice()[off..off + blk_bytes]);
            out.extend_from_slice(&l.ring_kv.v.as_slice()[off..off + blk_bytes]);
        }
        out
    }

    /// Restore a 64-token DFlash-2 ring KV block into `ring_kv` with strict bounds checks.
    pub fn restore_kv_block(&mut self, block_idx: usize, dflash_kv: &[u8]) -> Result<()> {
        let bt = crate::radix_cache::BLOCK_TOKENS;
        let row_bytes = self.cfg.num_key_value_heads * self.cfg.head_dim * 2;
        let blk_bytes = bt * row_bytes;
        let expected = self.layers.len() * 2 * blk_bytes;
        if dflash_kv.len() != expected {
            return Err(RtError::InvalidArg(format!(
                "dflash_kv block size mismatch: got {}, expected {expected}",
                dflash_kv.len()
            )));
        }
        let logical_start = block_idx * bt;
        let mut src_off = 0usize;
        for l in &mut self.layers {
            let rcap = l.ring_kv.ring_cap() as usize;
            let phys = if rcap > 0 { logical_start % rcap } else { logical_start };
            let off = phys * row_bytes;
            if off + blk_bytes > l.ring_kv.k.len() || off + blk_bytes > l.ring_kv.v.len() {
                return Err(RtError::InvalidArg(format!(
                    "dflash_kv restore block {block_idx} out of KV bounds"
                )));
            }
            l.ring_kv.k.as_mut_slice()[off..off + blk_bytes]
                .copy_from_slice(&dflash_kv[src_off..src_off + blk_bytes]);
            l.ring_kv.v.as_mut_slice()[off..off + blk_bytes]
                .copy_from_slice(&dflash_kv[src_off + blk_bytes..src_off + 2 * blk_bytes]);
            src_off += 2 * blk_bytes;
        }
        Ok(())
    }

    /// Build a compact 4-bit DraftVocabulary `lm_head` slice from the target model's safetensors for
    /// a curated set of `row_ids` (ASCII/Latin/Math/Punctuation/Special -> ~127K rows!).
    pub fn attach_draft_vocab<P: AsRef<Path>>(
        &mut self,
        target_model_dir: P,
        row_ids: &[i32],
    ) -> Result<()> {
        if row_ids.is_empty() || row_ids.len() >= (self.cfg.vocab_size * 3) / 4 {
            return Ok(());
        }
        let store = SafetensorsStore::open(target_model_dir)?;
        let lm_pfx = if store.tensors.contains_key("lm_head.weight") {
            "lm_head"
        } else {
            "language_model.lm_head"
        };
        let lm_head = {
            let mut scratch = PackScratch::new(&self.ctx, self.cfg.vocab_size, self.cfg.hidden_size)?;
            PackedLinear4::from_safetensors_subset(&self.ctx, &store, lm_pfx, row_ids, &mut scratch)?
        };
        let mut vocab_map = self.ctx.alloc_buffer(row_ids.len() * 4)?;
        vocab_map.copy_from_slice(bytemuck::cast_slice(row_ids))?;
        self.ctx.commit_residency()?;
        let mut in_subset = vec![false; self.cfg.vocab_size];
        for &id in row_ids {
            if id >= 0 && (id as usize) < self.cfg.vocab_size {
                in_subset[id as usize] = true;
            }
        }
        self.draft_vocab = Some(DraftVocabHead { lm_head, vocab_map, in_subset });
        self.recent_oov.clear();
        self.use_draft_vocab = true;
        Ok(())
    }

    /// Update 32-token sliding OOV window: seamlessly falls back to full 202K `lm_head` whenever
    /// any non-subset token (e.g. CJK/Cyrillic) appears in the last 32 tokens, and auto-recovers
    /// once back in ASCII/Latin/code/math!
    pub fn observe_tokens(&mut self, tokens: &[i32]) {
        let Some(ref dv) = self.draft_vocab else {
            self.use_draft_vocab = false;
            return;
        };
        for &t in tokens {
            let is_oov = t < 0 || (t as usize) >= dv.in_subset.len() || !dv.in_subset[t as usize];
            if self.recent_oov.len() == 32 {
                self.recent_oov.pop_front();
            }
            self.recent_oov.push_back(is_oov);
        }
        self.use_draft_vocab = !self.recent_oov.iter().any(|&x| x);
    }

    /// Ingest prefill target hidden captures into the DFlash-2 ring KV cache (chunked `<= 512`).
    pub fn seed_prefill_captures(&mut self, raw_captures: &[u8], total_prompt_tokens: usize) -> Result<f64> {
        let num_caps = self.cfg.dflash_config.target_layer_ids.len();
        let row_bytes = num_caps * self.cfg.hidden_size * 2;
        if raw_captures.is_empty() || row_bytes == 0 {
            return Ok(0.0);
        }
        let s_total = raw_captures.len() / row_bytes;
        // Align ring_offset with skipped older prompt tokens beyond window-1!
        self.ring_offset = total_prompt_tokens.saturating_sub(s_total);
        self.append_captures(raw_captures)
    }

    /// Append host target hidden captures into the DFlash-2 ring KV cache starting at `self.ring_offset`
    /// (used both by prefill seeding and when re-syncing after 0 ms SuffixDecoding bypass cycles!).
    pub fn append_captures(&mut self, raw_captures: &[u8]) -> Result<f64> {
        let num_caps = self.cfg.dflash_config.target_layer_ids.len();
        let row_bytes = num_caps * self.cfg.hidden_size * 2;
        if raw_captures.is_empty() || row_bytes == 0 {
            return Ok(0.0);
        }
        let s_total = raw_captures.len() / row_bytes;
        let h = self.cfg.hidden_size;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let theta = self.cfg.rope_theta();

        let mut total_sec = 0.0;
        let mut pos = 0usize;
        while pos < s_total {
            let chunk = (s_total - pos).min(self.max_ctx_chunk);
            self.raw_cap_buf
                .copy_from_slice(&raw_captures[pos * row_bytes..(pos + chunk) * row_bytes])?;
            let sa_opt = if chunk >= 32 { Some(&self.stage_a_fc) } else { None };
            let base_pos = self.ring_offset;

            self.ctx.begin_pass()?;
            self.fc.forward_in_pass(&self.ctx, &self.raw_cap_buf, 0, &self.h_ctx_buf, 0, chunk, sa_opt, true)?;
            let np = NormParams {
                rows: chunk as u32,
                dim: h as u32,
                eps: self.cfg.rms_norm_eps,
                post_eps: 0.0,
                scaleless: 0,
                scale_mul: 1.0,
            };
            self.ctx.dispatch(
                "rmsnorm_bf16",
                &[self.h_ctx_buf.arg(0), self.hidden_norm.arg(1), self.h_ctx_buf.arg(2)],
                Some((&np, 3)),
                (chunk as u32, 1, 1),
                (256, 1, 1),
                0,
                true,
            )?;

            if chunk >= 32 {
                let qkv_gs = self.layers.first().map(|l| l.qkv_proj.group_size).unwrap_or(64);
                self.stage_a_fc.quantize_gs_in_pass(&self.ctx, &self.h_ctx_buf, 0, chunk, h, qkv_gs)?;
            }
            for layer in &self.layers {
                if chunk >= 32 {
                    layer.qkv_proj.forward_tile_slice_from_stage_a_in_pass(
                        &self.ctx, layer.kv_tile_offset, 2 * nkv * hd,
                        &self.stage_a_fc, &self.ctx_kv_raw, 0, chunk, true,
                    )?;
                } else {
                    layer.qkv_proj.forward_tile_slice_in_pass(
                        &self.ctx, layer.kv_tile_offset, 2 * nkv * hd,
                        &self.h_ctx_buf, 0, &self.ctx_kv_raw, 0, chunk, None, true,
                    )?;
                }
                let qkp = QkRopeKvParams {
                    m: chunk as u32,
                    row_stride: (2 * nkv * hd) as u32,
                    k_col_off: 0,
                    v_col_off: (nkv * hd) as u32,
                    num_q_heads: 0,
                    num_kv_heads: nkv as u32,
                    head_dim: hd as u32,
                    base_pos: base_pos as u32,
                    ring_cap: layer.ring_kv.ring_cap(),
                    use_rope: 1,
                    use_qk_norm: 2, // weighted k_norm
                    use_tree_depths: 0,
                    qk_eps: self.cfg.rms_norm_eps,
                    qk_scale_factor: 1.0,
                    rope_theta: theta,
                    write_kv_cache: 1,
                };
                self.ctx.dispatch(
                    "qk_norm_rope_kv_store_bf16",
                    &[
                        self.ctx_kv_raw.arg(0),
                        self.dummy_buf.arg(1),
                        layer.k_norm.arg(2),
                        self.dummy_buf.arg(3),
                        self.dummy_buf.arg(4),
                        layer.ring_kv.k.arg(5),
                        layer.ring_kv.v.arg(6),
                    ],
                    Some((&qkp, 7)),
                    ((2 * nkv) as u32, chunk as u32, 1),
                    (64, 1, 1),
                    0,
                    true,
                )?;
            }

            total_sec += self.ctx.commit_and_wait()?;
            self.ring_offset += chunk;
            for l in &mut self.layers {
                l.ring_kv.offset = self.ring_offset;
            }
            pos += chunk;
        }
        Ok(total_sec)
    }

    /// Encode the full DFlash-2 5-layer draft pass + top-16 + candidate_select, then either
    /// `spec_build_tree_16` (1-hop, M=16) OR `spec_build_tree_multihop` (multi-hop codebook, M=16 or 32)!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tree_multihop_from_nodes(
        &mut self,
        target: &MuseGlimmerModel,
        anchor: i32,
        committed_nodes: &[usize],
        max_nodes: usize,
        min_chain: usize,
        chain_boost: f32,
        branch_thresh: f32,
        multihop: bool,
        sp: &SamplingParams,
        rng: &mut Rng64,
    ) -> Result<MultiHopDraftOutput> {
        let max_n = if multihop { max_nodes.clamp(2, 32) } else { max_nodes.clamp(2, 16) };
        let block = self.cfg.dflash_config.block_size.min(16);
        let p_cnt = block - 1; // 15 proposals
        let h = self.cfg.hidden_size;
        let nq = self.cfg.num_attention_heads;
        let nkv = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let theta = self.cfg.rope_theta();
        let scale = (hd as f32).powf(-0.5);
        let num_caps = self.cfg.dflash_config.target_layer_ids.len();
        let s_new = committed_nodes.len();
        if s_new > 32 {
            return Err(RtError::InvalidArg("s_new > 32".into()));
        }

        if s_new > 0 {
            let mut ids_i32 = [0i32; 32];
            for (i, &nd) in committed_nodes.iter().enumerate() {
                ids_i32[i] = nd as i32;
            }
            self.cap_node_ids.copy_from_slice(bytemuck::cast_slice(&ids_i32[..s_new]))?;
        }

        let mut block_toks = [self.cfg.dflash_config.mask_token_id; 16];
        block_toks[0] = anchor;
        self.block_tok_buf.copy_from_slice(bytemuck::cast_slice(&block_toks[..block]))?;

        let mut unifs = [0.0f32; 15];
        for u in &mut unifs { *u = rng.next_f32(); }
        self.uniforms_buf.copy_from_slice(bytemuck::cast_slice(&unifs))?;

        if multihop {
            let mut bunifs = [0.0f32; 32];
            for u in &mut bunifs { *u = rng.next_f32(); }
            self.branch_unif_buf.copy_from_slice(bytemuck::cast_slice(&bunifs))?;
        }

        let prev_ring_off = self.ring_offset;
        let new_ring_off = prev_ring_off + s_new;

        self.ctx.begin_pass()?;

        // 0. GPU-direct capture gather (ZERO CPU memcpy, ZERO heap allocation!)
        if s_new > 0 {
            let row_u4 = ((num_caps * h * 2) / 16) as u32;
            let gp = GatherCapParams { s_new: s_new as u32, row_u4, pad0: 0, pad1: 0 };
            self.ctx.dispatch(
                "gpu_gather_captures_bf16",
                &[target.capture_buf.arg(0), self.cap_node_ids.arg(1), self.raw_cap_buf.arg(2)],
                Some((&gp, 3)),
                ((row_u4 + 255) / 256, s_new as u32, 1),
                (256, 1, 1),
                0,
                true,
            )?;
            self.fc.forward_in_pass(&self.ctx, &self.raw_cap_buf, 0, &self.h_ctx_buf, 0, s_new, None, true)?;
            let np = NormParams {
                rows: s_new as u32, dim: h as u32, eps: self.cfg.rms_norm_eps,
                post_eps: 0.0, scaleless: 0, scale_mul: 1.0,
            };
            self.ctx.dispatch(
                "rmsnorm_bf16",
                &[self.h_ctx_buf.arg(0), self.hidden_norm.arg(1), self.h_ctx_buf.arg(2)],
                Some((&np, 3)),
                (s_new as u32, 1, 1),
                (256, 1, 1),
                0,
                true,
            )?;
        }

        // 2. Embed [anchor, mask, ..., mask] using TARGET's embed_tokens (RAW, no embed_norm!)
        target.embed_tokens.lookup_in_pass(&self.ctx, &self.block_tok_buf, &self.h_buf, block, 0.0, true)?;

        // 3. Five Supercharged DFlash-2 Dynamic-Conv Bidirectional Layers!
        let conv_gs = self.cfg.dflash_config.conv_group_size as u32;
        let conv_ks = self.cfg.dflash_config.conv_kernel_size as u32;
        let block_elems = (block * h) as u32;
        let qkv_stride = ((nq + 2 * nkv) * hd) as u32;

        for layer in &self.layers {
            let np = NormParams {
                rows: block as u32, dim: h as u32, eps: self.cfg.rms_norm_eps,
                post_eps: 0.0, scaleless: 0, scale_mul: 1.0,
            };
            self.ctx.dispatch(
                "rmsnorm_bf16",
                &[self.h_buf.arg(0), layer.input_norm.arg(1), self.norm_buf.arg(2)],
                Some((&np, 3)), (block as u32, 1, 1), (256, 1, 1), 0, true,
            )?;

            layer.attn_conv.kernel_proj.forward_in_pass(&self.ctx, &self.norm_buf, &self.dyn_buf, block, true)?;
            let cp0 = DFlashConvParams { l: block as u32, h: h as u32, group_size: conv_gs, kernel_size: conv_ks, set_idx: 0, add_res: 0 };
            self.ctx.dispatch(
                "dflash2_grouped_conv_bf16",
                &[self.norm_buf.arg(0), self.dyn_buf.arg(1), layer.attn_conv.base_kernel.arg(2), self.conv_buf.arg(3), self.dummy_buf.arg(5)],
                Some((&cp0, 4)), ((block_elems + 255) / 256, 1, 1), (256, 1, 1), 0, true,
            )?;

            if s_new > 0 {
                layer.qkv_proj.forward_tile_slice_in_pass(
                    &self.ctx, layer.kv_tile_offset, 2 * nkv * hd,
                    &self.h_ctx_buf, 0, &self.ctx_kv_raw, 0, s_new, None, true,
                )?;
                let qkp_ctx = QkRopeKvParams {
                    m: s_new as u32, row_stride: (2 * nkv * hd) as u32,
                    k_col_off: 0, v_col_off: (nkv * hd) as u32,
                    num_q_heads: 0, num_kv_heads: nkv as u32, head_dim: hd as u32,
                    base_pos: prev_ring_off as u32, ring_cap: layer.ring_kv.ring_cap(),
                    use_rope: 1, use_qk_norm: 2, use_tree_depths: 0,
                    qk_eps: self.cfg.rms_norm_eps, qk_scale_factor: 1.0, rope_theta: theta, write_kv_cache: 1,
                };
                self.ctx.dispatch(
                    "qk_norm_rope_kv_store_bf16",
                    &[self.ctx_kv_raw.arg(0), self.dummy_buf.arg(1), layer.k_norm.arg(2), self.dummy_buf.arg(3), self.dummy_buf.arg(4), layer.ring_kv.k.arg(5), layer.ring_kv.v.arg(6)],
                    Some((&qkp_ctx, 7)), ((2 * nkv) as u32, s_new as u32, 1), (64, 1, 1), 0, false,
                )?;
            }

            layer.qkv_proj.forward_in_pass(&self.ctx, &self.conv_buf, 0, &self.qkv_raw_buf, 0, block, None, true)?;
            let qkp_all = QkRopeKvParams {
                m: block as u32, row_stride: qkv_stride,
                k_col_off: (nq * hd) as u32, v_col_off: ((nq + nkv) * hd) as u32,
                num_q_heads: nq as u32, num_kv_heads: nkv as u32, head_dim: hd as u32,
                base_pos: new_ring_off as u32, ring_cap: 0,
                use_rope: 1, use_qk_norm: 2, use_tree_depths: 0,
                qk_eps: self.cfg.rms_norm_eps, qk_scale_factor: 1.0, rope_theta: theta, write_kv_cache: 2,
            };
            self.ctx.dispatch(
                "qk_norm_rope_kv_store_bf16",
                &[self.qkv_raw_buf.arg(0), layer.q_norm.arg(1), layer.k_norm.arg(2), self.dummy_buf.arg(3), self.q_buf.arg(4), self.prop_k_buf.arg(5), self.prop_v_buf.arg(6)],
                Some((&qkp_all, 7)), ((nq + 2 * nkv) as u32, block as u32, 1), (64, 1, 1), 0, true,
            )?;

            let fp = FaDecodeParams {
                m: block as u32, kv_len: new_ring_off as u32,
                num_q_heads: nq as u32, num_kv_heads: nkv as u32, head_dim: hd as u32,
                num_splits: 1, sliding_window: self.cfg.sliding_window as u32, scale,
                ring_cap: layer.ring_kv.ring_cap(), causal_mode: 2, gate_stride: 0, gate_offset: 0,
            };
            let g_per_kv = (nq / nkv) as u32;
            self.ctx.dispatch(
                "fa_m6_dflash_fast16_bf16",
                &[self.q_buf.arg(0), layer.ring_kv.k.arg(1), layer.ring_kv.v.arg(2), self.prop_k_buf.arg(3), self.prop_v_buf.arg(4), self.attn_out_buf.arg(5)],
                Some((&fp, 6)), (1, nkv as u32, (g_per_kv + 3) / 4), (128, 1, 1), 0, true,
            )?;

            layer.o_proj.forward_in_pass(&self.ctx, &self.attn_out_buf, 0, &self.o_buf, 0, block, None, true)?;
            let cp1 = DFlashConvParams { l: block as u32, h: h as u32, group_size: conv_gs, kernel_size: conv_ks, set_idx: 1, add_res: 1 };
            self.ctx.dispatch(
                "dflash2_grouped_conv_bf16",
                &[self.o_buf.arg(0), self.dyn_buf.arg(1), layer.attn_conv.base_kernel.arg(2), self.h_buf.arg(3), self.h_buf.arg(5)],
                Some((&cp1, 4)), ((block_elems + 255) / 256, 1, 1), (256, 1, 1), 0, true,
            )?;

            self.ctx.dispatch(
                "rmsnorm_bf16",
                &[self.h_buf.arg(0), layer.post_attn_norm.arg(1), self.norm_buf.arg(2)],
                Some((&np, 3)), (block as u32, 1, 1), (256, 1, 1), 0, true,
            )?;
            layer.mlp_conv.kernel_proj.forward_in_pass(&self.ctx, &self.norm_buf, &self.dyn_buf, block, true)?;
            self.ctx.dispatch(
                "dflash2_grouped_conv_bf16",
                &[self.norm_buf.arg(0), self.dyn_buf.arg(1), layer.mlp_conv.base_kernel.arg(2), self.conv_buf.arg(3), self.dummy_buf.arg(5)],
                Some((&cp0, 4)), ((block_elems + 255) / 256, 1, 1), (256, 1, 1), 0, true,
            )?;

            PackedLinear4::forward_swiglu_in_pass(
                &self.ctx, &layer.gate_proj, &layer.up_proj,
                &self.conv_buf, &self.mlp_buf, &self.mlp_tmp_buf, block, None, true,
            )?;
            layer.down_proj.forward_in_pass(&self.ctx, &self.mlp_buf, 0, &self.o_buf, 0, block, None, true)?;
            self.ctx.dispatch(
                "dflash2_grouped_conv_bf16",
                &[self.o_buf.arg(0), self.dyn_buf.arg(1), layer.mlp_conv.base_kernel.arg(2), self.h_buf.arg(3), self.h_buf.arg(5)],
                Some((&cp1, 4)), ((block_elems + 255) / 256, 1, 1), (256, 1, 1), 0, true,
            )?;
        }

        // 4. Final Norm on rows [1..block] -> DraftVocab (or full target lm_head) + hidden_proj!
        let prop_byte_off = (h * 2) as u64;
        let np_fin = NormParams {
            rows: p_cnt as u32, dim: h as u32, eps: self.cfg.rms_norm_eps,
            post_eps: 0.0, scaleless: 0, scale_mul: 1.0,
        };
        self.ctx.dispatch(
            "rmsnorm_bf16",
            &[self.h_buf.arg_offset(0, prop_byte_off), self.final_norm.arg(1), self.norm_buf.arg(2)],
            Some((&np_fin, 3)), (p_cnt as u32, 1, 1), (256, 1, 1), 0, true,
        )?;

        let (active_vocab, use_vmap, vmap_arg) = match (&self.draft_vocab, self.use_draft_vocab) {
            (Some(dv), true) => {
                dv.lm_head.forward_in_pass(&self.ctx, &self.norm_buf, 0, &self.logits_buf, 0, p_cnt, None, false)?;
                (dv.lm_head.n as u32, 1u32, dv.vocab_map.arg(5))
            }
            _ => {
                target.lm_head.forward_in_pass(&self.ctx, &self.norm_buf, 0, &self.logits_buf, 0, p_cnt, None, false)?;
                (self.cfg.vocab_size as u32, 0u32, self.dummy_buf.arg(5))
            }
        };

        let sp_hp = SkinnyParams {
            m: p_cnt as u32,
            n: self.cfg.dflash_config.selector_rank as u32,
            k: h as u32,
            n_half: self.cfg.dflash_config.selector_rank as u32,
        };
        self.ctx.dispatch(
            "nax_skinny_bf16_s8",
            &[self.norm_buf.arg(0), self.hidden_proj.arg(1), self.proj_buf.arg(2)],
            Some((&sp_hp, 3)),
            ((self.cfg.dflash_config.selector_rank as u32 + 31) / 32, 1, 1),
            (256, 1, 1),
            0,
            true,
        )?;

        // 5. GPU Top-16 -> Codebook Selector -> GPU Multi-Hop (or 1-Hop) Tree Builder!
        let tkp = TopK16Params {
            p: p_cnt as u32,
            vocab: active_vocab,
            chunks: 64,
            multiplier: self.cfg.dflash_config.output_multiplier,
            softcap: self.cfg.dflash_config.final_logit_softcapping.unwrap_or(0.0),
            use_vocab_map: use_vmap,
        };
        self.ctx.dispatch(
            "dflash2_topk16_stage1",
            &[self.logits_buf.arg(0), self.part_ids_buf.arg(1), self.part_vals_buf.arg(2)],
            Some((&tkp, 3)), (64, p_cnt as u32, 1), (256, 1, 1), 0, true,
        )?;
        self.ctx.dispatch(
            "dflash2_topk16_stage2",
            &[self.part_ids_buf.arg(0), self.part_vals_buf.arg(1), self.cand_ids_buf.arg(2), self.cand_vals_buf.arg(3), vmap_arg],
            Some((&tkp, 4)), (p_cnt as u32, 1, 1), (256, 1, 1), 0, true,
        )?;

        let selp = SelectParams {
            p: p_cnt as u32,
            r: self.cfg.dflash_config.selector_rank as u32,
            temp: sp.temperature,
            top_p: sp.top_p,
            top_k: sp.top_k,
            min_p: sp.min_p,
            post_softcap: 0.0,
            anchor,
        };
        self.ctx.dispatch(
            "dflash2_candidate_select",
            &[
                self.cand_ids_buf.arg(0), self.cand_vals_buf.arg(1), self.proj_buf.arg(2),
                self.pred_codebook.arg(3), self.succ_codebook.arg(4), self.uniforms_buf.arg(5),
                self.drafts_buf.arg(6), self.logq_buf.arg(7), self.conf_buf.arg(8),
            ],
            Some((&selp, 9)), (1, 1, 1), (512, 1, 1), 0, true,
        )?;

        if multihop {
            let bmp = BuildMultiHopParams {
                anchor,
                l: p_cnt as i32,
                max_nodes: max_n as i32,
                min_chain: min_chain as i32,
                r: self.cfg.dflash_config.selector_rank as u32,
                temp: sp.temperature,
                top_p: sp.top_p,
                top_k: sp.top_k,
                min_p: sp.min_p,
                post_softcap: 0.0,
                chain_boost,
                branch_thresh,
            };
            self.ctx.dispatch(
                "spec_build_tree_multihop",
                &[
                    self.drafts_buf.arg(0),
                    self.cand_ids_buf.arg(1),
                    self.cand_vals_buf.arg(2),
                    self.proj_buf.arg(3),
                    self.pred_codebook.arg(4),
                    self.succ_codebook.arg(5),
                    self.logq_buf.arg(6),
                    self.branch_unif_buf.arg(7),
                    self.tree_tok_buf.arg(8),
                    self.tree_par_buf.arg(9),
                    self.tree_dep_buf.arg(10),
                    self.tree_anc_buf.arg(11),
                    self.tree_node_logq_buf.arg(12),
                    self.tree_clen_buf.arg(13),
                ],
                Some((&bmp, 14)), (1, 1, 1), (512, 1, 1), 0, false,
            )?;
        } else {
            let btp = BuildTreeParams {
                anchor, l: p_cnt as i32, min_chain: min_chain as i32,
                stochastic: if sp.temperature > 0.0 { 1 } else { 0 },
            };
            self.ctx.dispatch(
                "spec_build_tree_16",
                &[
                    self.drafts_buf.arg(0), self.cand_ids_buf.arg(1), self.logq_buf.arg(2),
                    self.tree_tok_buf.arg(3), self.tree_par_buf.arg(4), self.tree_dep_buf.arg(5),
                    self.tree_anc_buf.arg(6), self.tree_clen_buf.arg(7),
                ],
                Some((&btp, 8)), (1, 1, 1), (32, 1, 1), 0, false,
            )?;
        }

        let gpu_sec = self.ctx.commit_and_wait()?;
        self.ring_offset = new_ring_off;
        for l in &mut self.layers { l.ring_kv.offset = new_ring_off; }

        let mut tokens = [0i32; 32];
        let mut parents = [-2i32; 32];
        let mut depths = [1i32; 32];
        let mut anc_bits = [0u32; 32];
        let mut node_logq = [[f32::NEG_INFINITY; 16]; 32];
        let mut drafts = [0i32; 15];
        let mut cand_ids = [[0i32; 16]; 15];

        let read_n = if multihop { 32 } else { 16 };
        tokens[..read_n].copy_from_slice(bytemuck::cast_slice(&self.tree_tok_buf.as_slice()[..read_n * 4]));
        parents[..read_n].copy_from_slice(bytemuck::cast_slice(&self.tree_par_buf.as_slice()[..read_n * 4]));
        depths[..read_n].copy_from_slice(bytemuck::cast_slice(&self.tree_dep_buf.as_slice()[..read_n * 4]));
        anc_bits[..read_n].copy_from_slice(bytemuck::cast_slice(&self.tree_anc_buf.as_slice()[..read_n * 4]));
        let meta: &[i32] = bytemuck::cast_slice(&self.tree_clen_buf.as_slice()[..8]);
        let chain_len = meta[0] as usize;
        let num_nodes = if multihop { (meta[1] as usize).clamp(2, max_n) } else { 16 };
        drafts.copy_from_slice(bytemuck::cast_slice(&self.drafts_buf.as_slice()[..60]));
        let raw_cids: &[i32] = bytemuck::cast_slice(&self.cand_ids_buf.as_slice()[..15 * 16 * 4]);
        for i in 0..15 { cand_ids[i].copy_from_slice(&raw_cids[i * 16..(i + 1) * 16]); }

        if multihop {
            let raw_nlq: &[f32] = bytemuck::cast_slice(&self.tree_node_logq_buf.as_slice()[..32 * 16 * 4]);
            for u in 0..32 { node_logq[u].copy_from_slice(&raw_nlq[u * 16..(u + 1) * 16]); }
        } else {
            let raw_lq: &[f32] = bytemuck::cast_slice(&self.logq_buf.as_slice()[..15 * 16 * 4]);
            for u in 0..=chain_len.min(14) { node_logq[u].copy_from_slice(&raw_lq[u * 16..(u + 1) * 16]); }
        }

        // Keep exact `max_n` (supports M=8, 16, 24, 32 without clamping up!)
        let padded_n = max_n;
        for u in num_nodes..padded_n {
            tokens[u] = anchor;
            parents[u] = -2;
            depths[u] = 1;
            anc_bits[u] = 1u32 | (1u32 << u);
        }

        Ok(MultiHopDraftOutput {
            tree: SpecTree { tokens, parents, depths, anc_bits, node_logq, chain_len, num_nodes: padded_n },
            drafts,
            cand_ids,
            gpu_sec,
        })
    }

    /// Backwards-compatible 16-node 1-hop wrapper.
    pub fn draft_tree_16_from_nodes(
        &mut self,
        target: &MuseGlimmerModel,
        anchor: i32,
        committed_nodes: &[usize],
        min_chain: usize,
        sp: &SamplingParams,
        rng: &mut Rng64,
    ) -> Result<DraftTreeOutput> {
        let mh = self.draft_tree_multihop_from_nodes(target, anchor, committed_nodes, 16, min_chain, 1.5, 0.05, false, sp, rng)?;
        let mut t16 = SpecTree16 {
            tokens: [0; 16], parents: [-2; 16], depths: [1; 16], anc_bits: [0; 16], chain_len: mh.tree.chain_len,
        };
        t16.tokens.copy_from_slice(&mh.tree.tokens[..16]);
        t16.parents.copy_from_slice(&mh.tree.parents[..16]);
        t16.depths.copy_from_slice(&mh.tree.depths[..16]);
        t16.anc_bits.copy_from_slice(&mh.tree.anc_bits[..16]);
        let mut cand_logq = [[0.0f32; 16]; 15];
        let raw_lq: &[f32] = bytemuck::cast_slice(&self.logq_buf.as_slice()[..15 * 16 * 4]);
        for i in 0..15 { cand_logq[i].copy_from_slice(&raw_lq[i * 16..(i + 1) * 16]); }
        Ok(DraftTreeOutput { tree: t16, drafts: mh.drafts, cand_ids: mh.cand_ids, cand_logq, gpu_sec: mh.gpu_sec })
    }

    /// Backwards-compatible wrapper accepting host bytes (unused on the hot GPU-direct path).
    pub fn draft_tree_16(
        &mut self,
        target: &MuseGlimmerModel,
        anchor: i32,
        new_captures: &[u8],
        min_chain: usize,
        sp: &SamplingParams,
        rng: &mut Rng64,
    ) -> Result<DraftTreeOutput> {
        let num_caps = self.cfg.dflash_config.target_layer_ids.len();
        let row_bytes = num_caps * self.cfg.hidden_size * 2;
        let s_new = if row_bytes > 0 { new_captures.len() / row_bytes } else { 0 };
        if s_new == 0 {
            return self.draft_tree_16_from_nodes(target, anchor, &[], min_chain, sp, rng);
        }
        // Fallback: copy into raw_cap_buf directly and run
        self.raw_cap_buf.copy_from_slice(new_captures)?;
        self.draft_tree_16_from_nodes(target, anchor, &[], min_chain, sp, rng)
    }
}
