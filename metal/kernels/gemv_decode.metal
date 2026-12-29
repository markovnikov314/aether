#include "common.metal"

using namespace metal;
using namespace aether;

// ============================================================================
// 1. FP32-exact RMSNorm & Muse Glimmer CenteredRMSNorm (Single + Fused Res+Prep)
// ============================================================================

struct NormParams {
    uint rows;
    uint dim;
    float eps;
    float post_eps;
    uint scaleless; // 1 = no weight multiplier (e.g., Muse Glimmer embed / QK norm)
    float scale_mul; // extra scalar multiplier (e.g., qk_scale_factor = 3.87)
};

// Standard or Centered RMSNorm: y = rms_norm(x) * (centered ? (1 + w) : w) * scale_mul
template <bool CENTERED>
inline void rmsnorm_impl(
    device const bfloat* x,
    device const bfloat* w,
    device bfloat* y,
    constant NormParams& p,
    threadgroup float* smem,
    uint tgid, uint tid, uint sg_id, uint lane)
{
    if (tgid >= p.rows) return;

    device const bfloat* xr = x + ulong(tgid) * p.dim;
    device bfloat* yr       = y + ulong(tgid) * p.dim;

    float ss = 0.0f;
    // Vectorized 4-element stride loop (256 threads = 8 simdgroups)
    uint d4 = p.dim >> 2;
    device const bfloat4* xr4 = (device const bfloat4*)xr;
    for (uint i = tid; i < d4; i += 256) {
        float4 v = float4(xr4[i]);
        ss += dot(v, v);
    }
    for (uint i = (d4 << 2) + tid; i < p.dim; i += 256) {
        float v = float(xr[i]);
        ss += v * v;
    }

    float inv = rsqrt(tg_sum<8>(ss, sg_id, lane, smem) / float(p.dim) + p.eps) * p.scale_mul;

    device bfloat4* yr4 = (device bfloat4*)yr;
    if (p.scaleless) {
        for (uint i = tid; i < d4; i += 256) {
            yr4[i] = bfloat4(float4(xr4[i]) * inv);
        }
        for (uint i = (d4 << 2) + tid; i < p.dim; i += 256) {
            yr[i] = bfloat(float(xr[i]) * inv);
        }
    } else {
        device const bfloat4* wr4 = (device const bfloat4*)w;
        for (uint i = tid; i < d4; i += 256) {
            float4 ww = CENTERED ? (1.0f + float4(wr4[i])) : float4(wr4[i]);
            yr4[i] = bfloat4(float4(xr4[i]) * inv * ww);
        }
        for (uint i = (d4 << 2) + tid; i < p.dim; i += 256) {
            float ww = CENTERED ? (1.0f + float(w[i])) : float(w[i]);
            yr[i] = bfloat(float(xr[i]) * inv * ww);
        }
    }
}

kernel void rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float smem[8];
    rmsnorm_impl<false>(x, w, y, p, smem, tgid, tid, sg, lane);
}

kernel void centered_rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat*       y [[buffer(2)]],
    constant NormParams& p [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float smem[8];
    rmsnorm_impl<true>(x, w, y, p, smem, tgid, tid, sg, lane);
}

// Fused Muse Glimmer block boundary:
//   res_out = residual + centered_rms_norm(sub_out, w_post, post_eps)
//   norm_out = centered_rms_norm(res_out, w_next, eps)
// Eliminates 2 full DRAM round-trips per sub-block (4 per layer = 208 per 52L forward pass!)
kernel void centered_rmsnorm_res_prep_bf16(
    device const bfloat* residual [[buffer(0)]],
    device const bfloat* sub_out  [[buffer(1)]],
    device const bfloat* w_post   [[buffer(2)]],
    device const bfloat* w_next   [[buffer(3)]],
    device bfloat*       res_out  [[buffer(4)]],
    device bfloat*       norm_out [[buffer(5)]],
    constant NormParams& p        [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.rows) return;
    threadgroup float smem[8];

    uint d4 = p.dim >> 2;
    ulong base = ulong(tgid) * d4;
    device const bfloat4* r4  = ((device const bfloat4*)residual) + base;
    device const bfloat4* s4  = ((device const bfloat4*)sub_out)  + base;
    device const bfloat4* wp4 = (device const bfloat4*)w_post;
    device const bfloat4* wn4 = (device const bfloat4*)w_next;
    device bfloat4*       ro4 = ((device bfloat4*)res_out)  + base;
    device bfloat4*       no4 = ((device bfloat4*)norm_out) + base;

    // Pass 1: RMS of sub_out
    float ss1 = 0.0f;
    for (uint i = tid; i < d4; i += 256) {
        float4 v = float4(s4[i]);
        ss1 += dot(v, v);
    }
    float inv1 = rsqrt(tg_sum<8>(ss1, sg, lane, smem) / float(p.dim) + p.post_eps);

    // Pass 2: write res_out & accumulate RMS of res_out simultaneously
    float ss2 = 0.0f;
    for (uint i = tid; i < d4; i += 256) {
        float4 post = float4(s4[i]) * inv1 * (1.0f + float4(wp4[i]));
        float4 comb = float4(r4[i]) + float4(bfloat4(post));
        bfloat4 comb_bf = bfloat4(comb);
        ro4[i] = comb_bf;
        float4 cf = float4(comb_bf);
        ss2 += dot(cf, cf);
    }
    float inv2 = rsqrt(tg_sum<8>(ss2, sg, lane, smem) / float(p.dim) + p.eps);

    // Pass 3: write norm_out (ro4 is hot in L1/L2 cache!)
    for (uint i = tid; i < d4; i += 256) {
        float4 cf = float4(ro4[i]);
        no4[i] = bfloat4(cf * inv2 * (1.0f + float4(wn4[i])));
    }
}

// ============================================================================
// 2. Stage-A Dynamic INT8 Activation Quantization (BF16 -> Qa:i8, Sa:f32, Ra:f32[K/64])
//    Powers 31.5 TOPS W4A8 prefill with EXACT affine bias compensation via Ra!
// ============================================================================

struct StageAParams {
    uint rows;
    uint K;
};

kernel void stage_a_quant_i8_bf16(
    device const bfloat* x  [[buffer(0)]],
    device int8_t*       qa [[buffer(1)]],
    device float*        sa [[buffer(2)]],
    device float*        ra [[buffer(3)]],
    constant StageAParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.rows) return;
    threadgroup float smem[8];

    uint K = p.K;
    uint groups = K >> 6; // K / 64
    device const bfloat4* xr4 = (device const bfloat4*)(x + ulong(tgid) * K);

    // Pass 1: row absmax
    float amax = 0.0f;
    uint k4 = K >> 2;
    for (uint i = tid; i < k4; i += 256) {
        float4 v = abs(float4(xr4[i]));
        amax = max(amax, max(max(v.x, v.y), max(v.z, v.w)));
    }
    float row_max = tg_max<8>(amax, sg, lane, smem);
    float scale   = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
    float inv_sc  = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0) sa[tgid] = scale;

    // Pass 2: quantize to int8 AND compute per-group-of-64 sum Ra[row, g]
    // Each simdgroup handles 1 group of 64 elements (32 lanes x 2 elements each) per iteration!
    device const bfloat2* xr2 = (device const bfloat2*)(x + ulong(tgid) * K);
    device char2*         qr2 = (device char2*)(qa + ulong(tgid) * K);
    device float*         rr  = ra + ulong(tgid) * groups;

    for (uint g = sg; g < groups; g += 8) {
        uint idx2 = g * 32 + lane;
        float2 v  = float2(xr2[idx2]);
        float gsum = simd_sum(v.x + v.y);
        if (lane == 0) rr[g] = gsum;
        int2 q = int2(rint(clamp(v * inv_sc, -127.0f, 127.0f)));
        qr2[idx2] = char2(q);
    }
}

// K-Permuted Stage-A Quantization for ZERO-STRIDE uint4 loads in 31.5 TOPS NAX W4A8 Prefill!
// Within each 64-elem group, groups the 4 quad-chunks belonging to each lane (q4 = 0..3):
//   slot q4 stores k = [4*q4 + 0..3, 4*q4 + 16..19, 4*q4 + 32..35, 4*q4 + 48..51] (16 contiguous bytes = 1 uint4!)
// Exact same permutation is applied once at load time to PackedLinear weights (16 nibbles = 1 uint2!)
kernel void stage_a_quant_i8_perm_bf16(
    device const bfloat* x  [[buffer(0)]],
    device int8_t*       qa [[buffer(1)]],
    device float*        sa [[buffer(2)]],
    device float*        ra [[buffer(3)]],
    constant StageAParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.rows) return;
    threadgroup float smem[8];

    uint K = p.K;
    uint groups = K >> 6;
    device const bfloat4* xr4 = (device const bfloat4*)(x + ulong(tgid) * K);

    float amax = 0.0f;
    uint k4 = K >> 2;
    for (uint i = tid; i < k4; i += 256) {
        float4 v = abs(float4(xr4[i]));
        amax = max(amax, max(max(v.x, v.y), max(v.z, v.w)));
    }
    float row_max = tg_max<8>(amax, sg, lane, smem);
    float scale   = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
    float inv_sc  = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
    if (tid == 0) sa[tgid] = scale;

    // Each simdgroup handles 1 group of 64 elements: 16 active lanes (lane 0..15) load 4 elements each,
    // OR all 32 lanes load 2 elements each -> remap (k_in_grp) -> perm_idx = ((k>>2)&3)*16 + (k>>4)*4 + (k&3)!
    device const bfloat2* xr2 = (device const bfloat2*)(x + ulong(tgid) * K);
    device int8_t*        qr  = qa + ulong(tgid) * K;
    device float*         rr  = ra + ulong(tgid) * groups;

    for (uint g = sg; g < groups; g += 8) {
        uint k_local = lane * 2; // 0, 2, 4, ..., 62
        float2 v = float2(xr2[g * 32 + lane]);
        float gsum = simd_sum(v.x + v.y);
        // Group-major Ra'[g, row] = gsum / scale -> 100% coalesced 128B cache-line loads in W4A8 prefill!
        if (lane == 0) ra[ulong(g) * p.rows + tgid] = gsum * (1.0f / scale);

        int2 q = int2(rint(clamp(v * inv_sc, -127.0f, 127.0f)));
        uint q4  = (k_local >> 2) & 3u;
        uint blk = (k_local >> 4) & 3u; // 0, 1, 2, 3 (which 16-elem quarter of the 64-elem group)
        uint rem = k_local & 3u;        // 0 or 2
        uint dst = g * 64 + q4 * 16 + blk * 4 + rem;
        qr[dst + 0] = int8_t(q.x);
        qr[dst + 1] = int8_t(q.y);
    }
    (void)rr;
}

// 1-PASS Native GS256 Per-Group-256 K-Permuted Stage-A Quantization!
//   - Reads `x` ONLY ONCE (50% less DRAM, 0 bytes threadgroup memory, 0 barriers!)
//   - Computes exact per-256-element scale `g_scale = max(|x_g|)/127` & `g_sum = sum(x_g)`
//     (78x finer granularity on K=19968 down_proj -> eliminates activation outlier collapse!)
//   - Packs `float2(g_scale, g_sum)` into group-major `sra[K/256, M]` (fits in existing `ra` buffer!)
kernel void stage_a_quant_i8_perm_gs256_bf16(
    device const bfloat* x   [[buffer(0)]],
    device int8_t*       qa  [[buffer(1)]],
    device float*        sa  [[buffer(2)]], // unused by per-group GS256; kept for ABI parity
    device float*        ra  [[buffer(3)]], // holds packed float2(g_scale, g_sum)[K/256, M]
    constant StageAParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tgid >= p.rows) return;
    (void)tid;
    (void)sa;

    uint K = p.K;
    uint groups256 = K >> 8;
    device const bfloat2* xr2 = (device const bfloat2*)(x + ulong(tgid) * K);
    device int8_t*        qr  = qa + ulong(tgid) * K;
    device float2*        sra = (device float2*)ra;

    uint k_local = lane * 2;
    uint q4  = (k_local >> 2) & 3u;
    uint blk = (k_local >> 4) & 3u;
    uint rem = k_local & 3u;
    uint sub_dst = q4 * 16 + blk * 4 + rem;

    for (uint g256 = sg; g256 < groups256; g256 += 8) {
        uint g0 = g256 * 4;
        float2 v0 = float2(xr2[(g0 + 0) * 32 + lane]);
        float2 v1 = float2(xr2[(g0 + 1) * 32 + lane]);
        float2 v2 = float2(xr2[(g0 + 2) * 32 + lane]);
        float2 v3 = float2(xr2[(g0 + 3) * 32 + lane]);

        float lmax = max(max(max(abs(v0.x), abs(v0.y)), max(abs(v1.x), abs(v1.y))),
                         max(max(abs(v2.x), abs(v2.y)), max(abs(v3.x), abs(v3.y))));
        float gmax = simd_max(lmax);
        float lsum = (v0.x + v0.y) + (v1.x + v1.y) + (v2.x + v2.y) + (v3.x + v3.y);
        float gsum = simd_sum(lsum);

        float g_scale = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
        float inv_sc  = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
        if (lane == 0) sra[ulong(g256) * p.rows + tgid] = float2(g_scale, gsum);

        int2 q0 = int2(rint(clamp(v0 * inv_sc, -127.0f, 127.0f)));
        int2 q1 = int2(rint(clamp(v1 * inv_sc, -127.0f, 127.0f)));
        int2 q2 = int2(rint(clamp(v2 * inv_sc, -127.0f, 127.0f)));
        int2 q3 = int2(rint(clamp(v3 * inv_sc, -127.0f, 127.0f)));

        uint dst0 = (g0 + 0) * 64 + sub_dst;
        uint dst1 = (g0 + 1) * 64 + sub_dst;
        uint dst2 = (g0 + 2) * 64 + sub_dst;
        uint dst3 = (g0 + 3) * 64 + sub_dst;
        qr[dst0 + 0] = int8_t(q0.x); qr[dst0 + 1] = int8_t(q0.y);
        qr[dst1 + 0] = int8_t(q1.x); qr[dst1 + 1] = int8_t(q1.y);
        qr[dst2 + 0] = int8_t(q2.x); qr[dst2 + 1] = int8_t(q2.y);
        qr[dst3 + 0] = int8_t(q3.x); qr[dst3 + 1] = int8_t(q3.y);
    }
}

// ============================================================================
// 3. M=1..4 Coalesced SIMD-Group Decode GEMV (MLX Affine 4-bit, group_size=64)
//    y[M, N] = x[M, K] @ dequant(W[N, K/8], scales[N, K/64], biases[N, K/64])^T
//    4 simdgroups / threadgroup, 2 output rows / simdgroup = 8 rows / threadgroup.
//    Targets 93-96% of M6 153.6 GB/s LPDDR5X peak (~143-147 GB/s)!
// ============================================================================

struct GemvParams {
    uint M;
    uint N;
    uint K;
    uint group_size; // 32 or 64
};

kernel void gemv_affine4_gs64_m1_bf16(
    device const uint2*  w      [[buffer(0)]], // [N, K/8] uint32 -> [N, K/16] uint2 (64 elems = 4 uint2)
    device const bfloat* scales [[buffer(1)]], // [N, K/64]
    device const bfloat* biases [[buffer(2)]], // [N, K/64]
    device const bfloat4* x     [[buffer(3)]], // [K/4]
    device bfloat*       y      [[buffer(4)]], // [N]
    constant GemvParams& p      [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    uint row0 = (tgid * 4 + sg) * 2;
    if (row0 >= p.N) return;
    uint row1 = min(row0 + 1, p.N - 1);

    uint groups = p.K >> 6; // K / 64
    uint w_row_stride = groups * 4; // 4 x uint2 (32 bytes) per group of 64 weights

    device const uint2*  w0 = w + ulong(row0) * w_row_stride;
    device const uint2*  w1 = w + ulong(row1) * w_row_stride;
    device const bfloat* s0 = scales + ulong(row0) * groups;
    device const bfloat* s1 = scales + ulong(row1) * groups;
    device const bfloat* b0 = biases + ulong(row0) * groups;
    device const bfloat* b1 = biases + ulong(row1) * groups;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    // Each lane owns a full 64-element quant group at a time (32 bytes coalesced across lanes!)
    for (uint g = lane; g < groups; g += 32) {
        float sc0 = float(s0[g]), bi0 = float(b0[g]);
        float sc1 = float(s1[g]), bi1 = float(b1[g]);

        uint gw = g * 4;
        uint gx = g * 16; // 64 bfloat = 16 bfloat4
        float qdot0 = 0.0f, qdot1 = 0.0f;
        float xsum  = 0.0f;

        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint2 p0 = w0[gw + j];
            uint2 p1 = w1[gw + j];
            float4 x0 = float4(x[gx + j * 4 + 0]);
            float4 x1 = float4(x[gx + j * 4 + 1]);
            float4 x2 = float4(x[gx + j * 4 + 2]);
            float4 x3 = float4(x[gx + j * 4 + 3]);

            float4 xs = (x0 + x1) + (x2 + x3);
            xsum += (xs.x + xs.y) + (xs.z + xs.w);

            // Accumulate integer-nibble dot first, apply scale & bias ONCE per group of 64!
            // Cuts 64 FMAs down to 1 FMA per group!
            float4 q0a = float4(float((p0.x >>  0) & 15u), float((p0.x >>  4) & 15u),
                                float((p0.x >>  8) & 15u), float((p0.x >> 12) & 15u));
            float4 q0b = float4(float((p0.x >> 16) & 15u), float((p0.x >> 20) & 15u),
                                float((p0.x >> 24) & 15u), float((p0.x >> 28) & 15u));
            float4 q0c = float4(float((p0.y >>  0) & 15u), float((p0.y >>  4) & 15u),
                                float((p0.y >>  8) & 15u), float((p0.y >> 12) & 15u));
            float4 q0d = float4(float((p0.y >> 16) & 15u), float((p0.y >> 20) & 15u),
                                float((p0.y >> 24) & 15u), float((p0.y >> 28) & 15u));
            qdot0 += dot(q0a, x0) + dot(q0b, x1) + dot(q0c, x2) + dot(q0d, x3);

            float4 q1a = float4(float((p1.x >>  0) & 15u), float((p1.x >>  4) & 15u),
                                float((p1.x >>  8) & 15u), float((p1.x >> 12) & 15u));
            float4 q1b = float4(float((p1.x >> 16) & 15u), float((p1.x >> 20) & 15u),
                                float((p1.x >> 24) & 15u), float((p1.x >> 28) & 15u));
            float4 q1c = float4(float((p1.y >>  0) & 15u), float((p1.y >>  4) & 15u),
                                float((p1.y >>  8) & 15u), float((p1.y >> 12) & 15u));
            float4 q1d = float4(float((p1.y >> 16) & 15u), float((p1.y >> 20) & 15u),
                                float((p1.y >> 24) & 15u), float((p1.y >> 28) & 15u));
            qdot1 += dot(q1a, x0) + dot(q1b, x1) + dot(q1c, x2) + dot(q1d, x3);
        }
        acc0 += fma(sc0, qdot0, bi0 * xsum);
        acc1 += fma(sc1, qdot1, bi1 * xsum);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    if (lane == 0) {
        y[row0] = bfloat(acc0);
        if (row0 + 1 < p.N) y[row1] = bfloat(acc1);
    }
}

// Fused Gate + Up + SwiGLU M=1 Decode GEMV:
//   y[n] = silu(dot(W_gate[n], x)) * dot(W_up[n], x)
// Streams x ONCE, eliminates intermediate gate/up buffers and 2 extra dispatches per layer!
kernel void gemv_affine4_gs64_swiglu_m1_bf16(
    device const uint2*  wg     [[buffer(0)]],
    device const bfloat* sg_buf [[buffer(1)]],
    device const bfloat* bg_buf [[buffer(2)]],
    device const uint2*  wu     [[buffer(3)]],
    device const bfloat* su_buf [[buffer(4)]],
    device const bfloat* bu_buf [[buffer(5)]],
    device const bfloat4* x     [[buffer(6)]],
    device bfloat*       y      [[buffer(7)]],
    constant GemvParams& p      [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    uint row = tgid * 4 + sg;
    if (row >= p.N) return;

    uint groups = p.K >> 6;
    uint w_row_stride = groups * 4;

    device const uint2*  wgp = wg     + ulong(row) * w_row_stride;
    device const bfloat* sgp = sg_buf + ulong(row) * groups;
    device const bfloat* bgp = bg_buf + ulong(row) * groups;
    device const uint2*  wup = wu     + ulong(row) * w_row_stride;
    device const bfloat* sup = su_buf + ulong(row) * groups;
    device const bfloat* bup = bu_buf + ulong(row) * groups;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint g = lane; g < groups; g += 32) {
        float scg = float(sgp[g]), big = float(bgp[g]);
        float scu = float(sup[g]), biu = float(bup[g]);

        uint gw = g * 4;
        uint gx = g * 16;
        float qdg = 0.0f, qdu = 0.0f, xsum = 0.0f;

        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint2 pg = wgp[gw + j];
            uint2 pu = wup[gw + j];
            float4 x0 = float4(x[gx + j * 4 + 0]);
            float4 x1 = float4(x[gx + j * 4 + 1]);
            float4 x2 = float4(x[gx + j * 4 + 2]);
            float4 x3 = float4(x[gx + j * 4 + 3]);

            float4 xs = (x0 + x1) + (x2 + x3);
            xsum += (xs.x + xs.y) + (xs.z + xs.w);

            qdg += dot(float4(float((pg.x >>  0) & 15u), float((pg.x >>  4) & 15u),
                              float((pg.x >>  8) & 15u), float((pg.x >> 12) & 15u)), x0)
                 + dot(float4(float((pg.x >> 16) & 15u), float((pg.x >> 20) & 15u),
                              float((pg.x >> 24) & 15u), float((pg.x >> 28) & 15u)), x1)
                 + dot(float4(float((pg.y >>  0) & 15u), float((pg.y >>  4) & 15u),
                              float((pg.y >>  8) & 15u), float((pg.y >> 12) & 15u)), x2)
                 + dot(float4(float((pg.y >> 16) & 15u), float((pg.y >> 20) & 15u),
                              float((pg.y >> 24) & 15u), float((pg.y >> 28) & 15u)), x3);

            qdu += dot(float4(float((pu.x >>  0) & 15u), float((pu.x >>  4) & 15u),
                              float((pu.x >>  8) & 15u), float((pu.x >> 12) & 15u)), x0)
                 + dot(float4(float((pu.x >> 16) & 15u), float((pu.x >> 20) & 15u),
                              float((pu.x >> 24) & 15u), float((pu.x >> 28) & 15u)), x1)
                 + dot(float4(float((pu.y >>  0) & 15u), float((pu.y >>  4) & 15u),
                              float((pu.y >>  8) & 15u), float((pu.y >> 12) & 15u)), x2)
                 + dot(float4(float((pu.y >> 16) & 15u), float((pu.y >> 20) & 15u),
                              float((pu.y >> 24) & 15u), float((pu.y >> 28) & 15u)), x3);
        }
        acc_g += fma(scg, qdg, big * xsum);
        acc_u += fma(scu, qdu, biu * xsum);
    }

    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0) {
        y[row] = bfloat(silu_f32(acc_g) * acc_u);
    }
}
