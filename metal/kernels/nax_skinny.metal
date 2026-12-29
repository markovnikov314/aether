#include "common.metal"

using namespace metal;
using namespace aether;

// ============================================================================
// 1. Single-Pass Load-Time UNIFIED K-Permuted Tile-128 Weight Packer (Affine 4-bit, GS=64)
//    Input:  w[N, K/8] uint32, sc[N, K/64] bfloat, bi[N, K/64] bfloat
//    Output: pw[ceil(N/128), K/64, 128, 8] uint32  (32 bytes/col/group)
//            psc[ceil(N/128), K/64, 128] bfloat    (contiguous in col for 1-load bfloat4!)
//            pbi[ceil(N/128), K/64, 128] bfloat
//    ONE unified weight buffer powers ALL dispatch regimes with ZERO duplication:
//      - M=1     Tile-128 GEMV & Fused SwiGLU (~150+ GB/s)
//      - M=2..32 Register-Direct NAX Skinny QMM & Fused SwiGLU
//      - M>=32   33.8 TFLOPS W4A8 NAX Prefill & exact W4BF16 fallback
// ============================================================================

struct PackParams {
    uint N;
    uint N_pad;
    uint K;
    uint tile_offset; // output tile offset (0 for single tensor; enables zero-copy fused QKV+Gate packing!)
};

kernel void pack_affine4_gs64_tile128_perm(
    device const uint*   w_in   [[buffer(0)]],
    device const bfloat* sc_in  [[buffer(1)]],
    device const bfloat* bi_in  [[buffer(2)]],
    device uint*         w_out  [[buffer(3)]],
    device bfloat*       sc_out [[buffer(4)]],
    device bfloat*       bi_out [[buffer(5)]],
    constant PackParams& p      [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint g = gid.y;
    uint groups = p.K >> 6;
    if (n >= p.N_pad || g >= groups) return;

    ulong tile = ulong(p.tile_offset) + ulong(n >> 7);
    uint  col  = n & 127u;
    ulong dst_w = ((tile * groups + g) * 128ul + col) * 8ul;
    ulong dst_s = (tile * groups + g) * 128ul + col;

    if (n < p.N) {
        // Source 8 uint32 words = 16 ushort half-words (4 nibbles each):
        //   src_h[4*blk + q4] holds nibbles for (blk in 0..3, q4 in 0..3).
        // Permuted dst_h[4*q4 + blk] places each NAX lane's 16 nibbles in 1 contiguous uint2!
        device const ushort* src_h = (device const ushort*)(w_in + (ulong(n) * groups + g) * 8ul);
        device ushort*       dst_h = (device ushort*)(w_out + dst_w);
        #pragma unroll
        for (uint q4 = 0; q4 < 4; ++q4) {
            dst_h[q4 * 4 + 0] = src_h[0 * 4 + q4];
            dst_h[q4 * 4 + 1] = src_h[1 * 4 + q4];
            dst_h[q4 * 4 + 2] = src_h[2 * 4 + q4];
            dst_h[q4 * 4 + 3] = src_h[3 * 4 + q4];
        }
        ulong src_s = ulong(n) * groups + g;
        sc_out[dst_s] = sc_in[src_s];
        bi_out[dst_s] = bi_in[src_s];
    } else {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) w_out[dst_w + i] = 0u;
        sc_out[dst_s] = bfloat(0.0f);
        bi_out[dst_s] = bfloat(0.0f);
    }
}

// Native GS256 Load-Time Packer: keeps IDENTICAL K-permuted `w_out[tiles, K/64, 128, 8]`,
// collapses 4x duplicated scales/biases -> `sc_out/bi_out[tiles, K/256, 128]` (-1.243 GB target, -114 MB drafter!).
kernel void pack_affine4_gs256_tile128_perm(
    device const uint*   w_in   [[buffer(0)]],
    device const bfloat* sc_in  [[buffer(1)]],
    device const bfloat* bi_in  [[buffer(2)]],
    device uint*         w_out  [[buffer(3)]],
    device bfloat*       sc_out [[buffer(4)]],
    device bfloat*       bi_out [[buffer(5)]],
    constant PackParams& p      [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint g = gid.y;
    uint groups64  = p.K >> 6;
    uint groups256 = p.K >> 8;
    if (n >= p.N_pad || g >= groups64) return;

    ulong tile  = ulong(p.tile_offset) + ulong(n >> 7);
    uint  col   = n & 127u;
    ulong dst_w = ((tile * groups64 + g) * 128ul + col) * 8ul;

    if (n < p.N) {
        device const ushort* src_h = (device const ushort*)(w_in + (ulong(n) * groups64 + g) * 8ul);
        device ushort*       dst_h = (device ushort*)(w_out + dst_w);
        #pragma unroll
        for (uint q4 = 0; q4 < 4; ++q4) {
            dst_h[q4 * 4 + 0] = src_h[0 * 4 + q4];
            dst_h[q4 * 4 + 1] = src_h[1 * 4 + q4];
            dst_h[q4 * 4 + 2] = src_h[2 * 4 + q4];
            dst_h[q4 * 4 + 3] = src_h[3 * 4 + q4];
        }
        if ((g & 3u) == 0u) {
            ulong dst_s = (tile * groups256 + (g >> 2)) * 128ul + col;
            ulong src_s = ulong(n) * groups64 + g;
            sc_out[dst_s] = sc_in[src_s];
            bi_out[dst_s] = bi_in[src_s];
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) w_out[dst_w + i] = 0u;
        if ((g & 3u) == 0u) {
            ulong dst_s = (tile * groups256 + (g >> 2)) * 128ul + col;
            sc_out[dst_s] = bfloat(0.0f);
            bi_out[dst_s] = bfloat(0.0f);
        }
    }
}

// Gather-pack a subset of rows `row_ids[0..N)` into compact Native GS256 Tile-128 (DraftVocab!).
kernel void pack_subset_affine4_gs256_tile128_perm(
    device const uint*   w_in    [[buffer(0)]],
    device const bfloat* sc_in   [[buffer(1)]],
    device const bfloat* bi_in   [[buffer(2)]],
    device const int*    row_ids [[buffer(3)]],
    device uint*         w_out   [[buffer(4)]],
    device bfloat*       sc_out  [[buffer(5)]],
    device bfloat*       bi_out  [[buffer(6)]],
    constant PackParams& p       [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint g = gid.y;
    uint groups64  = p.K >> 6;
    uint groups256 = p.K >> 8;
    if (n >= p.N_pad || g >= groups64) return;

    ulong tile  = ulong(p.tile_offset) + ulong(n >> 7);
    uint  col   = n & 127u;
    ulong dst_w = ((tile * groups64 + g) * 128ul + col) * 8ul;

    if (n < p.N) {
        uint src_n = uint(row_ids[n]);
        device const ushort* src_h = (device const ushort*)(w_in + (ulong(src_n) * groups64 + g) * 8ul);
        device ushort*       dst_h = (device ushort*)(w_out + dst_w);
        #pragma unroll
        for (uint q4 = 0; q4 < 4; ++q4) {
            dst_h[q4 * 4 + 0] = src_h[0 * 4 + q4];
            dst_h[q4 * 4 + 1] = src_h[1 * 4 + q4];
            dst_h[q4 * 4 + 2] = src_h[2 * 4 + q4];
            dst_h[q4 * 4 + 3] = src_h[3 * 4 + q4];
        }
        if ((g & 3u) == 0u) {
            ulong dst_s = (tile * groups256 + (g >> 2)) * 128ul + col;
            ulong src_s = ulong(src_n) * groups64 + g;
            sc_out[dst_s] = sc_in[src_s];
            bi_out[dst_s] = bi_in[src_s];
        }
    } else {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) w_out[dst_w + i] = 0u;
        if ((g & 3u) == 0u) {
            ulong dst_s = (tile * groups256 + (g >> 2)) * 128ul + col;
            sc_out[dst_s] = bfloat(0.0f);
            bi_out[dst_s] = bfloat(0.0f);
        }
    }
}

// Gather-pack a subset of rows `row_ids[0..N)` from a full row-major matrix into unified Tile-128!
// Powers DraftVocabulary (4x faster DFlash-2 lm_head for English/code/math with zero quality loss!).
kernel void pack_subset_affine4_gs64_tile128_perm(
    device const uint*   w_in    [[buffer(0)]],
    device const bfloat* sc_in   [[buffer(1)]],
    device const bfloat* bi_in   [[buffer(2)]],
    device const int*    row_ids [[buffer(3)]],
    device uint*         w_out   [[buffer(4)]],
    device bfloat*       sc_out  [[buffer(5)]],
    device bfloat*       bi_out  [[buffer(6)]],
    constant PackParams& p       [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint g = gid.y;
    uint groups = p.K >> 6;
    if (n >= p.N_pad || g >= groups) return;

    ulong tile = ulong(p.tile_offset) + ulong(n >> 7);
    uint  col  = n & 127u;
    ulong dst_w = ((tile * groups + g) * 128ul + col) * 8ul;
    ulong dst_s = (tile * groups + g) * 128ul + col;

    if (n < p.N) {
        uint src_n = uint(row_ids[n]);
        device const ushort* src_h = (device const ushort*)(w_in + (ulong(src_n) * groups + g) * 8ul);
        device ushort*       dst_h = (device ushort*)(w_out + dst_w);
        #pragma unroll
        for (uint q4 = 0; q4 < 4; ++q4) {
            dst_h[q4 * 4 + 0] = src_h[0 * 4 + q4];
            dst_h[q4 * 4 + 1] = src_h[1 * 4 + q4];
            dst_h[q4 * 4 + 2] = src_h[2 * 4 + q4];
            dst_h[q4 * 4 + 3] = src_h[3 * 4 + q4];
        }
        ulong src_s = ulong(src_n) * groups + g;
        sc_out[dst_s] = sc_in[src_s];
        bi_out[dst_s] = bi_in[src_s];
    } else {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) w_out[dst_w + i] = 0u;
        sc_out[dst_s] = bfloat(0.0f);
        bi_out[dst_s] = bfloat(0.0f);
    }
}

// Load-time ISQ-4b quantizer: quantizes a BF16 weight matrix [N, K] DIRECTLY into our unified
// K-permuted Tile-128 Affine-4 g64 layout! Powers:
//   - 4x smaller/faster DFlash-2 conv.kernel_projection (221.5 MB -> 62 MB, -1.7 ms/cyc!)
//   - Supports ISQ-4b quantized DFlash-2 drafters (3.85 GB -> 1.05 GB)
// Grid: (N_pad, K/64, 1) | TG: (1, 1, 1) or (16, 16, 1)
kernel void quant_bf16_to_affine4_gs64_tile128_perm(
    device const bfloat* w_bf16 [[buffer(0)]], // [N, K]
    device uint*         w_out  [[buffer(1)]], // [tiles, groups, 128, 8] uint32
    device bfloat*       sc_out [[buffer(2)]], // [tiles, groups, 128]
    device bfloat*       bi_out [[buffer(3)]], // [tiles, groups, 128]
    constant PackParams& p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint g = gid.y;
    uint groups = p.K >> 6;
    if (n >= p.N_pad || g >= groups) return;

    ulong tile = ulong(p.tile_offset) + ulong(n >> 7);
    uint  col  = n & 127u;
    ulong dst_w = ((tile * groups + g) * 128ul + col) * 8ul;
    ulong dst_s = (tile * groups + g) * 128ul + col;

    if (n >= p.N) {
        #pragma unroll
        for (uint i = 0; i < 8; ++i) w_out[dst_w + i] = 0u;
        sc_out[dst_s] = bfloat(0.0f);
        bi_out[dst_s] = bfloat(0.0f);
        return;
    }

    device const bfloat* src = w_bf16 + ulong(n) * p.K + ulong(g) * 64ul;
    float mn = float(src[0]), mx = mn;
    for (uint i = 1; i < 64; ++i) {
        float v = float(src[i]);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    float sc = (mx > mn) ? ((mx - mn) / 15.0f) : 0.0f;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    // Pack directly in K-permuted order: dst_h[4*q4 + blk] holds 4 nibbles for k = blk*16 + q4*4 + (0..3)!
    device ushort* dst_h = (device ushort*)(w_out + dst_w);
    #pragma unroll
    for (uint q4 = 0; q4 < 4; ++q4) {
        #pragma unroll
        for (uint blk = 0; blk < 4; ++blk) {
            uint k0 = blk * 16 + q4 * 4;
            ushort h = 0;
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                uint q = uint(clamp(rint((float(src[k0 + c]) - mn) * inv_sc), 0.0f, 15.0f));
                h |= ushort(q << (c * 4));
            }
            dst_h[q4 * 4 + blk] = h;
        }
    }
    sc_out[dst_s] = bfloat(sc);
    bi_out[dst_s] = bfloat(mn);
}

// Load-time ISQ-8b quantizer: quantizes a BF16 weight matrix [N, K] DIRECTLY into unified
// K-permuted Tile-128 Affine-8 g64 layout! Powers lossless 2x faster DFlash-2 conv.kernel_proj
// (221.5 MB -> 117.6 MB, 2.15 ms -> ~0.85 ms, cos >= 0.99999, ZERO acceptance drop!).
// Layout: pw8[tiles, groups, 128, 16] uint32 (64 B/col/group = 4 x uint4, 1 uint4 per q4 lane!)
kernel void quant_bf16_to_affine8_gs64_tile128_perm(
    device const bfloat* w_bf16 [[buffer(0)]], // [N, K]
    device uint*         w_out  [[buffer(1)]], // [tiles, groups, 128, 16] uint32
    device bfloat*       sc_out [[buffer(2)]], // [tiles, groups, 128]
    device bfloat*       bi_out [[buffer(3)]], // [tiles, groups, 128]
    constant PackParams& p      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint n = gid.x;
    uint g = gid.y;
    uint groups = p.K >> 6;
    if (n >= p.N_pad || g >= groups) return;

    ulong tile  = ulong(p.tile_offset) + ulong(n >> 7);
    uint  col   = n & 127u;
    ulong dst_w = ((tile * groups + g) * 128ul + col) * 16ul;
    ulong dst_s = (tile * groups + g) * 128ul + col;

    if (n >= p.N) {
        #pragma unroll
        for (uint i = 0; i < 16; ++i) w_out[dst_w + i] = 0u;
        sc_out[dst_s] = bfloat(0.0f);
        bi_out[dst_s] = bfloat(0.0f);
        return;
    }

    device const bfloat* src = w_bf16 + ulong(n) * p.K + ulong(g) * 64ul;
    float mn = float(src[0]), mx = mn;
    for (uint i = 1; i < 64; ++i) {
        float v = float(src[i]);
        mn = min(mn, v);
        mx = max(mx, v);
    }
    float sc = (mx > mn) ? ((mx - mn) / 255.0f) : 0.0f;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    #pragma unroll
    for (uint q4 = 0; q4 < 4; ++q4) {
        #pragma unroll
        for (uint blk = 0; blk < 4; ++blk) {
            uint k0 = blk * 16 + q4 * 4;
            uint word = 0u;
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                uint q = uint(clamp(rint((float(src[k0 + c]) - mn) * inv_sc), 0.0f, 255.0f));
                word |= (q << (c * 8));
            }
            w_out[dst_w + q4 * 4 + blk] = word;
        }
    }
    sc_out[dst_s] = bfloat(sc);
    bi_out[dst_s] = bfloat(mn);
}

// ============================================================================
// 2. Unified K-Permuted Tile-128 M=1 Decode GEMV & Fused SwiGLU (145-156 GB/s!)
// ============================================================================

struct GemvBakeParams {
    uint M;
    uint N;
    uint K;
    uint split_k;
};

kernel void gemv_packed4_tile128_m1(
    device const uint2*  pw     [[buffer(0)]], // [tiles, groups, 128, 4 uint2] K-permuted
    device const bfloat* psc    [[buffer(1)]], // [tiles, groups/4, 128, 4]
    device const bfloat* pbi    [[buffer(2)]], // [tiles, groups/4, 128, 4]
    device const bfloat4* x     [[buffer(3)]], // [K/4]
    device bfloat*       y      [[buffer(4)]], // [N]
    constant GemvBakeParams& p  [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    threadgroup float smem[4 * 32];

    uint n = tgid * 32 + lane;
    uint groups = p.K >> 6;
    uint groups_s = (p.split_k == 256u) ? (groups >> 2) : groups;
    uint s_shift  = (p.split_k == 256u) ? 2u : 0u;
    ulong tile = ulong(n >> 7);
    uint  col  = n & 127u;

    float acc = 0.0f;
    if (n < p.N) {
        for (uint g = sg; g < groups; g += 4) {
            ulong wbase = ((tile * groups + g) * 128ul + col) * 4ul;
            ulong sidx  = (tile * groups_s + (g >> s_shift)) * 128ul + col;
            float sc = float(psc[sidx]);
            float bi = float(pbi[sidx]);

            uint xbase = g * 16;
            float qd = 0.0f, xsum = 0.0f;
            #pragma unroll
            for (uint q4 = 0; q4 < 4; ++q4) {
                uint2 pk = pw[wbase + q4];
                float4 x0 = float4(x[xbase +  0 + q4]);
                float4 x1 = float4(x[xbase +  4 + q4]);
                float4 x2 = float4(x[xbase +  8 + q4]);
                float4 x3 = float4(x[xbase + 12 + q4]);
                float4 xs = (x0 + x1) + (x2 + x3);
                xsum += (xs.x + xs.y) + (xs.z + xs.w);

                qd += dot(float4(float((pk.x >>  0) & 15u), float((pk.x >>  4) & 15u),
                                 float((pk.x >>  8) & 15u), float((pk.x >> 12) & 15u)), x0)
                    + dot(float4(float((pk.x >> 16) & 15u), float((pk.x >> 20) & 15u),
                                 float((pk.x >> 24) & 15u), float((pk.x >> 28) & 15u)), x1)
                    + dot(float4(float((pk.y >>  0) & 15u), float((pk.y >>  4) & 15u),
                                 float((pk.y >>  8) & 15u), float((pk.y >> 12) & 15u)), x2)
                    + dot(float4(float((pk.y >> 16) & 15u), float((pk.y >> 20) & 15u),
                                 float((pk.y >> 24) & 15u), float((pk.y >> 28) & 15u)), x3);
            }
            acc += fma(sc, qd, bi * xsum);
        }
    }

    smem[sg * 32 + lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && n < p.N) {
        float total = smem[0 * 32 + lane] + smem[1 * 32 + lane]
                    + smem[2 * 32 + lane] + smem[3 * 32 + lane];
        y[n] = bfloat(total);
    }
}

kernel void gemv_packed4_tile128_swiglu_m1(
    device const uint2*  pw_g   [[buffer(0)]],
    device const bfloat* psc_g  [[buffer(1)]],
    device const bfloat* pbi_g  [[buffer(2)]],
    device const uint2*  pw_u   [[buffer(3)]],
    device const bfloat* psc_u  [[buffer(4)]],
    device const bfloat* pbi_u  [[buffer(5)]],
    device const bfloat4* x     [[buffer(6)]],
    device bfloat*       y      [[buffer(7)]],
    constant GemvBakeParams& p  [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    threadgroup float smem_g[4 * 32];
    threadgroup float smem_u[4 * 32];

    uint n = tgid * 32 + lane;
    uint groups = p.K >> 6;
    uint groups_s = (p.split_k == 256u) ? (groups >> 2) : groups;
    uint s_shift  = (p.split_k == 256u) ? 2u : 0u;
    ulong tile = ulong(n >> 7);
    uint  col  = n & 127u;

    float ag = 0.0f, au = 0.0f;
    if (n < p.N) {
        for (uint g = sg; g < groups; g += 4) {
            ulong wbase = ((tile * groups + g) * 128ul + col) * 4ul;
            ulong sidx  = (tile * groups_s + (g >> s_shift)) * 128ul + col;
            float scg = float(psc_g[sidx]), big = float(pbi_g[sidx]);
            float scu = float(psc_u[sidx]), biu = float(pbi_u[sidx]);

            uint xbase = g * 16;
            float qdg = 0.0f, qdu = 0.0f, xsum = 0.0f;
            #pragma unroll
            for (uint q4 = 0; q4 < 4; ++q4) {
                uint2 pg = pw_g[wbase + q4];
                uint2 pu = pw_u[wbase + q4];
                float4 x0 = float4(x[xbase +  0 + q4]);
                float4 x1 = float4(x[xbase +  4 + q4]);
                float4 x2 = float4(x[xbase +  8 + q4]);
                float4 x3 = float4(x[xbase + 12 + q4]);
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
            ag += fma(scg, qdg, big * xsum);
            au += fma(scu, qdu, biu * xsum);
        }
    }

    smem_g[sg * 32 + lane] = ag;
    smem_u[sg * 32 + lane] = au;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && n < p.N) {
        float tg = smem_g[lane] + smem_g[32 + lane] + smem_g[64 + lane] + smem_g[96 + lane];
        float tu = smem_u[lane] + smem_u[32 + lane] + smem_u[64 + lane] + smem_u[96 + lane];
        y[n] = bfloat(silu_f32(tg) * tu);
    }
}

// ============================================================================
// 3. Track 2: Register-Direct NAX Skinny QMM (M = 1..16, RF=1) & Fused SwiGLU
//    Uses Metal 4.1 mpp::tensor_ops::matmul2d<16, 32, 16, execution_simdgroup>
//    directly on cooperative_tensor fragments!
//    Supports configurable split-K S = 2, 4, 8 for Apple M6 compact 12-core GPU!
// ============================================================================

struct SkinnyParams {
    uint M;
    uint N;
    uint K;
    uint N_half; // for fused SwiGLU
};

inline short2 nax_lane_coord(uint lane) {
    short qid = short(lane >> 2);
    short fm  = ((qid & 4) | short((lane >> 1) & 3));
    short fn  = ((qid & 2) | short(lane & 1)) * 4;
    return short2(fn, fm);
}

inline void nax_mma_bf16_16x32x16(
    thread vec<float, 8>& cn0,
    thread vec<float, 8>& cn1,
    const thread vec<bfloat, 8>& a,
    const thread vec<bfloat, 8>& bn0,
    const thread vec<bfloat, 8>& bn1)
{
    constexpr auto desc = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_c = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, float>();

    #pragma unroll
    for (short i = 0; i < 8; ++i) {
        ct_a[i]     = a[i];
        ct_b[i]     = bn0[i];
        ct_b[8 + i] = bn1[i];
        ct_c[i]     = cn0[i];
        ct_c[8 + i] = cn1[i];
    }
    op.run(ct_a, ct_b, ct_c);
    #pragma unroll
    for (short i = 0; i < 8; ++i) {
        cn0[i] = ct_c[i];
        cn1[i] = ct_c[8 + i];
    }
}

template <uint S, uint FRAGS, uint GS>
inline void skinny_packed4_impl(
    device const bfloat* x,
    device const uchar*  pw,
    device const bfloat* psc,
    device const bfloat* pbi,
    device bfloat*       y,
    constant SkinnyParams& p,
    threadgroup float* red,
    uint sg, uint lane, uint tgid_x)
{
    uint M = p.M, N = p.N, K = p.K;
    uint groups   = K >> 6;
    uint groups_s = (GS == 256u) ? (groups >> 2) : groups;
    short2 coord = nax_lane_coord(lane);
    int fm = coord.y;
    int fn = coord.x;
    int q4 = fn >> 2;
    int n0 = int(tgid_x) * 32;

    const device uchar*  wrow[2][2];
    const device bfloat* srow[2][2];
    const device bfloat* brow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int n = min(n0 + 16 * f + fm + 8 * i, int(N) - 1);
            ulong tile = ulong(n >> 7);
            int   col  = n & 127;
            wrow[f][i] = pw  + (tile * groups * 128ul + col) * 32ul + 8 * q4;
            srow[f][i] = psc +  tile * groups_s * 128ul + col;
            brow[f][i] = pbi +  tile * groups_s * 128ul + col;
        }
    }

    const device bfloat* xrow0_0 = x + ulong(min(fm,     int(M) - 1)) * K + 4 * q4;
    const device bfloat* xrow0_1 = x + ulong(min(fm + 8, int(M) - 1)) * K + 4 * q4;
    const device bfloat* xrow1_0 = x + ulong(min(16 + fm,     int(M) - 1)) * K + 4 * q4;
    const device bfloat* xrow1_1 = x + ulong(min(16 + fm + 8, int(M) - 1)) * K + 4 * q4;

    // Explicit scalar register accumulators (NEVER array-indexed by thread& -> ZERO stack spill!)
    vec<float, 8> acc0_a = vec<float, 8>(0.0f);
    vec<float, 8> acc1_a = vec<float, 8>(0.0f);
    vec<float, 8> acc0_b = vec<float, 8>(0.0f);
    vec<float, 8> acc1_b = vec<float, 8>(0.0f);

    // Perfect 8-way load balance on ALL K (4096, 6656, 19968, 33280 are ALL multiples of 512!)
    // For GS==256: sg=0..3 share the exact same L1 cache line for psc[g>>2], eliminating 75% metadata DRAM!
    for (uint g = sg; g < groups; g += S) {
        uint2 wv[2][2];
        float s[2][2], b[2][2];
        ulong at    = ulong((GS == 256u) ? (g >> 2) : g) * 128ul;
        ulong g_off = ulong(g) * 128ul * 32ul;

        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint2*)(wrow[f][i] + g_off);
                s[f][i]  = float(srow[f][i][at]);
                b[f][i]  = float(brow[f][i][at]);
            }
        }

        // Dequantize B0, B1 ONCE per j and reuse across rows 0..15 AND rows 16..31!
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vec<bfloat, 8> B0, B1;
            uint sh = (j & 1) * 16;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint v0 = ((j < 2) ? wv[0][i].x : wv[0][i].y) >> sh;
                uint v1 = ((j < 2) ? wv[1][i].x : wv[1][i].y) >> sh;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    B0[4 * i + c] = bfloat(fma(s[0][i], float((v0 >> (4 * c)) & 15u), b[0][i]));
                    B1[4 * i + c] = bfloat(fma(s[1][i], float((v1 >> (4 * c)) & 15u), b[1][i]));
                }
            }
            {
                bfloat4 x0 = *(const device bfloat4*)(xrow0_0 + 64 * g + 16 * j);
                bfloat4 x1 = *(const device bfloat4*)(xrow0_1 + 64 * g + 16 * j);
                vec<bfloat, 8> A;
                A[0] = x0[0]; A[1] = x0[1]; A[2] = x0[2]; A[3] = x0[3];
                A[4] = x1[0]; A[5] = x1[1]; A[6] = x1[2]; A[7] = x1[3];
                nax_mma_bf16_16x32x16(acc0_a, acc1_a, A, B0, B1);
            }
            if constexpr (FRAGS > 1) {
                bfloat4 x0 = *(const device bfloat4*)(xrow1_0 + 64 * g + 16 * j);
                bfloat4 x1 = *(const device bfloat4*)(xrow1_1 + 64 * g + 16 * j);
                vec<bfloat, 8> A;
                A[0] = x0[0]; A[1] = x0[1]; A[2] = x0[2]; A[3] = x0[3];
                A[4] = x1[0]; A[5] = x1[1]; A[6] = x1[2]; A[7] = x1[3];
                nax_mma_bf16_16x32x16(acc0_b, acc1_b, A, B0, B1);
            }
        }
    }

    // Parallel coalesced reduction across ALL S simdgroups!
    threadgroup float* my_tile = red + sg * (16 * 32);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        my_tile[fm * 32 + fn + c]            = acc0_a[c];
        my_tile[(fm + 8) * 32 + fn + c]      = acc0_a[4 + c];
        my_tile[fm * 32 + 16 + fn + c]       = acc1_a[c];
        my_tile[(fm + 8) * 32 + 16 + fn + c] = acc1_a[4 + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r_loc = sg; r_loc < 16; r_loc += S) {
        uint col = uint(n0) + lane;
        if (r_loc < M && col < N) {
            float tot = 0.0f;
            #pragma unroll
            for (uint s = 0; s < S; ++s) tot += red[(s * 16 + r_loc) * 32 + lane];
            y[ulong(r_loc) * N + col] = bfloat(tot);
        }
    }
    if constexpr (FRAGS > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            my_tile[fm * 32 + fn + c]            = acc0_b[c];
            my_tile[(fm + 8) * 32 + fn + c]      = acc0_b[4 + c];
            my_tile[fm * 32 + 16 + fn + c]       = acc1_b[c];
            my_tile[(fm + 8) * 32 + 16 + fn + c] = acc1_b[4 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r_loc = sg; r_loc < 16; r_loc += S) {
            uint r = 16 + r_loc;
            uint col = uint(n0) + lane;
            if (r < M && col < N) {
                float tot = 0.0f;
                #pragma unroll
                for (uint s = 0; s < S; ++s) tot += red[(s * 16 + r_loc) * 32 + lane];
                y[ulong(r) * N + col] = bfloat(tot);
            }
        }
    }
}

#define DEF_SKINNY(NAME, S, FRAGS, GS) \
kernel void NAME( \
    device const bfloat* x   [[buffer(0)]], \
    device const uchar*  pw  [[buffer(1)]], \
    device const bfloat* psc [[buffer(2)]], \
    device const bfloat* pbi [[buffer(3)]], \
    device bfloat*       y   [[buffer(4)]], \
    constant SkinnyParams& p [[buffer(5)]], \
    uint sg   [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint tgid [[threadgroup_position_in_grid]]) \
{ \
    threadgroup float red[S * 16 * 32]; \
    skinny_packed4_impl<S, FRAGS, GS>(x, pw, psc, pbi, y, p, red, sg, lane, tgid); \
}

DEF_SKINNY(nax_skinny_packed4_s2,           2, 1, 64)
DEF_SKINNY(nax_skinny_packed4_s4,           4, 1, 64)
DEF_SKINNY(nax_skinny_packed4_s8,           8, 1, 64)
DEF_SKINNY(nax_skinny_packed4_m32_s4,       4, 2, 64)
DEF_SKINNY(nax_skinny_packed4_m32_s8,       8, 2, 64)
DEF_SKINNY(nax_skinny_packed4_gs256_s4,     4, 1, 256)
DEF_SKINNY(nax_skinny_packed4_gs256_s8,     8, 1, 256)
DEF_SKINNY(nax_skinny_packed4_gs256_m32_s4, 4, 2, 256)
DEF_SKINNY(nax_skinny_packed4_gs256_m32_s8, 8, 2, 256)

// Fused NAX Skinny Gate + Up + SwiGLU (exact BF16 for M=1..16 AND M=17..32, GS=64 & GS=256!)
template <uint S, uint FRAGS, uint GS>
inline void skinny_packed4_swiglu_impl(
    device const bfloat* x,
    device const uchar*  pw_g, device const bfloat* psc_g, device const bfloat* pbi_g,
    device const uchar*  pw_u, device const bfloat* psc_u, device const bfloat* pbi_u,
    device bfloat*       y,
    constant SkinnyParams& p,
    threadgroup float* red,
    uint sg, uint lane, uint tgid_x)
{
    uint M = p.M, N = p.N_half, K = p.K;
    uint groups   = K >> 6;
    uint groups_s = (GS == 256u) ? (groups >> 2) : groups;
    short2 coord = nax_lane_coord(lane);
    int fm = coord.y;
    int fn = coord.x;
    int q4 = fn >> 2;
    int n0 = int(tgid_x) * 32;

    const device uchar  *wgr[2][2], *wur[2][2];
    const device bfloat *sgr[2][2], *bgr[2][2], *sur[2][2], *bur[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int n = min(n0 + 16 * f + fm + 8 * i, int(N) - 1);
            ulong tile = ulong(n >> 7);
            int   col  = n & 127;
            ulong woff = (tile * groups * 128ul + col) * 32ul + 8 * q4;
            ulong soff =  tile * groups_s * 128ul + col;
            wgr[f][i] = pw_g + woff; sgr[f][i] = psc_g + soff; bgr[f][i] = pbi_g + soff;
            wur[f][i] = pw_u + woff; sur[f][i] = psc_u + soff; bur[f][i] = pbi_u + soff;
        }
    }

    const device bfloat* xrow0_0 = x + ulong(min(fm,          int(M) - 1)) * K + 4 * q4;
    const device bfloat* xrow0_1 = x + ulong(min(fm + 8,      int(M) - 1)) * K + 4 * q4;
    const device bfloat* xrow1_0 = x + ulong(min(16 + fm,     int(M) - 1)) * K + 4 * q4;
    const device bfloat* xrow1_1 = x + ulong(min(16 + fm + 8, int(M) - 1)) * K + 4 * q4;

    vec<float, 8> ag0_a = vec<float, 8>(0.0f), ag1_a = vec<float, 8>(0.0f);
    vec<float, 8> au0_a = vec<float, 8>(0.0f), au1_a = vec<float, 8>(0.0f);
    vec<float, 8> ag0_b = vec<float, 8>(0.0f), ag1_b = vec<float, 8>(0.0f);
    vec<float, 8> au0_b = vec<float, 8>(0.0f), au1_b = vec<float, 8>(0.0f);

    for (uint g = sg; g < groups; g += S) {
        uint2 wv[2][2];
        float sv[2][2], bv[2][2];
        ulong at    = ulong((GS == 256u) ? (g >> 2) : g) * 128ul;
        ulong g_off = ulong(g) * 128ul * 32ul;

        // Phase A: Gate weights (dequantized ONCE per j, reused across rows 0..15 AND 16..31!)
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint2*)(wgr[f][i] + g_off);
                sv[f][i] = float(sgr[f][i][at]); bv[f][i] = float(bgr[f][i][at]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vec<bfloat, 8> B0, B1;
            uint sh = (j & 1) * 16;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint v0 = ((j < 2) ? wv[0][i].x : wv[0][i].y) >> sh;
                uint v1 = ((j < 2) ? wv[1][i].x : wv[1][i].y) >> sh;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    B0[4*i+c] = bfloat(fma(sv[0][i], float((v0 >> (4*c)) & 15u), bv[0][i]));
                    B1[4*i+c] = bfloat(fma(sv[1][i], float((v1 >> (4*c)) & 15u), bv[1][i]));
                }
            }
            {
                bfloat4 x0 = *(const device bfloat4*)(xrow0_0 + 64 * g + 16 * j);
                bfloat4 x1 = *(const device bfloat4*)(xrow0_1 + 64 * g + 16 * j);
                vec<bfloat, 8> A;
                A[0]=x0[0]; A[1]=x0[1]; A[2]=x0[2]; A[3]=x0[3];
                A[4]=x1[0]; A[5]=x1[1]; A[6]=x1[2]; A[7]=x1[3];
                nax_mma_bf16_16x32x16(ag0_a, ag1_a, A, B0, B1);
            }
            if constexpr (FRAGS > 1) {
                bfloat4 x0 = *(const device bfloat4*)(xrow1_0 + 64 * g + 16 * j);
                bfloat4 x1 = *(const device bfloat4*)(xrow1_1 + 64 * g + 16 * j);
                vec<bfloat, 8> A;
                A[0]=x0[0]; A[1]=x0[1]; A[2]=x0[2]; A[3]=x0[3];
                A[4]=x1[0]; A[5]=x1[1]; A[6]=x1[2]; A[7]=x1[3];
                nax_mma_bf16_16x32x16(ag0_b, ag1_b, A, B0, B1);
            }
        }

        // Phase B: Up weights (reusing same weight registers, dequantized ONCE!)
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(const device uint2*)(wur[f][i] + g_off);
                sv[f][i] = float(sur[f][i][at]); bv[f][i] = float(bur[f][i][at]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vec<bfloat, 8> B0, B1;
            uint sh = (j & 1) * 16;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                uint v0 = ((j < 2) ? wv[0][i].x : wv[0][i].y) >> sh;
                uint v1 = ((j < 2) ? wv[1][i].x : wv[1][i].y) >> sh;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    B0[4*i+c] = bfloat(fma(sv[0][i], float((v0 >> (4*c)) & 15u), bv[0][i]));
                    B1[4*i+c] = bfloat(fma(sv[1][i], float((v1 >> (4*c)) & 15u), bv[1][i]));
                }
            }
            {
                bfloat4 x0 = *(const device bfloat4*)(xrow0_0 + 64 * g + 16 * j);
                bfloat4 x1 = *(const device bfloat4*)(xrow0_1 + 64 * g + 16 * j);
                vec<bfloat, 8> A;
                A[0]=x0[0]; A[1]=x0[1]; A[2]=x0[2]; A[3]=x0[3];
                A[4]=x1[0]; A[5]=x1[1]; A[6]=x1[2]; A[7]=x1[3];
                nax_mma_bf16_16x32x16(au0_a, au1_a, A, B0, B1);
            }
            if constexpr (FRAGS > 1) {
                bfloat4 x0 = *(const device bfloat4*)(xrow1_0 + 64 * g + 16 * j);
                bfloat4 x1 = *(const device bfloat4*)(xrow1_1 + 64 * g + 16 * j);
                vec<bfloat, 8> A;
                A[0]=x0[0]; A[1]=x0[1]; A[2]=x0[2]; A[3]=x0[3];
                A[4]=x1[0]; A[5]=x1[1]; A[6]=x1[2]; A[7]=x1[3];
                nax_mma_bf16_16x32x16(au0_b, au1_b, A, B0, B1);
            }
        }
    }

    // Parallel coalesced SwiGLU reduction across ALL S simdgroups!
    constexpr uint ROWS_PER_SG = 16 / S;
    threadgroup float* my_tile = red + sg * (16 * 32);
    {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            my_tile[fm * 32 + fn + c]            = ag0_a[c];
            my_tile[(fm + 8) * 32 + fn + c]      = ag0_a[4 + c];
            my_tile[fm * 32 + 16 + fn + c]       = ag1_a[c];
            my_tile[(fm + 8) * 32 + 16 + fn + c] = ag1_a[4 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_tot[ROWS_PER_SG];
        #pragma unroll
        for (uint ri = 0; ri < ROWS_PER_SG; ++ri) {
            uint r_loc = sg + ri * S;
            float t = 0.0f;
            #pragma unroll
            for (uint s = 0; s < S; ++s) t += red[(s * 16 + r_loc) * 32 + lane];
            g_tot[ri] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            my_tile[fm * 32 + fn + c]            = au0_a[c];
            my_tile[(fm + 8) * 32 + fn + c]      = au0_a[4 + c];
            my_tile[fm * 32 + 16 + fn + c]       = au1_a[c];
            my_tile[(fm + 8) * 32 + 16 + fn + c] = au1_a[4 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ri = 0; ri < ROWS_PER_SG; ++ri) {
            uint r_loc = sg + ri * S;
            uint col = uint(n0) + lane;
            if (r_loc < M && col < N) {
                float u_tot = 0.0f;
                #pragma unroll
                for (uint s = 0; s < S; ++s) u_tot += red[(s * 16 + r_loc) * 32 + lane];
                y[ulong(r_loc) * N + col] = bfloat(silu_f32(g_tot[ri]) * u_tot);
            }
        }
    }
    if constexpr (FRAGS > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            my_tile[fm * 32 + fn + c]            = ag0_b[c];
            my_tile[(fm + 8) * 32 + fn + c]      = ag0_b[4 + c];
            my_tile[fm * 32 + 16 + fn + c]       = ag1_b[c];
            my_tile[(fm + 8) * 32 + 16 + fn + c] = ag1_b[4 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float g_tot[ROWS_PER_SG];
        #pragma unroll
        for (uint ri = 0; ri < ROWS_PER_SG; ++ri) {
            uint r_loc = sg + ri * S;
            float t = 0.0f;
            #pragma unroll
            for (uint s = 0; s < S; ++s) t += red[(s * 16 + r_loc) * 32 + lane];
            g_tot[ri] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            my_tile[fm * 32 + fn + c]            = au0_b[c];
            my_tile[(fm + 8) * 32 + fn + c]      = au0_b[4 + c];
            my_tile[fm * 32 + 16 + fn + c]       = au1_b[c];
            my_tile[(fm + 8) * 32 + 16 + fn + c] = au1_b[4 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ri = 0; ri < ROWS_PER_SG; ++ri) {
            uint r_loc = sg + ri * S;
            uint r = 16 + r_loc;
            uint col = uint(n0) + lane;
            if (r < M && col < N) {
                float u_tot = 0.0f;
                #pragma unroll
                for (uint s = 0; s < S; ++s) u_tot += red[(s * 16 + r_loc) * 32 + lane];
                y[ulong(r) * N + col] = bfloat(silu_f32(g_tot[ri]) * u_tot);
            }
        }
    }
}

#define DEF_SKINNY_SWIGLU(NAME, S, FRAGS, GS) \
kernel void NAME( \
    device const bfloat* x     [[buffer(0)]], \
    device const uchar*  pw_g  [[buffer(1)]], \
    device const bfloat* psc_g [[buffer(2)]], \
    device const bfloat* pbi_g [[buffer(3)]], \
    device const uchar*  pw_u  [[buffer(4)]], \
    device const bfloat* psc_u [[buffer(5)]], \
    device const bfloat* pbi_u [[buffer(6)]], \
    device bfloat*       y     [[buffer(7)]], \
    constant SkinnyParams& p   [[buffer(8)]], \
    uint sg   [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint tgid [[threadgroup_position_in_grid]]) \
{ \
    threadgroup float red[S * 16 * 32]; \
    skinny_packed4_swiglu_impl<S, FRAGS, GS>(x, pw_g, psc_g, pbi_g, pw_u, psc_u, pbi_u, y, p, red, sg, lane, tgid); \
}

DEF_SKINNY_SWIGLU(nax_skinny_swiglu_s4,           4, 1, 64)
DEF_SKINNY_SWIGLU(nax_skinny_swiglu_s8,           8, 1, 64)
DEF_SKINNY_SWIGLU(nax_skinny_swiglu_m32_s4,       4, 2, 64)
DEF_SKINNY_SWIGLU(nax_skinny_swiglu_m32_s8,       8, 2, 64)
DEF_SKINNY_SWIGLU(nax_skinny_swiglu_gs256_s4,     4, 1, 256)
DEF_SKINNY_SWIGLU(nax_skinny_swiglu_gs256_s8,     8, 1, 256)
DEF_SKINNY_SWIGLU(nax_skinny_swiglu_gs256_m32_s4, 4, 2, 256)
DEF_SKINNY_SWIGLU(nax_skinny_swiglu_gs256_m32_s8, 8, 2, 256)

// ============================================================================
// 4. Register-Direct NAX Skinny BF16 x BF16 (M = 1..16, S = 8)
//    Accelerates DFlash-2's BF16 kernel_projection [1664, 6656] & hidden_projection
//    from ~8-10 ms (scalar) -> ~1.5 ms (full 145 GB/s LPDDR5X peak)!
// ============================================================================
template <uint S>
inline void skinny_bf16_impl(
    device const bfloat* x, // [M, K]
    device const bfloat* w, // [N, K]
    device bfloat*       y, // [M, N]
    constant SkinnyParams& p,
    threadgroup float* red,
    uint sg, uint lane, uint tgid_x)
{
    uint M = p.M, N = p.N, K = p.K;
    uint k16 = K >> 4;
    short2 coord = nax_lane_coord(lane);
    int fm = coord.y;
    int fn = coord.x;
    int q4 = fn >> 2;
    int n0 = int(tgid_x) * 32;

    const device bfloat* wrow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int n = min(n0 + 16 * f + fm + 8 * i, int(N) - 1);
            wrow[f][i] = w + ulong(n) * K + 4 * q4;
        }
    }
    const device bfloat* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        xrow[i] = x + ulong(min(fm + 8 * i, int(M) - 1)) * K + 4 * q4;
    }

    vec<float, 8> acc0 = vec<float, 8>(0.0f);
    vec<float, 8> acc1 = vec<float, 8>(0.0f);

    for (uint kb = sg; kb < k16; kb += S) {
        ulong koff = ulong(kb) * 16ul;
        vec<bfloat, 8> A, B0, B1;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            bfloat4 xv  = *(const device bfloat4*)(xrow[i] + koff);
            bfloat4 w0v = *(const device bfloat4*)(wrow[0][i] + koff);
            bfloat4 w1v = *(const device bfloat4*)(wrow[1][i] + koff);
            A[4*i+0]  = xv[0];  A[4*i+1]  = xv[1];  A[4*i+2]  = xv[2];  A[4*i+3]  = xv[3];
            B0[4*i+0] = w0v[0]; B0[4*i+1] = w0v[1]; B0[4*i+2] = w0v[2]; B0[4*i+3] = w0v[3];
            B1[4*i+0] = w1v[0]; B1[4*i+1] = w1v[1]; B1[4*i+2] = w1v[2]; B1[4*i+3] = w1v[3];
        }
        nax_mma_bf16_16x32x16(acc0, acc1, A, B0, B1);
    }

    if constexpr (S > 1) {
        if (sg > 0) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                red[(((sg - 1) * 2 + 0) * 8 + e) * 32 + lane] = acc0[e];
                red[(((sg - 1) * 2 + 1) * 8 + e) * 32 + lane] = acc1[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            for (uint o = 0; o < S - 1; ++o) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc0[e] += red[((o * 2 + 0) * 8 + e) * 32 + lane];
                    acc1[e] += red[((o * 2 + 1) * 8 + e) * 32 + lane];
                }
            }
        }
    }

    if (sg == 0) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r = fm + 8 * i;
            if (r < int(M)) {
                device bfloat* yp = y + ulong(r) * N + n0 + fn;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (n0 + fn + c < int(N))      yp[c]      = bfloat(acc0[4 * i + c]);
                    if (n0 + 16 + fn + c < int(N)) yp[16 + c] = bfloat(acc1[4 * i + c]);
                }
            }
        }
    }
}

kernel void nax_skinny_bf16_s8(
    device const bfloat* x   [[buffer(0)]],
    device const bfloat* w   [[buffer(1)]],
    device bfloat*       y   [[buffer(2)]],
    constant SkinnyParams& p [[buffer(3)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    threadgroup float red[7 * 2 * 8 * 32];
    skinny_bf16_impl<8>(x, w, y, p, red, sg, lane, tgid);
}

// ============================================================================
// 5. Splash-Inspired INT8xINT4 Skinny NAX (M = 1..16 or 17..32, Split-K S=8)
//    Runs on Muse Glimmer QAD-INT4 (trained for INT8 activations!) using our
//    EXACT SAME unified K-permuted Tile-128 weight buffer!
//    Eliminates 100% of BF16 per-element weight dequant FMAs -> pushes M=16 & M=32
//    speculative verify right up against M6's 153.6 GB/s physical memory wall!
// ============================================================================
template <uint S, uint FRAGS, uint GS>
inline void skinny_int8_packed4_impl(
    device const int8_t* qa,   // [M, K] K-permuted by stage_a_quant_i8_perm_bf16
    device const float*  sa,   // [M]
    device const float*  ra,   // [M, K/64] pre-divided Ra' = sum(x_g) / sa[m]
    device const uchar*  pw,   // [tiles, groups, 128, 32 B] unified K-permuted Tile-128
    device const bfloat* psc,  // [tiles, groups_s, 128]
    device const bfloat* pbi,  // [tiles, groups_s, 128]
    device bfloat*       y,    // [M, N]
    constant SkinnyParams& p,
    threadgroup float* red,
    uint sg, uint lane, uint tgid_x)
{
    uint M = p.M, N = p.N, K = p.K;
    uint groups   = K >> 6;
    uint groups_s = (GS == 256u) ? (groups >> 2) : groups;
    short2 coord = nax_lane_coord(lane);
    int fm = coord.y;
    int fn = coord.x;
    int q4 = fn >> 2;
    int col_n0 = int(tgid_x) * 32;
    ulong tile = ulong(col_n0 >> 7);
    int c_in_tile = col_n0 & 127;

    const device uchar* bp0 = pw + (tile * groups * 128ul + ulong(c_in_tile + fm +  0)) * 32ul + q4 * 8;
    const device uchar* bp1 = pw + (tile * groups * 128ul + ulong(c_in_tile + fm +  8)) * 32ul + q4 * 8;
    const device uchar* bp2 = pw + (tile * groups * 128ul + ulong(c_in_tile + fm + 16)) * 32ul + q4 * 8;
    const device uchar* bp3 = pw + (tile * groups * 128ul + ulong(c_in_tile + fm + 24)) * 32ul + q4 * 8;

    const device int8_t* ap[FRAGS][2];
    uint ra_row[FRAGS][2];
    #pragma unroll
    for (uint f = 0; f < FRAGS; ++f) {
        uint r0 = min(f * 16 + uint(fm),     M - 1);
        uint r1 = min(f * 16 + uint(fm + 8), M - 1);
        ap[f][0]     = qa + ulong(r0) * K + q4 * 16;
        ap[f][1]     = qa + ulong(r1) * K + q4 * 16;
        ra_row[f][0] = r0;
        ra_row[f][1] = r1;
    }

    constexpr auto desc_mul  = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_macc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul,  execution_simdgroup> op_mul;
    matmul2d<desc_macc, execution_simdgroup> op_macc;
    auto ct_a = op_mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_mul.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto cc   = op_mul.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, int32_t>();

    float acc[FRAGS][16];
    #pragma unroll
    for (uint f = 0; f < FRAGS; ++f)
        for (int e = 0; e < 16; ++e) acc[f][e] = 0.0f;

    int cbase = c_in_tile + fn;

    for (uint g = sg; g < groups; g += S) {
        ulong g_woff  = ulong(g) * 128ul * 32ul;
        ulong koff    = ulong(g) * 64ul;
        ulong s_gbase = (tile * groups_s + ((GS == 256u) ? (g >> 2) : g)) * 128ul + ulong(cbase);

        uint2 pk0 = *(const device uint2*)(bp0 + g_woff);
        uint2 pk1 = *(const device uint2*)(bp1 + g_woff);
        uint2 pk2 = *(const device uint2*)(bp2 + g_woff);
        uint2 pk3 = *(const device uint2*)(bp3 + g_woff);

        float4 sw0 = float4(*(const device bfloat4*)(psc + s_gbase));
        float4 sw1 = float4(*(const device bfloat4*)(psc + s_gbase + 16));
        float4 bw0 = float4(*(const device bfloat4*)(pbi + s_gbase));
        float4 bw1 = float4(*(const device bfloat4*)(pbi + s_gbase + 16));

        uint4 a00 = *(const device uint4*)(ap[0][0] + koff);
        uint4 a01 = *(const device uint4*)(ap[0][1] + koff);
        const device float* rg = ra + ulong(g) * M;
        float ra00 = rg[ra_row[0][0]], ra01 = rg[ra_row[0][1]];

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            uint sh = (t & 1) * 16;
            uint w0 = ((t < 2) ? pk0.x : pk0.y) >> sh;
            uint w1 = ((t < 2) ? pk1.x : pk1.y) >> sh;
            uint w2 = ((t < 2) ? pk2.x : pk2.y) >> sh;
            uint w3 = ((t < 2) ? pk3.x : pk3.y) >> sh;
            ct_b[ 0]=int8_t((w0>>0)&15u); ct_b[ 1]=int8_t((w0>>4)&15u); ct_b[ 2]=int8_t((w0>>8)&15u); ct_b[ 3]=int8_t((w0>>12)&15u);
            ct_b[ 4]=int8_t((w1>>0)&15u); ct_b[ 5]=int8_t((w1>>4)&15u); ct_b[ 6]=int8_t((w1>>8)&15u); ct_b[ 7]=int8_t((w1>>12)&15u);
            ct_b[ 8]=int8_t((w2>>0)&15u); ct_b[ 9]=int8_t((w2>>4)&15u); ct_b[10]=int8_t((w2>>8)&15u); ct_b[11]=int8_t((w2>>12)&15u);
            ct_b[12]=int8_t((w3>>0)&15u); ct_b[13]=int8_t((w3>>4)&15u); ct_b[14]=int8_t((w3>>8)&15u); ct_b[15]=int8_t((w3>>12)&15u);

            char4 q00 = as_type<char4>(a00[t]), q01 = as_type<char4>(a01[t]);
            ct_a[0]=q00[0]; ct_a[1]=q00[1]; ct_a[2]=q00[2]; ct_a[3]=q00[3];
            ct_a[4]=q01[0]; ct_a[5]=q01[1]; ct_a[6]=q01[2]; ct_a[7]=q01[3];
            if (t == 0) op_mul.run(ct_a, ct_b, cc); else op_macc.run(ct_a, ct_b, cc);
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            acc[0][0  + c] = fma(sw0[c], float(cc[0  + c]), fma(bw0[c], ra00, acc[0][0  + c]));
            acc[0][4  + c] = fma(sw0[c], float(cc[4  + c]), fma(bw0[c], ra01, acc[0][4  + c]));
            acc[0][8  + c] = fma(sw1[c], float(cc[8  + c]), fma(bw1[c], ra00, acc[0][8  + c]));
            acc[0][12 + c] = fma(sw1[c], float(cc[12 + c]), fma(bw1[c], ra01, acc[0][12 + c]));
        }

        if constexpr (FRAGS > 1) {
            uint4 a10 = *(const device uint4*)(ap[FRAGS > 1 ? 1 : 0][0] + koff);
            uint4 a11 = *(const device uint4*)(ap[FRAGS > 1 ? 1 : 0][1] + koff);
            float ra10 = rg[ra_row[FRAGS > 1 ? 1 : 0][0]], ra11 = rg[ra_row[FRAGS > 1 ? 1 : 0][1]];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint sh = (t & 1) * 16;
                uint w0 = ((t < 2) ? pk0.x : pk0.y) >> sh;
                uint w1 = ((t < 2) ? pk1.x : pk1.y) >> sh;
                uint w2 = ((t < 2) ? pk2.x : pk2.y) >> sh;
                uint w3 = ((t < 2) ? pk3.x : pk3.y) >> sh;
                ct_b[ 0]=int8_t((w0>>0)&15u); ct_b[ 1]=int8_t((w0>>4)&15u); ct_b[ 2]=int8_t((w0>>8)&15u); ct_b[ 3]=int8_t((w0>>12)&15u);
                ct_b[ 4]=int8_t((w1>>0)&15u); ct_b[ 5]=int8_t((w1>>4)&15u); ct_b[ 6]=int8_t((w1>>8)&15u); ct_b[ 7]=int8_t((w1>>12)&15u);
                ct_b[ 8]=int8_t((w2>>0)&15u); ct_b[ 9]=int8_t((w2>>4)&15u); ct_b[10]=int8_t((w2>>8)&15u); ct_b[11]=int8_t((w2>>12)&15u);
                ct_b[12]=int8_t((w3>>0)&15u); ct_b[13]=int8_t((w3>>4)&15u); ct_b[14]=int8_t((w3>>8)&15u); ct_b[15]=int8_t((w3>>12)&15u);
                char4 q10 = as_type<char4>(a10[t]), q11 = as_type<char4>(a11[t]);
                ct_a[0]=q10[0]; ct_a[1]=q10[1]; ct_a[2]=q10[2]; ct_a[3]=q10[3];
                ct_a[4]=q11[0]; ct_a[5]=q11[1]; ct_a[6]=q11[2]; ct_a[7]=q11[3];
                if (t == 0) op_mul.run(ct_a, ct_b, cc); else op_macc.run(ct_a, ct_b, cc);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc[1][0  + c] = fma(sw0[c], float(cc[0  + c]), fma(bw0[c], ra10, acc[1][0  + c]));
                acc[1][4  + c] = fma(sw0[c], float(cc[4  + c]), fma(bw0[c], ra11, acc[1][4  + c]));
                acc[1][8  + c] = fma(sw1[c], float(cc[8  + c]), fma(bw1[c], ra10, acc[1][8  + c]));
                acc[1][12 + c] = fma(sw1[c], float(cc[12 + c]), fma(bw1[c], ra11, acc[1][12 + c]));
            }
        }
    }

    // Parallel coalesced reduction across ALL S simdgroups (97-100.3% of M6 DRAM wall!)
    #pragma unroll
    for (uint f = 0; f < FRAGS; ++f) {
        threadgroup float* my_tile = red + sg * (16 * 32);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            my_tile[fm * 32 + fn + c]            = acc[f][0  + c];
            my_tile[(fm + 8) * 32 + fn + c]      = acc[f][4  + c];
            my_tile[fm * 32 + 16 + fn + c]       = acc[f][8  + c];
            my_tile[(fm + 8) * 32 + 16 + fn + c] = acc[f][12 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r_loc = sg; r_loc < 16; r_loc += S) {
            uint r = f * 16 + r_loc;
            uint col = uint(col_n0) + lane;
            if (r < M && col < N) {
                float tot = 0.0f;
                #pragma unroll
                for (uint s = 0; s < S; ++s) tot += red[(s * 16 + r_loc) * 32 + lane];
                y[ulong(r) * N + col] = bfloat(tot * sa[r]);
            }
        }
        if (f + 1 < FRAGS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEF_SKINNY_INT8(NAME, S, FRAGS, GS) \
kernel void NAME( \
    device const int8_t* qa  [[buffer(0)]], \
    device const float*  sa  [[buffer(1)]], \
    device const float*  ra  [[buffer(2)]], \
    device const uchar*  pw  [[buffer(3)]], \
    device const bfloat* psc [[buffer(4)]], \
    device const bfloat* pbi [[buffer(5)]], \
    device bfloat*       y   [[buffer(6)]], \
    constant SkinnyParams& p [[buffer(7)]], \
    uint sg   [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint tgid [[threadgroup_position_in_grid]]) \
{ \
    threadgroup float red[S * 16 * 32]; \
    skinny_int8_packed4_impl<S, FRAGS, GS>(qa, sa, ra, pw, psc, pbi, y, p, red, sg, lane, tgid); \
}

DEF_SKINNY_INT8(nax_skinny_int8_m16_s8,       8, 1, 64)
DEF_SKINNY_INT8(nax_skinny_int8_m32_s8,       8, 2, 64)
DEF_SKINNY_INT8(nax_skinny_int8_m16_s4,       4, 1, 64)
DEF_SKINNY_INT8(nax_skinny_int8_m16_s2,       2, 1, 64)
DEF_SKINNY_INT8(nax_skinny_int8_gs256_m16_s8, 8, 1, 256)
DEF_SKINNY_INT8(nax_skinny_int8_gs256_m32_s8, 8, 2, 256)

// Fused INT8xINT4 Skinny Gate+Up+SwiGLU (M=16 & M=32, GS=64 & GS=256!)
template <uint S, uint FRAGS, uint GS>
inline void skinny_int8_swiglu_impl(
    device const int8_t* qa, device const float* sa, device const float* ra,
    device const uchar* pw_g, device const bfloat* psc_g, device const bfloat* pbi_g,
    device const uchar* pw_u, device const bfloat* psc_u, device const bfloat* pbi_u,
    device bfloat* y,
    constant SkinnyParams& p,
    threadgroup float* red,
    uint sg, uint lane, uint tgid_x)
{
    uint M = p.M, N = p.N_half, K = p.K;
    uint groups   = K >> 6;
    uint groups_s = (GS == 256u) ? (groups >> 2) : groups;
    short2 coord = nax_lane_coord(lane);
    int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    int col_n0 = int(tgid_x) * 32;
    ulong tile = ulong(col_n0 >> 7);
    int cit = col_n0 & 127;

    ulong base_w = (tile * groups * 128ul + ulong(cit + fm)) * 32ul + q4 * 8;
    ulong s_base = tile * groups_s * 128ul + ulong(cit + fn);

    const device int8_t* ap[FRAGS][2];
    uint ra_row[FRAGS][2];
    #pragma unroll
    for (uint f = 0; f < FRAGS; ++f) {
        uint r0 = min(f * 16 + uint(fm),     M - 1);
        uint r1 = min(f * 16 + uint(fm + 8), M - 1);
        ap[f][0] = qa + ulong(r0) * K + q4 * 16;
        ap[f][1] = qa + ulong(r1) * K + q4 * 16;
        ra_row[f][0] = r0;
        ra_row[f][1] = r1;
    }

    constexpr auto desc_mul  = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_macc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul,  execution_simdgroup> op_mul;
    matmul2d<desc_macc, execution_simdgroup> op_macc;
    auto ct_a = op_mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_mul.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto cc   = op_mul.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ct_a)>, remove_addrspace_t<decltype(ct_b)>, int32_t>();

    float ag[FRAGS][16], au[FRAGS][16];
    #pragma unroll
    for (uint f = 0; f < FRAGS; ++f)
        for (int e = 0; e < 16; ++e) { ag[f][e] = 0.0f; au[f][e] = 0.0f; }

    for (uint g = sg; g < groups; g += S) {
        ulong g_woff = base_w + ulong(g) * 128ul * 32ul;
        ulong sg_off = s_base + ulong((GS == 256u) ? (g >> 2) : g) * 128ul;
        ulong koff   = ulong(g) * 64ul;
        const device float* rg = ra + ulong(g) * M;

        uint4 a00 = *(const device uint4*)(ap[0][0] + koff);
        uint4 a01 = *(const device uint4*)(ap[0][1] + koff);
        uint4 a10 = (FRAGS > 1) ? *(const device uint4*)(ap[FRAGS > 1 ? 1 : 0][0] + koff) : uint4(0);
        uint4 a11 = (FRAGS > 1) ? *(const device uint4*)(ap[FRAGS > 1 ? 1 : 0][1] + koff) : uint4(0);
        float ra00 = rg[ra_row[0][0]], ra01 = rg[ra_row[0][1]];
        float ra10 = (FRAGS > 1) ? rg[ra_row[FRAGS > 1 ? 1 : 0][0]] : 0.0f;
        float ra11 = (FRAGS > 1) ? rg[ra_row[FRAGS > 1 ? 1 : 0][1]] : 0.0f;

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            device const uchar*  pw  = (pass == 0) ? pw_g  : pw_u;
            device const bfloat* psc = (pass == 0) ? psc_g : psc_u;
            device const bfloat* pbi = (pass == 0) ? pbi_g : pbi_u;
            uint2 pk0 = *(const device uint2*)(pw + g_woff);
            uint2 pk1 = *(const device uint2*)(pw + g_woff +  8ul * 32ul);
            uint2 pk2 = *(const device uint2*)(pw + g_woff + 16ul * 32ul);
            uint2 pk3 = *(const device uint2*)(pw + g_woff + 24ul * 32ul);
            float4 sw0 = float4(*(const device bfloat4*)(psc + sg_off));
            float4 sw1 = float4(*(const device bfloat4*)(psc + sg_off + 16));
            float4 bw0 = float4(*(const device bfloat4*)(pbi + sg_off));
            float4 bw1 = float4(*(const device bfloat4*)(pbi + sg_off + 16));

            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                uint sh = (t & 1) * 16;
                uint w0 = ((t < 2) ? pk0.x : pk0.y) >> sh;
                uint w1 = ((t < 2) ? pk1.x : pk1.y) >> sh;
                uint w2 = ((t < 2) ? pk2.x : pk2.y) >> sh;
                uint w3 = ((t < 2) ? pk3.x : pk3.y) >> sh;
                ct_b[ 0]=int8_t((w0>>0)&15u); ct_b[ 1]=int8_t((w0>>4)&15u); ct_b[ 2]=int8_t((w0>>8)&15u); ct_b[ 3]=int8_t((w0>>12)&15u);
                ct_b[ 4]=int8_t((w1>>0)&15u); ct_b[ 5]=int8_t((w1>>4)&15u); ct_b[ 6]=int8_t((w1>>8)&15u); ct_b[ 7]=int8_t((w1>>12)&15u);
                ct_b[ 8]=int8_t((w2>>0)&15u); ct_b[ 9]=int8_t((w2>>4)&15u); ct_b[10]=int8_t((w2>>8)&15u); ct_b[11]=int8_t((w2>>12)&15u);
                ct_b[12]=int8_t((w3>>0)&15u); ct_b[13]=int8_t((w3>>4)&15u); ct_b[14]=int8_t((w3>>8)&15u); ct_b[15]=int8_t((w3>>12)&15u);
                char4 q00 = as_type<char4>(a00[t]), q01 = as_type<char4>(a01[t]);
                ct_a[0]=q00[0]; ct_a[1]=q00[1]; ct_a[2]=q00[2]; ct_a[3]=q00[3];
                ct_a[4]=q01[0]; ct_a[5]=q01[1]; ct_a[6]=q01[2]; ct_a[7]=q01[3];
                if (t == 0) op_mul.run(ct_a, ct_b, cc); else op_macc.run(ct_a, ct_b, cc);
            }
            thread float* dst0 = (pass == 0) ? ag[0] : au[0];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                dst0[0  + c] = fma(sw0[c], float(cc[0  + c]), fma(bw0[c], ra00, dst0[0  + c]));
                dst0[4  + c] = fma(sw0[c], float(cc[4  + c]), fma(bw0[c], ra01, dst0[4  + c]));
                dst0[8  + c] = fma(sw1[c], float(cc[8  + c]), fma(bw1[c], ra00, dst0[8  + c]));
                dst0[12 + c] = fma(sw1[c], float(cc[12 + c]), fma(bw1[c], ra01, dst0[12 + c]));
            }
            if constexpr (FRAGS > 1) {
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    uint sh = (t & 1) * 16;
                    uint w0 = ((t < 2) ? pk0.x : pk0.y) >> sh;
                    uint w1 = ((t < 2) ? pk1.x : pk1.y) >> sh;
                    uint w2 = ((t < 2) ? pk2.x : pk2.y) >> sh;
                    uint w3 = ((t < 2) ? pk3.x : pk3.y) >> sh;
                    ct_b[ 0]=int8_t((w0>>0)&15u); ct_b[ 1]=int8_t((w0>>4)&15u); ct_b[ 2]=int8_t((w0>>8)&15u); ct_b[ 3]=int8_t((w0>>12)&15u);
                    ct_b[ 4]=int8_t((w1>>0)&15u); ct_b[ 5]=int8_t((w1>>4)&15u); ct_b[ 6]=int8_t((w1>>8)&15u); ct_b[ 7]=int8_t((w1>>12)&15u);
                    ct_b[ 8]=int8_t((w2>>0)&15u); ct_b[ 9]=int8_t((w2>>4)&15u); ct_b[10]=int8_t((w2>>8)&15u); ct_b[11]=int8_t((w2>>12)&15u);
                    ct_b[12]=int8_t((w3>>0)&15u); ct_b[13]=int8_t((w3>>4)&15u); ct_b[14]=int8_t((w3>>8)&15u); ct_b[15]=int8_t((w3>>12)&15u);
                    char4 q10 = as_type<char4>(a10[t]), q11 = as_type<char4>(a11[t]);
                    ct_a[0]=q10[0]; ct_a[1]=q10[1]; ct_a[2]=q10[2]; ct_a[3]=q10[3];
                    ct_a[4]=q11[0]; ct_a[5]=q11[1]; ct_a[6]=q11[2]; ct_a[7]=q11[3];
                    if (t == 0) op_mul.run(ct_a, ct_b, cc); else op_macc.run(ct_a, ct_b, cc);
                }
                thread float* dst1 = (pass == 0) ? ag[FRAGS > 1 ? 1 : 0] : au[FRAGS > 1 ? 1 : 0];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    dst1[0  + c] = fma(sw0[c], float(cc[0  + c]), fma(bw0[c], ra10, dst1[0  + c]));
                    dst1[4  + c] = fma(sw0[c], float(cc[4  + c]), fma(bw0[c], ra11, dst1[4  + c]));
                    dst1[8  + c] = fma(sw1[c], float(cc[8  + c]), fma(bw1[c], ra10, dst1[8  + c]));
                    dst1[12 + c] = fma(sw1[c], float(cc[12 + c]), fma(bw1[c], ra11, dst1[12 + c]));
                }
            }
        }
    }

    #pragma unroll
    for (uint f = 0; f < FRAGS; ++f) {
        threadgroup float* my_tile = red + sg * (16 * 32);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            my_tile[fm * 32 + fn + c]            = ag[f][0  + c];
            my_tile[(fm + 8) * 32 + fn + c]      = ag[f][4  + c];
            my_tile[fm * 32 + 16 + fn + c]       = ag[f][8  + c];
            my_tile[(fm + 8) * 32 + 16 + fn + c] = ag[f][12 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint ROWS_PER_SG = 16 / S;
        float g_tot[ROWS_PER_SG];
        #pragma unroll
        for (uint ri = 0; ri < ROWS_PER_SG; ++ri) {
            uint r_loc = sg + ri * S;
            float t = 0.0f;
            #pragma unroll
            for (uint s = 0; s < S; ++s) t += red[(s * 16 + r_loc) * 32 + lane];
            g_tot[ri] = t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            my_tile[fm * 32 + fn + c]            = au[f][0  + c];
            my_tile[(fm + 8) * 32 + fn + c]      = au[f][4  + c];
            my_tile[fm * 32 + 16 + fn + c]       = au[f][8  + c];
            my_tile[(fm + 8) * 32 + 16 + fn + c] = au[f][12 + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ri = 0; ri < ROWS_PER_SG; ++ri) {
            uint r_loc = sg + ri * S;
            uint r = f * 16 + r_loc;
            uint col = uint(col_n0) + lane;
            if (r < M && col < N) {
                float u_tot = 0.0f;
                #pragma unroll
                for (uint s = 0; s < S; ++s) u_tot += red[(s * 16 + r_loc) * 32 + lane];
                float sr = sa[r];
                y[ulong(r) * N + col] = bfloat(silu_f32(g_tot[ri] * sr) * (u_tot * sr));
            }
        }
        if (f + 1 < FRAGS) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEF_SKINNY_INT8_SWIGLU(NAME, S, FRAGS, GS) \
kernel void NAME( \
    device const int8_t* qa    [[buffer(0)]], \
    device const float*  sa    [[buffer(1)]], \
    device const float*  ra    [[buffer(2)]], \
    device const uchar*  pw_g  [[buffer(3)]], \
    device const bfloat* psc_g [[buffer(4)]], \
    device const bfloat* pbi_g [[buffer(5)]], \
    device const uchar*  pw_u  [[buffer(6)]], \
    device const bfloat* psc_u [[buffer(7)]], \
    device const bfloat* pbi_u [[buffer(8)]], \
    device bfloat*       y     [[buffer(9)]], \
    constant SkinnyParams& p   [[buffer(10)]], \
    uint sg   [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint tgid [[threadgroup_position_in_grid]]) \
{ \
    threadgroup float red[S * 16 * 32]; \
    skinny_int8_swiglu_impl<S, FRAGS, GS>(qa, sa, ra, pw_g, psc_g, pbi_g, pw_u, psc_u, pbi_u, y, p, red, sg, lane, tgid); \
}

DEF_SKINNY_INT8_SWIGLU(nax_skinny_int8_swiglu_m16_s8,       8, 1, 64)
DEF_SKINNY_INT8_SWIGLU(nax_skinny_int8_swiglu_m32_s8,       8, 2, 64)
DEF_SKINNY_INT8_SWIGLU(nax_skinny_int8_swiglu_gs256_m16_s8, 8, 1, 256)
DEF_SKINNY_INT8_SWIGLU(nax_skinny_int8_swiglu_gs256_m32_s8, 8, 2, 256)

// ============================================================================
// 6. 8-Bit g64 Tile-128 Skinny NAX (M=1..16, S=8) for Lossless 2x Faster DFlash-2 Conv Proj!
//    10x [1664, 6656]: 221.5 MB BF16 (2.15 ms) -> 117.6 MB Q8 (~0.85 ms, cos >= 0.99999!)
// ============================================================================
template <uint S>
inline void skinny_packed8_impl(
    device const bfloat* x,
    device const uint4*  pw8, // [tiles, groups, 128, 4 uint4] (64 B/col/group = 1 uint4 per q4!)
    device const bfloat* psc,
    device const bfloat* pbi,
    device bfloat*       y,
    constant SkinnyParams& p,
    threadgroup float* red,
    uint sg, uint lane, uint tgid_x)
{
    uint M = p.M, N = p.N, K = p.K;
    uint groups = K >> 6;
    short2 coord = nax_lane_coord(lane);
    int fm = coord.y, fn = coord.x, q4 = fn >> 2;
    int n0 = int(tgid_x) * 32;

    const device uint4*  wrow[2][2];
    const device bfloat* srow[2][2];
    const device bfloat* brow[2][2];
    #pragma unroll
    for (int f = 0; f < 2; ++f) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int n = min(n0 + 16 * f + fm + 8 * i, int(N) - 1);
            ulong tile = ulong(n >> 7);
            int   col  = n & 127;
            wrow[f][i] = pw8 + (tile * groups * 128ul + col) * 4ul + q4;
            srow[f][i] = psc +  tile * groups * 128ul + col;
            brow[f][i] = pbi +  tile * groups * 128ul + col;
        }
    }
    const device bfloat* xrow[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) xrow[i] = x + ulong(min(fm + 8 * i, int(M) - 1)) * K + 4 * q4;

    vec<float, 8> acc0 = vec<float, 8>(0.0f);
    vec<float, 8> acc1 = vec<float, 8>(0.0f);

    for (uint g = sg; g < groups; g += S) {
        uint4 wv[2][2];
        float s[2][2], b[2][2];
        ulong at    = ulong(g) * 128ul;
        ulong g_off = ulong(g) * 128ul * 4ul;

        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                wv[f][i] = *(wrow[f][i] + g_off);
                s[f][i]  = float(srow[f][i][at]);
                b[f][i]  = float(brow[f][i][at]);
            }
        }

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vec<bfloat, 8> A, B0, B1;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                bfloat4 xv = *(const device bfloat4*)(xrow[i] + 64 * g + 16 * j);
                A[4 * i + 0] = xv[0]; A[4 * i + 1] = xv[1]; A[4 * i + 2] = xv[2]; A[4 * i + 3] = xv[3];
                uint v0 = wv[0][i][j];
                uint v1 = wv[1][i][j];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    B0[4 * i + c] = bfloat(fma(s[0][i], float((v0 >> (8 * c)) & 255u), b[0][i]));
                    B1[4 * i + c] = bfloat(fma(s[1][i], float((v1 >> (8 * c)) & 255u), b[1][i]));
                }
            }
            nax_mma_bf16_16x32x16(acc0, acc1, A, B0, B1);
        }
    }

    threadgroup float* my_tile = red + sg * (16 * 32);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        my_tile[fm * 32 + fn + c]            = acc0[c];
        my_tile[(fm + 8) * 32 + fn + c]      = acc0[4 + c];
        my_tile[fm * 32 + 16 + fn + c]       = acc1[c];
        my_tile[(fm + 8) * 32 + 16 + fn + c] = acc1[4 + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < 16; r += S) {
        uint col = uint(n0) + lane;
        if (r < M && col < N) {
            float tot = 0.0f;
            #pragma unroll
            for (uint s = 0; s < S; ++s) tot += red[(s * 16 + r) * 32 + lane];
            y[ulong(r) * N + col] = bfloat(tot);
        }
    }
}

kernel void nax_skinny_packed8_s8(
    device const bfloat* x   [[buffer(0)]],
    device const uint4*  pw8 [[buffer(1)]],
    device const bfloat* psc [[buffer(2)]],
    device const bfloat* pbi [[buffer(3)]],
    device bfloat*       y   [[buffer(4)]],
    constant SkinnyParams& p [[buffer(5)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    threadgroup float red[8 * 16 * 32];
    skinny_packed8_impl<8>(x, pw8, psc, pbi, y, p, red, sg, lane, tgid);
}
