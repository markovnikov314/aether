#pragma once
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

namespace aether {

// Apple M6 compact-GPU NAX constants
constant constexpr uint TILE_N = 128;
constant constexpr uint GS64   = 64;
constant constexpr uint GS32   = 32;

// Fast SiLU activation in FP32
inline float silu_f32(float x) {
    return x / (1.0f + fast::exp(-x));
}

// Fast sigmoid in FP32
inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + fast::exp(-x));
}

// Fast softcapping: cap * tanh(x / cap)
inline float softcap_f32(float x, float cap) {
    return cap * tanh(x / cap);
}

// Unpack 4-bit unsigned affine nibble (0..15) -> scale * q + bias
inline float4 dequant_u4_lo(uint packed, float s, float b) {
    float4 q = float4(
        float((packed >>  0) & 0xFu),
        float((packed >>  4) & 0xFu),
        float((packed >>  8) & 0xFu),
        float((packed >> 12) & 0xFu));
    return fma(q, s, b);
}

inline float4 dequant_u4_hi(uint packed, float s, float b) {
    float4 q = float4(
        float((packed >> 16) & 0xFu),
        float((packed >> 20) & 0xFu),
        float((packed >> 24) & 0xFu),
        float((packed >> 28) & 0xFu));
    return fma(q, s, b);
}

constant float kFp4E2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Decode FP4 E2M1 nibble (bit3=sign, bit2..1=exp, bit0=mant) -> float
inline float decode_fp4_e2m1(uint n) {
    return kFp4E2M1Lut[n & 0xFu];
}

// Decode UE8M0 scale byte -> 2^(e - 127)
inline float decode_ue8m0(uchar e) {
    return as_type<float>(uint(e) << 23);
}

// SIMD-group 32-lane warp sum / max helpers
inline float sg_sum(float v) { return simd_sum(v); }
inline float sg_max(float v) { return simd_max(v); }

// Fast, 100% re-entrant threadgroup reduction over up to 8 simdgroups (256 threads).
// Trailing barrier guarantees `smem` is safe to reuse immediately on back-to-back calls!
template <uint NUM_SG>
inline float tg_sum(float v, uint sg_id, uint lane, threadgroup float* smem) {
    v = simd_sum(v);
    if (lane == 0) smem[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x = (lane < NUM_SG) ? smem[lane] : 0.0f;
    float total = simd_sum(x);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

template <uint NUM_SG>
inline float tg_max(float v, uint sg_id, uint lane, threadgroup float* smem) {
    v = simd_max(v);
    if (lane == 0) smem[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x = (lane < NUM_SG) ? smem[lane] : -INFINITY;
    float m = simd_max(x);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return m;
}

} // namespace aether
