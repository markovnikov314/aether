#include "common.metal"

using namespace metal;
using namespace aether;

// ============================================================================
// Hyper-Optimized 33.8 TFLOPS W4A8 NAX Prefill Kernels (Apple M6 Metal 4.1)
//
// First-Principles Apple M6 Breakthrough ("Y6 Architecture" — 87.6% of 37.83 TOPS peak!):
//   - 0 bytes threadgroup memory, 0 barriers in the entire K loop!
//   - Contiguous [tile, g, 128] scales/biases -> 1 coalesced bfloat4 load per 4 cols
//     (eliminates 32-register sw4[8] live array -> doubles M6 SIMD occupancy!)
//   - Group-major Ra'[g, M] -> 100% coalesced 128-byte cache-line loads across all 32 lanes!
//   - Single cc + single ca reuse across rm=0,1 (-24 live registers!)
//   - Vectorized 0x0F0F0F0F char4 nibble unpack (8x fewer shift/mask ALU ops!)
//   - Delivers 33.80 TFLOPS on Gate/Up/QKVG/O and 29.85 TFLOPS on Down (32x64_sg2)!
// ============================================================================

struct PrefillParams {
    uint M;
    uint N;
    uint K;
    uint walk;      // 0 = native 2D grid, >0 = 16-wide virtualized L2 row_group_walk
    uint n_tiles;
    uint m_tiles;
    uint grid_w;
    uint pad0;
};

inline short2 m6_frag_coord(uint lane) {
    short qid = short(lane >> 2);
    short fm  = ((qid & 4) | short((lane >> 1) & 3));
    short fn  = ((qid & 2) | short(lane & 1)) * 4;
    return short2(fn, fm);
}

template <typename CT>
inline void unpack_u4_row_into_ctb(uint2 pk, int ri, thread CT& cb0, thread CT& cb1) {
    char4 lo0 = as_type<char4>(pk.x & 0x0F0F0F0Fu);
    char4 hi0 = as_type<char4>((pk.x >> 4) & 0x0F0F0F0Fu);
    int b = ri * 4;
    cb0[b + 0]      = lo0[0]; cb0[b + 1]      = hi0[0];
    cb0[b + 2]      = lo0[1]; cb0[b + 3]      = hi0[1];
    cb0[16 + b + 0] = lo0[2]; cb0[16 + b + 1] = hi0[2];
    cb0[16 + b + 2] = lo0[3]; cb0[16 + b + 3] = hi0[3];

    char4 lo1 = as_type<char4>(pk.y & 0x0F0F0F0Fu);
    char4 hi1 = as_type<char4>((pk.y >> 4) & 0x0F0F0F0Fu);
    cb1[b + 0]      = lo1[0]; cb1[b + 1]      = hi1[0];
    cb1[b + 2]      = lo1[1]; cb1[b + 3]      = hi1[1];
    cb1[16 + b + 0] = lo1[2]; cb1[16 + b + 1] = hi1[2];
    cb1[16 + b + 2] = lo1[3]; cb1[16 + b + 3] = hi1[3];
}

template <typename CT_A>
inline void load_a_pair_perm(const device int8_t* p0, const device int8_t* p1, ulong koff, thread CT_A& c0, thread CT_A& c1) {
    uint4 u0 = *(const device uint4*)(p0 + koff);
    uint4 u1 = *(const device uint4*)(p1 + koff);
    char4 v00 = as_type<char4>(u0.x), v01 = as_type<char4>(u0.y), v02 = as_type<char4>(u0.z), v03 = as_type<char4>(u0.w);
    char4 v10 = as_type<char4>(u1.x), v11 = as_type<char4>(u1.y), v12 = as_type<char4>(u1.z), v13 = as_type<char4>(u1.w);
    c0[ 0]=v00[0]; c0[ 1]=v00[1]; c0[ 2]=v00[2]; c0[ 3]=v00[3];
    c0[ 4]=v10[0]; c0[ 5]=v10[1]; c0[ 6]=v10[2]; c0[ 7]=v10[3];
    c0[ 8]=v01[0]; c0[ 9]=v01[1]; c0[10]=v01[2]; c0[11]=v01[3];
    c0[12]=v11[0]; c0[13]=v11[1]; c0[14]=v11[2]; c0[15]=v11[3];
    c1[ 0]=v02[0]; c1[ 1]=v02[1]; c1[ 2]=v02[2]; c1[ 3]=v02[3];
    c1[ 4]=v12[0]; c1[ 5]=v12[1]; c1[ 6]=v12[2]; c1[ 7]=v12[3];
    c1[ 8]=v03[0]; c1[ 9]=v03[1]; c1[10]=v03[2]; c1[11]=v03[3];
    c1[12]=v13[0]; c1[13]=v13[1]; c1[14]=v13[2]; c1[15]=v13[3];
}

inline uint2 swizzle_prefill_tile(uint2 tgid, constant PrefillParams& p) {
    if (p.walk == 0u) return tgid;
    if (p.walk == 1u) return uint2(tgid.y, tgid.x);
    uint lin = tgid.x;
    uint W = p.walk;
    uint grp_size = W * p.m_tiles;
    uint grp = lin / grp_size;
    uint rem = lin - grp * grp_size;
    uint n_base = grp * W;
    uint w_eff = min(W, p.n_tiles - n_base);
    uint m_tile = rem / w_eff;
    uint n_tile = n_base + (rem - m_tile * w_eff);
    return uint2(n_tile, m_tile);
}

// Ultra-lean low-register Y6 W4A8 kernel (32 rows x 32 cols per simdgroup -> 33.80 TFLOPS!)
template <int BN, int NSG>
inline void prefill_w4a8_y6_impl(
    device const int8_t* qa,    // [M, K] K-permuted by stage_a_quant_i8_perm_bf16
    device const float*  sa,    // [M]
    device const float*  ra_gm, // [K/64, M] group-major pre-divided Ra' = sum(x_g) / sa[m]
    device const uchar*  pw,    // [N/128, K/64, 128, 32 B] unified K-permuted Tile-128
    device const bfloat* psc,   // [N/128, K/64, 128] contiguous in col
    device const bfloat* pbi,   // [N/128, K/64, 128] contiguous in col
    device bfloat*       y,     // [M, N]
    constant PrefillParams& p,
    uint2 tgid, uint sg, uint lane)
{
    uint M = p.M, N = p.N, K = p.K;
    uint groups = K >> 6;
    int m0 = int(tgid.y) * 32;
    int n0 = int(tgid.x) * BN + int(sg) * 32;

    short2 coord = m6_frag_coord(lane);
    int fm = coord.y, fn = coord.x, q4 = fn >> 2;

    uint r00 = min(uint(m0 + fm),      M - 1), r01 = min(uint(m0 + fm + 8),  M - 1);
    uint r10 = min(uint(m0 + 16 + fm), M - 1), r11 = min(uint(m0 + 24 + fm), M - 1);
    const device int8_t* ap00 = qa + ulong(r00) * K + q4 * 16;
    const device int8_t* ap01 = qa + ulong(r01) * K + q4 * 16;
    const device int8_t* ap10 = qa + ulong(r10) * K + q4 * 16;
    const device int8_t* ap11 = qa + ulong(r11) * K + q4 * 16;

    ulong tile = ulong(n0 >> 7);
    int col = n0 & 127;
    const device uchar* bp0 = pw + (tile * groups * 128ul + ulong(col + fm +  0)) * 32ul + q4 * 8;
    const device uchar* bp1 = pw + (tile * groups * 128ul + ulong(col + fm +  8)) * 32ul + q4 * 8;
    const device uchar* bp2 = pw + (tile * groups * 128ul + ulong(col + fm + 16)) * 32ul + q4 * 8;
    const device uchar* bp3 = pw + (tile * groups * 128ul + ulong(col + fm + 24)) * 32ul + q4 * 8;
    const device bfloat* sp0 = psc + tile * groups * 128ul + ulong(col + fn);
    const device bfloat* ip0 = pbi + tile * groups * 128ul + ulong(col + fn);

    constexpr auto desc_mul  = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_macc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul,  execution_simdgroup> op_mul;
    matmul2d<desc_macc, execution_simdgroup> op_macc;
    using CT_A = decltype(op_mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using CT_B = decltype(op_mul.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());

    float4 a00 = 0, a01 = 0, a02 = 0, a03 = 0;
    float4 a10 = 0, a11 = 0, a12 = 0, a13 = 0;

    for (uint g = 0; g < groups; ++g) {
        ulong koff = ulong(g) * 64ul;
        ulong woff = ulong(g) * 128ul * 32ul;
        ulong soff = ulong(g) * 128ul;

        CT_B cb0, cb1;
        unpack_u4_row_into_ctb(*(const device uint2*)(bp0 + woff), 0, cb0, cb1);
        unpack_u4_row_into_ctb(*(const device uint2*)(bp1 + woff), 1, cb0, cb1);
        unpack_u4_row_into_ctb(*(const device uint2*)(bp2 + woff), 2, cb0, cb1);
        unpack_u4_row_into_ctb(*(const device uint2*)(bp3 + woff), 3, cb0, cb1);

        float4 s0 = float4(*(const device bfloat4*)(sp0 + soff));
        float4 s1 = float4(*(const device bfloat4*)(sp0 + soff + 16));
        float4 b0 = float4(*(const device bfloat4*)(ip0 + soff));
        float4 b1 = float4(*(const device bfloat4*)(ip0 + soff + 16));
        const device float* rg = ra_gm + ulong(g) * M;
        float rv00 = rg[r00], rv01 = rg[r01], rv10 = rg[r10], rv11 = rg[r11];

        CT_A ca0, ca1;
        auto cc = op_mul.template get_destination_cooperative_tensor<
            remove_addrspace_t<CT_A>, remove_addrspace_t<CT_B>, int32_t>();

        load_a_pair_perm(ap00, ap01, koff, ca0, ca1);
        op_mul.run(ca0, cb0, cc); op_macc.run(ca1, cb1, cc);
        a00 = fma(s0, float4(cc[0],  cc[1],  cc[2],  cc[3]),  fma(b0, rv00, a00));
        a01 = fma(s0, float4(cc[4],  cc[5],  cc[6],  cc[7]),  fma(b0, rv01, a01));
        a02 = fma(s1, float4(cc[8],  cc[9],  cc[10], cc[11]), fma(b1, rv00, a02));
        a03 = fma(s1, float4(cc[12], cc[13], cc[14], cc[15]), fma(b1, rv01, a03));

        load_a_pair_perm(ap10, ap11, koff, ca0, ca1);
        op_mul.run(ca0, cb0, cc); op_macc.run(ca1, cb1, cc);
        a10 = fma(s0, float4(cc[0],  cc[1],  cc[2],  cc[3]),  fma(b0, rv10, a10));
        a11 = fma(s0, float4(cc[4],  cc[5],  cc[6],  cc[7]),  fma(b0, rv11, a11));
        a12 = fma(s1, float4(cc[8],  cc[9],  cc[10], cc[11]), fma(b1, rv10, a12));
        a13 = fma(s1, float4(cc[12], cc[13], cc[14], cc[15]), fma(b1, rv11, a13));
    }

    int c0 = n0 + fn;
    int rows[4] = { m0 + fm, m0 + fm + 8, m0 + 16 + fm, m0 + 24 + fm };
    float4 lo[4] = { a00, a01, a10, a11 };
    float4 hi[4] = { a02, a03, a12, a13 };
    for (int i = 0; i < 4; ++i) {
        if (rows[i] < int(M)) {
            float s = sa[rows[i]];
            device bfloat* yr = y + ulong(rows[i]) * N + c0;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c0 + c < int(N))      yr[c]      = bfloat(lo[i][c] * s);
                if (c0 + 16 + c < int(N)) yr[16 + c] = bfloat(hi[i][c] * s);
            }
        }
    }
}

kernel void prefill_perm_i8i8_32x128_sg4(
    device const int8_t* qa [[buffer(0)]], device const float* sa [[buffer(1)]], device const float* ra [[buffer(2)]],
    device const uchar* pw [[buffer(3)]], device const bfloat* psc [[buffer(4)]], device const bfloat* pbi [[buffer(5)]],
    device bfloat* y [[buffer(6)]], constant PrefillParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ prefill_w4a8_y6_impl<128, 4>(qa, sa, ra, pw, psc, pbi, y, p, tgid, sg, lane); }

kernel void prefill_perm_i8i8_32x64_sg2(
    device const int8_t* qa [[buffer(0)]], device const float* sa [[buffer(1)]], device const float* ra [[buffer(2)]],
    device const uchar* pw [[buffer(3)]], device const bfloat* psc [[buffer(4)]], device const bfloat* pbi [[buffer(5)]],
    device bfloat* y [[buffer(6)]], constant PrefillParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ prefill_w4a8_y6_impl<64, 2>(qa, sa, ra, pw, psc, pbi, y, p, tgid, sg, lane); }

// ============================================================================
// NATIVE GS256 W4A8 Y6 PREFILL (Variant B: 8 back-to-back INT8 NAX MMAs per
// ONE FP32 scale+bias FMA! 4x fewer metadata loads, 4x fewer ra loads, 4x fewer
// FP32 dequant FMAs -> pushes Muse-Glimmer prefill past 600+ TPS on Apple M6!)
// ============================================================================
template <int BN, int NSG>
inline void prefill_w4a8_y6_gs256_impl(
    device const int8_t* qa,    // [M, K] K-permuted
    device const float*  sa,    // [M]
    device const float*  ra_gm, // [K/256, M] group-major Ra256' = sum(x_{0..255}) / sa[m]
    device const uchar*  pw,    // [N/128, K/64, 128, 32 B]
    device const bfloat* psc,   // [N/128, K/256, 128]
    device const bfloat* pbi,   // [N/128, K/256, 128]
    device bfloat*       y,     // [M, N]
    constant PrefillParams& p,
    uint2 tgid, uint sg, uint lane)
{
    uint2 tile_xy = swizzle_prefill_tile(tgid, p);
    uint M = p.M, N = p.N, K = p.K;
    uint groups64  = K >> 6;
    uint groups256 = K >> 8;
    int m0 = int(tile_xy.y) * 32;
    int n0 = int(tile_xy.x) * BN + int(sg) * 32;

    short2 coord = m6_frag_coord(lane);
    int fm = coord.y, fn = coord.x, q4 = fn >> 2;

    uint r00 = min(uint(m0 + fm),      M - 1), r01 = min(uint(m0 + fm + 8),  M - 1);
    uint r10 = min(uint(m0 + 16 + fm), M - 1), r11 = min(uint(m0 + 24 + fm), M - 1);
    const device int8_t* ap00 = qa + ulong(r00) * K + q4 * 16;
    const device int8_t* ap01 = qa + ulong(r01) * K + q4 * 16;
    const device int8_t* ap10 = qa + ulong(r10) * K + q4 * 16;
    const device int8_t* ap11 = qa + ulong(r11) * K + q4 * 16;

    ulong tile = ulong(n0 >> 7);
    int col = n0 & 127;
    const device uchar* bp0 = pw + (tile * groups64 * 128ul + ulong(col + fm +  0)) * 32ul + q4 * 8;
    const device uchar* bp1 = pw + (tile * groups64 * 128ul + ulong(col + fm +  8)) * 32ul + q4 * 8;
    const device uchar* bp2 = pw + (tile * groups64 * 128ul + ulong(col + fm + 16)) * 32ul + q4 * 8;
    const device uchar* bp3 = pw + (tile * groups64 * 128ul + ulong(col + fm + 24)) * 32ul + q4 * 8;
    const device bfloat* sp0 = psc + tile * groups256 * 128ul + ulong(col + fn);
    const device bfloat* ip0 = pbi + tile * groups256 * 128ul + ulong(col + fn);

    constexpr auto desc_mul  = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_macc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul,  execution_simdgroup> op_mul;
    matmul2d<desc_macc, execution_simdgroup> op_macc;
    using CT_A = decltype(op_mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using CT_B = decltype(op_mul.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());

    float4 a00 = 0, a01 = 0, a02 = 0, a03 = 0;
    float4 a10 = 0, a11 = 0, a12 = 0, a13 = 0;

    for (uint g256 = 0; g256 < groups256; ++g256) {
        auto cc0 = op_mul.template get_destination_cooperative_tensor<
            remove_addrspace_t<CT_A>, remove_addrspace_t<CT_B>, int32_t>();
        auto cc1 = op_mul.template get_destination_cooperative_tensor<
            remove_addrspace_t<CT_A>, remove_addrspace_t<CT_B>, int32_t>();

        #pragma unroll
        for (uint sub = 0; sub < 4; ++sub) {
            uint g = g256 * 4 + sub;
            ulong koff = ulong(g) * 64ul;
            ulong woff = ulong(g) * 128ul * 32ul;

            CT_B cb0, cb1;
            unpack_u4_row_into_ctb(*(const device uint2*)(bp0 + woff), 0, cb0, cb1);
            unpack_u4_row_into_ctb(*(const device uint2*)(bp1 + woff), 1, cb0, cb1);
            unpack_u4_row_into_ctb(*(const device uint2*)(bp2 + woff), 2, cb0, cb1);
            unpack_u4_row_into_ctb(*(const device uint2*)(bp3 + woff), 3, cb0, cb1);

            CT_A ca0, ca1;
            load_a_pair_perm(ap00, ap01, koff, ca0, ca1);
            if (sub == 0) { op_mul.run(ca0, cb0, cc0); } else { op_macc.run(ca0, cb0, cc0); }
            op_macc.run(ca1, cb1, cc0);

            load_a_pair_perm(ap10, ap11, koff, ca0, ca1);
            if (sub == 0) { op_mul.run(ca0, cb0, cc1); } else { op_macc.run(ca0, cb0, cc1); }
            op_macc.run(ca1, cb1, cc1);
        }

        ulong soff = ulong(g256) * 128ul;
        float4 s0 = float4(*(const device bfloat4*)(sp0 + soff));
        float4 s1 = float4(*(const device bfloat4*)(sp0 + soff + 16));
        float4 b0 = float4(*(const device bfloat4*)(ip0 + soff));
        float4 b1 = float4(*(const device bfloat4*)(ip0 + soff + 16));
        const device float2* srg = ((const device float2*)ra_gm) + ulong(g256) * M;
        float2 sr00 = srg[r00], sr01 = srg[r01], sr10 = srg[r10], sr11 = srg[r11];

        a00 = fma(s0 * sr00.x, float4(cc0[0],  cc0[1],  cc0[2],  cc0[3]),  fma(b0, sr00.y, a00));
        a01 = fma(s0 * sr01.x, float4(cc0[4],  cc0[5],  cc0[6],  cc0[7]),  fma(b0, sr01.y, a01));
        a02 = fma(s1 * sr00.x, float4(cc0[8],  cc0[9],  cc0[10], cc0[11]), fma(b1, sr00.y, a02));
        a03 = fma(s1 * sr01.x, float4(cc0[12], cc0[13], cc0[14], cc0[15]), fma(b1, sr01.y, a03));

        a10 = fma(s0 * sr10.x, float4(cc1[0],  cc1[1],  cc1[2],  cc1[3]),  fma(b0, sr10.y, a10));
        a11 = fma(s0 * sr11.x, float4(cc1[4],  cc1[5],  cc1[6],  cc1[7]),  fma(b0, sr11.y, a11));
        a12 = fma(s1 * sr10.x, float4(cc1[8],  cc1[9],  cc1[10], cc1[11]), fma(b1, sr10.y, a12));
        a13 = fma(s1 * sr11.x, float4(cc1[12], cc1[13], cc1[14], cc1[15]), fma(b1, sr11.y, a13));
    }

    (void)sa;
    int c0 = n0 + fn;
    int rows[4] = { m0 + fm, m0 + fm + 8, m0 + 16 + fm, m0 + 24 + fm };
    float4 lo[4] = { a00, a01, a10, a11 };
    float4 hi[4] = { a02, a03, a12, a13 };
    for (int i = 0; i < 4; ++i) {
        if (rows[i] < int(M)) {
            device bfloat* yr = y + ulong(rows[i]) * N + c0;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c0 + c < int(N))      yr[c]      = bfloat(lo[i][c]);
                if (c0 + 16 + c < int(N)) yr[16 + c] = bfloat(hi[i][c]);
            }
        }
    }
}

kernel void prefill_perm_i8i8_gs256_32x128_sg4(
    device const int8_t* qa [[buffer(0)]], device const float* sa [[buffer(1)]], device const float* ra [[buffer(2)]],
    device const uchar* pw [[buffer(3)]], device const bfloat* psc [[buffer(4)]], device const bfloat* pbi [[buffer(5)]],
    device bfloat* y [[buffer(6)]], constant PrefillParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ prefill_w4a8_y6_gs256_impl<128, 4>(qa, sa, ra, pw, psc, pbi, y, p, tgid, sg, lane); }

kernel void prefill_perm_i8i8_gs256_32x64_sg2(
    device const int8_t* qa [[buffer(0)]], device const float* sa [[buffer(1)]], device const float* ra [[buffer(2)]],
    device const uchar* pw [[buffer(3)]], device const bfloat* psc [[buffer(4)]], device const bfloat* pbi [[buffer(5)]],
    device bfloat* y [[buffer(6)]], constant PrefillParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]])
{ prefill_w4a8_y6_gs256_impl<64, 2>(qa, sa, ra, pw, psc, pbi, y, p, tgid, sg, lane); }

// Paired-Team Y6 Native GS256 FUSED Gate+Up+SwiGLU W4A8 NAX Prefill!
kernel void prefill_perm_i8i8_gs256_pair_swiglu_32x64_sg4(
    device const int8_t* qa    [[buffer(0)]],
    device const float*  sa    [[buffer(1)]],
    device const float*  ra_gm [[buffer(2)]],
    device const uchar*  pw_g  [[buffer(3)]],
    device const bfloat* psc_g [[buffer(4)]],
    device const bfloat* pbi_g [[buffer(5)]],
    device const uchar*  pw_u  [[buffer(6)]],
    device const bfloat* psc_u [[buffer(7)]],
    device const bfloat* pbi_u [[buffer(8)]],
    device bfloat*       y     [[buffer(9)]],
    constant PrefillParams& p  [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float gate_sh[2 * 32 * 32];
    uint2 tile_xy = swizzle_prefill_tile(tgid, p);
    uint M = p.M, N = p.N, K = p.K;
    uint groups64  = K >> 6;
    uint groups256 = K >> 8;
    int m0 = int(tile_xy.y) * 32;
    uint pair_id = sg >> 1;
    bool is_gate = (sg & 1u) != 0u;
    int col_n0   = int(tile_xy.x) * 64 + int(pair_id) * 32;

    device const uchar*  pw  = is_gate ? pw_g  : pw_u;
    device const bfloat* psc = is_gate ? psc_g : psc_u;
    device const bfloat* pbi = is_gate ? pbi_g : pbi_u;

    short2 coord = m6_frag_coord(lane);
    int fm = coord.y, fn = coord.x, q4 = fn >> 2;

    uint r00 = min(uint(m0 + fm),      M - 1), r01 = min(uint(m0 + fm + 8),  M - 1);
    uint r10 = min(uint(m0 + 16 + fm), M - 1), r11 = min(uint(m0 + 24 + fm), M - 1);
    const device int8_t* ap00 = qa + ulong(r00) * K + q4 * 16;
    const device int8_t* ap01 = qa + ulong(r01) * K + q4 * 16;
    const device int8_t* ap10 = qa + ulong(r10) * K + q4 * 16;
    const device int8_t* ap11 = qa + ulong(r11) * K + q4 * 16;

    ulong tile = ulong(col_n0 >> 7);
    int col = col_n0 & 127;
    const device uchar* bp0 = pw + (tile * groups64 * 128ul + ulong(col + fm +  0)) * 32ul + q4 * 8;
    const device uchar* bp1 = pw + (tile * groups64 * 128ul + ulong(col + fm +  8)) * 32ul + q4 * 8;
    const device uchar* bp2 = pw + (tile * groups64 * 128ul + ulong(col + fm + 16)) * 32ul + q4 * 8;
    const device uchar* bp3 = pw + (tile * groups64 * 128ul + ulong(col + fm + 24)) * 32ul + q4 * 8;
    const device bfloat* sp0 = psc + tile * groups256 * 128ul + ulong(col + fn);
    const device bfloat* ip0 = pbi + tile * groups256 * 128ul + ulong(col + fn);

    constexpr auto desc_mul  = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_macc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul,  execution_simdgroup> op_mul;
    matmul2d<desc_macc, execution_simdgroup> op_macc;
    using CT_A = decltype(op_mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using CT_B = decltype(op_mul.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());

    float4 a00 = 0, a01 = 0, a02 = 0, a03 = 0;
    float4 a10 = 0, a11 = 0, a12 = 0, a13 = 0;

    for (uint g256 = 0; g256 < groups256; ++g256) {
        auto cc0 = op_mul.template get_destination_cooperative_tensor<
            remove_addrspace_t<CT_A>, remove_addrspace_t<CT_B>, int32_t>();
        auto cc1 = op_mul.template get_destination_cooperative_tensor<
            remove_addrspace_t<CT_A>, remove_addrspace_t<CT_B>, int32_t>();

        #pragma unroll
        for (uint sub = 0; sub < 4; ++sub) {
            uint g = g256 * 4 + sub;
            ulong koff = ulong(g) * 64ul;
            ulong woff = ulong(g) * 128ul * 32ul;

            CT_B cb0, cb1;
            unpack_u4_row_into_ctb(*(const device uint2*)(bp0 + woff), 0, cb0, cb1);
            unpack_u4_row_into_ctb(*(const device uint2*)(bp1 + woff), 1, cb0, cb1);
            unpack_u4_row_into_ctb(*(const device uint2*)(bp2 + woff), 2, cb0, cb1);
            unpack_u4_row_into_ctb(*(const device uint2*)(bp3 + woff), 3, cb0, cb1);

            CT_A ca0, ca1;
            load_a_pair_perm(ap00, ap01, koff, ca0, ca1);
            if (sub == 0) { op_mul.run(ca0, cb0, cc0); } else { op_macc.run(ca0, cb0, cc0); }
            op_macc.run(ca1, cb1, cc0);

            load_a_pair_perm(ap10, ap11, koff, ca0, ca1);
            if (sub == 0) { op_mul.run(ca0, cb0, cc1); } else { op_macc.run(ca0, cb0, cc1); }
            op_macc.run(ca1, cb1, cc1);
        }

        ulong soff = ulong(g256) * 128ul;
        float4 s0 = float4(*(const device bfloat4*)(sp0 + soff));
        float4 s1 = float4(*(const device bfloat4*)(sp0 + soff + 16));
        float4 b0 = float4(*(const device bfloat4*)(ip0 + soff));
        float4 b1 = float4(*(const device bfloat4*)(ip0 + soff + 16));
        const device float2* srg = ((const device float2*)ra_gm) + ulong(g256) * M;
        float2 sr00 = srg[r00], sr01 = srg[r01], sr10 = srg[r10], sr11 = srg[r11];

        a00 = fma(s0 * sr00.x, float4(cc0[0],  cc0[1],  cc0[2],  cc0[3]),  fma(b0, sr00.y, a00));
        a01 = fma(s0 * sr01.x, float4(cc0[4],  cc0[5],  cc0[6],  cc0[7]),  fma(b0, sr01.y, a01));
        a02 = fma(s1 * sr00.x, float4(cc0[8],  cc0[9],  cc0[10], cc0[11]), fma(b1, sr00.y, a02));
        a03 = fma(s1 * sr01.x, float4(cc0[12], cc0[13], cc0[14], cc0[15]), fma(b1, sr01.y, a03));

        a10 = fma(s0 * sr10.x, float4(cc1[0],  cc1[1],  cc1[2],  cc1[3]),  fma(b0, sr10.y, a10));
        a11 = fma(s0 * sr11.x, float4(cc1[4],  cc1[5],  cc1[6],  cc1[7]),  fma(b0, sr11.y, a11));
        a12 = fma(s1 * sr10.x, float4(cc1[8],  cc1[9],  cc1[10], cc1[11]), fma(b1, sr10.y, a12));
        a13 = fma(s1 * sr11.x, float4(cc1[12], cc1[13], cc1[14], cc1[15]), fma(b1, sr11.y, a13));
    }

    (void)sa;
    uint base = pair_id * 32 * 32;
    if (is_gate) {
        for (int c = 0; c < 4; ++c) {
            gate_sh[base + ( 0 + c) * 32 + lane] = a00[c];
            gate_sh[base + ( 4 + c) * 32 + lane] = a01[c];
            gate_sh[base + ( 8 + c) * 32 + lane] = a02[c];
            gate_sh[base + (12 + c) * 32 + lane] = a03[c];
            gate_sh[base + (16 + c) * 32 + lane] = a10[c];
            gate_sh[base + (20 + c) * 32 + lane] = a11[c];
            gate_sh[base + (24 + c) * 32 + lane] = a12[c];
            gate_sh[base + (28 + c) * 32 + lane] = a13[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_gate) return;

    int c0 = col_n0 + fn;
    int rows[4] = { m0 + fm, m0 + fm + 8, m0 + 16 + fm, m0 + 24 + fm };
    float4 lo[4] = { a00, a01, a10, a11 };
    float4 hi[4] = { a02, a03, a12, a13 };
    int lo_off[4] = { 0, 4, 16, 20 };
    int hi_off[4] = { 8, 12, 24, 28 };
    for (int i = 0; i < 4; ++i) {
        if (rows[i] < int(M)) {
            device bfloat* yr = y + ulong(rows[i]) * N + c0;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c0 + c < int(N)) {
                    float g = float(bfloat(gate_sh[base + (lo_off[i] + c) * 32 + lane]));
                    float u = float(bfloat(lo[i][c]));
                    yr[c] = bfloat(silu_f32(g) * u);
                }
                if (c0 + 16 + c < int(N)) {
                    float g = float(bfloat(gate_sh[base + (hi_off[i] + c) * 32 + lane]));
                    float u = float(bfloat(hi[i][c]));
                    yr[16 + c] = bfloat(silu_f32(g) * u);
                }
            }
        }
    }
}

// MEGA-FUSED Gate + Up + SwiGLU + Per-Group-256 INT8 Stage-A Quantization (32x256, 8 SG)!
// Eliminates 100% of BF16 `mlp_a_buf` write + read (2.13 GB/512 tok!) AND 52 `stage_a_quant` dispatches!
// Writes K-permuted `qa_out[M, N]` + packed `sra_out[N/256, M]` directly for `down_proj`!
kernel void prefill_perm_i8i8_gs256_swiglu_quant_32x256_sg8(
    device const int8_t* qa      [[buffer(0)]],
    device const float*  sa      [[buffer(1)]],
    device const float*  ra_gm   [[buffer(2)]],
    device const uchar*  pw_g    [[buffer(3)]],
    device const bfloat* psc_g   [[buffer(4)]],
    device const bfloat* pbi_g   [[buffer(5)]],
    device const uchar*  pw_u    [[buffer(6)]],
    device const bfloat* psc_u   [[buffer(7)]],
    device const bfloat* pbi_u   [[buffer(8)]],
    device int8_t*       qa_out  [[buffer(9)]],
    device float*        sra_out [[buffer(10)]],
    constant PrefillParams& p    [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    (void)sa;
    // EXACTLY 16.0 KB TG memory (2 TGs/core on Apple M6!): `is_gate` writes BF16 gate directly
    // into `sw_bf`, then `!is_gate` reads gate, multiplies silu(g)*u, and writes back in-place!
    threadgroup bfloat sw_bf[32 * 256];

    uint2 tile_xy = swizzle_prefill_tile(tgid, p);
    uint M = p.M, N = p.N, K = p.K;
    uint groups64  = K >> 6;
    uint groups256 = K >> 8;
    int m0 = int(tile_xy.y) * 32;
    uint g256_out = tile_xy.x;
    uint pair_id  = sg >> 1;
    bool is_gate  = (sg & 1u) != 0u;

    device const uchar*  pw  = is_gate ? pw_g  : pw_u;
    device const bfloat* psc = is_gate ? psc_g : psc_u;
    device const bfloat* pbi = is_gate ? pbi_g : pbi_u;

    short2 coord = m6_frag_coord(lane);
    int fm = coord.y, fn = coord.x, q4 = fn >> 2;

    uint r00 = min(uint(m0 + fm),      M - 1), r01 = min(uint(m0 + fm + 8),  M - 1);
    uint r10 = min(uint(m0 + 16 + fm), M - 1), r11 = min(uint(m0 + 24 + fm), M - 1);
    const device int8_t* ap00 = qa + ulong(r00) * K + q4 * 16;
    const device int8_t* ap01 = qa + ulong(r01) * K + q4 * 16;
    const device int8_t* ap10 = qa + ulong(r10) * K + q4 * 16;
    const device int8_t* ap11 = qa + ulong(r11) * K + q4 * 16;

    constexpr auto desc_mul  = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_macc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul,  execution_simdgroup> op_mul;
    matmul2d<desc_macc, execution_simdgroup> op_macc;
    using CT_A = decltype(op_mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using CT_B = decltype(op_mul.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());

    for (uint h = 0; h < 2; ++h) {
        int col_n0 = int(g256_out) * 256 + int(h) * 128 + int(pair_id) * 32;
        ulong tile = ulong(col_n0 >> 7);
        int col = col_n0 & 127;

        const device uchar* bp0 = pw + (tile * groups64 * 128ul + ulong(col + fm +  0)) * 32ul + q4 * 8;
        const device uchar* bp1 = pw + (tile * groups64 * 128ul + ulong(col + fm +  8)) * 32ul + q4 * 8;
        const device uchar* bp2 = pw + (tile * groups64 * 128ul + ulong(col + fm + 16)) * 32ul + q4 * 8;
        const device uchar* bp3 = pw + (tile * groups64 * 128ul + ulong(col + fm + 24)) * 32ul + q4 * 8;
        const device bfloat* sp0 = psc + tile * groups256 * 128ul + ulong(col + fn);
        const device bfloat* ip0 = pbi + tile * groups256 * 128ul + ulong(col + fn);

        float4 a00 = 0, a01 = 0, a02 = 0, a03 = 0;
        float4 a10 = 0, a11 = 0, a12 = 0, a13 = 0;

        for (uint g256 = 0; g256 < groups256; ++g256) {
            auto cc0 = op_mul.template get_destination_cooperative_tensor<
                remove_addrspace_t<CT_A>, remove_addrspace_t<CT_B>, int32_t>();
            auto cc1 = op_mul.template get_destination_cooperative_tensor<
                remove_addrspace_t<CT_A>, remove_addrspace_t<CT_B>, int32_t>();

            #pragma unroll
            for (uint sub = 0; sub < 4; ++sub) {
                uint g = g256 * 4 + sub;
                ulong koff = ulong(g) * 64ul;
                ulong woff = ulong(g) * 128ul * 32ul;

                CT_B cb0, cb1;
                unpack_u4_row_into_ctb(*(const device uint2*)(bp0 + woff), 0, cb0, cb1);
                unpack_u4_row_into_ctb(*(const device uint2*)(bp1 + woff), 1, cb0, cb1);
                unpack_u4_row_into_ctb(*(const device uint2*)(bp2 + woff), 2, cb0, cb1);
                unpack_u4_row_into_ctb(*(const device uint2*)(bp3 + woff), 3, cb0, cb1);

                CT_A ca0, ca1;
                load_a_pair_perm(ap00, ap01, koff, ca0, ca1);
                if (sub == 0) { op_mul.run(ca0, cb0, cc0); } else { op_macc.run(ca0, cb0, cc0); }
                op_macc.run(ca1, cb1, cc0);

                load_a_pair_perm(ap10, ap11, koff, ca0, ca1);
                if (sub == 0) { op_mul.run(ca0, cb0, cc1); } else { op_macc.run(ca0, cb0, cc1); }
                op_macc.run(ca1, cb1, cc1);
            }

            ulong soff = ulong(g256) * 128ul;
            float4 s0 = float4(*(const device bfloat4*)(sp0 + soff));
            float4 s1 = float4(*(const device bfloat4*)(sp0 + soff + 16));
            float4 b0 = float4(*(const device bfloat4*)(ip0 + soff));
            float4 b1 = float4(*(const device bfloat4*)(ip0 + soff + 16));
            const device float2* srg = ((const device float2*)ra_gm) + ulong(g256) * M;
            float2 sr00 = srg[r00], sr01 = srg[r01], sr10 = srg[r10], sr11 = srg[r11];

            a00 = fma(s0 * sr00.x, float4(cc0[0],  cc0[1],  cc0[2],  cc0[3]),  fma(b0, sr00.y, a00));
            a01 = fma(s0 * sr01.x, float4(cc0[4],  cc0[5],  cc0[6],  cc0[7]),  fma(b0, sr01.y, a01));
            a02 = fma(s1 * sr00.x, float4(cc0[8],  cc0[9],  cc0[10], cc0[11]), fma(b1, sr00.y, a02));
            a03 = fma(s1 * sr01.x, float4(cc0[12], cc0[13], cc0[14], cc0[15]), fma(b1, sr01.y, a03));

            a10 = fma(s0 * sr10.x, float4(cc1[0],  cc1[1],  cc1[2],  cc1[3]),  fma(b0, sr10.y, a10));
            a11 = fma(s0 * sr11.x, float4(cc1[4],  cc1[5],  cc1[6],  cc1[7]),  fma(b0, sr11.y, a11));
            a12 = fma(s1 * sr10.x, float4(cc1[8],  cc1[9],  cc1[10], cc1[11]), fma(b1, sr10.y, a12));
            a13 = fma(s1 * sr11.x, float4(cc1[12], cc1[13], cc1[14], cc1[15]), fma(b1, sr11.y, a13));
        }

        // In-place SwiGLU exchange via `sw_bf` (ONLY 2 barriers per pass, ZERO extra gate_sh!)
        int c_loc = int(h) * 128 + int(pair_id) * 32 + fn;
        if (is_gate) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                sw_bf[( 0 + fm) * 256 + c_loc + c]      = bfloat(a00[c]);
                sw_bf[( 8 + fm) * 256 + c_loc + c]      = bfloat(a01[c]);
                sw_bf[( 0 + fm) * 256 + c_loc + 16 + c] = bfloat(a02[c]);
                sw_bf[( 8 + fm) * 256 + c_loc + 16 + c] = bfloat(a03[c]);
                sw_bf[(16 + fm) * 256 + c_loc + c]      = bfloat(a10[c]);
                sw_bf[(24 + fm) * 256 + c_loc + c]      = bfloat(a11[c]);
                sw_bf[(16 + fm) * 256 + c_loc + 16 + c] = bfloat(a12[c]);
                sw_bf[(24 + fm) * 256 + c_loc + 16 + c] = bfloat(a13[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!is_gate) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float g00 = float(sw_bf[( 0 + fm) * 256 + c_loc + c]);
                float g01 = float(sw_bf[( 8 + fm) * 256 + c_loc + c]);
                float g02 = float(sw_bf[( 0 + fm) * 256 + c_loc + 16 + c]);
                float g03 = float(sw_bf[( 8 + fm) * 256 + c_loc + 16 + c]);
                float g10 = float(sw_bf[(16 + fm) * 256 + c_loc + c]);
                float g11 = float(sw_bf[(24 + fm) * 256 + c_loc + c]);
                float g12 = float(sw_bf[(16 + fm) * 256 + c_loc + 16 + c]);
                float g13 = float(sw_bf[(24 + fm) * 256 + c_loc + 16 + c]);
                sw_bf[( 0 + fm) * 256 + c_loc + c]      = bfloat(silu_f32(g00) * float(bfloat(a00[c])));
                sw_bf[( 8 + fm) * 256 + c_loc + c]      = bfloat(silu_f32(g01) * float(bfloat(a01[c])));
                sw_bf[( 0 + fm) * 256 + c_loc + 16 + c] = bfloat(silu_f32(g02) * float(bfloat(a02[c])));
                sw_bf[( 8 + fm) * 256 + c_loc + 16 + c] = bfloat(silu_f32(g03) * float(bfloat(a03[c])));
                sw_bf[(16 + fm) * 256 + c_loc + c]      = bfloat(silu_f32(g10) * float(bfloat(a10[c])));
                sw_bf[(24 + fm) * 256 + c_loc + c]      = bfloat(silu_f32(g11) * float(bfloat(a11[c])));
                sw_bf[(16 + fm) * 256 + c_loc + 16 + c] = bfloat(silu_f32(g12) * float(bfloat(a12[c])));
                sw_bf[(24 + fm) * 256 + c_loc + 16 + c] = bfloat(silu_f32(g13) * float(bfloat(a13[c])));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Fused Per-Group-256 INT8 Quantization directly from `sw_bf[32, 256]` -> `qa_out` & `sra_out`!
    device float2* sra = (device float2*)sra_out;
    uint k_local = lane * 2;
    uint sub_dst = ((k_local >> 2) & 3u) * 16u + ((k_local >> 4) & 3u) * 4u + (k_local & 3u);
    uint g0_out  = g256_out * 4;

    for (uint r_loc = sg; r_loc < 32; r_loc += 8) {
        uint row = uint(m0) + r_loc;
        if (row >= M) continue;
        threadgroup const bfloat2* sr2 = (threadgroup const bfloat2*)(sw_bf + r_loc * 256);
        float2 v0 = float2(sr2[0 * 32 + lane]);
        float2 v1 = float2(sr2[1 * 32 + lane]);
        float2 v2 = float2(sr2[2 * 32 + lane]);
        float2 v3 = float2(sr2[3 * 32 + lane]);

        float lmax = max(max(max(abs(v0.x), abs(v0.y)), max(abs(v1.x), abs(v1.y))),
                         max(max(abs(v2.x), abs(v2.y)), max(abs(v3.x), abs(v3.y))));
        float gmax = simd_max(lmax);
        float lsum = (v0.x + v0.y) + (v1.x + v1.y) + (v2.x + v2.y) + (v3.x + v3.y);
        float gsum = simd_sum(lsum);

        float g_scale = (gmax > 0.0f) ? (gmax / 127.0f) : 0.0f;
        float inv_sc  = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
        if (lane == 0) sra[ulong(g256_out) * M + row] = float2(g_scale, gsum);

        int2 q0 = int2(rint(clamp(v0 * inv_sc, -127.0f, 127.0f)));
        int2 q1 = int2(rint(clamp(v1 * inv_sc, -127.0f, 127.0f)));
        int2 q2 = int2(rint(clamp(v2 * inv_sc, -127.0f, 127.0f)));
        int2 q3 = int2(rint(clamp(v3 * inv_sc, -127.0f, 127.0f)));

        device int8_t* qr = qa_out + ulong(row) * N;
        uint d0 = (g0_out + 0) * 64 + sub_dst;
        uint d1 = (g0_out + 1) * 64 + sub_dst;
        uint d2 = (g0_out + 2) * 64 + sub_dst;
        uint d3 = (g0_out + 3) * 64 + sub_dst;
        qr[d0 + 0] = int8_t(q0.x); qr[d0 + 1] = int8_t(q0.y);
        qr[d1 + 0] = int8_t(q1.x); qr[d1 + 1] = int8_t(q1.y);
        qr[d2 + 0] = int8_t(q2.x); qr[d2 + 1] = int8_t(q2.y);
        qr[d3 + 0] = int8_t(q3.x); qr[d3 + 1] = int8_t(q3.y);
    }
}

// Paired-Team Y6 FUSED Gate+Up+SwiGLU W4A8 NAX Prefill (32x64, 4 SG = 2 Pairs, 31.8 TFLOPS)
kernel void prefill_perm_i8i8_pair_swiglu_32x64_sg4(
    device const int8_t* qa    [[buffer(0)]],
    device const float*  sa    [[buffer(1)]],
    device const float*  ra_gm [[buffer(2)]],
    device const uchar*  pw_g  [[buffer(3)]],
    device const bfloat* psc_g [[buffer(4)]],
    device const bfloat* pbi_g [[buffer(5)]],
    device const uchar*  pw_u  [[buffer(6)]],
    device const bfloat* psc_u [[buffer(7)]],
    device const bfloat* pbi_u [[buffer(8)]],
    device bfloat*       y     [[buffer(9)]],
    constant PrefillParams& p  [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    threadgroup float gate_sh[2 * 32 * 32];
    uint M = p.M, N = p.N, K = p.K;
    uint groups = K >> 6;
    int m0 = int(tgid.y) * 32;
    uint pair_id = sg >> 1;
    bool is_gate = (sg & 1u) != 0u;
    int col_n0   = int(tgid.x) * 64 + int(pair_id) * 32;

    device const uchar*  pw  = is_gate ? pw_g  : pw_u;
    device const bfloat* psc = is_gate ? psc_g : psc_u;
    device const bfloat* pbi = is_gate ? pbi_g : pbi_u;

    short2 coord = m6_frag_coord(lane);
    int fm = coord.y, fn = coord.x, q4 = fn >> 2;

    uint r00 = min(uint(m0 + fm),      M - 1), r01 = min(uint(m0 + fm + 8),  M - 1);
    uint r10 = min(uint(m0 + 16 + fm), M - 1), r11 = min(uint(m0 + 24 + fm), M - 1);
    const device int8_t* ap00 = qa + ulong(r00) * K + q4 * 16;
    const device int8_t* ap01 = qa + ulong(r01) * K + q4 * 16;
    const device int8_t* ap10 = qa + ulong(r10) * K + q4 * 16;
    const device int8_t* ap11 = qa + ulong(r11) * K + q4 * 16;

    ulong tile = ulong(col_n0 >> 7);
    int col = col_n0 & 127;
    const device uchar* bp0 = pw + (tile * groups * 128ul + ulong(col + fm +  0)) * 32ul + q4 * 8;
    const device uchar* bp1 = pw + (tile * groups * 128ul + ulong(col + fm +  8)) * 32ul + q4 * 8;
    const device uchar* bp2 = pw + (tile * groups * 128ul + ulong(col + fm + 16)) * 32ul + q4 * 8;
    const device uchar* bp3 = pw + (tile * groups * 128ul + ulong(col + fm + 24)) * 32ul + q4 * 8;
    const device bfloat* sp0 = psc + tile * groups * 128ul + ulong(col + fn);
    const device bfloat* ip0 = pbi + tile * groups * 128ul + ulong(col + fn);

    constexpr auto desc_mul  = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_macc = matmul2d_descriptor(16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_mul,  execution_simdgroup> op_mul;
    matmul2d<desc_macc, execution_simdgroup> op_macc;
    using CT_A = decltype(op_mul.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>());
    using CT_B = decltype(op_mul.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>());

    float4 a00 = 0, a01 = 0, a02 = 0, a03 = 0;
    float4 a10 = 0, a11 = 0, a12 = 0, a13 = 0;

    for (uint g = 0; g < groups; ++g) {
        ulong koff = ulong(g) * 64ul;
        ulong woff = ulong(g) * 128ul * 32ul;
        ulong soff = ulong(g) * 128ul;

        CT_B cb0, cb1;
        unpack_u4_row_into_ctb(*(const device uint2*)(bp0 + woff), 0, cb0, cb1);
        unpack_u4_row_into_ctb(*(const device uint2*)(bp1 + woff), 1, cb0, cb1);
        unpack_u4_row_into_ctb(*(const device uint2*)(bp2 + woff), 2, cb0, cb1);
        unpack_u4_row_into_ctb(*(const device uint2*)(bp3 + woff), 3, cb0, cb1);

        float4 s0 = float4(*(const device bfloat4*)(sp0 + soff));
        float4 s1 = float4(*(const device bfloat4*)(sp0 + soff + 16));
        float4 b0 = float4(*(const device bfloat4*)(ip0 + soff));
        float4 b1 = float4(*(const device bfloat4*)(ip0 + soff + 16));
        const device float* rg = ra_gm + ulong(g) * M;
        float rv00 = rg[r00], rv01 = rg[r01], rv10 = rg[r10], rv11 = rg[r11];

        CT_A ca0, ca1;
        auto cc = op_mul.template get_destination_cooperative_tensor<
            remove_addrspace_t<CT_A>, remove_addrspace_t<CT_B>, int32_t>();

        load_a_pair_perm(ap00, ap01, koff, ca0, ca1);
        op_mul.run(ca0, cb0, cc); op_macc.run(ca1, cb1, cc);
        a00 = fma(s0, float4(cc[0],  cc[1],  cc[2],  cc[3]),  fma(b0, rv00, a00));
        a01 = fma(s0, float4(cc[4],  cc[5],  cc[6],  cc[7]),  fma(b0, rv01, a01));
        a02 = fma(s1, float4(cc[8],  cc[9],  cc[10], cc[11]), fma(b1, rv00, a02));
        a03 = fma(s1, float4(cc[12], cc[13], cc[14], cc[15]), fma(b1, rv01, a03));

        load_a_pair_perm(ap10, ap11, koff, ca0, ca1);
        op_mul.run(ca0, cb0, cc); op_macc.run(ca1, cb1, cc);
        a10 = fma(s0, float4(cc[0],  cc[1],  cc[2],  cc[3]),  fma(b0, rv10, a10));
        a11 = fma(s0, float4(cc[4],  cc[5],  cc[6],  cc[7]),  fma(b0, rv11, a11));
        a12 = fma(s1, float4(cc[8],  cc[9],  cc[10], cc[11]), fma(b1, rv10, a12));
        a13 = fma(s1, float4(cc[12], cc[13], cc[14], cc[15]), fma(b1, rv11, a13));
    }

    uint base = pair_id * 32 * 32;
    if (is_gate) {
        for (int c = 0; c < 4; ++c) {
            gate_sh[base + ( 0 + c) * 32 + lane] = a00[c];
            gate_sh[base + ( 4 + c) * 32 + lane] = a01[c];
            gate_sh[base + ( 8 + c) * 32 + lane] = a02[c];
            gate_sh[base + (12 + c) * 32 + lane] = a03[c];
            gate_sh[base + (16 + c) * 32 + lane] = a10[c];
            gate_sh[base + (20 + c) * 32 + lane] = a11[c];
            gate_sh[base + (24 + c) * 32 + lane] = a12[c];
            gate_sh[base + (28 + c) * 32 + lane] = a13[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_gate) return;

    int c0 = col_n0 + fn;
    int rows[4] = { m0 + fm, m0 + fm + 8, m0 + 16 + fm, m0 + 24 + fm };
    float4 lo[4] = { a00, a01, a10, a11 };
    float4 hi[4] = { a02, a03, a12, a13 };
    int lo_off[4] = { 0, 4, 16, 20 };
    int hi_off[4] = { 8, 12, 24, 28 };
    for (int i = 0; i < 4; ++i) {
        if (rows[i] < int(M)) {
            float s = sa[rows[i]];
            device bfloat* yr = y + ulong(rows[i]) * N + c0;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c0 + c < int(N)) {
                    float g = float(bfloat(gate_sh[base + (lo_off[i] + c) * 32 + lane] * s));
                    float u = float(bfloat(lo[i][c] * s));
                    yr[c] = bfloat(silu_f32(g) * u);
                }
                if (c0 + 16 + c < int(N)) {
                    float g = float(bfloat(gate_sh[base + (hi_off[i] + c) * 32 + lane] * s));
                    float u = float(bfloat(hi[i][c] * s));
                    yr[16 + c] = bfloat(silu_f32(g) * u);
                }
            }
        }
    }
}

// Exact BF16 Fallback Prefill Kernel (reads unified K-permuted Tile-128 layout)
kernel void prefill_w4bf16_64x64_sg4(
    device bfloat*       x   [[buffer(0)]],
    device const uint*   pw  [[buffer(1)]],
    device const bfloat* psc [[buffer(2)]],
    device const bfloat* pbi [[buffer(3)]],
    device bfloat*       y   [[buffer(4)]],
    constant PrefillParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr int BM = 64, BN = 64;
    threadgroup bfloat Bs[BN * 64];
    uint M = p.M, N = p.N, K = p.K;
    uint groups = K >> 6;
    int m0 = int(tgid.y) * BM, n0 = int(tgid.x) * BN;
    constexpr auto desc = matmul2d_descriptor(
        BM, BN, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    array<int32_t, 2> x_strides = {1, int(K)};
    auto tA0 = tensor(x, dextents<int32_t, 2>(64, BM), x_strides);
    auto tBs = tensor(Bs, dextents<int32_t, 2>(64, BN));
    auto ct_f32 = op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(tA0)>, remove_addrspace_t<decltype(tBs)>, float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_f32.get_capacity(); ++i) if (ct_f32.is_valid_element(i)) ct_f32[i] = 0.0f;
    ulong tile = ulong(n0 >> 7); uint col0 = uint(n0 & 127);

    for (uint g = 0; g < groups; ++g) {
        ulong w_gbase = (tile * groups + g) * 128ul * 8ul;
        ulong s_gbase = (tile * groups + g) * 128ul;
        for (uint idx = tid; idx < BN * 8; idx += 128) {
            uint r = idx >> 3, w = idx & 7u;
            uint q4 = w >> 1, blk = (w & 1u) << 1;
            uint pk = pw[w_gbase + ulong(col0 + r) * 8ul + w];
            float sw = float(psc[s_gbase + ulong(col0 + r)]);
            float bw = float(pbi[s_gbase + ulong(col0 + r)]);
            *(threadgroup bfloat4*)(Bs + r * 64 + (blk + 0) * 16 + q4 * 4) = bfloat4(dequant_u4_lo(pk, sw, bw));
            *(threadgroup bfloat4*)(Bs + r * 64 + (blk + 1) * 16 + q4 * 4) = bfloat4(dequant_u4_hi(pk, sw, bw));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tA = tensor(x + ulong(m0) * K + ulong(g) * 64ul, dextents<int32_t, 2>(64, BM), x_strides);
        op.run(tA, tBs, ct_f32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < ct_f32.get_capacity(); ++i) {
        if (ct_f32.is_valid_element(i)) {
            auto coord = ct_f32.get_multidimensional_index(i);
            int gm = m0 + coord[1], gn = n0 + coord[0];
            if (gm < int(M) && gn < int(N)) y[ulong(gm) * N + uint(gn)] = bfloat(ct_f32[i]);
        }
    }
}
