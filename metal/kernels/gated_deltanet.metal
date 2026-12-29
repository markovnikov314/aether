#include "common.metal"

using namespace metal;
using namespace aether;

// ============================================================================
// Track 5: Gated DeltaNet + Snapshot-Free TreeWY Speculative Tree Verification
//   Powers BOTH Qwen3.8-27B (48/64 layers) AND Qwen4-35B-A3B (30/40 layers)!
//
// Exact Gated DeltaNet recurrence per V-head h (d_k = 128, d_v = 128, FP32 state):
//   gamma_t = exp(g_t)
//   S_t = gamma_t * S_{t-1} + beta_t * k_t * (v_t - gamma_t * S_{t-1}^T k_t)^T
//   o_t = S_t^T q_t
//
// TreeWY Exact Zero-Snapshot Theorem (for arbitrary branching tree of M <= 16 nodes):
//   Let anc(i) be the root-to-i ancestor chain, Gamma_i = exp(sum_{u in anc(i)} g_u),
//   Gamma_{i|j} = Gamma_i / Gamma_j. Then with ZERO copies of S_0:
//     P_K[i] = S_0^T k_i,   P_Q[i] = S_0^T q_i           (1 read-only pass over S_0!)
//     u_i = beta_i * (v_i - Gamma_i * P_K[i] - sum_{j < i} Gamma_{i|j} (k_j^T k_i) u_j)
//     o_i = Gamma_i * P_Q[i] + sum_{j <= i} Gamma_{i|j} (k_j^T q_i) u_j
//   After tree verification picks accepted path c_1..c_L:
//     S_new = Gamma_{c_L} * S_0 + sum_{r=1..L} Gamma_{c_L|c_r} * k_{c_r} * u_{c_r}^T
// ============================================================================

struct GdnParams {
    uint num_k_heads; // e.g., 16
    uint num_v_heads; // e.g., 32 (grouped 2 V-heads per K-head)
    uint dk;          // 128
    uint dv;          // 128
    uint M;           // number of tree nodes (1..16)
    uint accept_len;  // number of accepted nodes on commit path (1..16)
};

// M=1 Fused Gated DeltaNet Step: 1 TG per V-head, 128 threads (each thread owns 1 d_v column!)
kernel void gdn_step_m1_f32(
    device float*       state [[buffer(0)]], // [num_v_heads, dk, dv] row-major (dk=128, dv=128)
    device const float* q     [[buffer(1)]], // [num_k_heads, dk]
    device const float* k     [[buffer(2)]], // [num_k_heads, dk]
    device const float* v     [[buffer(3)]], // [num_v_heads, dv]
    device const float* g_log [[buffer(4)]], // [num_v_heads] (log decay <= 0)
    device const float* beta  [[buffer(5)]], // [num_v_heads] (0..1)
    device float*       out   [[buffer(6)]], // [num_v_heads, dv]
    constant GdnParams& p     [[buffer(7)]],
    uint hv  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) // 0..127 -> dv column!
{
    if (hv >= p.num_v_heads || tid >= 128) return;
    uint hk = hv * p.num_k_heads / p.num_v_heads;

    threadgroup float ks[128];
    threadgroup float qs[128];
    ks[tid] = k[hk * 128 + tid];
    qs[tid] = q[hk * 128 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float gamma = exp(g_log[hv]);
    float bt    = beta[hv];
    float v_col = v[hv * 128 + tid];

    device float* S = state + ulong(hv) * 128ul * 128ul + tid;

    // Pass 1: dot(S[:, tid], k)
    float sk = 0.0f;
    #pragma unroll 8
    for (uint i = 0; i < 128; ++i) {
        sk = fma(S[i * 128], ks[i], sk);
    }

    float u_col = bt * (v_col - gamma * sk);

    // Pass 2: update S[:, tid] in-place AND compute output dot(S_new[:, tid], q) simultaneously!
    float o_col = 0.0f;
    #pragma unroll 8
    for (uint i = 0; i < 128; ++i) {
        float s_new = fma(gamma, S[i * 128], ks[i] * u_col);
        S[i * 128] = s_new;
        o_col = fma(s_new, qs[i], o_col);
    }
    out[hv * 128 + tid] = o_col;
}

// Snapshot-Free TreeWY Speculative Tree Verification (M <= 16 arbitrary branching tree!)
// Reads S_0 ONCE (NEVER modifies S_0!), outputs BOTH exact o[M, hv, 128] AND pseudo-values u[M, hv, 128]
// so commit_path does a single rank-L update without recomputing anything!
kernel void gdn_tree_wy_verify_f32(
    device const float* state0   [[buffer(0)]], // [num_v_heads, 128, 128] READ-ONLY!
    device const float* q        [[buffer(1)]], // [M, num_k_heads, 128]
    device const float* k        [[buffer(2)]], // [M, num_k_heads, 128]
    device const float* v        [[buffer(3)]], // [M, num_v_heads, 128]
    device const float* g_log    [[buffer(4)]], // [M, num_v_heads]
    device const float* beta     [[buffer(5)]], // [M, num_v_heads]
    device const int*   parent   [[buffer(6)]], // [M] topological parent index (-1 for root; parent[i] < i)
    device float*       out      [[buffer(7)]], // [M, num_v_heads, 128]
    device float*       u_out    [[buffer(8)]], // [M, num_v_heads, 128] (saved for O(1) commit!)
    constant GdnParams& p        [[buffer(9)]],
    uint hv  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])   // 0..127 -> dv column!
{
    if (hv >= p.num_v_heads || tid >= 128) return;
    uint M = p.M; // <= 16
    uint hk = hv * p.num_k_heads / p.num_v_heads;

    // Shared memory: K_all[16][128] (8 KB) + Q_all[16][128] (8 KB) + anc/decay metadata (<2 KB) = ~18 KB < 32 KB!
    threadgroup float K_all[16][128];
    threadgroup float Q_all[16][128];
    threadgroup float log_G[16];
    threadgroup uint  anc_mask[16]; // bitmask of j <= i on path from root to i
    threadgroup float kk_mat[16][16];
    threadgroup float kq_mat[16][16];

    for (uint m = 0; m < M; ++m) {
        K_all[m][tid] = k[(m * p.num_k_heads + hk) * 128 + tid];
        Q_all[m][tid] = q[(m * p.num_k_heads + hk) * 128 + tid];
    }

    if (tid == 0) {
        for (uint m = 0; m < M; ++m) {
            int par = parent[m];
            float gm = g_log[m * p.num_v_heads + hv];
            if (par < 0) {
                log_G[m] = gm;
                anc_mask[m] = (1u << m);
            } else {
                log_G[m] = log_G[par] + gm;
                anc_mask[m] = anc_mask[par] | (1u << m);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute 16x16 Gram dot products kk[i][j] = k_j^T k_i and kq[i][j] = k_j^T q_i (parallel across 128 threads!)
    // Threads 0..127 handle pairs (i, j) via 2 iterations (256 pairs / 128 = 2!)
    for (uint pair = tid; pair < M * M; pair += 128) {
        uint i = pair / M;
        uint j = pair % M;
        if ((anc_mask[i] >> j) & 1u) {
            float dkk = 0.0f, dkq = 0.0f;
            #pragma unroll 8
            for (uint d = 0; d < 128; ++d) {
                float kj = K_all[j][d];
                dkk = fma(kj, K_all[i][d], dkk);
                dkq = fma(kj, Q_all[i][d], dkq);
            }
            float rel_g = exp(log_G[i] - log_G[j]);
            kk_mat[i][j] = rel_g * dkk;
            kq_mat[i][j] = rel_g * dkq;
        } else {
            kk_mat[i][j] = 0.0f;
            kq_mat[i][j] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // SINGLE read-only streaming pass over S_0[:, tid] computing P_K[0..M-1] and P_Q[0..M-1] in registers!
    float pk[16], pq[16];
    for (uint m = 0; m < M; ++m) { pk[m] = 0.0f; pq[m] = 0.0f; }

    device const float* S0 = state0 + ulong(hv) * 128ul * 128ul + tid;
    for (uint d = 0; d < 128; ++d) {
        float s_val = S0[d * 128];
        for (uint m = 0; m < M; ++m) {
            pk[m] = fma(s_val, K_all[m][d], pk[m]);
            pq[m] = fma(s_val, Q_all[m][d], pq[m]);
        }
    }

    // Exact topological WY triangular solve in registers (ZERO snapshots!)
    float u_reg[16];
    for (uint i = 0; i < M; ++i) {
        float Gi = exp(log_G[i]);
        float bt = beta[i * p.num_v_heads + hv];
        float vi = v[(i * p.num_v_heads + hv) * 128 + tid];

        float prev_k = Gi * pk[i];
        uint mask_strict = anc_mask[i] & ~(1u << i);
        for (uint j = 0; j < i; ++j) {
            if ((mask_strict >> j) & 1u) {
                prev_k = fma(kk_mat[i][j], u_reg[j], prev_k);
            }
        }
        float ui = bt * (vi - prev_k);
        u_reg[i] = ui;
        u_out[(i * p.num_v_heads + hv) * 128 + tid] = ui;

        float oi = Gi * pq[i];
        uint mask_incl = anc_mask[i];
        for (uint j = 0; j <= i; ++j) {
            if ((mask_incl >> j) & 1u) {
                oi = fma(kq_mat[i][j], u_reg[j], oi);
            }
        }
        out[(i * p.num_v_heads + hv) * 128 + tid] = oi;
    }
}

// O(1) Single-Pass Rank-L Commit of Accepted Root-to-Leaf Path into S_0!
kernel void gdn_commit_path_f32(
    device float*       state        [[buffer(0)]], // [num_v_heads, 128, 128] updated IN-PLACE!
    device const float* k            [[buffer(1)]], // [M, num_k_heads, 128]
    device const float* u_saved      [[buffer(2)]], // [M, num_v_heads, 128] from TreeWY verify
    device const float* g_log        [[buffer(3)]], // [M, num_v_heads]
    device const int*   accept_nodes [[buffer(4)]], // [accept_len] node indices along winning path (root -> leaf)
    constant GdnParams& p            [[buffer(5)]],
    uint hv  [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (hv >= p.num_v_heads || tid >= 128) return;
    uint L = p.accept_len;
    if (L == 0) return;
    uint hk = hv * p.num_k_heads / p.num_v_heads;

    threadgroup float K_path[16][128];
    threadgroup float rel_decay[16];
    threadgroup float total_decay;

    if (tid == 0) {
        float suffix_log = 0.0f;
        for (int r = int(L) - 1; r >= 0; --r) {
            int nid = accept_nodes[r];
            rel_decay[r] = exp(suffix_log);
            suffix_log += g_log[nid * p.num_v_heads + hv];
        }
        total_decay = exp(suffix_log);
    }
    for (uint r = 0; r < L; ++r) {
        int nid = accept_nodes[r];
        K_path[r][tid] = k[(nid * p.num_k_heads + hk) * 128 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float u_col[16];
    for (uint r = 0; r < L; ++r) {
        int nid = accept_nodes[r];
        u_col[r] = rel_decay[r] * u_saved[(nid * p.num_v_heads + hv) * 128 + tid];
    }

    float g_tot = total_decay;
    device float* S = state + ulong(hv) * 128ul * 128ul + tid;
    for (uint d = 0; d < 128; ++d) {
        float acc = g_tot * S[d * 128];
        for (uint r = 0; r < L; ++r) {
            acc = fma(K_path[r][d], u_col[r], acc);
        }
        S[d * 128] = acc;
    }
}
