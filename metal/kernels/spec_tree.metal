#include "common.metal"

using namespace metal;
using namespace aether;

// ============================================================================
// DFlash-2 Dynamic Convolution + Low-Rank Candidate Selector +
// Filtration-Safe 16-Node GPU Speculative Tree Builder & Verifier!
// ============================================================================

struct DFlashConvParams {
    uint L;           // block length (e.g., 16)
    uint H;           // hidden_size (6656)
    uint group_size;  // 16
    uint kernel_size; // 2
    uint set_idx;     // 0 = prepare, 1 = finish
    uint add_res;     // 1 => fuse residual add: out[gid] = bfloat(float(acc) + float(res[gid]))!
};

kernel void dflash2_grouped_conv_bf16(
    device const bfloat* x    [[buffer(0)]], // [L, H]
    device const bfloat* dyn  [[buffer(1)]], // [L, 2, KS, G]
    device const bfloat* base [[buffer(2)]], // [2, KS, H]
    device bfloat*       out  [[buffer(3)]], // [L, H]
    constant DFlashConvParams& p [[buffer(4)]],
    device const bfloat* res  [[buffer(5)]], // optional residual when add_res == 1
    uint gid [[thread_position_in_grid]])
{
    uint total = p.L * p.H;
    if (gid >= total) return;
    uint c = gid % p.H;
    uint t = gid / p.H;
    uint G = p.H / p.group_size;
    uint g = c / p.group_size;

    bfloat acc = bfloat(0.0f);
    for (uint o = 0; o < p.kernel_size; ++o) {
        bfloat xv = (t >= o) ? x[gid - o * p.H] : bfloat(0.0f);
        bfloat k  = bfloat(float(base[(p.set_idx * p.kernel_size + o) * p.H + c])
                         + float(dyn[((t * 2 + p.set_idx) * p.kernel_size + o) * G + g]));
        bfloat prod = bfloat(float(k) * float(xv));
        acc = bfloat(float(acc) + float(prod));
    }
    if (p.add_res) {
        acc = bfloat(float(acc) + float(res[gid]));
    }
    out[gid] = acc;
}

// ============================================================================
// Fast GPU Top-16 Candidate Extractor over [P, vocab] BF16 Logits
//   Stage 1: 64 threadgroups per row extract local top-16 -> partial[P, 64, 16]
//   Stage 2: 1 threadgroup per row merges 64*16 = 1024 -> final top-16[P, 16]!
// ============================================================================
struct TopK16Params {
    uint P;        // proposal positions (e.g., 15)
    uint vocab;    // active vocab rows (full 202048 or DraftVocabulary subset!)
    uint chunks;   // 64
    float multiplier;
    float softcap; // <= 0 disables softcap
    uint use_vocab_map; // 1 => remap winning local index through vocab_map[idx]!
};

kernel void dflash2_topk16_stage1(
    device const bfloat* logits    [[buffer(0)]], // [P, vocab]
    device int*          part_ids  [[buffer(1)]], // [P, chunks, 16]
    device float*        part_vals [[buffer(2)]], // [P, chunks, 16]
    constant TopK16Params& p       [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    uint chunk = tgid.x;
    uint row   = tgid.y;
    if (chunk >= p.chunks || row >= p.P) return;

    uint per_chunk = (p.vocab + p.chunks - 1) / p.chunks;
    uint beg = chunk * per_chunk;
    uint end = min(beg + per_chunk, p.vocab);

    device const bfloat* lr = logits + ulong(row) * p.vocab;

    // 100% EXACT top-16 extraction: track thread-local top-4 in registers + exact fallback refill
    // if a single lane ever supplies >= 4 winners (guaranteed 0 dropped candidates, ~0 extra latency!).
    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int   ti[4] = {-1, -1, -1, -1};
    uint  cnt_in_lane = 0u;
    for (uint i = beg + tid; i < end; i += 256) {
        cnt_in_lane++;
        float v = float(lr[i]) * p.multiplier;
        if (p.softcap > 0.0f) v = softcap_f32(v, p.softcap);
        int idx = int(i);
        if (v > tv[3] || (v == tv[3] && idx < ti[3])) {
            tv[3] = v; ti[3] = idx;
            if (tv[3] > tv[2] || (tv[3] == tv[2] && ti[3] < ti[2])) {
                float fv = tv[2]; tv[2] = tv[3]; tv[3] = fv;
                int   fi = ti[2]; ti[2] = ti[3]; ti[3] = fi;
                if (tv[2] > tv[1] || (tv[2] == tv[1] && ti[2] < ti[1])) {
                    fv = tv[1]; tv[1] = tv[2]; tv[2] = fv;
                    fi = ti[1]; ti[1] = ti[2]; ti[2] = fi;
                    if (tv[1] > tv[0] || (tv[1] == tv[0] && ti[1] < ti[0])) {
                        fv = tv[0]; tv[0] = tv[1]; tv[1] = fv;
                        fi = ti[0]; ti[0] = ti[1]; ti[1] = fi;
                    }
                }
            }
        }
    }

    threadgroup float sv[8];
    threadgroup int   si[8];
    threadgroup int   ti_win;
    int popped_ids[16];
    int n_popped = 0;

    ulong out_base = (ulong(row) * p.chunks + chunk) * 16ul;

    // Iteratively extract 100% exact global top-16 inside this chunk!
    for (int k = 0; k < 16; ++k) {
        float wmax = simd_max(tv[0]);
        int   widx = simd_min((tv[0] == wmax && ti[0] >= 0) ? ti[0] : int(p.vocab));
        if (lane == 0) { sv[sg] = wmax; si[sg] = widx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float cv = (lane < 8) ? sv[lane] : -INFINITY;
            int   ci = (lane < 8) ? si[lane] : int(p.vocab);
            float gm = simd_max(cv);
            int   gi = simd_min((cv == gm && ci < int(p.vocab)) ? ci : int(p.vocab));
            if (lane == 0) {
                ti_win = (gm > -INFINITY && gi < int(p.vocab)) ? gi : -1;
                part_vals[out_base + k] = gm;
                part_ids[out_base + k]  = ti_win;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ti[0] >= 0 && ti[0] == ti_win) {
            popped_ids[n_popped++] = ti[0];
            tv[0] = tv[1]; ti[0] = ti[1];
            tv[1] = tv[2]; ti[1] = ti[2];
            tv[2] = tv[3]; ti[2] = ti[3];
            tv[3] = -INFINITY; ti[3] = -1;
            // Exact fallback: if all 4 cached slots were consumed and lane has more elements, refill!
            if (ti[0] < 0 && uint(n_popped) < cnt_in_lane) {
                float bv = -INFINITY; int bi = -1;
                for (uint i = beg + tid; i < end; i += 256) {
                    int idx = int(i);
                    bool skip = false;
                    for (int p0 = 0; p0 < n_popped; ++p0) {
                        if (popped_ids[p0] == idx) { skip = true; break; }
                    }
                    if (skip) continue;
                    float v = float(lr[i]) * p.multiplier;
                    if (p.softcap > 0.0f) v = softcap_f32(v, p.softcap);
                    if (v > bv || (v == bv && (bi < 0 || idx < bi))) { bv = v; bi = idx; }
                }
                tv[0] = bv; ti[0] = bi;
            }
        }
    }
}

kernel void dflash2_topk16_stage2(
    device const int*   part_ids  [[buffer(0)]], // [P, chunks, 16]
    device const float* part_vals [[buffer(1)]], // [P, chunks, 16]
    device int*         cand_ids  [[buffer(2)]], // [P, 16]
    device float*       cand_vals [[buffer(3)]], // [P, 16]
    constant TopK16Params& p      [[buffer(4)]],
    device const int*   vocab_map [[buffer(5)]], // optional global token ID map when use_vocab_map == 1
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid;
    if (row >= p.P) return;

    uint total = p.chunks * 16; // 1024 -> 256 threads x 4 elements each
    ulong in_base = ulong(row) * total;

    float v[4];
    int   id[4];
    #pragma unroll
    for (uint j = 0; j < 4; ++j) {
        uint idx = tid + j * 256;
        if (idx < total) {
            v[j]  = part_vals[in_base + idx];
            id[j] = part_ids[in_base + idx];
        } else {
            v[j]  = -INFINITY;
            id[j] = -1;
        }
    }

    threadgroup float sv[8];
    threadgroup int   si[8];
    threadgroup int   win_id;

    for (int k = 0; k < 16; ++k) {
        float lv = v[0]; int li = id[0];
        #pragma unroll
        for (int j = 1; j < 4; ++j) {
            if (v[j] > lv || (v[j] == lv && id[j] >= 0 && (li < 0 || id[j] < li))) {
                lv = v[j]; li = id[j];
            }
        }
        float wmax = simd_max(lv);
        int   widx = simd_min((lv == wmax && li >= 0) ? li : int(p.vocab));
        if (lane == 0) { sv[sg] = wmax; si[sg] = widx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float cv = (lane < 8) ? sv[lane] : -INFINITY;
            int   ci = (lane < 8) ? si[lane] : int(p.vocab);
            float gm = simd_max(cv);
            int   gi = simd_min((cv == gm) ? ci : int(p.vocab));
            if (lane == 0) {
                win_id = (gm > -INFINITY) ? gi : -1;
                cand_vals[row * 16 + k] = gm;
                cand_ids[row * 16 + k]  = (win_id >= 0 && p.use_vocab_map) ? vocab_map[win_id] : win_id;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (id[j] == win_id) { v[j] = -INFINITY; id[j] = -1; }
        }
    }
}

// ============================================================================
// DFlash-2 Fused Low-Rank Codebook Candidate Selector (16 simdgroups = 512 threads)
//   Exact match to omlx_dflash2_select!
// ============================================================================
struct SelectParams {
    uint  P;            // 15
    uint  R;            // 256 (selector_rank)
    float temp;
    float top_p;
    int   top_k;
    float min_p;
    float post_softcap;
    int   anchor;
};

kernel void dflash2_candidate_select(
    device const int*    cand     [[buffer(0)]], // [P, 16]
    device const float*  unary    [[buffer(1)]], // [P, 16]
    device const bfloat* proj     [[buffer(2)]], // [P, R]
    device const bfloat* pcb      [[buffer(3)]], // [vocab, R] predecessor_codebook
    device const bfloat* scb      [[buffer(4)]], // [vocab, R] successor_codebook
    device const float*  uniforms [[buffer(5)]], // [P]
    device int*          tokens   [[buffer(6)]], // [P]
    device float*        logq     [[buffer(7)]], // [P, 16]
    device float*        conf     [[buffer(8)]], // [P]
    constant SelectParams& p      [[buffer(9)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int C = 16;
    threadgroup float scores[C];
    threadgroup int pred_tg;

    if (sg == 0 && lane == 0) pred_tg = p.anchor;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pos = 0; pos < p.P; ++pos) {
        int pred = pred_tg;
        int cid  = cand[pos * C + sg];
        device const bfloat* pc = pcb  + ulong(max(pred, 0)) * p.R;
        device const bfloat* sc = scb  + ulong(max(cid, 0))  * p.R;
        device const bfloat* pj = proj + ulong(pos)          * p.R;

        float acc = 0.0f;
        if (cid >= 0) {
            for (uint d = lane; d < p.R; d += 32) {
                acc += float(pc[d]) * float(pj[d]) * float(sc[d]);
            }
        }
        acc = simd_sum(acc);
        if (lane == 0) {
            float s = (cid >= 0) ? (unary[pos * C + sg] + acc) : -INFINITY;
            if (p.post_softcap > 0.0f && isfinite(s)) s = softcap_f32(s, p.post_softcap);
            scores[sg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0) {
            bool live = int(lane) < C && isfinite(scores[lane]);
            float s = live ? scores[lane] : -INFINITY;
            float m = simd_max(s);
            int pick = 0;
            float q = -INFINITY;
            float sure = 0.0f;
            if (p.temp <= 0.0f) {
                pick = simd_min((live && s == m) ? int(lane) : C);
                float z = simd_sum(live ? exp(s - m) : 0.0f);
                sure = (z > 0.0f) ? (1.0f / z) : 0.0f;
                q = live ? (s - m - log(z)) : -INFINITY;
            } else {
                float lp = s - m - log(simd_sum(live ? exp(s - m) : 0.0f));
                if (!live) lp = -INFINITY;
                if (p.top_k > 0 && p.top_k < C) {
                    int greater = 0;
                    for (int j = 0; j < C; ++j)
                        greater += (simd_shuffle(lp, ushort(j)) > lp) ? 1 : 0;
                    if (greater >= p.top_k) lp = -INFINITY;
                }
                if (p.top_p > 0.0f && p.top_p < 1.0f) {
                    float prefix = 0.0f;
                    for (int j = 0; j < C; ++j) {
                        float o = simd_shuffle(lp, ushort(j));
                        if (o > lp || (o == lp && j < int(lane))) prefix += exp(o);
                    }
                    if (!(prefix < p.top_p)) lp = -INFINITY;
                }
                if (p.min_p > 0.0f) {
                    float floor_v = simd_max(lp) + log(p.min_p);
                    if (lp < floor_v) lp = -INFINITY;
                }
                float scaled = lp / p.temp;
                float sm = simd_max(scaled);
                float e = (scaled == -INFINITY) ? 0.0f : exp(scaled - sm);
                float total = simd_sum(e);
                q = (scaled == -INFINITY) ? -INFINITY : (scaled - sm - log(total));
                sure = (total > 0.0f) ? (1.0f / total) : 0.0f;
                float cdf = simd_prefix_inclusive_sum(e) / max(total, 1e-12f);
                float u = uniforms[pos];
                int first = simd_min((e > 0.0f && cdf > u) ? int(lane) : C);
                int last  = simd_max((e > 0.0f) ? int(lane) : -1);
                pick = (first < C) ? first : max(last, 0);
            }
            if (int(lane) < C) logq[pos * C + lane] = q;
            if (lane == 0) {
                int tok = cand[pos * C + pick];
                tokens[pos] = tok;
                conf[pos]   = sure;
                pred_tg     = tok;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 5 us GPU Filtration-Safe 16-Node Speculative Tree Builder!
//   Outputs: tree_tokens[16], tree_parents[16], tree_depths[16],
//            tree_anc_bits[16] (packed 16-bit ancestor masks for FA-M6!), tree_chain_len[1]
// ============================================================================
struct BuildTreeParams {
    int  anchor;
    int  L;           // proposal count (<= 15)
    int  min_chain;   // e.g. 8
    uint stochastic;  // 0 = greedy (p_main), 1 = filtration-safe stochastic (p_max)
};

kernel void spec_build_tree_16(
    device const int*   drafts         [[buffer(0)]], // [L]
    device const int*   cand_ids       [[buffer(1)]], // [L, 16]
    device const float* cand_logq      [[buffer(2)]], // [L, 16]
    device int*         tree_tokens    [[buffer(3)]], // [16]
    device int*         tree_parents   [[buffer(4)]], // [16]
    device int*         tree_depths    [[buffer(5)]], // [16]
    device uint*        tree_anc_bits  [[buffer(6)]], // [16] bitmask for FA-M6!
    device int*         tree_chain_len [[buffer(7)]], // [1]
    constant BuildTreeParams& bp       [[buffer(8)]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (lane != 0) return;

    constexpr int MAX_N = 16;
    constexpr int MAX_D = 15;
    constexpr int K = 16;
    constexpr int MAX_SIB = 10;

    int L = clamp(bp.L, 1, MAX_D);
    float p_main[MAX_D];
    float p_max[MAX_D];
    float reach[MAX_D];
    int   sib_tok[MAX_D][MAX_SIB];
    float sib_prob[MAX_D][MAX_SIB];
    int   sib_cnt[MAX_D];

    for (int pos = 0; pos < L; ++pos) {
        int d_tok = drafts[pos];
        float mp = -1.0f, rmax = -1.0f;
        int cnt = 0;
        for (int c = 0; c < K; ++c) {
            int cid = cand_ids[pos * K + c];
            float lq = cand_logq[pos * K + c];
            float prob = (lq > -30.0f && isfinite(lq)) ? exp(lq) : 0.0f;
            if (cid >= 0 && prob > rmax) rmax = prob;
            if (cid == d_tok) {
                if (prob > mp) mp = prob;
                continue;
            }
            if (cid < 0) continue;
            int dup = -1;
            for (int j = 0; j < cnt; ++j) if (sib_tok[pos][j] == cid) { dup = j; break; }
            if (dup >= 0) {
                if (prob > sib_prob[pos][dup]) {
                    sib_prob[pos][dup] = prob;
                    while (dup > 0 && sib_prob[pos][dup] > sib_prob[pos][dup - 1]) {
                        int tt = sib_tok[pos][dup]; sib_tok[pos][dup] = sib_tok[pos][dup - 1]; sib_tok[pos][dup - 1] = tt;
                        float tp = sib_prob[pos][dup]; sib_prob[pos][dup] = sib_prob[pos][dup - 1]; sib_prob[pos][dup - 1] = tp;
                        dup--;
                    }
                }
                continue;
            }
            if (cnt < MAX_SIB) {
                int k = cnt++;
                while (k > 0 && prob > sib_prob[pos][k - 1]) {
                    sib_tok[pos][k] = sib_tok[pos][k - 1];
                    sib_prob[pos][k] = sib_prob[pos][k - 1];
                    k--;
                }
                sib_tok[pos][k] = cid;
                sib_prob[pos][k] = prob;
            } else if (prob > sib_prob[pos][MAX_SIB - 1]) {
                int k = MAX_SIB - 1;
                while (k > 0 && prob > sib_prob[pos][k - 1]) {
                    sib_tok[pos][k] = sib_tok[pos][k - 1];
                    sib_prob[pos][k] = sib_prob[pos][k - 1];
                    k--;
                }
                sib_tok[pos][k] = cid;
                sib_prob[pos][k] = prob;
            }
        }
        p_main[pos] = min(0.99f, mp >= 0.0f ? mp : 0.5f);
        p_max[pos]  = min(0.99f, rmax >= 0.0f ? rmax : 0.5f);
        sib_cnt[pos] = cnt;
    }

    reach[0] = 1.0f;
    for (int pos = 1; pos < L; ++pos) {
        reach[pos] = reach[pos - 1] * (bp.stochastic ? p_max[pos - 1] : p_main[pos - 1]);
    }

    int C = min(L, clamp(bp.min_chain, 1, MAX_D));
    int budget = MAX_D - C;
    int next_p = C;
    int sib_ptr[MAX_D];
    for (int pos = 0; pos < L; ++pos) sib_ptr[pos] = 0;

    int out_sib_parent[MAX_D];
    int out_sib_tok[MAX_D];
    int n_sib = 0;

    while (budget > 0) {
        float chain_gain = (next_p < L)
            ? (reach[next_p] * (bp.stochastic ? p_max[next_p] : p_main[next_p]) * 1.5f)
            : -1.0f;
        int best_p = -1;
        float best_g = -1.0f;
        for (int pos = 0; pos < C; ++pos) {
            int idx = sib_ptr[pos];
            if (idx < sib_cnt[pos]) {
                float g = reach[pos] * sib_prob[pos][idx];
                if (g > best_g) { best_g = g; best_p = pos; }
            }
        }
        if (next_p < L && (best_g < 0.05f || chain_gain >= best_g)) {
            C++; next_p++; budget--;
        } else if (best_p >= 0) {
            out_sib_parent[n_sib] = best_p;
            out_sib_tok[n_sib]    = sib_tok[best_p][sib_ptr[best_p]];
            sib_ptr[best_p]++;
            n_sib++;
            budget--;
        } else if (next_p < L) {
            C++; next_p++; budget--;
        } else {
            break;
        }
    }

    tree_chain_len[0] = C;
    tree_tokens[0]    = bp.anchor;
    tree_parents[0]   = -1;
    tree_depths[0]    = 0;
    for (int i = 1; i <= C; ++i) {
        tree_tokens[i]  = drafts[i - 1];
        tree_parents[i] = i - 1;
        tree_depths[i]  = i;
    }
    for (int s = 0; s < n_sib; ++s) {
        int u = C + 1 + s;
        int par = out_sib_parent[s];
        tree_tokens[u]  = out_sib_tok[s];
        tree_parents[u] = par;
        tree_depths[u]  = par + 1;
    }
    for (int u = C + 1 + n_sib; u < MAX_N; ++u) {
        tree_tokens[u]  = 0;
        tree_parents[u] = -2;
        tree_depths[u]  = 1;
    }
    for (int u = 0; u < MAX_N; ++u) {
        int par = tree_parents[u];
        uint bits = 0u;
        for (int v = 0; v < MAX_N; ++v) {
            bool vis;
            if (u <= C)        vis = (v <= u);
            else if (par >= 0) vis = (v <= par) || (v == u);
            else               vis = (v == 0)   || (v == u);
            if (vis) bits |= (1u << v);
        }
        tree_anc_bits[u] = bits;
    }
}

// ============================================================================
// ~24 us Zero-Cost Codebook Multi-Hop GPU Speculative Tree Builder (M = 16 or 32!)
//   512 threads (16 simdgroups): queries DFlash-2's already-computed
//   (unary, proj, pcb, scb) to grow best-first 2-hop / 3-hop / N-hop conditioned
//   sibling chains with ZERO extra transformer layers & ZERO extra lm_head passes!
//   100% filtration-safe for stochastic sampling (temp > 0): every branch node's
//   first attached child is drawn from its exact conditioned q_u using an
//   independent branch uniform, and reach uses p_max so realized draws never leak!
// ============================================================================
struct BuildMultiHopParams {
    int   anchor;
    int   L;            // proposal count (15)
    int   max_nodes;    // 8, 16, 24, or 32
    int   min_chain;    // 1..15 (e.g. 1=unrestricted PASTree, 4, 8, 15)
    uint  R;            // selector_rank (256)
    float temp;
    float top_p;
    int   top_k;
    float min_p;
    float post_softcap;
    float chain_boost;   // 1.0 = pure pairwise expected tokens, 1.5..2.2 = chain preference
    float branch_thresh; // minimum gain to beat chain extension (0.0 for pure PASTree)
};

kernel void spec_build_tree_multihop(
    device const int*    drafts          [[buffer(0)]],  // [L]
    device const int*    cand_ids        [[buffer(1)]],  // [L, 16]
    device const float*  unary           [[buffer(2)]],  // [L, 16]
    device const bfloat* proj            [[buffer(3)]],  // [L, R]
    device const bfloat* pcb             [[buffer(4)]],  // [vocab, R]
    device const bfloat* scb             [[buffer(5)]],  // [vocab, R]
    device const float*  logq_main       [[buffer(6)]],  // [L, 16]
    device const float*  branch_uniforms [[buffer(7)]],  // [32]
    device int*          tree_tokens     [[buffer(8)]],  // [32]
    device int*          tree_parents    [[buffer(9)]],  // [32]
    device int*          tree_depths     [[buffer(10)]], // [32]
    device uint*         tree_anc_bits   [[buffer(11)]], // [32]
    device float*        tree_node_logq  [[buffer(12)]], // [32, 16]
    device int*          tree_meta       [[buffer(13)]], // [2]: [chain_len, num_nodes]
    constant BuildMultiHopParams& bp     [[buffer(14)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int MAX_N = 32;
    constexpr int C = 16;

    threadgroup int   tg_tok[MAX_N];
    threadgroup int   tg_par[MAX_N];
    threadgroup int   tg_dep[MAX_N];
    threadgroup uint  tg_anc[MAX_N];
    threadgroup float tg_reach[MAX_N];
    threadgroup float tg_logq[MAX_N][C];
    threadgroup float tg_pmax[MAX_N];
    threadgroup int   tg_primary[MAX_N];   // candidate index 0..15 for first child of node u
    threadgroup uint  tg_used[MAX_N];      // 16-bit bitmask of already-attached candidates of node u
    threadgroup uchar tg_scored[MAX_N];    // 1 if tg_logq[u] is populated
    threadgroup int   tg_num_nodes;
    threadgroup int   tg_chain_len;
    threadgroup int   tg_chain_tip;        // node index of current main-chain tip!
    threadgroup int   tg_score_node;       // >= 0 => all 16 simdgroups score this newly added branch node!
    threadgroup float tg_scores[C];

    int L = clamp(bp.L, 1, 15);
    int max_n = clamp(bp.max_nodes, 2, MAX_N);
    bool stoch = (bp.temp > 0.0f);

    // 1. Initialize root + initial main chain [0..C_init]
    if (sg == 0 && lane == 0) {
        int c_init = min(L, clamp(bp.min_chain, 1, min(L, max_n - 1)));
        for (int u = 0; u < MAX_N; ++u) {
            tg_tok[u] = 0;
            tg_par[u] = -2;
            tg_dep[u] = 1;
            tg_anc[u] = 0u;
            tg_reach[u] = 0.0f;
            tg_pmax[u] = 0.0f;
            tg_primary[u] = -1;
            tg_used[u] = 0u;
            tg_scored[u] = 0;
            for (int k = 0; k < C; ++k) tg_logq[u][k] = -INFINITY;
        }

        tg_tok[0] = bp.anchor;
        tg_par[0] = -1;
        tg_dep[0] = 0;
        tg_anc[0] = 1u;
        tg_reach[0] = 1.0f;

        // Populate main-chain logq for nodes 0..=c_init (dep = 0..c_init)
        for (int pos = 0; pos < L; ++pos) {
            if (pos <= c_init) {
                float mp = -1.0f, rmax = -1.0f;
                int p_idx = -1;
                int d_tok = drafts[pos];
                for (int k = 0; k < C; ++k) {
                    float lq = logq_main[pos * C + k];
                    tg_logq[pos][k] = lq;
                    int cid = cand_ids[pos * C + k];
                    float pr = (lq > -30.0f && isfinite(lq)) ? exp(lq) : 0.0f;
                    if (cid >= 0 && pr > rmax) rmax = pr;
                    if (cid == d_tok && p_idx < 0) { p_idx = k; mp = pr; }
                }
                tg_pmax[pos] = min(0.99f, rmax >= 0.0f ? rmax : 0.5f);
                tg_primary[pos] = p_idx;
                tg_scored[pos] = 1;
                if (pos < c_init) {
                    int child = pos + 1;
                    tg_tok[child] = d_tok;
                    tg_par[child] = pos;
                    tg_dep[child] = child;
                    tg_anc[child] = tg_anc[pos] | (1u << child);
                    float step_p = stoch ? tg_pmax[pos] : min(0.99f, mp >= 0.0f ? mp : 0.5f);
                    tg_reach[child] = tg_reach[pos] * step_p;
                    if (p_idx >= 0) tg_used[pos] |= (1u << p_idx);
                }
            }
        }
        tg_chain_len = c_init;
        tg_chain_tip = c_init;
        tg_num_nodes = c_init + 1;
        tg_score_node = -1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Best-First Multi-Hop Tree Expansion Loop (up to max_n - (c_init + 1) iterations)
    for (int iter = 0; iter < MAX_N; ++iter) {
        if (sg == 0 && lane == 0) {
            tg_score_node = -1;
            if (tg_num_nodes < max_n) {
                int best_par = -1;
                int best_cand = -1;
                float best_gain = -1.0f;
                bool best_is_chain_ext = false;

                // Option A: Extend main chain from tg_chain_tip (when tg_chain_len < L, e.g. M=16!)
                if (tg_chain_len < L && tg_scored[tg_chain_tip]) {
                    int tip = tg_chain_tip;
                    int p_idx = tg_primary[tip];
                    if (p_idx < 0 || !((tg_used[tip] >> p_idx) & 1u)) {
                        float sp = stoch ? tg_pmax[tip]
                            : ((p_idx >= 0 && isfinite(tg_logq[tip][p_idx])) ? min(0.99f, exp(tg_logq[tip][p_idx])) : 0.5f);
                        best_par = tip;
                        best_cand = p_idx;
                        best_gain = tg_reach[tip] * sp * bp.chain_boost;
                        best_is_chain_ext = true;
                    }
                }

                // Option B: Best unused child across ALL existing scored tree nodes (main chain AND branches!)
                for (int u = 0; u < tg_num_nodes; ++u) {
                    int d = tg_dep[u];
                    if (d >= L || !tg_scored[u]) continue;
                    // For stochastic nodes without any child yet, MUST attach tg_primary[u] first!
                    bool must_primary = stoch && (tg_used[u] == 0u) && (tg_primary[u] >= 0);
                    if (must_primary) {
                        if (u == tg_chain_tip && tg_chain_len < L) continue; // handled by Option A!
                        int k = tg_primary[u];
                        if (cand_ids[d * C + k] >= 0) {
                            float g = tg_reach[u] * tg_pmax[u];
                            if (g > best_gain && (!best_is_chain_ext || g >= bp.branch_thresh)) {
                                best_gain = g;
                                best_par = u;
                                best_cand = k;
                                best_is_chain_ext = false;
                            }
                        }
                        continue;
                    }
                    for (int k = 0; k < C; ++k) {
                        if ((tg_used[u] >> k) & 1u) continue;
                        if (u == tg_chain_tip && tg_chain_len < L && k == tg_primary[u]) continue;
                        int cid = cand_ids[d * C + k];
                        if (cid < 0) continue;
                        float lq = tg_logq[u][k];
                        if (!(lq > -20.0f && isfinite(lq))) continue;
                        float pr = exp(lq);
                        float g = tg_reach[u] * pr;
                        if (g > best_gain && (!best_is_chain_ext || g >= bp.branch_thresh)) {
                            best_gain = g;
                            best_par = u;
                            best_cand = k;
                            best_is_chain_ext = false;
                        }
                    }
                }

                if (best_par >= 0) {
                    int new_u = tg_num_nodes;
                    int par_d = tg_dep[best_par];
                    int new_d = par_d + 1;
                    int tok = best_is_chain_ext
                        ? drafts[par_d]
                        : ((best_cand >= 0) ? cand_ids[par_d * C + best_cand] : drafts[par_d]);

                    bool dup = false;
                    for (int e = 0; e < tg_num_nodes; ++e) {
                        if (tg_par[e] == best_par && tg_tok[e] == tok) { dup = true; break; }
                    }
                    bool was_empty = (tg_used[best_par] == 0u);
                    if (best_cand >= 0) tg_used[best_par] |= (1u << best_cand);

                    if (!dup) {
                        tg_tok[new_u] = tok;
                        tg_par[new_u] = best_par;
                        tg_dep[new_u] = new_d;
                        tg_anc[new_u] = tg_anc[best_par] | (1u << new_u);
                        float child_p = (best_cand >= 0 && isfinite(tg_logq[best_par][best_cand]))
                            ? min(0.99f, exp(tg_logq[best_par][best_cand])) : 0.5f;
                        bool used_pmax = stoch && (best_is_chain_ext || was_empty);
                        tg_reach[new_u] = tg_reach[best_par] * (used_pmax ? tg_pmax[best_par] : child_p);
                        tg_num_nodes = new_u + 1;

                        if (best_is_chain_ext) {
                            tg_chain_len = new_d;
                            tg_chain_tip = new_u;
                            if (new_d < L) {
                                // Copy precomputed main-chain logq[new_d] directly (0 codebook ops!)
                                float rmax = -1.0f;
                                int p_idx = -1;
                                int next_d = drafts[new_d];
                                for (int k = 0; k < C; ++k) {
                                    float lq = logq_main[new_d * C + k];
                                    tg_logq[new_u][k] = lq;
                                    int cid = cand_ids[new_d * C + k];
                                    float pr = (lq > -30.0f && isfinite(lq)) ? exp(lq) : 0.0f;
                                    if (cid >= 0 && pr > rmax) rmax = pr;
                                    if (cid == next_d && p_idx < 0) p_idx = k;
                                }
                                tg_pmax[new_u] = min(0.99f, rmax >= 0.0f ? rmax : 0.5f);
                                tg_primary[new_u] = p_idx;
                                tg_scored[new_u] = 1;
                            }
                        } else if (new_d < L && tg_num_nodes < max_n) {
                            // Branch node with room for children -> ask all 16 simdgroups to score it!
                            tg_score_node = new_u;
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int su = tg_score_node;
        if (su >= 0) {
            // ALL 16 simdgroups compute exact conditioned codebook logits for branch node `su`!
            int pos  = tg_dep[su];
            int pred = tg_tok[su];
            int cid  = cand_ids[pos * C + sg];
            device const bfloat* pc = pcb  + ulong(max(pred, 0)) * bp.R;
            device const bfloat* sc = scb  + ulong(max(cid, 0))  * bp.R;
            device const bfloat* pj = proj + ulong(pos)          * bp.R;

            float acc = 0.0f;
            if (cid >= 0) {
                for (uint d = lane; d < bp.R; d += 32) {
                    acc += float(pc[d]) * float(pj[d]) * float(sc[d]);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0) {
                float s = (cid >= 0) ? (unary[pos * C + sg] + acc) : -INFINITY;
                if (bp.post_softcap > 0.0f && isfinite(s)) s = softcap_f32(s, bp.post_softcap);
                tg_scores[sg] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg == 0) {
                bool live = int(lane) < C && isfinite(tg_scores[lane]);
                float s = live ? tg_scores[lane] : -INFINITY;
                float m = simd_max(s);
                float q = -INFINITY;
                int pick = -1;
                float pmax_v = 0.0f;

                if (bp.temp <= 0.0f) {
                    float z = simd_sum(live ? exp(s - m) : 0.0f);
                    q = live ? (s - m - log(z)) : -INFINITY;
                    pick = simd_min((live && s == m) ? int(lane) : C);
                    if (pick >= C) pick = -1;
                    pmax_v = (z > 0.0f) ? (1.0f / z) : 0.0f;
                } else {
                    float lp = s - m - log(simd_sum(live ? exp(s - m) : 0.0f));
                    if (!live) lp = -INFINITY;
                    if (bp.top_k > 0 && bp.top_k < C) {
                        int greater = 0;
                        for (int j = 0; j < C; ++j)
                            greater += (simd_shuffle(lp, ushort(j)) > lp) ? 1 : 0;
                        if (greater >= bp.top_k) lp = -INFINITY;
                    }
                    if (bp.top_p > 0.0f && bp.top_p < 1.0f) {
                        float prefix = 0.0f;
                        for (int j = 0; j < C; ++j) {
                            float o = simd_shuffle(lp, ushort(j));
                            if (o > lp || (o == lp && j < int(lane))) prefix += exp(o);
                        }
                        if (!(prefix < bp.top_p)) lp = -INFINITY;
                    }
                    if (bp.min_p > 0.0f) {
                        float floor_v = simd_max(lp) + log(bp.min_p);
                        if (lp < floor_v) lp = -INFINITY;
                    }
                    float scaled = lp / bp.temp;
                    float sm = simd_max(scaled);
                    float e = (scaled == -INFINITY) ? 0.0f : exp(scaled - sm);
                    float total = simd_sum(e);
                    q = (scaled == -INFINITY) ? -INFINITY : (scaled - sm - log(total));
                    float pr = (total > 0.0f) ? (e / total) : 0.0f;
                    pmax_v = simd_max(pr);
                    float cdf = simd_prefix_inclusive_sum(e) / max(total, 1e-12f);
                    float u_val = branch_uniforms[su];
                    int first = simd_min((e > 0.0f && cdf > u_val) ? int(lane) : C);
                    int last  = simd_max((e > 0.0f) ? int(lane) : -1);
                    pick = (first < C) ? first : last;
                }

                if (int(lane) < C) tg_logq[su][lane] = q;
                if (lane == 0) {
                    tg_pmax[su] = min(0.99f, pmax_v);
                    tg_primary[su] = pick;
                    tg_scored[su] = 1;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tg_num_nodes >= max_n) break;
    }

    // 3. Write outputs in parallel!
    if (sg == 0 && int(lane) < MAX_N) {
        int u = int(lane);
        if (u < tg_num_nodes) {
            tree_tokens[u]   = tg_tok[u];
            tree_parents[u]  = tg_par[u];
            tree_depths[u]   = tg_dep[u];
            tree_anc_bits[u] = tg_anc[u];
        } else {
            tree_tokens[u]   = 0;
            tree_parents[u]  = -2;
            tree_depths[u]   = 1;
            tree_anc_bits[u] = 1u | (1u << u);
        }
        if (u == 0) {
            tree_meta[0] = tg_chain_len;
            tree_meta[1] = tg_num_nodes;
        }
    }
    // All 16 simdgroups write tree_node_logq[32, 16] in 2 coalesced stores!
    if (int(lane) < C) {
        tree_node_logq[sg * C + lane]        = tg_logq[sg][lane];
        tree_node_logq[(sg + 16) * C + lane] = tg_logq[sg + 16][lane];
    }
}
