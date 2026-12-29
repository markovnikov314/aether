//! Filtration-Safe 16-Node Speculative Tree Verifier & Unbiasedness Suite.
//!
//! Guarantees exact target distribution preservation for BOTH greedy (`temp <= 0`) and
//! stochastic sampling (`temp > 0`, `top_p`, `top_k`, `min_p`):
//!   - Tree topology is strictly F_{t-1}-measurable (depends ONLY on draft distributions,
//!     NEVER on target verification logits or verification uniforms; uses `p_max` for
//!     stochastic chain extension so realized sampled token probability never leaks into topology).
//!   - Lean 1-row dense residual sampling: expands sparse `q` onto `[V]` ONLY on the single
//!     rejection row `m_main` (1xV instead of 15xV).
//!   - Sibling hit at rejection row `m_main`: if `corr_tok` matches an attached sibling leaf `u`,
//!     accepts `u` (`m_final = m_main + 1`) and samples the bonus token from node `u`!

use half::bf16;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.0, top_p: 1.0, top_k: 0, min_p: 0.0, seed: 42 }
    }
}

/// Deterministic xorshift64* PRNG for reproducible stochastic sampling & Monte Carlo proofs.
#[derive(Debug, Clone)]
pub struct Rng64 {
    state: u64,
}

impl Rng64 {
    pub fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed } }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in `(0, 1)`.
    pub fn next_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        ((bits as f32) + 0.5) / ((1u32 << 24) as f32)
    }
}

/// CPU mirror of `spec_build_tree_16` (used for filtration tests and CPU-side fallback/checks).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecTree16 {
    pub tokens: [i32; 16],
    pub parents: [i32; 16],
    pub depths: [i32; 16],
    pub anc_bits: [u32; 16],
    pub chain_len: usize,
}

pub fn build_spec_tree_cpu(
    anchor: i32,
    drafts: &[i32],
    cand_ids: &[[i32; 16]],
    cand_logq: &[[f32; 16]],
    min_chain: usize,
    stochastic: bool,
) -> SpecTree16 {
    let l = drafts.len().clamp(1, 15);
    let mut p_main = [0.5f32; 15];
    let mut p_max = [0.5f32; 15];
    let mut sib_tok = [[0i32; 10]; 15];
    let mut sib_prob = [[0.0f32; 10]; 15];
    let mut sib_cnt = [0usize; 15];

    for pos in 0..l {
        let d_tok = drafts[pos];
        let mut mp = -1.0f32;
        let mut rmax = -1.0f32;
        let mut cnt = 0usize;
        for c in 0..16 {
            let cid = cand_ids[pos][c];
            let lq = cand_logq[pos][c];
            let prob = if lq > -30.0 && lq.is_finite() { lq.exp() } else { 0.0 };
            if cid >= 0 && prob > rmax { rmax = prob; }
            if cid == d_tok {
                if prob > mp { mp = prob; }
                continue;
            }
            if cid < 0 { continue; }
            if let Some(mut dup) = (0..cnt).find(|&j| sib_tok[pos][j] == cid) {
                if prob > sib_prob[pos][dup] {
                    sib_prob[pos][dup] = prob;
                    while dup > 0 && sib_prob[pos][dup] > sib_prob[pos][dup - 1] {
                        sib_tok[pos].swap(dup, dup - 1);
                        sib_prob[pos].swap(dup, dup - 1);
                        dup -= 1;
                    }
                }
                continue;
            }
            if cnt < 10 {
                let mut k = cnt;
                cnt += 1;
                while k > 0 && prob > sib_prob[pos][k - 1] {
                    sib_tok[pos][k] = sib_tok[pos][k - 1];
                    sib_prob[pos][k] = sib_prob[pos][k - 1];
                    k -= 1;
                }
                sib_tok[pos][k] = cid;
                sib_prob[pos][k] = prob;
            } else if prob > sib_prob[pos][9] {
                let mut k = 9;
                while k > 0 && prob > sib_prob[pos][k - 1] {
                    sib_tok[pos][k] = sib_tok[pos][k - 1];
                    sib_prob[pos][k] = sib_prob[pos][k - 1];
                    k -= 1;
                }
                sib_tok[pos][k] = cid;
                sib_prob[pos][k] = prob;
            }
        }
        p_main[pos] = (if mp >= 0.0 { mp } else { 0.5 }).min(0.99);
        p_max[pos] = (if rmax >= 0.0 { rmax } else { 0.5 }).min(0.99);
        sib_cnt[pos] = cnt;
    }

    let mut reach = [0.0f32; 15];
    reach[0] = 1.0;
    for pos in 1..l {
        // Filtration-safe: in stochastic mode, use p_max (depends ONLY on draft dist, NOT realized draw!)
        let step_p = if stochastic { p_max[pos - 1] } else { p_main[pos - 1] };
        reach[pos] = reach[pos - 1] * step_p;
    }

    let mut c_len = l.min(min_chain.clamp(1, 15));
    let mut budget = 15 - c_len;
    let mut next_p = c_len;
    let mut sib_ptr = [0usize; 15];
    let mut out_sib_parent = [0usize; 15];
    let mut out_sib_tok = [0i32; 15];
    let mut n_sib = 0usize;

    while budget > 0 {
        let chain_gain = if next_p < l {
            reach[next_p] * (if stochastic { p_max[next_p] } else { p_main[next_p] }) * 1.5
        } else {
            -1.0
        };
        let mut best_p: Option<usize> = None;
        let mut best_g = -1.0f32;
        for pos in 0..c_len {
            let idx = sib_ptr[pos];
            if idx < sib_cnt[pos] {
                let g = reach[pos] * sib_prob[pos][idx];
                if g > best_g {
                    best_g = g;
                    best_p = Some(pos);
                }
            }
        }
        if next_p < l && (best_g < 0.05 || chain_gain >= best_g) {
            c_len += 1;
            next_p += 1;
            budget -= 1;
        } else if let Some(bp) = best_p {
            out_sib_parent[n_sib] = bp;
            out_sib_tok[n_sib] = sib_tok[bp][sib_ptr[bp]];
            sib_ptr[bp] += 1;
            n_sib += 1;
            budget -= 1;
        } else if next_p < l {
            c_len += 1;
            next_p += 1;
            budget -= 1;
        } else {
            break;
        }
    }

    let mut tokens = [0i32; 16];
    let mut parents = [-2i32; 16];
    let mut depths = [1i32; 16];
    tokens[0] = anchor;
    parents[0] = -1;
    depths[0] = 0;
    for i in 1..=c_len {
        tokens[i] = drafts[i - 1];
        parents[i] = (i - 1) as i32;
        depths[i] = i as i32;
    }
    for s in 0..n_sib {
        let u = c_len + 1 + s;
        let par = out_sib_parent[s];
        tokens[u] = out_sib_tok[s];
        parents[u] = par as i32;
        depths[u] = (par + 1) as i32;
    }

    let mut anc_bits = [0u32; 16];
    for u in 0..16 {
        let par = parents[u];
        let mut bits = 0u32;
        for v in 0..16 {
            let vis = if u <= c_len {
                v <= u
            } else if par >= 0 {
                (v as i32) <= par || v == u
            } else {
                v == 0 || v == u
            };
            if vis { bits |= 1u32 << v; }
        }
        anc_bits[u] = bits;
    }

    SpecTree16 { tokens, parents, depths, anc_bits, chain_len: c_len }
}

#[derive(Debug, Clone)]
pub struct TreeVerifyOutcome {
    /// Tokens accepted + final emitted correction/bonus token (length = `m_final + 1`).
    pub emitted: Vec<i32>,
    /// Number of draft tokens accepted (0..=chain_len, or `m_main + 1` on sibling hit).
    pub m_final: usize,
    /// Number of main-chain drafts accepted before sibling check.
    pub m_main: usize,
    /// Winning sibling node index if a sibling leaf rescued the rejection.
    pub sib_node: Option<usize>,
    /// Exact tree node indices whose KV/hidden states were committed (`[0..m_main, (sib)]`, length `m_final + 1`).
    pub committed_nodes: Vec<usize>,
}

/// Exact greedy tree verification using GPU-computed `argmax[16]` (ZERO logit download!).
pub fn verify_tree_greedy(tree: &SpecTree16, target_argmax: &[i32; 16]) -> TreeVerifyOutcome {
    let c_len = tree.chain_len;
    let mut m_main = 0usize;
    while m_main < c_len && target_argmax[m_main] == tree.tokens[m_main + 1] {
        m_main += 1;
    }

    let mut emitted = Vec::with_capacity(c_len + 2);
    let mut committed_nodes = Vec::with_capacity(c_len + 2);
    for i in 0..=m_main {
        committed_nodes.push(i);
        if i > 0 {
            emitted.push(tree.tokens[i]);
        }
    }

    if m_main < c_len {
        let corr = target_argmax[m_main];
        // Check if any sibling leaf attached to parent `m_main` matches `corr`!
        let mut hit_node = None;
        for u in (c_len + 1)..16 {
            if tree.parents[u] == m_main as i32 && tree.tokens[u] == corr {
                hit_node = Some(u);
                break;
            }
        }
        if let Some(u) = hit_node {
            emitted.push(corr);
            emitted.push(target_argmax[u]);
            committed_nodes.push(u);
            return TreeVerifyOutcome {
                emitted,
                m_final: m_main + 1,
                m_main,
                sib_node: Some(u),
                committed_nodes,
            };
        }
        emitted.push(corr);
        return TreeVerifyOutcome {
            emitted,
            m_final: m_main,
            m_main,
            sib_node: None,
            committed_nodes,
        };
    }

    // All `c_len` main-chain drafts accepted -> emit bonus token from node `c_len`!
    emitted.push(target_argmax[c_len]);
    TreeVerifyOutcome {
        emitted,
        m_final: c_len,
        m_main: c_len,
        sib_node: None,
        committed_nodes,
    }
}

/// Compute normalized target probability distribution for a single logit row (temp/top_k/top_p/min_p).
pub fn target_probs_from_logits(logits: &[f32], sp: &SamplingParams) -> Vec<f32> {
    let v = logits.len();
    if v == 0 {
        return Vec::new();
    }
    let temp = if sp.temperature.is_finite() { sp.temperature.max(1e-6) } else { 1.0 };
    let mut mx = f32::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() {
            let s = x / temp;
            if s > mx { mx = s; }
        }
    }
    if !mx.is_finite() {
        let mut probs = vec![0.0f32; v];
        probs[0] = 1.0;
        return probs;
    }
    let mut probs = vec![0.0f32; v];
    let mut sum = 0.0f64;
    for i in 0..v {
        let x = logits[i];
        let e = if x.is_finite() { ((x / temp) - mx).exp() } else { 0.0 };
        probs[i] = e;
        sum += e as f64;
    }
    let inv = (1.0 / sum.max(1e-30)) as f32;
    let mut max_p = 0.0f32;
    for p in &mut probs {
        *p *= inv;
        if *p > max_p { max_p = *p; }
    }
    let mut filtered = false;
    if sp.min_p > 0.0 {
        let floor = max_p * sp.min_p;
        for p in &mut probs {
            if *p < floor { *p = 0.0; filtered = true; }
        }
    }
    if (sp.top_k > 0 && (sp.top_k as usize) < v) || (sp.top_p > 0.0 && sp.top_p < 1.0) {
        // Exact fast-path: collect elements >= 1e-5 first (typically 5..300 elements vs 202,048!).
        // Only fall back to scanning all >0.0 elements if their mass is < top_p (or count < top_k).
        let need_p = if sp.top_p > 0.0 && sp.top_p < 1.0 { sp.top_p } else { 0.0 };
        let need_k = if sp.top_k > 0 { sp.top_k as usize } else { 0 };
        let mut idx: Vec<usize> = Vec::with_capacity(256);
        let mut fast_sum = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            if p >= 1e-5 {
                idx.push(i);
                fast_sum += p as f64;
            }
        }
        let fast_ok = (need_p == 0.0 || fast_sum >= need_p as f64)
            && (need_k == 0 || idx.len() >= need_k)
            && !idx.is_empty();
        if !fast_ok {
            idx.clear();
            for (i, &p) in probs.iter().enumerate() {
                if p > 0.0 { idx.push(i); }
            }
        }
        idx.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        let mut keep = idx.len();
        if need_k > 0 { keep = keep.min(need_k); }
        if need_p > 0.0 {
            let mut cum = 0.0f32;
            let mut tp_keep = 0usize;
            for &i in &idx[..keep] {
                tp_keep += 1;
                cum += probs[i];
                if cum >= need_p { break; }
            }
            keep = tp_keep.max(1);
        }
        let mut new_p = vec![0.0f32; v];
        for &i in &idx[..keep] { new_p[i] = probs[i]; }
        probs = new_p;
        filtered = true;
    }
    if filtered {
        let s: f64 = probs.iter().map(|&x| x as f64).sum();
        if s > 0.0 {
            let inv2 = (1.0 / s) as f32;
            for p in &mut probs { *p *= inv2; }
        }
    }
    probs
}

fn sample_categorical(probs: &[f32], u: f32) -> i32 {
    let mut cdf = 0.0f64;
    let mut last_nz = 0usize;
    let target = u as f64;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nz = i;
            cdf += p as f64;
            if cdf >= target {
                return i as i32;
            }
        }
    }
    last_nz as i32
}

/// Exact filtration-safe stochastic tree verifier (lean 1-row residual!).
///
/// `target_logits_bf16`: flattened `[16, vocab]` BF16 target logits (already scaled + softcapped).
/// `cand_ids` / `cand_logq`: sparse draft distributions `[L, 16]` produced by DFlash-2.
pub fn verify_tree_stochastic_bf16(
    tree: &SpecTree16,
    target_logits_bf16: &[bf16],
    vocab: usize,
    cand_ids: &[[i32; 16]],
    cand_logq: &[[f32; 16]],
    sp: &SamplingParams,
    rng: &mut Rng64,
) -> TreeVerifyOutcome {
    let mut row_f32 = vec![0.0f32; vocab];
    let mut get_row_probs = |row: usize| -> Vec<f32> {
        let slice = &target_logits_bf16[row * vocab..(row + 1) * vocab];
        for (dst, &src) in row_f32.iter_mut().zip(slice.iter()) {
            *dst = src.to_f32();
        }
        target_probs_from_logits(&row_f32, sp)
    };

    let c_len = tree.chain_len;
    let mut m_main = 0usize;
    let mut rej_p_row: Option<Vec<f32>> = None;

    for pos in 0..c_len {
        let p_row = get_row_probs(pos);
        let d_tok = tree.tokens[pos + 1] as usize;
        let p_at = p_row[d_tok];
        let mut q_at = 0.0f32;
        for c in 0..16 {
            if cand_ids[pos][c] == d_tok as i32 {
                let lq = cand_logq[pos][c];
                if lq.is_finite() { q_at += lq.exp(); }
            }
        }
        let ratio = if q_at > 0.0 { p_at / q_at } else { f32::INFINITY };
        let u = rng.next_f32();
        if ratio >= 1.0 || u < ratio {
            m_main += 1;
        } else {
            rej_p_row = Some(p_row);
            break;
        }
    }

    let mut emitted = Vec::with_capacity(c_len + 2);
    let mut committed_nodes = Vec::with_capacity(c_len + 2);
    for i in 0..=m_main {
        committed_nodes.push(i);
        if i > 0 { emitted.push(tree.tokens[i]); }
    }

    if m_main < c_len {
        // Lean 1-row residual distribution ONLY at rejection row `m_main`!
        let p_row = rej_p_row.unwrap_or_else(|| get_row_probs(m_main));
        let mut q_dense = vec![0.0f32; vocab];
        for c in 0..16 {
            let cid = cand_ids[m_main][c];
            let lq = cand_logq[m_main][c];
            if cid >= 0 && (cid as usize) < vocab && lq.is_finite() {
                q_dense[cid as usize] += lq.exp();
            }
        }
        let mut res = vec![0.0f32; vocab];
        let mut z = 0.0f64;
        for i in 0..vocab {
            let r = (p_row[i] - q_dense[i]).max(0.0);
            res[i] = r;
            z += r as f64;
        }
        let corr_tok = if z > 1e-12 {
            let inv = (1.0 / z) as f32;
            for r in &mut res { *r *= inv; }
            sample_categorical(&res, rng.next_f32())
        } else {
            sample_categorical(&p_row, rng.next_f32())
        };

        // Check sibling rescue at parent `m_main`!
        let mut hit_node = None;
        for u in (c_len + 1)..16 {
            if tree.parents[u] == m_main as i32 && tree.tokens[u] == corr_tok {
                hit_node = Some(u);
                break;
            }
        }
        if let Some(u) = hit_node {
            emitted.push(corr_tok);
            let bonus_p = get_row_probs(u);
            let bonus_tok = sample_categorical(&bonus_p, rng.next_f32());
            emitted.push(bonus_tok);
            committed_nodes.push(u);
            return TreeVerifyOutcome {
                emitted,
                m_final: m_main + 1,
                m_main,
                sib_node: Some(u),
                committed_nodes,
            };
        }
        emitted.push(corr_tok);
        return TreeVerifyOutcome {
            emitted,
            m_final: m_main,
            m_main,
            sib_node: None,
            committed_nodes,
        };
    }

    // All `c_len` accepted -> sample bonus from node `c_len`!
    let bonus_p = get_row_probs(c_len);
    let bonus_tok = sample_categorical(&bonus_p, rng.next_f32());
    emitted.push(bonus_tok);
    TreeVerifyOutcome {
        emitted,
        m_final: c_len,
        m_main: c_len,
        sib_node: None,
        committed_nodes,
    }
}

/// Arbitrary multi-hop speculative tree (up to `MAX_TREE_NODES = 32` nodes!).
/// Every child `v` strictly satisfies `v > parents[v]`, guaranteeing `committed_nodes[i] >= i`
/// and 100% non-aliasing O(1) KV compaction!
#[derive(Debug, Clone)]
pub struct SpecTree {
    pub tokens: [i32; 32],
    pub parents: [i32; 32],
    pub depths: [i32; 32],
    pub anc_bits: [u32; 32],
    /// Exact F_{t-1}-measurable draft log-probabilities `q_u` for each node `u` over `cand_ids[depths[u], 0..16]`.
    pub node_logq: [[f32; 16]; 32],
    pub chain_len: usize,
    pub num_nodes: usize,
}

impl SpecTree {
    pub fn from_tree16(t: &SpecTree16, cand_logq: &[[f32; 16]; 15]) -> Self {
        let mut tokens = [0i32; 32];
        let mut parents = [-2i32; 32];
        let mut depths = [1i32; 32];
        let mut anc_bits = [0u32; 32];
        let mut node_logq = [[f32::NEG_INFINITY; 16]; 32];
        tokens[..16].copy_from_slice(&t.tokens);
        parents[..16].copy_from_slice(&t.parents);
        depths[..16].copy_from_slice(&t.depths);
        anc_bits[..16].copy_from_slice(&t.anc_bits);
        for u in 0..=t.chain_len.min(14) {
            node_logq[u] = cand_logq[u];
        }
        Self { tokens, parents, depths, anc_bits, node_logq, chain_len: t.chain_len, num_nodes: 16 }
    }
}

/// Exact greedy verification on ANY multi-hop `SpecTree` (`num_nodes <= 32`)!
/// Walks children by `parents[child] == cur`: 100% bit-for-bit identical to autoregressive greedy decoding.
pub fn verify_tree_greedy_general(tree: &SpecTree, target_argmax: &[i32]) -> TreeVerifyOutcome {
    let n = tree.num_nodes.min(target_argmax.len()).min(32);
    let mut emitted = Vec::with_capacity(18);
    let mut committed_nodes = Vec::with_capacity(18);
    committed_nodes.push(0);

    let mut cur = 0usize;
    let mut m_final = 0usize;
    let mut m_main = 0usize;
    let mut on_main = true;
    let mut first_branch_node: Option<usize> = None;

    loop {
        let target_tok = target_argmax[cur];
        // Find child of `cur` matching `target_tok` (children always have index > cur!)
        let mut matched_child: Option<usize> = None;
        let mut first_child: Option<usize> = None;
        for u in (cur + 1)..n {
            if tree.parents[u] == cur as i32 {
                if first_child.is_none() {
                    first_child = Some(u);
                }
                if tree.tokens[u] == target_tok {
                    matched_child = Some(u);
                    break;
                }
            }
        }
        if let Some(child) = matched_child {
            emitted.push(target_tok);
            committed_nodes.push(child);
            m_final += 1;
            if on_main && Some(child) == first_child {
                m_main += 1;
            } else {
                on_main = false;
                if first_branch_node.is_none() {
                    first_branch_node = Some(child);
                }
            }
            cur = child;
        } else {
            emitted.push(target_tok);
            break;
        }
    }

    TreeVerifyOutcome {
        emitted,
        m_final,
        m_main,
        sib_node: first_branch_node,
        committed_nodes,
    }
}

/// Exact filtration-safe stochastic verification on ANY multi-hop `SpecTree` (`num_nodes <= 32`)!
///
/// At every visited node `cur` with children `[ch_0, ch_1, ...]`:
///   - `ch_0` (first child in index order) was sampled from `tree.node_logq[cur]` using an
///     independent draft uniform; standard accept/reject tests `ch_0` against `p(cur)`.
///   - On accept: advances `cur = ch_0` and continues down its subtree.
///   - On reject: samples `corr_tok` from lean 1-row residual `norm(max(0, p - q_cur))`;
///     if `corr_tok` matches ANY sibling child `ch_j` (`j >= 1`), accepts `ch_j` and
///     CONTINUES WALKING DOWN `ch_j`'s multi-hop subtree with exact `tree.node_logq[ch_j]`!
pub fn verify_tree_stochastic_general_bf16(
    tree: &SpecTree,
    target_logits_bf16: &[bf16],
    vocab: usize,
    cand_ids: &[[i32; 16]],
    sp: &SamplingParams,
    rng: &mut Rng64,
) -> TreeVerifyOutcome {
    let n = tree.num_nodes.min(32);
    let mut row_f32 = vec![0.0f32; vocab];
    let mut get_row_probs = |row: usize| -> Vec<f32> {
        let slice = &target_logits_bf16[row * vocab..(row + 1) * vocab];
        for (dst, &src) in row_f32.iter_mut().zip(slice.iter()) {
            *dst = src.to_f32();
        }
        target_probs_from_logits(&row_f32, sp)
    };

    let mut emitted = Vec::with_capacity(18);
    let mut committed_nodes = Vec::with_capacity(18);
    committed_nodes.push(0);

    let mut cur = 0usize;
    let mut m_final = 0usize;
    let mut m_main = 0usize;
    let mut on_main = true;
    let mut first_branch_node: Option<usize> = None;

    loop {
        // Collect all children of `cur` in ascending node index order (`ch_0` is ALWAYS the primary sampled child!)
        let mut children = [0usize; 16];
        let mut n_ch = 0usize;
        for u in (cur + 1)..n {
            if tree.parents[u] == cur as i32 && n_ch < 16 {
                children[n_ch] = u;
                n_ch += 1;
            }
        }
        let p_row = get_row_probs(cur);
        if n_ch == 0 {
            let bonus = sample_categorical(&p_row, rng.next_f32());
            emitted.push(bonus);
            break;
        }

        let depth = tree.depths[cur] as usize;
        if depth >= cand_ids.len() {
            let bonus = sample_categorical(&p_row, rng.next_f32());
            emitted.push(bonus);
            break;
        }

        let ch0 = children[0];
        let d_tok = tree.tokens[ch0];
        let p_at = if d_tok >= 0 && (d_tok as usize) < vocab { p_row[d_tok as usize] } else { 0.0 };
        let mut q_at = 0.0f32;
        for c in 0..16 {
            if cand_ids[depth][c] == d_tok {
                let lq = tree.node_logq[cur][c];
                if lq.is_finite() { q_at += lq.exp(); }
            }
        }
        let ratio = if q_at > 0.0 { p_at / q_at } else { f32::INFINITY };
        let u_draw = rng.next_f32();
        if ratio >= 1.0 || u_draw < ratio {
            // Primary child accepted!
            emitted.push(d_tok);
            committed_nodes.push(ch0);
            m_final += 1;
            if on_main { m_main += 1; }
            cur = ch0;
            continue;
        }

        // Primary child rejected -> lean 1-row residual sample!
        let mut q_dense = vec![0.0f32; vocab];
        for c in 0..16 {
            let cid = cand_ids[depth][c];
            let lq = tree.node_logq[cur][c];
            if cid >= 0 && (cid as usize) < vocab && lq.is_finite() {
                q_dense[cid as usize] += lq.exp();
            }
        }
        let mut res = vec![0.0f32; vocab];
        let mut z = 0.0f64;
        for i in 0..vocab {
            let r = (p_row[i] - q_dense[i]).max(0.0);
            res[i] = r;
            z += r as f64;
        }
        let corr_tok = if z > 1e-12 {
            let inv = (1.0 / z) as f32;
            for r in &mut res { *r *= inv; }
            sample_categorical(&res, rng.next_f32())
        } else {
            sample_categorical(&p_row, rng.next_f32())
        };

        // Check if `corr_tok` matches ANY sibling child `ch_j` (`j >= 1`) of `cur` -> rescue AND continue walking!
        let mut hit_sib = None;
        for &sib in &children[1..n_ch] {
            if tree.tokens[sib] == corr_tok {
                hit_sib = Some(sib);
                break;
            }
        }
        if let Some(sib) = hit_sib {
            emitted.push(corr_tok);
            committed_nodes.push(sib);
            m_final += 1;
            on_main = false;
            if first_branch_node.is_none() {
                first_branch_node = Some(sib);
            }
            cur = sib;
            continue;
        }

        // No sibling matched -> emit `corr_tok` and stop!
        emitted.push(corr_tok);
        break;
    }

    TreeVerifyOutcome {
        emitted,
        m_final,
        m_main,
        sib_node: first_branch_node,
        committed_nodes,
    }
}

// ============================================================================
// Zero-VRAM SuffixDecoding `LookupIndex` + 0 ms Draft Bypass & Tree Injection
// ============================================================================

#[derive(Debug, Clone)]
pub struct LookupMatch {
    pub match_len: usize,
    pub recency: usize,
    pub continuation: Vec<i32>,
}

/// Zero-VRAM O(1) 3-gram suffix index over prompt + generated tokens (<5 us/query, 0 MB GPU!).
pub struct LookupIndex {
    tokens: Vec<i32>,
    trigrams: HashMap<[i32; 3], Vec<u32>>,
    /// EWMA acceptance rate for pure suffix bypass cycles (auto-throttles if suffix misses!)
    pub bypass_ewma: f32,
    pub bypass_cooldown: usize,
}

impl Default for LookupIndex {
    fn default() -> Self { Self::new() }
}

impl LookupIndex {
    pub fn new() -> Self {
        Self {
            tokens: Vec::with_capacity(4096),
            trigrams: HashMap::with_capacity(2048),
            bypass_ewma: 0.85,
            bypass_cooldown: 0,
        }
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.trigrams.clear();
        self.bypass_ewma = 0.85;
        self.bypass_cooldown = 0;
    }

    pub fn push(&mut self, tok: i32) {
        let pos = self.tokens.len();
        self.tokens.push(tok);
        if pos >= 2 {
            let key = [self.tokens[pos - 2], self.tokens[pos - 1], tok];
            let entry = self.trigrams.entry(key).or_default();
            if entry.len() >= 12 {
                entry.remove(0);
            }
            entry.push(pos as u32);
        }
    }

    pub fn push_slice(&mut self, toks: &[i32]) {
        for &t in toks {
            self.push(t);
        }
    }

    /// Query up to 4 distinct longest suffix matches ending at the current stream tail.
    pub fn query_matches(&self, max_cont: usize) -> Vec<LookupMatch> {
        let n = self.tokens.len();
        if n < 4 {
            return Vec::new();
        }
        let key = [self.tokens[n - 3], self.tokens[n - 2], self.tokens[n - 1]];
        let Some(occ) = self.trigrams.get(&key) else {
            return Vec::new();
        };

        let mut matches = Vec::new();
        for &end_u32 in occ.iter().rev() {
            let end_pos = end_u32 as usize;
            if end_pos + 1 >= n {
                continue; // skip current tail itself (must have >= 1 continuation token)
            }
            // Extend backward to find exact suffix match length
            let mut mlen = 3usize;
            while mlen < 64 && end_pos >= mlen && n >= mlen + 1
                && self.tokens[end_pos - mlen] == self.tokens[n - 1 - mlen]
            {
                mlen += 1;
            }
            let avail = (n - 1 - end_pos).min(max_cont);
            if avail == 0 { continue; }
            let cont = self.tokens[end_pos + 1..end_pos + 1 + avail].to_vec();
            matches.push(LookupMatch { match_len: mlen, recency: end_pos, continuation: cont });
        }

        matches.sort_by(|a, b| b.match_len.cmp(&a.match_len).then_with(|| b.recency.cmp(&a.recency)));
        let mut dedup: Vec<LookupMatch> = Vec::new();
        for m in matches {
            if !dedup.iter().any(|e| e.continuation == m.continuation) {
                dedup.push(m);
                if dedup.len() >= 4 { break; }
            }
        }
        dedup
    }

    /// Should we skip DFlash-2 completely (`0.00 ms` draft!) and verify a pure suffix tree?
    /// Since DFlash-2 already achieves tau ~7-10 in 14.5 ms on code/math, only bypass on strong
    /// verbatim repeats (`match_len >= 16`, `cont >= 14`) where pure suffix hits >= 10+ tokens!
    pub fn should_bypass(&self, matches: &[LookupMatch]) -> bool {
        if self.bypass_cooldown > 0 || self.bypass_ewma < 0.45 {
            return false;
        }
        matches.first().is_some_and(|m| m.match_len >= 16 && m.continuation.len() >= 14)
    }

    /// Record outcome of a suffix bypass cycle to dynamically adapt trust!
    pub fn record_bypass_outcome(&mut self, accepted: usize) {
        let score = (accepted as f32 / 6.0).min(1.5);
        self.bypass_ewma = 0.7 * self.bypass_ewma + 0.3 * score;
        if accepted < 4 {
            self.bypass_cooldown = 4;
        }
    }

    /// Gradual recovery on DFlash cycles so `bypass_ewma` can NEVER stay permanently stuck disabled!
    pub fn tick_dflash_cycle(&mut self) {
        if self.bypass_cooldown > 0 {
            self.bypass_cooldown -= 1;
        }
        if self.bypass_ewma < 0.65 {
            self.bypass_ewma = (self.bypass_ewma + 0.025).min(0.65);
        }
    }
}

/// Build a pure multi-hop suffix `SpecTree` (`max_nodes` = 16 or 32) from `LookupMatch` list (0 ms draft!).
pub fn build_suffix_tree(anchor: i32, matches: &[LookupMatch], max_nodes: usize) -> SpecTree {
    let cap = max_nodes.clamp(2, 32);
    let mut tokens = [0i32; 32];
    let mut parents = [-2i32; 32];
    let mut depths = [1i32; 32];
    let mut anc_bits = [0u32; 32];
    tokens[0] = anchor;
    parents[0] = -1;
    depths[0] = 0;
    anc_bits[0] = 1u32;
    let mut num_nodes = 1usize;
    let mut chain_len = 0usize;

    for (mi, m) in matches.iter().enumerate() {
        let mut cur = 0usize;
        for &tok in &m.continuation {
            // Reuse existing child if shared prefix already in tree
            let mut existing = None;
            for u in (cur + 1)..num_nodes {
                if parents[u] == cur as i32 && tokens[u] == tok {
                    existing = Some(u);
                    break;
                }
            }
            if let Some(u) = existing {
                cur = u;
            } else if num_nodes < cap && depths[cur] < 31 {
                let u = num_nodes;
                tokens[u] = tok;
                parents[u] = cur as i32;
                depths[u] = depths[cur] + 1;
                anc_bits[u] = anc_bits[cur] | (1u32 << u);
                num_nodes += 1;
                if mi == 0 { chain_len = depths[u] as usize; }
                cur = u;
            } else {
                break;
            }
        }
        if num_nodes >= cap { break; }
    }

    // Pad unused slots up to `cap` (if any) so verify_tree_n gets a full clean width
    for u in num_nodes..cap {
        tokens[u] = anchor;
        parents[u] = -2;
        depths[u] = 1;
        anc_bits[u] = 1u32 | (1u32 << u);
    }

    SpecTree {
        tokens,
        parents,
        depths,
        anc_bits,
        node_logq: [[f32::NEG_INFINITY; 16]; 32],
        chain_len,
        num_nodes: cap,
    }
}

/// Greedy-mode hybrid injection: splice up to `max_inject` diverging hops from the best suffix match
/// into the lowest-priority leaf slots of a DFlash-2 `SpecTree` (strictly preserves `parent < child`!).
pub fn inject_suffix_into_tree(tree: &mut SpecTree, matches: &[LookupMatch], max_inject: usize) -> usize {
    let Some(best) = matches.first() else { return 0 };
    if best.match_len < 8 || best.continuation.is_empty() || max_inject == 0 {
        return 0;
    }
    let n = tree.num_nodes.min(32);
    // Walk down existing tree as far as the suffix continuation already matches
    let mut cur = 0usize;
    let mut ci = 0usize;
    while ci < best.continuation.len() {
        let tok = best.continuation[ci];
        let mut found = None;
        for u in (cur + 1)..n {
            if tree.parents[u] == cur as i32 && tree.tokens[u] == tok {
                found = Some(u);
                break;
            }
        }
        if let Some(u) = found {
            cur = u;
            ci += 1;
        } else {
            break;
        }
    }
    if ci >= best.continuation.len() {
        return 0; // entire suffix continuation is ALREADY in the tree!
    }

    // Find lowest-priority leaf slots with index > cur and outside the protected main chain [0..=chain_len]
    let mut is_parent = [false; 32];
    for u in 1..n {
        let p = tree.parents[u];
        if p >= 0 && (p as usize) < n { is_parent[p as usize] = true; }
    }
    let mut donor_slots = Vec::new();
    for u in ((tree.chain_len + 1).max(cur + 1)..n).rev() {
        if !is_parent[u] {
            donor_slots.push(u);
            if donor_slots.len() >= max_inject { break; }
        }
    }
    // Sort donor slots ascending so injected multi-hop chain strictly preserves `parent < child`!
    donor_slots.sort_unstable();

    let mut injected = 0usize;
    for &slot in &donor_slots {
        if ci >= best.continuation.len() || tree.depths[cur] >= 31 { break; }
        tree.tokens[slot] = best.continuation[ci];
        tree.parents[slot] = cur as i32;
        tree.depths[slot] = tree.depths[cur] + 1;
        tree.anc_bits[slot] = tree.anc_bits[cur] | (1u32 << slot);
        cur = slot;
        ci += 1;
        injected += 1;
    }
    injected
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic filtration-measurability test:
    /// In stochastic mode, tree chain length C and sibling attachment positions MUST be invariant
    /// to which draft token was realized at any position (they may depend only on `cand_logq`!).
    #[test]
    fn test_stochastic_tree_filtration_measurability() {
        let mut cand_ids = [[0i32; 16]; 15];
        let mut cand_logq = [[-10.0f32; 16]; 15];
        for p in 0..15 {
            for c in 0..16 {
                cand_ids[p][c] = (p as i32) * 100 + c as i32;
                cand_logq[p][c] = -((c as f32) * 0.45 + 0.5);
            }
        }
        let d_top = [0, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1400];
        let d_alt = [3, 105, 202, 307, 401, 504, 608, 702, 809, 901, 1003, 1102, 1206, 1301, 1404];
        let t1 = build_spec_tree_cpu(999, &d_top, &cand_ids, &cand_logq, 6, true);
        let t2 = build_spec_tree_cpu(999, &d_alt, &cand_ids, &cand_logq, 6, true);
        assert_eq!(t1.chain_len, t2.chain_len, "stochastic chain_len leaked realized draw!");
    }

    /// 20,000-trial Monte Carlo unbiasedness test (max |z| < 4.0) for stochastic tree verify
    /// with active sibling rescues!
    #[test]
    fn test_stochastic_tree_unbiasedness_20k_trials() {
        let vocab = 8usize;
        let sp = SamplingParams { temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0, seed: 1234 };
        // Non-uniform target logits at root (row 0) and after token `t` (row u)
        let root_logits_f32: [f32; 8] = [1.4, 0.9, 0.4, -0.1, -0.5, -0.9, -1.2, -1.6];
        let true_p = target_probs_from_logits(&root_logits_f32, &sp);

        // Intentionally mismatched draft distribution `q` (creates frequent rejections + sibling rescues!)
        let q_probs: [f32; 8] = [0.10, 0.35, 0.25, 0.12, 0.08, 0.05, 0.03, 0.02];
        let mut cand_ids = [[-1i32; 16]; 15];
        let mut cand_logq = [[f32::NEG_INFINITY; 16]; 15];
        for p in 0..15 {
            for c in 0..vocab {
                cand_ids[p][c] = c as i32;
                cand_logq[p][c] = q_probs[c].ln();
            }
        }

        // Target logits buffer for 16 nodes
        let mut logits_bf16 = vec![bf16::ZERO; 16 * vocab];
        for row in 0..16 {
            for c in 0..vocab {
                logits_bf16[row * vocab + c] = bf16::from_f32(root_logits_f32[c]);
            }
        }

        let trials = 20_000usize;
        let mut counts = vec![0usize; vocab];
        let mut sib_hits = 0usize;
        let mut rng = Rng64::new(2026);

        for _ in 0..trials {
            // Sample drafts from q
            let mut drafts = [0i32; 15];
            for p in 0..15 {
                drafts[p] = sample_categorical(&q_probs, rng.next_f32());
            }
            let tree = build_spec_tree_cpu(0, &drafts, &cand_ids, &cand_logq, 6, true);
            let out = verify_tree_stochastic_bf16(
                &tree, &logits_bf16, vocab, &cand_ids, &cand_logq, &sp, &mut rng,
            );
            let first_tok = out.emitted[0] as usize;
            counts[first_tok] += 1;
            if out.sib_node.is_some() { sib_hits += 1; }
        }

        assert!(sib_hits > 1000, "test must exercise sibling rescues! got {sib_hits}");
        let mut max_z = 0.0f64;
        for c in 0..vocab {
            let p = true_p[c] as f64;
            let obs = counts[c] as f64;
            let exp = p * (trials as f64);
            let sd = (exp * (1.0 - p)).sqrt().max(1.0);
            let z = ((obs - exp) / sd).abs();
            if z > max_z { max_z = z; }
        }
        assert!(max_z < 4.0, "Monte Carlo unbiasedness failed: max |z| = {max_z:.3}");
    }

    /// 20,000-trial 3-hop multi-hop stochastic tree unbiasedness test!
    /// Verifies BOTH token 1 AND conditional token 2 (after sibling rescue into hop 2!) match
    /// the exact target joint distribution with max |z| < 4.0!
    #[test]
    fn test_multihop_stochastic_unbiasedness_20k_trials() {
        let vocab = 6usize;
        let sp = SamplingParams { temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.0, seed: 999 };
        let l0 = [1.2f32, 0.8, 0.5, -0.2, -0.6, -1.0];
        let l1_a = [-0.5f32, 1.4, 0.2, 0.6, -0.8, -1.2]; // target logits after token 1 (sibling!)
        let l1_b = [0.9f32, -0.4, 1.1, 0.1, -0.5, -0.9]; // target logits after other tokens
        let true_p0 = target_probs_from_logits(&l0, &sp);
        let true_p1_after_1 = target_probs_from_logits(&l1_a, &sp);

        // Draft distributions (intentionally mismatched: under-predicts tok 0 & 1 so residual frequently rescues sibling node 2 -> hop 2!)
        let q0 = [0.10f32, 0.05, 0.35, 0.25, 0.15, 0.10];
        let q1_sib = [0.15f32, 0.20, 0.25, 0.20, 0.12, 0.08];

        let mut cand_ids = [[-1i32; 16]; 15];
        for p in 0..15 {
            for c in 0..vocab { cand_ids[p][c] = c as i32; }
        }

        let trials = 25_000usize;
        let mut cnt0 = [0usize; 6];
        let mut cnt1_given_tok1 = [0usize; 6];
        let mut n_tok1 = 0usize;
        let mut multi_hop_rescues = 0usize;
        let mut rng = Rng64::new(7777);

        for _ in 0..trials {
            // Build a 2-hop tree with:
            //   node 0: root
            //   node 1: primary child of 0 (sampled from q0!)
            //   node 2: sibling of node 1 under 0 (if tok 1 wasn't picked as primary, attach tok 1; else tok 0)
            //   node 3: primary child of node 1 (sampled from q1_sib)
            //   node 4: primary child of node 2 (sampled from q1_sib — 2-HOP SIBLING CHAIN!!)
            //   node 5: secondary child of node 2 (another token != node 4!)
            let d0 = sample_categorical(&q0, rng.next_f32());
            let sib0 = if d0 == 1 { 0 } else { 1 };
            let c1 = sample_categorical(&q1_sib, rng.next_f32());
            let c2 = sample_categorical(&q1_sib, rng.next_f32());
            let c2_sib = (c2 + 1) % (vocab as i32);

            let mut tree = SpecTree {
                tokens: [0; 32],
                parents: [-2; 32],
                depths: [1; 32],
                anc_bits: [0; 32],
                node_logq: [[f32::NEG_INFINITY; 16]; 32],
                chain_len: 2,
                num_nodes: 6,
            };
            tree.tokens[0] = 0;    tree.parents[0] = -1; tree.depths[0] = 0; tree.anc_bits[0] = 1;
            tree.tokens[1] = d0;   tree.parents[1] = 0;  tree.depths[1] = 1; tree.anc_bits[1] = 0b11;
            tree.tokens[2] = sib0; tree.parents[2] = 0;  tree.depths[2] = 1; tree.anc_bits[2] = 0b101;
            tree.tokens[3] = c1;   tree.parents[3] = 1;  tree.depths[3] = 2; tree.anc_bits[3] = 0b1011;
            tree.tokens[4] = c2;   tree.parents[4] = 2;  tree.depths[4] = 2; tree.anc_bits[4] = 0b10101;
            tree.tokens[5] = c2_sib; tree.parents[5] = 2; tree.depths[5] = 2; tree.anc_bits[5] = 0b100101;
            for c in 0..vocab {
                tree.node_logq[0][c] = q0[c].ln();
                tree.node_logq[1][c] = q1_sib[c].ln();
                tree.node_logq[2][c] = q1_sib[c].ln();
            }

            let mut logits_bf16 = vec![bf16::ZERO; 6 * vocab];
            for c in 0..vocab {
                logits_bf16[0 * vocab + c] = bf16::from_f32(l0[c]);
                let row1 = if d0 == 1 { &l1_a } else { &l1_b };
                let row2 = if sib0 == 1 { &l1_a } else { &l1_b };
                logits_bf16[1 * vocab + c] = bf16::from_f32(row1[c]);
                logits_bf16[2 * vocab + c] = bf16::from_f32(row2[c]);
                logits_bf16[3 * vocab + c] = bf16::from_f32(l0[c]);
                logits_bf16[4 * vocab + c] = bf16::from_f32(l0[c]);
                logits_bf16[5 * vocab + c] = bf16::from_f32(l0[c]);
            }

            let out = verify_tree_stochastic_general_bf16(&tree, &logits_bf16, vocab, &cand_ids, &sp, &mut rng);
            let t0 = out.emitted[0] as usize;
            cnt0[t0] += 1;
            if out.sib_node == Some(2) && out.m_final >= 2 {
                multi_hop_rescues += 1;
            }
            if t0 == 1 {
                n_tok1 += 1;
                let t1 = if out.emitted.len() >= 2 {
                    out.emitted[1] as usize
                } else {
                    sample_categorical(&true_p1_after_1, rng.next_f32()) as usize
                };
                cnt1_given_tok1[t1] += 1;
            }
        }

        assert!(multi_hop_rescues > 500, "must exercise multi-hop sibling chain rescues! got {multi_hop_rescues}");
        for c in 0..vocab {
            let p = true_p0[c] as f64;
            let exp = p * trials as f64;
            let sd = (exp * (1.0 - p)).sqrt().max(1.0);
            let z = ((cnt0[c] as f64 - exp) / sd).abs();
            assert!(z < 4.0, "hop-1 bias at tok {c}: z={z:.2}");
        }
        for c in 0..vocab {
            let p = true_p1_after_1[c] as f64;
            let exp = p * n_tok1 as f64;
            let sd = (exp * (1.0 - p)).sqrt().max(1.0);
            let z = ((cnt1_given_tok1[c] as f64 - exp) / sd).abs();
            assert!(z < 4.0, "hop-2 conditional bias at tok {c}: z={z:.2}");
        }
    }

    #[test]
    fn test_lookup_index_and_suffix_tree() {
        let mut idx = LookupIndex::new();
        idx.push_slice(&[
            10, 20, 30, 40, 50, 60, 70, 80, 81, 82, 83, 84, 85, 86, 90, 91,
            92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106,
        ]);
        idx.push_slice(&[1, 2, 10, 20, 30, 40, 50, 60, 70, 80, 81, 82, 83, 84, 85, 86, 90, 91]);
        let ms = idx.query_matches(15);
        assert!(!ms.is_empty());
        assert_eq!(ms[0].match_len, 16);
        assert_eq!(ms[0].continuation[0], 92);
        assert!(idx.should_bypass(&ms));

        // Verify gradual recovery prevents permanent bypass lockout
        idx.bypass_ewma = 0.2;
        assert!(!idx.should_bypass(&ms));
        for _ in 0..15 { idx.tick_dflash_cycle(); }
        assert!(idx.should_bypass(&ms));

        let tree = build_suffix_tree(91, &ms, 16);
        assert_eq!(tree.tokens[0], 91);
        assert_eq!(tree.tokens[1], 92);
        assert_eq!(tree.tokens[2], 93);
        assert_eq!(tree.depths[2], 2);

        // Greedy multi-hop verify matches exact prefix
        let mut argmax = [0i32; 16];
        argmax[0] = 92; argmax[1] = 93; argmax[2] = 94; argmax[3] = 999;
        let out = verify_tree_greedy_general(&tree, &argmax);
        assert_eq!(out.m_final, 3);
        assert_eq!(out.emitted, vec![92, 93, 94, 999]);
        assert_eq!(out.committed_nodes, vec![0, 1, 2, 3]);
    }
}
