// The end of a step: the output projection over every row, and the commit.
#include "dflash.metalh"
#include "lanes.metalh"

// Grid 160 (8 x 20 M5 cores), 320 threads (10 simdgroups/TG).
template <ushort R>
inline void vocab_rows(uint rows, device const half* mix_h, device const uchar* output_proj, device long* best, uint lid, uint tg, uint ngrid) {
    constexpr uint G = R / 8u;
    const uint lane = lid & 31u, sid = lid >> 5u;
    const A10Mat<FMT_Q6K> M(output_proj, VOCAB, HIDDEN);
    const uint r0 = l32_r0(lane), c0 = l32_c0(lane), c1 = c0 + 16u;
    const uint ntiles = VOCAB / 32u;
    float best_v[G];
    uint best_id[G];
    for (uint g = 0u; g < G; ++g) { best_v[g] = -INFINITY; best_id[g] = 0u; }
    for (uint t = tg * OUT_WARPS_V + sid; t < ntiles; t += ngrid * OUT_WARPS_V) {
        float4 o[A10_O(R)];
        a10_matrix_dev<FMT_Q6K, R>(M, t, const_cast<device half*>(mix_h), HIDDEN, (device const float*)nullptr, 0u, HIDDEN / 32u, lane, nullptr, o);
        const uint id0 = t * 32u + c0, id1 = t * 32u + c1;
        for (uint g = 0u; g < G; ++g)
            for (uint i = 0u; i < 4u; ++i) {
                const float a = o[2u * g][i], b = o[2u * g + 1u][i];
                if (a > best_v[g] || (a == best_v[g] && id0 + i < best_id[g])) { best_v[g] = a; best_id[g] = id0 + i; }
                if (b > best_v[g] || (b == best_v[g] && id1 + i < best_id[g])) { best_v[g] = b; best_id[g] = id1 + i; }
            }
    }
    for (uint g = 0u; g < G; ++g) {
        ulong k = rank_key(best_v[g], best_id[g]);
        const ulong k1 = shfl_xor64(k, 1u); k = k1 > k ? k1 : k;
        const ulong k8 = shfl_xor64(k, 8u); k = k8 > k ? k8 : k;
        if (r0 + 8u * g < rows && c0 == 0u) atomic_max_explicit(reinterpret_cast<device atomic_ulong*>(best) + r0 + 8u * g, k, memory_order_relaxed);
    }
}
[[max_total_threads_per_threadgroup(320)]]
kernel void vocab(device const uint* verify_rows [[buffer(0)]], device const half* mix_h [[buffer(1)]],
                  device const uchar* output_proj [[buffer(2)]], device long* best [[buffer(3)]],
                  uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]],
                  uint ngrid [[threadgroups_per_grid]]) {
    const uint rows = verify_rows[0];
    BY_ROWS(rows, (vocab_rows<R>(rows, mix_h, output_proj, best, lid, tg, ngrid)));
}

// The step's commit.
//! entry commit
//! Commit a verified step: the accepted ids, the cursor, what is pending and where the drafter's new context starts.
//! stream: at-next-position
//! cursor-index: 0
//! rows-max: 16
[[max_total_threads_per_threadgroup(32)]]
kernel void commit(device const uint* verify_rows [[buffer(0)]], device long* best [[buffer(1)]], device uint* row_tok [[buffer(2)]],
                   device uint* seq_tok [[buffer(3)]], device uint* all_ids [[buffer(4)]], device uint* cursor [[buffer(5)]],
                   device uint* gdn_prev [[buffer(6)]], device uint* draft_pos [[buffer(7)]], device uint* generation_end [[buffer(8)]],
                   device const uint* stop_ids [[buffer(9)]], constant uint& stop_count [[buffer(10)]], constant uint& max_seq [[buffer(11)]],
                   device const uint* tree [[buffer(12)]], device uint* tree_path [[buffer(13)]], device uint* df_wide [[buffer(14)]],
                   device uint* df_tok [[buffer(15)]], device const float* df_p [[buffer(16)]], device float* df_cal [[buffer(17)]],
                   uint lid [[thread_index_in_threadgroup]]) {
    if (lid) return;
    uint ids[ROWS], a = 0u;
    for (uint r = 0u; r < ROWS; r++) { ids[r] = rank_id(ulong(best[r])); best[r] = 0; }
    const uint p = cursor[0], end = min(generation_end[0], max_seq - 1u);
    draft_pos[0] = p;
    if (p >= end) {
        for (uint k = 0u; k < ROWS; k++) tree_path[k] = k;
        gdn_prev[0] = p;
        gdn_prev[1] = p;
        return;
    }
    // The tree's walk: from the root, the child whose draft is the token its parent's row chose. path[k] the row at depth k.
    uint path[ROWS], at = 0u;
    path[0] = 0u;
    for (uint r = 1u; r < verify_rows[0]; r++) {
        if (tree_parent(tree, r) == at && row_tok[r] == ids[at]) { path[++a] = r; at = r; }
    }
    {
        uint right = 0u;
        for (uint k = 1u; k <= a; k++) right |= 1u << path[k];
        float hit = df_cal[0], sum = df_cal[1];
        for (uint r = 1u; r < verify_rows[0]; r++)
            if (df_p[r] > 0.0f) { sum += df_p[r]; hit += float((right >> r) & 1u); }
        df_cal[0] = hit; df_cal[1] = sum;
    }
    a = min(a, end - p - 1u);
    for (uint k = 0u; k <= a; k++) {
        bool stop = false;
        for (uint s = 0u; s < stop_count; s++) stop = stop || ids[path[k]] == stop_ids[s];
        if (stop) { a = k; generation_end[0] = p + a + 1u; }
    }
    bool above = false;
    for (uint k = 0u; k <= a; k++) {
        const uint id = ids[path[k]];
        all_ids[p + 1u + k] = id;
        seq_tok[p + 1u + k] = id;
        above = above || (id >= DF_DRAFT_ROWS && id < ADDED_TOKENS_BASE);
    }
    const uint wide = df_wide[0];
    df_wide[0] = above ? DF_WIDE_STEPS : (wide != 0u ? wide - 1u : 0u);
    for (uint k = 0u; k < ROWS; k++) tree_path[k] = k <= a ? path[k] : k;
    row_tok[0] = ids[path[a]];
    df_tok[0] = row_tok[0];
    df_tok[1] = DF_MASK;
    gdn_prev[0] = p;
    gdn_prev[1] = p;
    cursor[0] = p + a + 1u;
    all_ids[0] = p + a + 1u;
}
