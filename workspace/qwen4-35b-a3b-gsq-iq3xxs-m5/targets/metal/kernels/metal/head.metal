// The end of a step: the output projection over every row, and the commit.
#include "dflash.metalh"
#include "lanes.metalh"

constant HeadTiles ALL_TILES = {HEAD_TILES, HEAD_TILES, 0u};
[[max_total_threads_per_threadgroup(320)]]
kernel void vocab_rough(device const uint* verify_rows [[buffer(0)]], device const half* mix_h [[buffer(1)]], device const uchar* output_proj [[buffer(2)]],
                        device half* head_tiles [[buffer(3)]], device uint* head_top [[buffer(4)]],
                        uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint ngrid [[threadgroups_per_grid]]) {
    const uint rows = verify_rows[0], g = tg * OUT_WARPS_V + (lid >> 5u), ng = ngrid * OUT_WARPS_V;
    BY_ROWS(rows, (head_rough<R>(mix_h, output_proj, ALL_TILES, head_tiles, reinterpret_cast<device atomic_uint*>(head_top), rows, lid & 31u, g, ng)));
}

// The exact one, over the tiles it leaves: one 64-bit atomic max rank key a row into `best`.
template <ushort R>
inline void vocab_rows(uint rows, device const half* mix_h, device const uchar* output_proj, device const half* head_tiles, device const uint* head_top,
                       device atomic_ulong* best, uint lane, uint g, uint ng) {
    ulong key[R / 8u];
    if (!head_exact<R>(mix_h, output_proj, ALL_TILES, head_tiles, head_top, HEAD_MARGIN, 0u, rows, lane, g, ng, key)) return;
    for (uint q = 0u; q < R / 8u; ++q) {
        const uint r = l32_r0(lane) + 8u * q;
        if (l32_c0(lane) == 0u && r < rows) atomic_max_explicit(best + r, key[q], memory_order_relaxed);
    }
}
[[max_total_threads_per_threadgroup(320)]]
kernel void vocab(device const uint* verify_rows [[buffer(0)]], device const half* mix_h [[buffer(1)]], device const uchar* output_proj [[buffer(2)]],
                  device const half* head_tiles [[buffer(3)]], device const uint* head_top [[buffer(4)]], device long* best [[buffer(5)]],
                  uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint ngrid [[threadgroups_per_grid]]) {
    const uint rows = verify_rows[0], g = tg * OUT_WARPS_V + (lid >> 5u), ng = ngrid * OUT_WARPS_V;
    BY_ROWS(rows, (vocab_rows<R>(rows, mix_h, output_proj, head_tiles, head_top, reinterpret_cast<device atomic_ulong*>(best), lid & 31u, g, ng)));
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
