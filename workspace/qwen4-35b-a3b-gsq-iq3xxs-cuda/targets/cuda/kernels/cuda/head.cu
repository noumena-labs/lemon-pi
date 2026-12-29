// The end of a step: the output projection over every row, and the commit.
#include "head.cuh"

// Grid 82, 320 threads.
extern "C" __global__ void vocab(const u32* __restrict__ verify_rows, const float* __restrict__ mix, const u32* __restrict__ attn_amax, const u8* __restrict__ output_proj, u64* __restrict__ best) {
    vocab_walk(verify_rows[0], mix, attn_amax, output_proj, best, nullptr);
}

// The step's commit.
//! entry commit
//! Commit a verified step: the accepted ids, the cursor, what is pending and where the drafter's new context starts.
//! stream: at-next-position
//! cursor-index: 0
//! rows-max: 8
extern "C" __global__ void commit(const u32* __restrict__ verify_rows, u64* __restrict__ best, u32* __restrict__ row_tok, u32* __restrict__ seq_tok, u32* __restrict__ all_ids, u32* __restrict__ cursor, u32* __restrict__ gdn_prev,
                                  u32* __restrict__ draft_pos, u32* __restrict__ generation_end, const u32* __restrict__ stop_ids, u32 stop_count, u32 max_seq,
                                  const u32* __restrict__ tree, u32* __restrict__ tree_path, u32* __restrict__ df_wide) {
    if (threadIdx.x) return;
    u32 ids[ROWS], a = 0u;
    for (u32 r = 0u; r < ROWS; r++) { ids[r] = rank_id(best[r]); best[r] = 0ull; }
    const u32 p = cursor[0], end = min(generation_end[0], max_seq - 1u);
    draft_pos[0] = p;
    if (p >= end) {
        for (u32 k = 0u; k < ROWS; k++) tree_path[k] = k;
        gdn_prev[0] = p;
        gdn_prev[1] = p;
        return;
    }
    // The tree's walk: from the root, the child whose draft is the token its parent's row chose. path[k] the row at depth k.
    u32 path[ROWS], at = 0u;
    path[0] = 0u;
    for (u32 r = 1u; r < verify_rows[0]; r++) {
        if (((tree[r] >> 16) & 0xffu) == at && row_tok[r] == ids[at]) { path[++a] = r; at = r; }
    }
    a = min(a, end - p - 1u);
    for (u32 k = 0u; k <= a; k++) {
        bool stop = false;
        for (u32 s = 0u; s < stop_count; s++) stop = stop || ids[path[k]] == stop_ids[s];
        if (stop) { a = k; generation_end[0] = p + a + 1u; }
    }
    bool above = false;
    for (u32 k = 0u; k <= a; k++) {
        const u32 id = ids[path[k]];
        all_ids[p + 1u + k] = id;
        seq_tok[p + 1u + k] = id;
        above = above || (id >= DF_DRAFT_ROWS && id < ADDED_TOKENS_BASE);
    }
    const u32 wide = df_wide[0];
    df_wide[0] = above ? DF_WIDE_STEPS : (wide != 0u ? wide - 1u : 0u);
    for (u32 k = 0u; k < ROWS; k++) tree_path[k] = k <= a ? path[k] : k;
    row_tok[0] = ids[path[a]];
    gdn_prev[0] = p;
    gdn_prev[1] = p;
    cursor[0] = p + a + 1u;
    all_ids[0] = p + a + 1u;
}
