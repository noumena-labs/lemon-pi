// The prompt pass's end: the last row's residual as the decode step leaves one, so the step's own head reads it.
#include "prefill.metalh"
#include "dflash.metalh"  // DF_MASK, which pf_commit writes into df_tok

// The last row's streams (halves) into `res` row 0 as floats.
struct LastRow {
    device const half* pres;
    uint r, hb;
    float operator()(uint, uint s, uint i) const { return float(pres[((ulong(hb) * STREAMS + s) * PT + r) * 32u + i]); }
};
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_last(device const half* pres [[buffer(0)]], device const uint* rows [[buffer(1)]], device const float* output_hc_norm [[buffer(2)]],
                    device half* hc_y [[buffer(3)]], device float* res [[buffer(4)]],
                    device float* attn_ss [[buffer(5)]], device uint* attn_amax [[buffer(6)]], device uint* verify_rows [[buffer(7)]],
                    uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    grid_zero(attn_amax, STEP_ROWS * 8u, hb * HC_THREADS + lid, HIDDEN_BLOCKS * HC_THREADS);
    if (hb == 0u && lid == 0u) verify_rows[0] = 1u;  // the head's launches after this one read it
    const LastRow out{pres, rows[0] - 1u, hb};
    hc_write<true, true>(out, 1u, hb, nullptr, res, nullptr, output_hc_norm, hc_y, attn_ss, lid);
}

// The prompt's next token, under the decode step's contract (head.metal `commit`).
//! entry pf_commit
//! The first token after a prompt, under the contract of `commit`.
//! stream: at-next-position
//! cursor-index: 0
[[max_total_threads_per_threadgroup(32)]]
kernel void pf_commit(device long* best [[buffer(0)]], device const uint* rows [[buffer(1)]], device uint* row_tok [[buffer(2)]], device uint* seq_tok [[buffer(3)]],
                      device uint* all_ids [[buffer(4)]], device uint* cursor [[buffer(5)]], device uint* gdn_prev [[buffer(6)]], device uint* verify_rows [[buffer(7)]],
                      device uint* generation_end [[buffer(8)]], device const uint* stop_ids [[buffer(9)]], constant uint& stop_count [[buffer(10)]],
                      device uint* df_tok [[buffer(11)]], device float* df_cal [[buffer(12)]], uint lid [[thread_index_in_threadgroup]]) {
    if (lid) return;
    const uint id = ~uint(ulong(best[0])), p = cursor[0] + rows[0];
    for (uint r = 0u; r < STEP_ROWS; ++r) best[r] = 0;
    for (uint s = 0u; s < stop_count; ++s) if (id == stop_ids[s]) generation_end[0] = p;
    all_ids[p] = id;
    all_ids[0] = p;
    seq_tok[p] = id;
    row_tok[0] = id;
    df_tok[0] = id;
    df_tok[1] = DF_MASK;
    cursor[0] = p;
    gdn_prev[0] = p - min(rows[0], PROMPT_TAIL);
    gdn_prev[1] = p;
    verify_rows[0] = 0u;  // the drafter's context is written: its next pass adds no row
    df_cal[0] = 0.0f;
    df_cal[1] = 0.0f;
}
