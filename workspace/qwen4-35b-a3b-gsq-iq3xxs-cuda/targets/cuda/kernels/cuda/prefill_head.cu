#include "prefill.cuh"

// Grid HIDDEN_BLOCKS, 256 threads.
extern "C" __global__ void pf_last(const half* __restrict__ pres, const u32* __restrict__ rows, const float* __restrict__ output_hc_norm, const u8* __restrict__ output_hc_down,
                                   float* __restrict__ res, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, u32* __restrict__ attn_amax, u32* __restrict__ verify_rows) {
    grid_zero(attn_amax, STEP_ROWS * 8u);
    if (blockIdx.x == 0u && threadIdx.x == 0u) verify_rows[0] = 1u;  // the head's launches after this one read it
    __shared__ HcStage<1u, true> st;  // output_hc_down is BF16
    const u32 hb = blockIdx.x, r = rows[0] - 1u;
    HcAhead<1u, 8u, true, true> ahead;
    ahead.load(0u, hb, nullptr, nullptr, output_hc_norm, output_hc_down);
    const auto out = [&](u32, u32 s, u32 i) { return __half2float(pres[(((size_t)hb * STREAMS + s) * PT + r) * 32u + i]); };
    hc_write<1u, 8u, true, decltype(out), true>(out, 0u, hb, res, attn_lo, attn_ss, st, ahead);
}

// The prompt's next token, under the decode step's contract (head.cu `commit`).
//! entry pf_commit
//! The first token after a prompt, under the contract of `commit`.
//! stream: at-next-position
//! cursor-index: 0
extern "C" __global__ void pf_commit(u64* __restrict__ best, const u32* __restrict__ rows, u32* __restrict__ row_tok, u32* __restrict__ seq_tok, u32* __restrict__ all_ids, u32* __restrict__ cursor,
                                     u32* __restrict__ gdn_prev, u32* __restrict__ verify_rows, u32* __restrict__ generation_end, const u32* __restrict__ stop_ids,
                                     u32 stop_count, u32 tokens) {
    if (threadIdx.x) return;
    const u32 id = ~(u32)best[0], p = cursor[0] + rows[0];  // head.cuh `rank_key`
    for (u32 r = 0u; r < STEP_ROWS; r++) best[r] = 0ull;
    for (u32 s = 0u; s < stop_count; s++) if (id == stop_ids[s]) generation_end[0] = p;
    all_ids[p] = id;
    all_ids[0] = p;
    seq_tok[p] = id;
    row_tok[0] = id;
    cursor[0] = p;
    gdn_prev[0] = p - min(tokens, PROMPT_TAIL);
    gdn_prev[1] = p;  // and every pooled indexer key is made
    verify_rows[0] = 0u;  // the drafter's context is written: its next pass adds no row
}
