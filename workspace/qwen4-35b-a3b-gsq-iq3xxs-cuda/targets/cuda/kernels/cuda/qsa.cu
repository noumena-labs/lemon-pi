// The model's QSA attention layers (qsa.cuh): the projections in the checkpoint's formats, an entry a format.
#include "qsa.cuh"
#include "mixer.cuh"

// Grid 74, 288 threads (qsa.cuh).
extern "C" __launch_bounds__(288) __global__ void qsa_in_q4k(const u32* __restrict__ verify_rows, const float* __restrict__ mix, const u8* __restrict__ attn_q8, const u8* __restrict__ attn_qkv, const u8* __restrict__ attn_kv, const float* __restrict__ attn_q_norm,
                                  const float* __restrict__ attn_k_norm, const u8* __restrict__ indexer_kq, const float* __restrict__ indexer_q_norm,
                                  const float* __restrict__ indexer_k_norm, const u32* __restrict__ cursor, const u32* __restrict__ rope_shift, u8* __restrict__ aq, float* __restrict__ aq_d, float* __restrict__ agz, u8* __restrict__ kv_k,
                                  u8* __restrict__ kv_v, float* __restrict__ kv_d, float* __restrict__ idx_raw, half* __restrict__ idx_pool, half* __restrict__ idx_vpool, half* __restrict__ idx_q, float4* __restrict__ qsa_part,
                                  u32* __restrict__ qsa_ticket, const u32* __restrict__ tree, const u32* __restrict__ gdn_prev) {
    qsa_in_body<TileK<0u>>(verify_rows[0], mix, attn_q8, attn_qkv, attn_kv, attn_q_norm, attn_k_norm, indexer_kq, indexer_q_norm, indexer_k_norm, cursor, rope_shift[0], aq, aq_d, agz, kv_k, kv_v, kv_d, idx_raw, idx_pool, idx_vpool, idx_q, qsa_part, qsa_ticket, tree, gdn_prev);
}
extern "C" __launch_bounds__(288) __global__ void qsa_in_q5k(const u32* __restrict__ verify_rows, const float* __restrict__ mix, const u8* __restrict__ attn_q8, const u8* __restrict__ attn_qkv, const u8* __restrict__ attn_kv, const float* __restrict__ attn_q_norm,
                                  const float* __restrict__ attn_k_norm, const u8* __restrict__ indexer_kq, const float* __restrict__ indexer_q_norm,
                                  const float* __restrict__ indexer_k_norm, const u32* __restrict__ cursor, const u32* __restrict__ rope_shift, u8* __restrict__ aq, float* __restrict__ aq_d, float* __restrict__ agz, u8* __restrict__ kv_k,
                                  u8* __restrict__ kv_v, float* __restrict__ kv_d, float* __restrict__ idx_raw, half* __restrict__ idx_pool, half* __restrict__ idx_vpool, half* __restrict__ idx_q, float4* __restrict__ qsa_part,
                                  u32* __restrict__ qsa_ticket, const u32* __restrict__ tree, const u32* __restrict__ gdn_prev) {
    qsa_in_body<TileK<1u>>(verify_rows[0], mix, attn_q8, attn_qkv, attn_kv, attn_q_norm, attn_k_norm, indexer_kq, indexer_q_norm, indexer_k_norm, cursor, rope_shift[0], aq, aq_d, agz, kv_k, kv_v, kv_d, idx_raw, idx_pool, idx_vpool, idx_q, qsa_part, qsa_ticket, tree, gdn_prev);
}
extern "C" __launch_bounds__(288) __global__ void qsa_in_iq4xs(const u32* __restrict__ verify_rows, const float* __restrict__ mix, const u8* __restrict__ attn_q8, const u8* __restrict__ attn_qkv, const u8* __restrict__ attn_kv, const float* __restrict__ attn_q_norm,
                                  const float* __restrict__ attn_k_norm, const u8* __restrict__ indexer_kq, const float* __restrict__ indexer_q_norm,
                                  const float* __restrict__ indexer_k_norm, const u32* __restrict__ cursor, const u32* __restrict__ rope_shift, u8* __restrict__ aq, float* __restrict__ aq_d, float* __restrict__ agz, u8* __restrict__ kv_k,
                                  u8* __restrict__ kv_v, float* __restrict__ kv_d, float* __restrict__ idx_raw, half* __restrict__ idx_pool, half* __restrict__ idx_vpool, half* __restrict__ idx_q, float4* __restrict__ qsa_part,
                                  u32* __restrict__ qsa_ticket, const u32* __restrict__ tree, const u32* __restrict__ gdn_prev) {
    qsa_in_body<TileI4>(verify_rows[0], mix, attn_q8, attn_qkv, attn_kv, attn_q_norm, attn_k_norm, indexer_kq, indexer_q_norm, indexer_k_norm, cursor, rope_shift[0], aq, aq_d, agz, kv_k, kv_v, kv_d, idx_raw, idx_pool, idx_vpool, idx_q, qsa_part, qsa_ticket, tree, gdn_prev);
}
// Grid 82, 256 threads.
extern "C" __global__ void idx_score(const u32* __restrict__ verify_rows, const half* __restrict__ idx_q, const half* __restrict__ idx_pool, const u32* __restrict__ cursor, u32 max_seq, half* __restrict__ block_score) {
    idx_score_body(verify_rows, idx_q, idx_pool, cursor, max_seq, block_score);
}
// Grid ROWS, 1024 threads.
extern "C" __global__ void idx_select(const u32* __restrict__ verify_rows, half* __restrict__ block_score, const u32* __restrict__ cursor, u32 max_seq, const u32* __restrict__ tree,
                                      const half* __restrict__ idx_q, const half* __restrict__ idx_vpool, u32* __restrict__ qsa_list, u32* __restrict__ qsa_count) {
    idx_select_body(verify_rows, block_score, cursor, max_seq, tree, idx_q, idx_vpool, qsa_list, qsa_count);
}
// Grid 82, 256 threads.
extern "C" __global__ void qsa_score(const u8* __restrict__ aq, const float* __restrict__ aq_d, const u8* __restrict__ kv_k, const float* __restrict__ kv_d, const u32* __restrict__ qsa_list, const u32* __restrict__ qsa_count,
                                     const u32* __restrict__ cursor, float* __restrict__ qsa_s, u32* __restrict__ qsa_max, const u32* __restrict__ tree) {
    qsa_score_body(aq, aq_d, kv_k, kv_d, qsa_list, qsa_count, cursor, qsa_s, qsa_max, tree);
}
// Grid 32 ROWS, 256 threads.
extern "C" __launch_bounds__(256, 4) __global__ void qsa_value(const float* __restrict__ qsa_s, const u32* __restrict__ qsa_max, const u8* __restrict__ kv_v, const float* __restrict__ kv_d, const u32* __restrict__ qsa_list,
                                     const u32* __restrict__ qsa_count, const float* __restrict__ agz, float* __restrict__ gated, u8* __restrict__ gated_q8, u32* __restrict__ value_ticket,
                                     const u32* __restrict__ cursor, const u32* __restrict__ tree) {
    qsa_value_body(qsa_s, qsa_max, kv_v, kv_d, qsa_list, qsa_count, agz, gated, gated_q8, value_ticket, cursor, tree);
}
// Grid HIDDEN_BLOCKS, 512 threads: the out-projection into the streams, then the FFN half's input (mixer.cuh `ffn_up`).
template<class W> __device__ __forceinline__ void qsa_out_body(const u32* __restrict__ verify_rows, const u8* __restrict__ gated_q8, const u8* __restrict__ attn_output, float* __restrict__ hc_gains,
                                   float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                   const u8* __restrict__ hc_ffn_up, const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                   i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, i64* __restrict__ ba_sum,
                                   u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                   u32* __restrict__ grid_bar) {
    __shared__ union { OutShared<W> out; UpShared<Tile8> up; } sh;
    mixer_out<W>(sh.out, nullptr, attn_output, hc_gains, res, hc_ffn_norm, hc_ffn_down, ffn_lo, ffn_ss, verify_rows[0], gated_q8,
                 hc_ffn_up + (size_t)blockIdx.x * 8u * Tile8::BYTES, 8u * Tile8::BYTES,
                 ffn_router + (size_t)blockIdx.x * (EXPERTS + 1u) * HIDDEN_BLOCK * 2u, (EXPERTS + 1u) * HIDDEN_BLOCK * 2u);
    ffn_up(sh.up, verify_rows[0], ffn_lo, ffn_ss, res, hc_ffn_norm, hc_ffn_up, ffn_router, mix, ffn_amax, hc_gains, router_sum, attn_lo, attn_ss, ba_sum, attn_amax, qsa_max, mix_q8, ffn_ticket, grid_bar);
}
extern "C" __launch_bounds__(512) __global__ void qsa_out_q4k(const u32* __restrict__ verify_rows, const u8* __restrict__ gated_q8, const u8* __restrict__ attn_output, float* __restrict__ hc_gains,
                                   float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                   const u8* __restrict__ hc_ffn_up, const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                   i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, i64* __restrict__ ba_sum,
                                   u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                   u32* __restrict__ grid_bar) {
    qsa_out_body<TileK<0u>>(verify_rows, gated_q8, attn_output, hc_gains, res, hc_ffn_norm, hc_ffn_down, ffn_lo, ffn_ss, hc_ffn_up, ffn_router, mix, ffn_amax, router_sum, attn_lo, attn_ss, ba_sum, attn_amax, qsa_max, mix_q8, ffn_ticket, grid_bar);
}
extern "C" __launch_bounds__(512) __global__ void qsa_out_q5k(const u32* __restrict__ verify_rows, const u8* __restrict__ gated_q8, const u8* __restrict__ attn_output, float* __restrict__ hc_gains,
                                   float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                   const u8* __restrict__ hc_ffn_up, const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                   i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, i64* __restrict__ ba_sum,
                                   u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                   u32* __restrict__ grid_bar) {
    qsa_out_body<TileK<1u>>(verify_rows, gated_q8, attn_output, hc_gains, res, hc_ffn_norm, hc_ffn_down, ffn_lo, ffn_ss, hc_ffn_up, ffn_router, mix, ffn_amax, router_sum, attn_lo, attn_ss, ba_sum, attn_amax, qsa_max, mix_q8, ffn_ticket, grid_bar);
}
extern "C" __launch_bounds__(512) __global__ void qsa_out_q6k(const u32* __restrict__ verify_rows, const u8* __restrict__ gated_q8, const u8* __restrict__ attn_output, float* __restrict__ hc_gains,
                                   float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                   const u8* __restrict__ hc_ffn_up, const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                   i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, i64* __restrict__ ba_sum,
                                   u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                   u32* __restrict__ grid_bar) {
    qsa_out_body<Tile6>(verify_rows, gated_q8, attn_output, hc_gains, res, hc_ffn_norm, hc_ffn_down, ffn_lo, ffn_ss, hc_ffn_up, ffn_router, mix, ffn_amax, router_sum, attn_lo, attn_ss, ba_sum, attn_amax, qsa_max, mix_q8, ffn_ticket, grid_bar);
}
