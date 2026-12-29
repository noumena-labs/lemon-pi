// The model's mixture of experts (moe.cuh), an entry a format.
#include "moe.cuh"

extern "C" __launch_bounds__(512) __global__ void moe_gate_up_iq3xxs(const u32* __restrict__ verify_rows, const i64* __restrict__ router_sum, const u8* __restrict__ mix_q8, const float* __restrict__ mix, const u8* __restrict__ ffn_gu_exps,
                                        const u8* __restrict__ ffn_gu_shexp, uint2* __restrict__ moe_ids, float* __restrict__ moe_p, float* __restrict__ mid, u32* __restrict__ mid_amax) {
    gate_up<FMT_IQ3XXS>(verify_rows, router_sum, mix_q8, mix, ffn_gu_exps, ffn_gu_shexp, moe_ids, moe_p, mid, mid_amax);
}
extern "C" __launch_bounds__(640) __global__ void moe_down_iq3s(const u32* __restrict__ verify_rows, const uint2* __restrict__ moe_ids, const float* __restrict__ moe_p, const float* __restrict__ mid, const u32* __restrict__ mid_amax,
                                     const u8* __restrict__ ffn_down_exps, const u8* __restrict__ ffn_down_shexp, const float* __restrict__ hc_gains, float* __restrict__ res,
                                     const float* __restrict__ hc_next_norm, const u8* __restrict__ hc_next_down, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss) {
    down<FMT_IQ3S>(verify_rows, moe_ids, moe_p, mid, mid_amax, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_next_down, attn_lo, attn_ss);
}
extern "C" __launch_bounds__(512) __global__ void moe_gate_up_iq1m(const u32* __restrict__ verify_rows, const i64* __restrict__ router_sum, const u8* __restrict__ mix_q8, const float* __restrict__ mix, const u8* __restrict__ ffn_gu_exps,
                                        const u8* __restrict__ ffn_gu_shexp, uint2* __restrict__ moe_ids, float* __restrict__ moe_p, float* __restrict__ mid, u32* __restrict__ mid_amax) {
    gate_up<FMT_IQ1M>(verify_rows, router_sum, mix_q8, mix, ffn_gu_exps, ffn_gu_shexp, moe_ids, moe_p, mid, mid_amax);
}
extern "C" __launch_bounds__(512) __global__ void moe_gate_up_iq2xxs(const u32* __restrict__ verify_rows, const i64* __restrict__ router_sum, const u8* __restrict__ mix_q8, const float* __restrict__ mix, const u8* __restrict__ ffn_gu_exps,
                                        const u8* __restrict__ ffn_gu_shexp, uint2* __restrict__ moe_ids, float* __restrict__ moe_p, float* __restrict__ mid, u32* __restrict__ mid_amax) {
    gate_up<FMT_IQ2XXS>(verify_rows, router_sum, mix_q8, mix, ffn_gu_exps, ffn_gu_shexp, moe_ids, moe_p, mid, mid_amax);
}
extern "C" __launch_bounds__(512) __global__ void moe_gate_up_iq2xs(const u32* __restrict__ verify_rows, const i64* __restrict__ router_sum, const u8* __restrict__ mix_q8, const float* __restrict__ mix, const u8* __restrict__ ffn_gu_exps,
                                        const u8* __restrict__ ffn_gu_shexp, uint2* __restrict__ moe_ids, float* __restrict__ moe_p, float* __restrict__ mid, u32* __restrict__ mid_amax) {
    gate_up<FMT_IQ2XS>(verify_rows, router_sum, mix_q8, mix, ffn_gu_exps, ffn_gu_shexp, moe_ids, moe_p, mid, mid_amax);
}
extern "C" __launch_bounds__(512) __global__ void moe_gate_up_iq2s(const u32* __restrict__ verify_rows, const i64* __restrict__ router_sum, const u8* __restrict__ mix_q8, const float* __restrict__ mix, const u8* __restrict__ ffn_gu_exps,
                                        const u8* __restrict__ ffn_gu_shexp, uint2* __restrict__ moe_ids, float* __restrict__ moe_p, float* __restrict__ mid, u32* __restrict__ mid_amax) {
    gate_up<FMT_IQ2S>(verify_rows, router_sum, mix_q8, mix, ffn_gu_exps, ffn_gu_shexp, moe_ids, moe_p, mid, mid_amax);
}
extern "C" __launch_bounds__(512) __global__ void moe_gate_up_iq3s(const u32* __restrict__ verify_rows, const i64* __restrict__ router_sum, const u8* __restrict__ mix_q8, const float* __restrict__ mix, const u8* __restrict__ ffn_gu_exps,
                                        const u8* __restrict__ ffn_gu_shexp, uint2* __restrict__ moe_ids, float* __restrict__ moe_p, float* __restrict__ mid, u32* __restrict__ mid_amax) {
    gate_up<FMT_IQ3S>(verify_rows, router_sum, mix_q8, mix, ffn_gu_exps, ffn_gu_shexp, moe_ids, moe_p, mid, mid_amax);
}
extern "C" __launch_bounds__(640) __global__ void moe_down_iq2xxs(const u32* __restrict__ verify_rows, const uint2* __restrict__ moe_ids, const float* __restrict__ moe_p, const float* __restrict__ mid, const u32* __restrict__ mid_amax,
                                     const u8* __restrict__ ffn_down_exps, const u8* __restrict__ ffn_down_shexp, const float* __restrict__ hc_gains, float* __restrict__ res,
                                     const float* __restrict__ hc_next_norm, const u8* __restrict__ hc_next_down, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss) {
    down<FMT_IQ2XXS>(verify_rows, moe_ids, moe_p, mid, mid_amax, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_next_down, attn_lo, attn_ss);
}
extern "C" __launch_bounds__(640) __global__ void moe_down_iq2xs(const u32* __restrict__ verify_rows, const uint2* __restrict__ moe_ids, const float* __restrict__ moe_p, const float* __restrict__ mid, const u32* __restrict__ mid_amax,
                                     const u8* __restrict__ ffn_down_exps, const u8* __restrict__ ffn_down_shexp, const float* __restrict__ hc_gains, float* __restrict__ res,
                                     const float* __restrict__ hc_next_norm, const u8* __restrict__ hc_next_down, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss) {
    down<FMT_IQ2XS>(verify_rows, moe_ids, moe_p, mid, mid_amax, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_next_down, attn_lo, attn_ss);
}
extern "C" __launch_bounds__(640) __global__ void moe_down_iq2s(const u32* __restrict__ verify_rows, const uint2* __restrict__ moe_ids, const float* __restrict__ moe_p, const float* __restrict__ mid, const u32* __restrict__ mid_amax,
                                     const u8* __restrict__ ffn_down_exps, const u8* __restrict__ ffn_down_shexp, const float* __restrict__ hc_gains, float* __restrict__ res,
                                     const float* __restrict__ hc_next_norm, const u8* __restrict__ hc_next_down, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss) {
    down<FMT_IQ2S>(verify_rows, moe_ids, moe_p, mid, mid_amax, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_next_down, attn_lo, attn_ss);
}
extern "C" __launch_bounds__(640) __global__ void moe_down_iq3xxs(const u32* __restrict__ verify_rows, const uint2* __restrict__ moe_ids, const float* __restrict__ moe_p, const float* __restrict__ mid, const u32* __restrict__ mid_amax,
                                     const u8* __restrict__ ffn_down_exps, const u8* __restrict__ ffn_down_shexp, const float* __restrict__ hc_gains, float* __restrict__ res,
                                     const float* __restrict__ hc_next_norm, const u8* __restrict__ hc_next_down, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss) {
    down<FMT_IQ3XXS>(verify_rows, moe_ids, moe_p, mid, mid_amax, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_next_down, attn_lo, attn_ss);
}
// Layer 39: the next mixer is the output's, whose `down` is BF16.
extern "C" __launch_bounds__(640) __global__ void moe_down_iq3s_last(const u32* __restrict__ verify_rows, const uint2* __restrict__ moe_ids, const float* __restrict__ moe_p, const float* __restrict__ mid, const u32* __restrict__ mid_amax,
                                          const u8* __restrict__ ffn_down_exps, const u8* __restrict__ ffn_down_shexp, const float* __restrict__ hc_gains, float* __restrict__ res,
                                          const float* __restrict__ hc_next_norm, const u8* __restrict__ hc_next_down, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss) {
    down<FMT_IQ3S, true, true>(verify_rows, moe_ids, moe_p, mid, mid_amax, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_next_down, attn_lo, attn_ss);
}
extern "C" __launch_bounds__(640) __global__ void moe_down_first(const u32* __restrict__ verify_rows, const uint2* __restrict__ moe_ids, const float* __restrict__ moe_p, const float* __restrict__ mid, const u32* __restrict__ mid_amax,
                                          const u8* __restrict__ ffn_down_exps, const u8* __restrict__ ffn_down_shexp, const float* __restrict__ hc_gains, float* __restrict__ res,
                                          i64* __restrict__ ple_ss) {
    down<FMT_IQ3S, false>(verify_rows, moe_ids, moe_p, mid, mid_amax, ffn_down_exps, ffn_down_shexp, hc_gains, res, nullptr, nullptr, nullptr, ple_ss);
}
