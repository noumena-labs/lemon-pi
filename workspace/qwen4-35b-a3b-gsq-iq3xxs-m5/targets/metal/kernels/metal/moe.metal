// The model's mixture of experts (moe.metalh) on Apple10 matmul2d.
#include "moe.metalh"

//! entry moe_route
//! The step's routing: each live row's top-8 experts and weights, and the step's distinct experts as a table in `moe_ids`.
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_route(device const uint* verify_rows [[buffer(0)]], device const long* router_sum [[buffer(1)]],
                      device uint* moe_ids [[buffer(2)]], device float* moe_p [[buffer(3)]],
                      uint lid [[thread_index_in_threadgroup]]) {
    threadgroup RouteShared st;
    BY_ROWS(verify_rows[0], (moe_route_rows<R>(st, verify_rows, router_sum, moe_ids, moe_p, lid)));
}
//! entry moe_gate_up_iq1m
//! Gate/up of the shared expert and of every routed expert in the step's table (`moe_ids`), SwiGLU into expert-major `mid`.
//! expert-rows: index=moe_ids table=ffn_gu_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq1m(device const uint* verify_rows [[buffer(0)]],
                             device const uint* moe_ids [[buffer(1)]],
                             device const half* mix_h [[buffer(2)]],
                             device const uchar* ffn_gu_exps [[buffer(3)]],
                             device const uchar* ffn_gu_shexp [[buffer(4)]],
                             device half* mid [[buffer(5)]],
                             device uint* mid_amax [[buffer(6)]], device const half* mix_hx [[buffer(7)]],
                             uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ1M, false> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ1M, false, R>(st, verify_rows, nullptr, const_cast<device uint*>(moe_ids), nullptr, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, nullptr, nullptr, mid_amax, mix_hx, lid, tg, grid)));
}
//! entry moe_gate_up_iq2xxs
//! Gate/up of the shared expert and of every routed expert in the step's table (`moe_ids`), SwiGLU into expert-major `mid`.
//! expert-rows: index=moe_ids table=ffn_gu_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq2xxs(device const uint* verify_rows [[buffer(0)]],
                             device const uint* moe_ids [[buffer(1)]],
                             device const half* mix_h [[buffer(2)]],
                             device const uchar* ffn_gu_exps [[buffer(3)]],
                             device const uchar* ffn_gu_shexp [[buffer(4)]],
                             device half* mid [[buffer(5)]],
                             device const char* mix_q8 [[buffer(6)]],
                             device const float* mix_d [[buffer(7)]],
                             device uint* mid_amax [[buffer(8)]],
                             uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ2XXS, false> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ2XXS, false, R>(st, verify_rows, nullptr, const_cast<device uint*>(moe_ids), nullptr, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, mix_q8, mix_d, mid_amax, nullptr, lid, tg, grid)));
}
//! entry moe_gate_up_iq2xs
//! Gate/up of the shared expert and of every routed expert in the step's table (`moe_ids`), SwiGLU into expert-major `mid`.
//! expert-rows: index=moe_ids table=ffn_gu_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq2xs(device const uint* verify_rows [[buffer(0)]],
                             device const uint* moe_ids [[buffer(1)]],
                             device const half* mix_h [[buffer(2)]],
                             device const uchar* ffn_gu_exps [[buffer(3)]],
                             device const uchar* ffn_gu_shexp [[buffer(4)]],
                             device half* mid [[buffer(5)]],
                             device uint* mid_amax [[buffer(6)]], device const half* mix_hx [[buffer(7)]],
                             uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ2XS, false> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ2XS, false, R>(st, verify_rows, nullptr, const_cast<device uint*>(moe_ids), nullptr, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, nullptr, nullptr, mid_amax, mix_hx, lid, tg, grid)));
}
//! entry moe_gate_up_iq2s
//! Gate/up of the shared expert and of every routed expert in the step's table (`moe_ids`), SwiGLU into expert-major `mid`.
//! expert-rows: index=moe_ids table=ffn_gu_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq2s(device const uint* verify_rows [[buffer(0)]],
                             device const uint* moe_ids [[buffer(1)]],
                             device const half* mix_h [[buffer(2)]],
                             device const uchar* ffn_gu_exps [[buffer(3)]],
                             device const uchar* ffn_gu_shexp [[buffer(4)]],
                             device half* mid [[buffer(5)]],
                             device uint* mid_amax [[buffer(6)]], device const half* mix_hx [[buffer(7)]],
                             uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ2S, false> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ2S, false, R>(st, verify_rows, nullptr, const_cast<device uint*>(moe_ids), nullptr, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, nullptr, nullptr, mid_amax, mix_hx, lid, tg, grid)));
}
//! entry moe_gate_up_iq3xxs
//! Gate/up of the shared expert and of every routed expert in the step's table (`moe_ids`), SwiGLU into expert-major `mid`.
//! expert-rows: index=moe_ids table=ffn_gu_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq3xxs(device const uint* verify_rows [[buffer(0)]],
                             device const uint* moe_ids [[buffer(1)]],
                             device const half* mix_h [[buffer(2)]],
                             device const uchar* ffn_gu_exps [[buffer(3)]],
                             device const uchar* ffn_gu_shexp [[buffer(4)]],
                             device half* mid [[buffer(5)]],
                             device const char* mix_q8 [[buffer(6)]],
                             device const float* mix_d [[buffer(7)]],
                             device uint* mid_amax [[buffer(8)]],
                             uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ3XXS, false> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ3XXS, false, R>(st, verify_rows, nullptr, const_cast<device uint*>(moe_ids), nullptr, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, mix_q8, mix_d, mid_amax, nullptr, lid, tg, grid)));
}
//! entry moe_gate_up_iq3s
//! Gate/up of the shared expert and of every routed expert in the step's table (`moe_ids`), SwiGLU into expert-major `mid`.
//! expert-rows: index=moe_ids table=ffn_gu_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq3s(device const uint* verify_rows [[buffer(0)]],
                             device const uint* moe_ids [[buffer(1)]],
                             device const half* mix_h [[buffer(2)]],
                             device const uchar* ffn_gu_exps [[buffer(3)]],
                             device const uchar* ffn_gu_shexp [[buffer(4)]],
                             device half* mid [[buffer(5)]],
                             device const char* mix_q8 [[buffer(6)]],
                             device const float* mix_d [[buffer(7)]],
                             device uint* mid_amax [[buffer(8)]],
                             uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ3S, false> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ3S, false, R>(st, verify_rows, nullptr, const_cast<device uint*>(moe_ids), nullptr, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, mix_q8, mix_d, mid_amax, nullptr, lid, tg, grid)));
}
// Gate/up for a load that holds every expert (`device.experts_streamed` 0).
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq1m_fused(device const uint* verify_rows [[buffer(0)]], device const long* router_sum [[buffer(1)]], device const half* mix_h [[buffer(2)]],
                                   device const uchar* ffn_gu_exps [[buffer(3)]], device const uchar* ffn_gu_shexp [[buffer(4)]],
                                   device uint* moe_ids [[buffer(5)]], device float* moe_p [[buffer(6)]], device half* mid [[buffer(7)]],
                                   device uint* mid_amax [[buffer(8)]], device const half* mix_hx [[buffer(9)]],
                                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ1M, true> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ1M, true, R>(st, verify_rows, router_sum, moe_ids, moe_p, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, nullptr, nullptr, mid_amax, mix_hx, lid, tg, grid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq2xxs_fused(device const uint* verify_rows [[buffer(0)]], device const long* router_sum [[buffer(1)]], device const half* mix_h [[buffer(2)]],
                                   device const uchar* ffn_gu_exps [[buffer(3)]], device const uchar* ffn_gu_shexp [[buffer(4)]],
                                   device uint* moe_ids [[buffer(5)]], device float* moe_p [[buffer(6)]], device half* mid [[buffer(7)]],
                                   device const char* mix_q8 [[buffer(8)]], device const float* mix_d [[buffer(9)]],
                                   device uint* mid_amax [[buffer(10)]],
                                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ2XXS, true> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ2XXS, true, R>(st, verify_rows, router_sum, moe_ids, moe_p, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, mix_q8, mix_d, mid_amax, nullptr, lid, tg, grid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq2xs_fused(device const uint* verify_rows [[buffer(0)]], device const long* router_sum [[buffer(1)]], device const half* mix_h [[buffer(2)]],
                                   device const uchar* ffn_gu_exps [[buffer(3)]], device const uchar* ffn_gu_shexp [[buffer(4)]],
                                   device uint* moe_ids [[buffer(5)]], device float* moe_p [[buffer(6)]], device half* mid [[buffer(7)]],
                                   device uint* mid_amax [[buffer(8)]], device const half* mix_hx [[buffer(9)]],
                                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ2XS, true> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ2XS, true, R>(st, verify_rows, router_sum, moe_ids, moe_p, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, nullptr, nullptr, mid_amax, mix_hx, lid, tg, grid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq2s_fused(device const uint* verify_rows [[buffer(0)]], device const long* router_sum [[buffer(1)]], device const half* mix_h [[buffer(2)]],
                                   device const uchar* ffn_gu_exps [[buffer(3)]], device const uchar* ffn_gu_shexp [[buffer(4)]],
                                   device uint* moe_ids [[buffer(5)]], device float* moe_p [[buffer(6)]], device half* mid [[buffer(7)]],
                                   device uint* mid_amax [[buffer(8)]], device const half* mix_hx [[buffer(9)]],
                                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ2S, true> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ2S, true, R>(st, verify_rows, router_sum, moe_ids, moe_p, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, nullptr, nullptr, mid_amax, mix_hx, lid, tg, grid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq3xxs_fused(device const uint* verify_rows [[buffer(0)]], device const long* router_sum [[buffer(1)]], device const half* mix_h [[buffer(2)]],
                                   device const uchar* ffn_gu_exps [[buffer(3)]], device const uchar* ffn_gu_shexp [[buffer(4)]],
                                   device uint* moe_ids [[buffer(5)]], device float* moe_p [[buffer(6)]], device half* mid [[buffer(7)]],
                                   device const char* mix_q8 [[buffer(8)]], device const float* mix_d [[buffer(9)]],
                                   device uint* mid_amax [[buffer(10)]],
                                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ3XXS, true> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ3XXS, true, R>(st, verify_rows, router_sum, moe_ids, moe_p, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, mix_q8, mix_d, mid_amax, nullptr, lid, tg, grid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_gate_up_iq3s_fused(device const uint* verify_rows [[buffer(0)]], device const long* router_sum [[buffer(1)]], device const half* mix_h [[buffer(2)]],
                                   device const uchar* ffn_gu_exps [[buffer(3)]], device const uchar* ffn_gu_shexp [[buffer(4)]],
                                   device uint* moe_ids [[buffer(5)]], device float* moe_p [[buffer(6)]], device half* mid [[buffer(7)]],
                                   device const char* mix_q8 [[buffer(8)]], device const float* mix_d [[buffer(9)]],
                                   device uint* mid_amax [[buffer(10)]],
                                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    threadgroup GuShared<FMT_IQ3S, true> st;
    BY_ROWS(verify_rows[0], (moe_gate_up<FMT_IQ3S, true, R>(st, verify_rows, router_sum, moe_ids, moe_p, mix_h, ffn_gu_exps, ffn_gu_shexp, mid, mix_q8, mix_d, mid_amax, nullptr, lid, tg, grid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_mid_q8(device const uint* moe_ids [[buffer(0)]], device const half* mid [[buffer(1)]], device const uint* mid_amax [[buffer(2)]],
                       device char* mid_q8 [[buffer(3)]], device float* mid_d [[buffer(4)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    mid_quantize(moe_ids, mid, mid_amax, mid_q8, mid_d, lid, tg);
}
//! entry moe_down_iq2xxs
//! The shared expert and the step's routed experts (`moe_ids`) down, weighted, into the streams.
//! expert-rows: index=moe_ids table=ffn_down_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_down_iq2xxs(device const uint* verify_rows [[buffer(0)]], device const uint* moe_ids [[buffer(1)]], device const float* moe_p [[buffer(2)]],
                            device const half* mid [[buffer(3)]], device const uchar* ffn_down_exps [[buffer(4)]],
                            device const uchar* ffn_down_shexp [[buffer(5)]], device const float* hc_gains [[buffer(6)]], device float* res [[buffer(7)]],
                            device const float* hc_next_norm [[buffer(8)]], device half* hc_y [[buffer(9)]],
                            device float* attn_ss [[buffer(10)]],
                          device const char* mid_q8 [[buffer(11)]], device const float* mid_d [[buffer(12)]],
                          uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DownShared<FMT_IQ2XXS> st;
    BY_ROWS(verify_rows[0], (moe_down<FMT_IQ2XXS, true, false, R>(st, verify_rows, moe_ids, moe_p, mid, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_y, attn_ss, mid_q8, mid_d, lid, hb)));
}
//! entry moe_down_iq2xs
//! The shared expert and the step's routed experts (`moe_ids`) down, weighted, into the streams.
//! expert-rows: index=moe_ids table=ffn_down_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_down_iq2xs(device const uint* verify_rows [[buffer(0)]], device const uint* moe_ids [[buffer(1)]], device const float* moe_p [[buffer(2)]],
                           device const half* mid [[buffer(3)]], device const uchar* ffn_down_exps [[buffer(4)]],
                           device const uchar* ffn_down_shexp [[buffer(5)]], device const float* hc_gains [[buffer(6)]], device float* res [[buffer(7)]],
                           device const float* hc_next_norm [[buffer(8)]], device half* hc_y [[buffer(9)]],
                           device float* attn_ss [[buffer(10)]], uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DownShared<FMT_IQ2XS> st;
    BY_ROWS(verify_rows[0], (moe_down<FMT_IQ2XS, true, false, R>(st, verify_rows, moe_ids, moe_p, mid, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_y, attn_ss, nullptr, nullptr, lid, hb)));
}
//! entry moe_down_iq2s
//! The shared expert and the step's routed experts (`moe_ids`) down, weighted, into the streams.
//! expert-rows: index=moe_ids table=ffn_down_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_down_iq2s(device const uint* verify_rows [[buffer(0)]], device const uint* moe_ids [[buffer(1)]], device const float* moe_p [[buffer(2)]],
                          device const half* mid [[buffer(3)]], device const uchar* ffn_down_exps [[buffer(4)]],
                          device const uchar* ffn_down_shexp [[buffer(5)]], device const float* hc_gains [[buffer(6)]], device float* res [[buffer(7)]],
                          device const float* hc_next_norm [[buffer(8)]], device half* hc_y [[buffer(9)]],
                          device float* attn_ss [[buffer(10)]], uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DownShared<FMT_IQ2S> st;
    BY_ROWS(verify_rows[0], (moe_down<FMT_IQ2S, true, false, R>(st, verify_rows, moe_ids, moe_p, mid, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_y, attn_ss, nullptr, nullptr, lid, hb)));
}
//! entry moe_down_iq3xxs
//! The shared expert and the step's routed experts (`moe_ids`) down, weighted, into the streams.
//! expert-rows: index=moe_ids table=ffn_down_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_down_iq3xxs(device const uint* verify_rows [[buffer(0)]], device const uint* moe_ids [[buffer(1)]], device const float* moe_p [[buffer(2)]],
                            device const half* mid [[buffer(3)]], device const uchar* ffn_down_exps [[buffer(4)]],
                            device const uchar* ffn_down_shexp [[buffer(5)]], device const float* hc_gains [[buffer(6)]], device float* res [[buffer(7)]],
                            device const float* hc_next_norm [[buffer(8)]], device half* hc_y [[buffer(9)]],
                            device float* attn_ss [[buffer(10)]],
                          device const char* mid_q8 [[buffer(11)]], device const float* mid_d [[buffer(12)]],
                          uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DownShared<FMT_IQ3XXS> st;
    BY_ROWS(verify_rows[0], (moe_down<FMT_IQ3XXS, true, false, R>(st, verify_rows, moe_ids, moe_p, mid, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_y, attn_ss, mid_q8, mid_d, lid, hb)));
}
//! entry moe_down_iq3s
//! The shared expert and the step's routed experts (`moe_ids`) down, weighted, into the streams.
//! expert-rows: index=moe_ids table=ffn_down_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_down_iq3s(device const uint* verify_rows [[buffer(0)]], device const uint* moe_ids [[buffer(1)]], device const float* moe_p [[buffer(2)]],
                          device const half* mid [[buffer(3)]], device const uchar* ffn_down_exps [[buffer(4)]],
                          device const uchar* ffn_down_shexp [[buffer(5)]], device const float* hc_gains [[buffer(6)]], device float* res [[buffer(7)]],
                          device const float* hc_next_norm [[buffer(8)]], device half* hc_y [[buffer(9)]],
                          device float* attn_ss [[buffer(10)]],
                          device const char* mid_q8 [[buffer(11)]], device const float* mid_d [[buffer(12)]],
                          uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DownShared<FMT_IQ3S> st;
    BY_ROWS(verify_rows[0], (moe_down<FMT_IQ3S, true, false, R>(st, verify_rows, moe_ids, moe_p, mid, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_y, attn_ss, mid_q8, mid_d, lid, hb)));
}
// Layer 39: the next mixer is the output's, whose `down` is BF16 (256 rows, no gains).
//! entry moe_down_iq3s_last
//! The shared expert and the step's routed experts (`moe_ids`) down, weighted, into the streams.
//! expert-rows: index=moe_ids table=ffn_down_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_down_iq3s_last(device const uint* verify_rows [[buffer(0)]], device const uint* moe_ids [[buffer(1)]], device const float* moe_p [[buffer(2)]],
                               device const half* mid [[buffer(3)]], device const uchar* ffn_down_exps [[buffer(4)]],
                               device const uchar* ffn_down_shexp [[buffer(5)]], device const float* hc_gains [[buffer(6)]], device float* res [[buffer(7)]],
                               device const float* hc_next_norm [[buffer(8)]], device half* hc_y [[buffer(9)]],
                               device float* attn_ss [[buffer(10)]],
                          device const char* mid_q8 [[buffer(11)]], device const float* mid_d [[buffer(12)]],
                          uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DownShared<FMT_IQ3S> st;
    BY_ROWS(verify_rows[0], (moe_down<FMT_IQ3S, true, true, R>(st, verify_rows, moe_ids, moe_p, mid, ffn_down_exps, ffn_down_shexp, hc_gains, res, hc_next_norm, hc_y, attn_ss, mid_q8, mid_d, lid, hb)));
}
//! entry moe_down_first
//! The shared expert and the step's routed experts (`moe_ids`) down, weighted, into the streams.
//! expert-rows: index=moe_ids table=ffn_down_exps stride=3 count=128
[[max_total_threads_per_threadgroup(256)]]
kernel void moe_down_first(device const uint* verify_rows [[buffer(0)]], device const uint* moe_ids [[buffer(1)]], device const float* moe_p [[buffer(2)]],
                           device const half* mid [[buffer(3)]], device const uchar* ffn_down_exps [[buffer(4)]],
                           device const uchar* ffn_down_shexp [[buffer(5)]], device const float* hc_gains [[buffer(6)]], device float* res [[buffer(7)]],
                           device float* ple_ss [[buffer(8)]],
                          device const char* mid_q8 [[buffer(9)]], device const float* mid_d [[buffer(10)]],
                          uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DownShared<FMT_IQ3S> st;
    BY_ROWS(verify_rows[0], (moe_down<FMT_IQ3S, false, false, R>(st, verify_rows, moe_ids, moe_p, mid, ffn_down_exps, ffn_down_shexp, hc_gains, res, nullptr, nullptr, ple_ss, mid_q8, mid_d, lid, hb)));
}
