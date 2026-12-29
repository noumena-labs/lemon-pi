// The weights the Neural Engine reads, made for each visit.
#include "prefill_moe.metalh"

// Tile t's 32 weight rows of K values into `to` [row][K] and their scales.
template <uint F>
inline void stage_tile(typename A10MatOf<F>::T M, uint t, uint K, threadgroup const uchar* tab, device uchar* to, device half* scales, uint lane) {
    constexpr bool FOLD = A10<F>::KIND == A10_FOLD;
    const uint jn = a9_row(lane), run = FOLD ? l32_g1(lane) + 2u * (lane & 1u) : 2u * l32_g1(lane) + (lane & 1u);
    // f(block, output nb, its values 0..3, 4..7, step, least): w = v * step - least.
    auto walk = [&](auto f) {
        for (uint g = 0u; g < K / 256u; ++g) {
            float2 d[4];
            #pragma clang loop unroll(full)
            for (uint nb = 0u; nb < 4u; ++nb) {
                const uint c = 8u * nb + jn;
                if constexpr (FOLD) d[nb] = float2(A10<F>::sb_coef(M, t, g, c & ~3u)[c & 3u], 0.0f);
                else if constexpr (A10<F>::PER_BLOCK == 0u) d[nb] = float2(A10<F>::dd(M, t, g, c));
            }
            for (uint kk = g * 8u; kk < g * 8u + 8u; ++kk) {
                half4 lo[4], hi[4];
                float4 s = 0.0f, least = 0.0f;
                const typename A10<F>::Raw r = A10<F>::fetch(M, t, kk, lane);
                if constexpr (FOLD) {
                    A9Operand b;
                    A10<F>::operand(b, M, t, kk, lane, r, tab);
                    #pragma clang loop unroll(full)
                    for (uint nb = 0u; nb < 4u; ++nb) {
                        lo[nb] = half4(b.v[4u * nb], b.v[4u * nb + 1u], b.v[4u * nb + 2u], b.v[4u * nb + 3u]);
                        hi[nb] = half4(b.v[4u * nb + 16u], b.v[4u * nb + 17u], b.v[4u * nb + 18u], b.v[4u * nb + 19u]);
                        s[nb] = d[nb].x;
                    }
                } else {
                    A10<F>::operand(r, tab, lo, hi);
                    #pragma clang loop unroll(full)
                    for (uint nb = 0u; nb < 4u; ++nb) {
                        if constexpr (A10<F>::PER_BLOCK) s[nb] = A10<F>::coef(M, t, kk, 8u * nb + jn);
                        else s[nb] = d[nb].x;
                        if constexpr (A10<F>::MIN) least[nb] = d[nb].y * float(A10<F>::mins(M, t, kk, 8u * nb + jn));
                    }
                }
                #pragma clang loop unroll(full)
                for (uint nb = 0u; nb < 4u; ++nb) f(kk, nb, float4(lo[nb]), float4(hi[nb]), s[nb], least[nb]);
            }
        }
    };
    float4 peak = 0.0f;
    walk([&](uint, uint nb, float4 a, float4 b, float s, float least) {
        const float4 m = max(fabs(a * s - least), fabs(b * s - least));
        peak[nb] = max(peak[nb], max(max(m.x, m.y), max(m.z, m.w)));
    });
    peak = max(peak, simd_shuffle_xor(peak, ushort(1)));
    peak = max(max(peak, simd_shuffle_xor(peak, ushort(8))), 1e-6f);
    const float4 inv = 127.0f / peak;
    walk([&](uint kk, uint nb, float4 a, float4 b, float s, float least) {
        const float m = s * inv[nb], o = least * inv[nb];
        const uint2 q = uint2(as_type<uint>(char4(rint(a * m - o))), as_type<uint>(char4(rint(b * m - o))));
        *reinterpret_cast<device uint2*>(to + ulong(t * 32u + 8u * nb + jn) * K + 32u * kk + 8u * run) = q;
    });
    if (run == 0u) for (uint nb = 0u; nb < 4u; ++nb) scales[(t * 32u + 8u * nb + jn) * ENGINE_SCALE] = half(peak[nb] * (128.0f / 127.0f));
}
// A slot's 32 tiles of gate (16) and up over four threadgroups of eight simdgroups.
template <uint F>
inline void stage_gate_up(threadgroup A10Tab<A10<F>::TAB>& tab, device const uint* pslot, device const uchar* w, device uchar* pewg, device uchar* pewu, device half* pesg, device half* pesu,
                          uint tg, uint lid) {
    const uint slot = tg / 4u, t = tg % 4u * 8u + (lid >> 5), side = t / (EXPERT_WIDTH / 32u);
    if (slot >= pslot[0]) return;
    if constexpr (A10<F>::TAB > 0u) {
        A10<F>::table(tab.ptr(), lid, 256u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const typename A10MatOf<F>::T M(w + ulong(pslot[1u + slot]) * A10Mat<F>(w, 2u * EXPERT_WIDTH, HIDDEN).bytes(), 2u * EXPERT_WIDTH, HIDDEN);
    // `up`'s rows follow gate's in the expert, and have a plane of their own.
    const long row = long(slot) * EXPERT_WIDTH - long(side) * EXPERT_WIDTH;
    stage_tile<F>(M, t, HIDDEN, tab.ptr(), (side ? pewu : pewg) + row * long(HIDDEN), (side ? pesu : pesg) + row * long(ENGINE_SCALE), lid & 31u);
}
// A slot's 64 tiles of down over eight threadgroups.
template <uint F>
inline void stage_down(threadgroup A10Tab<A10<F>::TAB>& tab, device const uint* pslot, device const uchar* w, device uchar* pewd, device half* pesd, uint tg, uint lid) {
    const uint slot = tg / 8u, t = tg % 8u * 8u + (lid >> 5);
    if (slot >= pslot[0]) return;
    if constexpr (A10<F>::TAB > 0u) {
        A10<F>::table(tab.ptr(), lid, 256u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const typename A10MatOf<F>::T M(w + ulong(pslot[1u + slot]) * A10Mat<F>(w, HIDDEN, EXPERT_WIDTH).bytes(), HIDDEN, EXPERT_WIDTH);
    stage_tile<F>(M, t, EXPERT_WIDTH, tab.ptr(), pewd + ulong(slot * HIDDEN) * EXPERT_WIDTH, pesd + ulong(slot * HIDDEN) * ENGINE_SCALE, lid & 31u);
}
template <uint F>
inline void stage_dense(threadgroup A10Tab<A10<F>::TAB>& tab, device const uchar* w, uint N, uint K, uint first, uint count, device uchar* to, device half* scales, uint tg, uint lid) {
    const uint t = tg * 8u + (lid >> 5);
    if constexpr (A10<F>::TAB > 0u) {
        A10<F>::table(tab.ptr(), lid, 256u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const long row = -32l * long(first);  // the tile's rows count from `first`'s
    if (t < count) stage_tile<F>(typename A10MatOf<F>::T(w, N, K), first + t, K, tab.ptr(), to + row * long(K), scales + row * long(ENGINE_SCALE), lid & 31u);
}
//! entry pf_stage_gate_up_iq1m
//! The slots' gate and up as int8 rows, iq1m.
//! expert-rows: index=pslot table=ffn_gu_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_gate_up_iq1m(device const uint* pslot [[buffer(0)]], device const uchar* ffn_gu_exps [[buffer(1)]], device uchar* pewg [[buffer(2)]], device uchar* pewu [[buffer(3)]],
                device half* pesg [[buffer(4)]], device half* pesu [[buffer(5)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ1M>::TAB> tab;
    stage_gate_up<FMT_IQ1M>(tab, pslot, ffn_gu_exps, pewg, pewu, pesg, pesu, tg, lid);
}
//! entry pf_stage_gate_up_iq2xxs
//! The slots' gate and up as int8 rows, iq2xxs.
//! expert-rows: index=pslot table=ffn_gu_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_gate_up_iq2xxs(device const uint* pslot [[buffer(0)]], device const uchar* ffn_gu_exps [[buffer(1)]], device uchar* pewg [[buffer(2)]], device uchar* pewu [[buffer(3)]],
                device half* pesg [[buffer(4)]], device half* pesu [[buffer(5)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2XXS>::TAB> tab;
    stage_gate_up<FMT_IQ2XXS>(tab, pslot, ffn_gu_exps, pewg, pewu, pesg, pesu, tg, lid);
}
//! entry pf_stage_gate_up_iq2xs
//! The slots' gate and up as int8 rows, iq2xs.
//! expert-rows: index=pslot table=ffn_gu_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_gate_up_iq2xs(device const uint* pslot [[buffer(0)]], device const uchar* ffn_gu_exps [[buffer(1)]], device uchar* pewg [[buffer(2)]], device uchar* pewu [[buffer(3)]],
                device half* pesg [[buffer(4)]], device half* pesu [[buffer(5)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2XS>::TAB> tab;
    stage_gate_up<FMT_IQ2XS>(tab, pslot, ffn_gu_exps, pewg, pewu, pesg, pesu, tg, lid);
}
//! entry pf_stage_gate_up_iq2s
//! The slots' gate and up as int8 rows, iq2s.
//! expert-rows: index=pslot table=ffn_gu_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_gate_up_iq2s(device const uint* pslot [[buffer(0)]], device const uchar* ffn_gu_exps [[buffer(1)]], device uchar* pewg [[buffer(2)]], device uchar* pewu [[buffer(3)]],
                device half* pesg [[buffer(4)]], device half* pesu [[buffer(5)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2S>::TAB> tab;
    stage_gate_up<FMT_IQ2S>(tab, pslot, ffn_gu_exps, pewg, pewu, pesg, pesu, tg, lid);
}
//! entry pf_stage_gate_up_iq3xxs
//! The slots' gate and up as int8 rows, iq3xxs.
//! expert-rows: index=pslot table=ffn_gu_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_gate_up_iq3xxs(device const uint* pslot [[buffer(0)]], device const uchar* ffn_gu_exps [[buffer(1)]], device uchar* pewg [[buffer(2)]], device uchar* pewu [[buffer(3)]],
                device half* pesg [[buffer(4)]], device half* pesu [[buffer(5)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ3XXS>::TAB> tab;
    stage_gate_up<FMT_IQ3XXS>(tab, pslot, ffn_gu_exps, pewg, pewu, pesg, pesu, tg, lid);
}
//! entry pf_stage_gate_up_iq3s
//! The slots' gate and up as int8 rows, iq3s.
//! expert-rows: index=pslot table=ffn_gu_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_gate_up_iq3s(device const uint* pslot [[buffer(0)]], device const uchar* ffn_gu_exps [[buffer(1)]], device uchar* pewg [[buffer(2)]], device uchar* pewu [[buffer(3)]],
                device half* pesg [[buffer(4)]], device half* pesu [[buffer(5)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ3S>::TAB> tab;
    stage_gate_up<FMT_IQ3S>(tab, pslot, ffn_gu_exps, pewg, pewu, pesg, pesu, tg, lid);
}
//! entry pf_stage_down_iq2xxs
//! The slots' down as int8 rows, iq2xxs.
//! expert-rows: index=pslot table=ffn_down_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_down_iq2xxs(device const uint* pslot [[buffer(0)]], device const uchar* ffn_down_exps [[buffer(1)]], device uchar* pewd [[buffer(2)]], device half* pesd [[buffer(3)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2XXS>::TAB> tab;
    stage_down<FMT_IQ2XXS>(tab, pslot, ffn_down_exps, pewd, pesd, tg, lid);
}
//! entry pf_stage_down_iq2xs
//! The slots' down as int8 rows, iq2xs.
//! expert-rows: index=pslot table=ffn_down_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_down_iq2xs(device const uint* pslot [[buffer(0)]], device const uchar* ffn_down_exps [[buffer(1)]], device uchar* pewd [[buffer(2)]], device half* pesd [[buffer(3)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2XS>::TAB> tab;
    stage_down<FMT_IQ2XS>(tab, pslot, ffn_down_exps, pewd, pesd, tg, lid);
}
//! entry pf_stage_down_iq2s
//! The slots' down as int8 rows, iq2s.
//! expert-rows: index=pslot table=ffn_down_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_down_iq2s(device const uint* pslot [[buffer(0)]], device const uchar* ffn_down_exps [[buffer(1)]], device uchar* pewd [[buffer(2)]], device half* pesd [[buffer(3)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2S>::TAB> tab;
    stage_down<FMT_IQ2S>(tab, pslot, ffn_down_exps, pewd, pesd, tg, lid);
}
//! entry pf_stage_down_iq3xxs
//! The slots' down as int8 rows, iq3xxs.
//! expert-rows: index=pslot table=ffn_down_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_down_iq3xxs(device const uint* pslot [[buffer(0)]], device const uchar* ffn_down_exps [[buffer(1)]], device uchar* pewd [[buffer(2)]], device half* pesd [[buffer(3)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ3XXS>::TAB> tab;
    stage_down<FMT_IQ3XXS>(tab, pslot, ffn_down_exps, pewd, pesd, tg, lid);
}
//! entry pf_stage_down_iq3s
//! The slots' down as int8 rows, iq3s.
//! expert-rows: index=pslot table=ffn_down_exps stride=1 header=1 count=32
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_down_iq3s(device const uint* pslot [[buffer(0)]], device const uchar* ffn_down_exps [[buffer(1)]], device uchar* pewd [[buffer(2)]], device half* pesd [[buffer(3)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ3S>::TAB> tab;
    stage_down<FMT_IQ3S>(tab, pslot, ffn_down_exps, pewd, pesd, tg, lid);
}
//! entry pf_stage_attn_qkv_gate_q4k
//! GDN's v and gate as int8 rows, q4k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_attn_qkv_gate_q4k(device const uchar* attn_qkv_gate [[buffer(0)]], device uchar* pdwi [[buffer(1)]], device half* pdsi [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q4K>::TAB> tab;
    stage_dense<FMT_Q4K>(tab, attn_qkv_gate, 12288u, HIDDEN, 128u, 256u, pdwi, pdsi, tg, lid);
}
//! entry pf_stage_attn_qkv_gate_q5k
//! GDN's v and gate as int8 rows, q5k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_attn_qkv_gate_q5k(device const uchar* attn_qkv_gate [[buffer(0)]], device uchar* pdwi [[buffer(1)]], device half* pdsi [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q5K>::TAB> tab;
    stage_dense<FMT_Q5K>(tab, attn_qkv_gate, 12288u, HIDDEN, 128u, 256u, pdwi, pdsi, tg, lid);
}
//! entry pf_stage_attn_qkv_gate_iq4xs
//! GDN's v and gate as int8 rows, iq4xs.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_attn_qkv_gate_iq4xs(device const uchar* attn_qkv_gate [[buffer(0)]], device uchar* pdwi [[buffer(1)]], device half* pdsi [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ4XS>::TAB> tab;
    stage_dense<FMT_IQ4XS>(tab, attn_qkv_gate, 12288u, HIDDEN, 128u, 256u, pdwi, pdsi, tg, lid);
}
//! entry pf_stage_attn_qkv_q4k
//! QSA's queries and gates as int8 rows, q4k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_attn_qkv_q4k(device const uchar* attn_qkv [[buffer(0)]], device uchar* pdwi [[buffer(1)]], device half* pdsi [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q4K>::TAB> tab;
    stage_dense<FMT_Q4K>(tab, attn_qkv, 8192u, HIDDEN, 0u, 256u, pdwi, pdsi, tg, lid);
}
//! entry pf_stage_attn_qkv_q5k
//! QSA's queries and gates as int8 rows, q5k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_attn_qkv_q5k(device const uchar* attn_qkv [[buffer(0)]], device uchar* pdwi [[buffer(1)]], device half* pdsi [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q5K>::TAB> tab;
    stage_dense<FMT_Q5K>(tab, attn_qkv, 8192u, HIDDEN, 0u, 256u, pdwi, pdsi, tg, lid);
}
//! entry pf_stage_attn_qkv_iq4xs
//! QSA's queries and gates as int8 rows, iq4xs.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_attn_qkv_iq4xs(device const uchar* attn_qkv [[buffer(0)]], device uchar* pdwi [[buffer(1)]], device half* pdsi [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ4XS>::TAB> tab;
    stage_dense<FMT_IQ4XS>(tab, attn_qkv, 8192u, HIDDEN, 0u, 256u, pdwi, pdsi, tg, lid);
}
//! entry pf_stage_ssm_out_q4k
//! GDN's output projection as int8 rows, q4k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_ssm_out_q4k(device const uchar* ssm_out [[buffer(0)]], device uchar* pdwo [[buffer(1)]], device half* pdso [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q4K>::TAB> tab;
    stage_dense<FMT_Q4K>(tab, ssm_out, HIDDEN, 4096u, 0u, 64u, pdwo, pdso, tg, lid);
}
//! entry pf_stage_ssm_out_q5k
//! GDN's output projection as int8 rows, q5k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_ssm_out_q5k(device const uchar* ssm_out [[buffer(0)]], device uchar* pdwo [[buffer(1)]], device half* pdso [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q5K>::TAB> tab;
    stage_dense<FMT_Q5K>(tab, ssm_out, HIDDEN, 4096u, 0u, 64u, pdwo, pdso, tg, lid);
}
//! entry pf_stage_ssm_out_q6k
//! GDN's output projection as int8 rows, q6k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_ssm_out_q6k(device const uchar* ssm_out [[buffer(0)]], device uchar* pdwo [[buffer(1)]], device half* pdso [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q6K>::TAB> tab;
    stage_dense<FMT_Q6K>(tab, ssm_out, HIDDEN, 4096u, 0u, 64u, pdwo, pdso, tg, lid);
}
//! entry pf_stage_ssm_out_iq4xs
//! GDN's output projection as int8 rows, iq4xs.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_ssm_out_iq4xs(device const uchar* ssm_out [[buffer(0)]], device uchar* pdwo [[buffer(1)]], device half* pdso [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ4XS>::TAB> tab;
    stage_dense<FMT_IQ4XS>(tab, ssm_out, HIDDEN, 4096u, 0u, 64u, pdwo, pdso, tg, lid);
}
//! entry pf_stage_attn_output_q4k
//! QSA's output projection as int8 rows, q4k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_attn_output_q4k(device const uchar* attn_output [[buffer(0)]], device uchar* pdwo [[buffer(1)]], device half* pdso [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q4K>::TAB> tab;
    stage_dense<FMT_Q4K>(tab, attn_output, HIDDEN, 4096u, 0u, 64u, pdwo, pdso, tg, lid);
}
//! entry pf_stage_attn_output_q5k
//! QSA's output projection as int8 rows, q5k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_attn_output_q5k(device const uchar* attn_output [[buffer(0)]], device uchar* pdwo [[buffer(1)]], device half* pdso [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q5K>::TAB> tab;
    stage_dense<FMT_Q5K>(tab, attn_output, HIDDEN, 4096u, 0u, 64u, pdwo, pdso, tg, lid);
}
//! entry pf_stage_attn_output_q6k
//! QSA's output projection as int8 rows, q6k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_stage_attn_output_q6k(device const uchar* attn_output [[buffer(0)]], device uchar* pdwo [[buffer(1)]], device half* pdso [[buffer(2)]],
                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_Q6K>::TAB> tab;
    stage_dense<FMT_Q6K>(tab, attn_output, HIDDEN, 4096u, 0u, 64u, pdwo, pdso, tg, lid);
}
