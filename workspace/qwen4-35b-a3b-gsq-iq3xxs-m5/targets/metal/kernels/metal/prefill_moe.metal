// The prompt pass's mixture of experts on Apple10 matmul2d (prefill_moe.metalh).
#include "prefill_moe.metalh"

// A row a simdgroup.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_route(device const float* prt [[buffer(0)]], device const uint* rows [[buffer(1)]], device uint* pid [[buffer(2)]], device float* pp [[buffer(3)]],
                     device uint* pchosen [[buffer(4)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint r = tg * 8u + (lid >> 5);
    if (r >= rows[0]) return;
    const uint lane = lid & 31u;
    device const float* z = prt + ulong(r) * 272u;
    float v[8];
    if (res_short(rows[0])) {
        device const float* q = prt + ulong(RT_SHORT0 + r) * 272u;
        constexpr ulong Q = ulong(RES_SHORT_ROWS) * 272u;
        for (uint j = 0u; j < 8u; ++j) {
            const uint c = 8u * lane + j;
            v[j] = (q[c] + q[Q + c]) + (q[2u * Q + c] + q[3u * Q + c]);
        }
    } else {
        for (uint j = 0u; j < 8u; ++j) v[j] = z[8u * lane + j];
    }
    pf_route_row(v, z[EXPERTS], r, pid, pp, pchosen, lane);
}

// Threadgroup 0: the lists' first positions and the tasks, an expert's together (its full bands, then its tail).
struct PlanStage { uint sum[8][3]; ushort list[PT]; };  // a row a ushort: PT <= 65,536
template <bool I8>
inline void plan(threadgroup PlanStage& st, device const uint* pchosen, device uint* plist, device ushort* pplace, device uint* poff, device uint* ptask,
                 device const half* pmix, device half* pgx, device char* pgx8, device float* pgxd, device const uint* rows, uint th, uint tg) {
    threadgroup uint (&sum)[8][3] = st.sum;
    threadgroup ushort (&list)[PT] = st.list;
    const uint lane = th & 31u, wid = th >> 5;
    const uint words = (rows[0] + 31u) / 32u;  // the chunk's membership words (the rest are clear)
    if (tg) {
        const uint id = tg - 1u;
        uint before = 0u;  // the rows of the experts before this one
        if (th < id) {
            device const uint4* b = reinterpret_cast<device const uint4*>(pchosen + th * (PT / 32u));
            for (uint i = 0u; i < (words + 3u) / 4u; ++i) { const uint4 v = b[i]; before += popcount(v.x) + popcount(v.y) + popcount(v.z) + popcount(v.w); }
        }
        before = simd_sum(before);
        if (lane == 0u) sum[wid][0] = before;
        if (wid == 0u) {  // the expert's words, a word a lane, 32 words at a time
            uint n = 0u;
            for (uint w = lane; w < (words + 31u) / 32u * 32u; w += 32u) {  // whole simdgroups
                uint bits = pchosen[id * (PT / 32u) + w];
                uint at = n + simd_prefix_exclusive_sum(popcount(bits));
                n += simd_sum(popcount(bits));
                for (; bits; bits &= bits - 1u, ++at) {
                    const uint r = 32u * w + ctz(bits);
                    list[at] = ushort(r);
                    plist[ulong(id) * PT + at] = r;
                    pplace[ulong(id) * PT + r] = ushort(at);
                }
            }
            if (lane == 0u) sum[0][2] = n;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint first = 0u;
        for (uint j = 0u; j < 8u; ++j) first += sum[j][0];
        const uint n = sum[0][2];
        if (I8) {  // a simdgroup a superblock of the row, under Q8_K
            for (uint i = 0u; i < n; ++i)
                q8k_put<true, false>(pmix + ulong(list[i]) * HIDDEN + wid * 256u, gx8_row(pgx8, first + i, wid),
                        pgxd + ulong(first + i) * (HIDDEN / 256u) + wid, lane, true);
        } else {
            for (uint i = 0u; i < n; ++i) {  // in X order: source halves 8 th + 4 w at l32_x of them
                const uint4 v = reinterpret_cast<device const uint4*>(pmix + ulong(list[i]) * HIDDEN)[th];
                device uint2* dst = reinterpret_cast<device uint2*>(pgx + ulong(first + i) * HIDDEN);
                dst[l32_x(8u * th) >> 2u] = v.xy;
                dst[l32_x(8u * th + 4u) >> 2u] = v.zw;
            }
        }
        return;
    }
    uint mine = 0u;
    for (uint i = 0u; i < words; i += 4u) {
        const uint4 b = reinterpret_cast<device const uint4*>(pchosen + th * (PT / 32u))[i / 4u];
        mine += popcount(b.x) + popcount(b.y) + popcount(b.z) + popcount(b.w);
    }
    const uint n[3] = {mine, mine / GB, mine % GB ? 1u : 0u};
    uint s[3], full = 0u, part = 0u;
    for (uint i = 0u; i < 3u; ++i) {
        s[i] = simd_prefix_inclusive_sum(n[i]);
        if (lane == 31u) sum[wid][i] = s[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = 0u; j < 8u; ++j) {
        if (j < wid) { s[0] += sum[j][0]; s[1] += sum[j][1]; s[2] += sum[j][2]; }
        full += sum[j][1]; part += sum[j][2];
    }
    const uint at = s[0] - n[0];
    poff[th] = at;
    device uint4* task = reinterpret_cast<device uint4*>(ptask);
    const uint first = (s[1] - n[1]) + (s[2] - n[2]);
    for (uint b = 0u; b < n[1]; ++b) task[1u + first + b] = uint4(th, b * GB, GB, at + b * GB);
    if (n[2]) task[1u + first + n[1]] = uint4(th, n[1] * GB, mine - n[1] * GB, at + n[1] * GB);
    if (th == 255u) { poff[256] = s[0]; task[0] = uint4(full + part, 0u, 0u, 0u); }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void pf_plan(device const uint* pchosen [[buffer(0)]], device uint* plist [[buffer(1)]], device ushort* pplace [[buffer(2)]], device uint* poff [[buffer(3)]],
                    device uint* ptask [[buffer(4)]], device const half* pmix [[buffer(5)]], device half* pgx [[buffer(6)]], device const uint* rows [[buffer(7)]],
                    uint th [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup PlanStage st;
    plan<false>(st, pchosen, plist, pplace, poff, ptask, pmix, pgx, nullptr, nullptr, rows, th, tg);
}
// The same, its gather under Q8_K into pgx8 and pgxd: before an integer gate/up (IQ3_S, IQ3_XXS, IQ2_XXS).
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_plan_i8(device const uint* pchosen [[buffer(0)]], device uint* plist [[buffer(1)]], device ushort* pplace [[buffer(2)]], device uint* poff [[buffer(3)]],
                       device uint* ptask [[buffer(4)]], device const half* pmix [[buffer(5)]], device char* pgx8 [[buffer(6)]], device float* pgxd [[buffer(7)]],
                       device const uint* rows [[buffer(8)]],
                       uint th [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup PlanStage st;
    plan<true>(st, pchosen, plist, pplace, poff, ptask, pmix, nullptr, pgx8, pgxd, rows, th, tg);
}

// Mid = silu(gate) * up over an expert's positions on matmul2d: pgx (half) or pgx8.
//! entry pf_expert_gu_iq1m
//! The chunk's gate/up of each task's expert over its gathered rows (`ptask`), SwiGLU into `pmid`.
//! expert-rows: index=ptask table=ffn_gu_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_gu_iq1m(device const uint* ptask [[buffer(0)]], device const half* pgx [[buffer(1)]],
                              device const uchar* ffn_gu_exps [[buffer(2)]], device half* pmid [[buffer(3)]],
                              uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ1M>::TAB> tab;
    expert_gu<FMT_IQ1M>(tab, ptask, pgx, ffn_gu_exps, pmid, tg, lid);
}
//! entry pf_expert_gu_iq2xxs
//! The chunk's gate/up of each task's expert over its gathered rows (`ptask`), SwiGLU into `pmid`.
//! expert-rows: index=ptask table=ffn_gu_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_gu_iq2xxs(device const uint* ptask [[buffer(0)]], device const char* pgx8 [[buffer(1)]], device const float* pgxd [[buffer(2)]],
                                device const uchar* ffn_gu_exps [[buffer(3)]], device half* pmid [[buffer(4)]],
                                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    expert_gu_i8<FMT_IQ2XXS>(ptask, pgx8, pgxd, ffn_gu_exps, pmid, tg, lid);
}
//! entry pf_expert_gu_iq2xs
//! The chunk's gate/up of each task's expert over its gathered rows (`ptask`), SwiGLU into `pmid`.
//! expert-rows: index=ptask table=ffn_gu_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_gu_iq2xs(device const uint* ptask [[buffer(0)]], device const half* pgx [[buffer(1)]],
                               device const uchar* ffn_gu_exps [[buffer(2)]], device half* pmid [[buffer(3)]],
                               uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2XS>::TAB> tab;
    expert_gu<FMT_IQ2XS>(tab, ptask, pgx, ffn_gu_exps, pmid, tg, lid);
}
//! entry pf_expert_gu_iq2s
//! The chunk's gate/up of each task's expert over its gathered rows (`ptask`), SwiGLU into `pmid`.
//! expert-rows: index=ptask table=ffn_gu_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_gu_iq2s(device const uint* ptask [[buffer(0)]], device const half* pgx [[buffer(1)]],
                              device const uchar* ffn_gu_exps [[buffer(2)]], device half* pmid [[buffer(3)]],
                              uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2S>::TAB> tab;
    expert_gu<FMT_IQ2S>(tab, ptask, pgx, ffn_gu_exps, pmid, tg, lid);
}
//! entry pf_expert_gu_iq3xxs
//! The chunk's gate/up of each task's expert over its gathered rows (`ptask`), SwiGLU into `pmid`.
//! expert-rows: index=ptask table=ffn_gu_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_gu_iq3xxs(device const uint* ptask [[buffer(0)]], device const char* pgx8 [[buffer(1)]], device const float* pgxd [[buffer(2)]],
                                device const uchar* ffn_gu_exps [[buffer(3)]], device half* pmid [[buffer(4)]],
                                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    expert_gu_i8<FMT_IQ3XXS>(ptask, pgx8, pgxd, ffn_gu_exps, pmid, tg, lid);
}
//! entry pf_expert_gu_iq3s
//! The chunk's gate/up of each task's expert over its gathered rows (`ptask`), SwiGLU into `pmid`.
//! expert-rows: index=ptask table=ffn_gu_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_gu_iq3s(device const uint* ptask [[buffer(0)]], device const char* pgx8 [[buffer(1)]], device const float* pgxd [[buffer(2)]],
                              device const uchar* ffn_gu_exps [[buffer(3)]], device half* pmid [[buffer(4)]],
                              uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    expert_gu_i8<FMT_IQ3S>(ptask, pgx8, pgxd, ffn_gu_exps, pmid, tg, lid);
}

// Shared expert SwiGLU mid into row-major half `sq[PT][512]`, and clears `pchosen` for the next layer.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_mid(device const half* y [[buffer(0)]], device const uint* rows [[buffer(1)]], device half* sq [[buffer(2)]],
                   device uint* pchosen [[buffer(3)]],
                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint grid [[threadgroups_per_grid]]) {
    grid_zero(pchosen, 256u * (PT / 32u), tg * MOE_THREADS + lid, grid * MOE_THREADS);
    const uint lane = lid & 31u, n_rows = rows[0], r = tg * 8u + (lid >> 5u);
    if (r >= n_rows) return;
    device const half* g = y + ulong(r) * (2u * EXPERT_WIDTH);
    device const half* u = g + EXPERT_WIDTH;
    device half* dst = sq + ulong(r) * EXPERT_WIDTH;
    for (uint k = lane; k < EXPERT_WIDTH / 4u; k += 32u) {
        const float4 a = half4_at(g + 4u * k), b = half4_at(u + 4u * k);
        put_half4(dst + 4u * k, float4(silu(a.x) * b.x, silu(a.y) * b.y, silu(a.z) * b.z, silu(a.w) * b.w));
    }
}

// Eo = down(pmid) over an expert's positions on matmul2d.
//! entry pf_expert_down_iq2xxs
//! The chunk's down of each task's expert over its rows of `pmid`, into `eo`.
//! expert-rows: index=ptask table=ffn_down_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_down_iq2xxs(device const uint* ptask [[buffer(0)]], device const half* pmid [[buffer(1)]],
                                  device const uchar* ffn_down_exps [[buffer(2)]], device half* eo [[buffer(3)]],
                                  uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup DownStage st;
    expert_down_i8<FMT_IQ2XXS>(st, ptask, pmid, ffn_down_exps, eo, tg, lid);
}
//! entry pf_expert_down_iq2xs
//! The chunk's down of each task's expert over its rows of `pmid`, into `eo`.
//! expert-rows: index=ptask table=ffn_down_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_down_iq2xs(device const uint* ptask [[buffer(0)]], device const half* pmid [[buffer(1)]],
                                 device const uchar* ffn_down_exps [[buffer(2)]], device half* eo [[buffer(3)]],
                                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2XS>::TAB> tab;
    expert_down<FMT_IQ2XS>(tab, ptask, pmid, ffn_down_exps, eo, tg, lid);
}
//! entry pf_expert_down_iq2s
//! The chunk's down of each task's expert over its rows of `pmid`, into `eo`.
//! expert-rows: index=ptask table=ffn_down_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_down_iq2s(device const uint* ptask [[buffer(0)]], device const half* pmid [[buffer(1)]],
                                device const uchar* ffn_down_exps [[buffer(2)]], device half* eo [[buffer(3)]],
                                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ2S>::TAB> tab;
    expert_down<FMT_IQ2S>(tab, ptask, pmid, ffn_down_exps, eo, tg, lid);
}
//! entry pf_expert_down_iq3xxs
//! The chunk's down of each task's expert over its rows of `pmid`, into `eo`.
//! expert-rows: index=ptask table=ffn_down_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_down_iq3xxs(device const uint* ptask [[buffer(0)]], device const half* pmid [[buffer(1)]],
                                  device const uchar* ffn_down_exps [[buffer(2)]], device half* eo [[buffer(3)]],
                                  uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup DownStage st;
    expert_down_i8<FMT_IQ3XXS>(st, ptask, pmid, ffn_down_exps, eo, tg, lid);
}
//! entry pf_expert_down_iq3s
//! The chunk's down of each task's expert over its rows of `pmid`, into `eo`.
//! expert-rows: index=ptask table=ffn_down_exps stride=4 header=4 count=2304
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_expert_down_iq3s(device const uint* ptask [[buffer(0)]], device const half* pmid [[buffer(1)]],
                                device const uchar* ffn_down_exps [[buffer(2)]], device half* eo [[buffer(3)]],
                                uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup DownStage st;
    expert_down_i8<FMT_IQ3S>(st, ptask, pmid, ffn_down_exps, eo, tg, lid);
}

// The shared expert's down (Q8_0, 2,048 x 512, the register tile), and in its epilogue the FFN's output a row.
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_down_shexp(device const uchar* ffn_down_shexp [[buffer(0)]], device const half* sq [[buffer(1)]], device const uint* rows [[buffer(2)]],
                          device const uint* pid [[buffer(3)]], device const ushort* pplace [[buffer(4)]], device const float* pp [[buffer(5)]],
                          device const uint* poff [[buffer(6)]], device const half* eo [[buffer(7)]], device float* pfo [[buffer(8)]],
                          uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float4 part[3][32][8];
    const uint n_rows = rows[0], bands = (n_rows + 31u) / 32u, lane = lid & 31u, sid = lid >> 5u;
    const bool split = res_short(n_rows);
    const uint tile = split ? tg / bands : (tg / bands) * 4u + sid, row0 = (tg % bands) * 32u;
    if (tile >= HIDDEN / 32u || row0 >= n_rows) return;
    const uint m = min(32u, n_rows - row0), r0 = l32_r0(lane), c0 = l32_c0(lane);
    const A10Mat<FMT_Q80> M(ffn_down_shexp, HIDDEN, EXPERT_WIDTH);
    device half* xp = const_cast<device half*>(sq + ulong(row0) * EXPERT_WIDTH);
    float4 o[8];
    if (split) {
        const bool mine = m <= 8u ? a10_q80_split4<8>(M, tile, xp, EXPERT_WIDTH, lane, sid, part, o)
                                  : a10_q80_split4<32>(M, tile, xp, EXPERT_WIDTH, lane, sid, part, o);
        if (!mine) return;
    } else if (m <= 8u) a10_matrix_dev<FMT_Q80, 8>(M, tile, xp, EXPERT_WIDTH, (device const float*)nullptr, 0u, EXPERT_WIDTH / 32u, lane, nullptr, o);
    else a10_matrix_dev<FMT_Q80, 32>(M, tile, xp, EXPERT_WIDTH, (device const float*)nullptr, 0u, EXPERT_WIDTH / 32u, lane, nullptr, o);
    const ExpertOut out{pid, pplace, pp, poff, eo};
    for (uint rg = 0u; rg < (m <= 8u ? 1u : 4u); ++rg) {
        const uint rr = rg * 8u + r0;
        if (rr >= m) continue;
        for (uint h = 0u; h < 2u; ++h) {
            const uint col = tile * 32u + c0 + 16u * h;
            *reinterpret_cast<device float4*>(pfo + ulong(row0 + rr) * HIDDEN + col) = out.value(row0 + rr, col, float4(half4(o[2u * rg + h])));
        }
    }
}
// The FFN's output into the residual, and the next mixer's `down`.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_res_ffn(device const float* pfo [[buffer(0)]], device const float* pgain [[buffer(1)]], device const uint* rows [[buffer(2)]],
                       device const float* hc_next_norm [[buffer(3)]], device const uchar* hc_next_down [[buffer(4)]], device half* pres [[buffer(5)]],
                       device float* plo [[buffer(6)]], device float* psq [[buffer(7)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup ResStage st;
    const FfnOut out{pfo};
    res_down<true, true>(st, out, rows[0], pgain, hc_next_norm, hc_next_down, pres, plo, psq, tg, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_res_ffn_last(device const float* pfo [[buffer(0)]], device const float* pgain [[buffer(1)]], device const uint* rows [[buffer(2)]],
                            device half* pres [[buffer(3)]], device float* plo [[buffer(4)]], device float* psq [[buffer(5)]],
                            uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup ResStage st;
    const FfnOut out{pfo};
    res_down<true, false>(st, out, rows[0], pgain, nullptr, nullptr, pres, plo, psq, tg, lid);
}
