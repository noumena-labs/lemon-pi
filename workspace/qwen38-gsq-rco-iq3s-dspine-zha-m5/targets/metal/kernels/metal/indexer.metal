#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// The hierarchical sparse-attention indexer's kernels.

constant uint KV_WIDTH = 1024u;
constant uint HEAD_DIM = 256u;
constant uint KV_HEADS = 4u;
constant uint GROUP_SIZE = 6u;
constant uint ROT_DIMS = 64u;
constant uint MTP_ROWS = 16u;
constant float NEG_INF = -3.4e38f;

// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/zha.metalh"

//! entry zha_build_leaves
//! Summarize every 64-key chunk the prompt's rows have completed that the tree lacks.
// Grid (chunk, KV head) over the capacity.
[[max_total_threads_per_threadgroup(256)]]
kernel void zha_build_leaves(device const uchar* kvq8 [[buffer(0)]],
                             device uchar* zha_tree [[buffer(1)]],
                             device const half* zha_refq [[buffer(2)]],
                             device const float* rope_cos [[buffer(3)]],
                             device const float* rope_sin [[buffer(4)]],
                             constant uint& max_seq [[buffer(5)]],
                             constant uint& request_last_prompt_position [[buffer(6)]],
                             uint lidx [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    uint chunk = gid.x, kvh = gid.y, end = request_last_prompt_position + 1u;
    ZhaTree t = zha_tree_of(zha_tree, max_seq);
    if ((chunk + 1u) * ZHA_C > end || t.flags[zha_slot(t, kvh, chunk)] != 0u) return;
    threadgroup float tg[ZHA_TG];
    zha_build_leaf(t, kvq8, max_seq, zha_refq, rope_cos, rope_sin, kvh, chunk, lidx, lane, sg, tg);
    threadgroup_barrier(mem_flags::mem_device);
    if (lidx == 0u) t.flags[zha_slot(t, kvh, chunk)] = 1u;
}

//! entry zha_build_level
//! Merge every level-2 node the prompt's rows have completed that the tree lacks.
[[max_total_threads_per_threadgroup(256)]]
kernel void zha_build_level(device uchar* zha_tree [[buffer(0)]],
                            device const half* zha_refq [[buffer(1)]],
                            device const float* rope_cos [[buffer(2)]],
                            device const float* rope_sin [[buffer(3)]],
                            constant uint& max_seq [[buffer(4)]],
                            constant uint& request_last_prompt_position [[buffer(5)]],
                            uint lidx [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    uint node = gid.x, kvh = gid.y, end = request_last_prompt_position + 1u;
    ZhaTree t = zha_tree_of(zha_tree, max_seq);
    if ((node + 1u) * ZHA_C * ZHA_C > end || t.flags[zha_slot(t, kvh, t.n1 + node)] != 0u) return;
    threadgroup float tg[ZHA_TG];
    zha_build_parent(t, zha_refq, rope_cos, rope_sin, kvh, node, lidx, lane, sg, 256u, tg);
    threadgroup_barrier(mem_flags::mem_device);
    if (lidx == 0u) t.flags[zha_slot(t, kvh, t.n1 + node)] = 1u;
}

//! entry zha_route_top
//! Keep the tree current with the committed keys, route the top level, and list the level-1 candidates.
//! rows-max: 16
// A threadgroup a KV head.
[[max_total_threads_per_threadgroup(1024)]]
kernel void zha_route_top(device const uint* pos [[buffer(0)]],
                          device const uchar* kvq8 [[buffer(1)]],
                          device uchar* zha_tree [[buffer(2)]],
                          device const half* zha_refq [[buffer(3)]],
                          device const float* rope_cos [[buffer(4)]],
                          device const float* rope_sin [[buffer(5)]],
                          device const half* mtp_rqa [[buffer(6)]],
                          device uint* zha_sel [[buffer(7)]],
                          constant uint& max_seq [[buffer(8)]],
                          constant uint& verify_rows [[buffer(9)]],
                          constant uint& zha_p [[buffer(10)]],
                          constant uint& zha_levels [[buffer(11)]],
                          constant uint& zha_refs [[buffer(12)]],
                          constant uint& zha_rows [[buffer(13)]],
                          constant uint& zha_from [[buffer(14)]],
                          uint lidx [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint3 gid [[threadgroup_position_in_grid]]) {
    uint kvh = gid.x, base = pos[0];
    uint steps = min(verify_rows, max_seq - min(base, max_seq));
    uint routed = min(steps, max(zha_rows, 1u));  // the verify rows whose queries route (zha_rows)
    uint n_c = min(base / ZHA_C, ZHA_MAX_LEAVES), n2c = n_c / ZHA_C;
    ZhaTree t = zha_tree_of(zha_tree, max_seq);
    device uint* sel = zha_sel + ulong(kvh) * zha_sel_stride(max_seq);
    device uint* cand = sel + zha_cand_at(max_seq);
    device uint* mask2 = sel + zha_mask_at(max_seq);
    threadgroup float tg[ZHA_TG];
    threadgroup atomic_uint pending[65];
    threadgroup atomic_uint parents[3];

    // Maintenance: every complete leaf, then every complete level-2 node, that is not built.
    for (uint level = 1u; level <= 2u; ++level) {
        uint complete = level == 1u ? n_c : n2c, first = level == 1u ? 0u : t.n1;
        for (;;) {
            if (lidx == 0u) atomic_store_explicit(&pending[0], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
            for (uint c = lidx; c < complete; c += 1024u) {
                if (t.flags[zha_slot(t, kvh, first + c)] == 0u) {
                    uint k = atomic_fetch_add_explicit(&pending[0], 1u, memory_order_relaxed);
                    if (k < 64u) atomic_store_explicit(&pending[1u + k], c, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint found = atomic_load_explicit(&pending[0], memory_order_relaxed);
            for (uint k = 0u; k < min(found, 64u); ++k) {
                uint c = atomic_load_explicit(&pending[1u + k], memory_order_relaxed);
                if (level == 1u) zha_build_leaf(t, kvq8, max_seq, zha_refq, rope_cos, rope_sin, kvh, c, lidx, lane, sg, tg);
                else zha_build_parent(t, zha_refq, rope_cos, rope_sin, kvh, c, lidx, lane, sg, 1024u, tg);
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                if (lidx == 0u) t.flags[zha_slot(t, kvh, first + c)] = 1u;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (found <= 64u) break;
        }
    }

    bool all = zha_p >= 1000u || n_c <= 1u || base < zha_from;
    bool two = !all && zha_levels >= 2u && n2c > 0u;
    uint active = clamp(zha_refs, 1u, ZHA_R);
    float p = float(zha_p) / 1000.0f;
    if (lidx < 3u) atomic_store_explicit(&parents[lidx], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (two) {
        // The complete level-2 nodes scored for the routed queries a simdgroup a (node, query tile) on the simdgroup matrices.
        uint queries = routed * GROUP_SIZE, qtiles = (queries + 7u) / 8u;
        for (uint item = sg; item < n2c * qtiles; item += 32u) {
            uint node = item % n2c, qt = item / n2c;
            ZhaNodeFrag f = zha_node_frag(t, kvh, t.n1 + node, active, lane);
            float s = zha_score_tile(f, mtp_rqa + (ulong(kvh) * ZHA_Q + qt * 8u) * HEAD_DIM, active, lane);
            uint qi = qt * 8u + zha_frag_row(lane);
            if ((lane & 9u) == 0u) tg[qi * n2c + node] = qi < queries ? s : NEG_INF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint qi = sg; qi < ZHA_Q; qi += 32u) {
            uint m0 = 0u, m1 = 0u;
            if (qi / GROUP_SIZE < routed) {
                auto score = [&](uint i) { return tg[qi * n2c + i]; };
                float tau = zha_threshold(score, n2c, p, lane);
                bool on0 = lane < n2c && tg[qi * n2c + lane] >= tau;
                bool on1 = lane + 32u < n2c && tg[qi * n2c + lane + 32u] >= tau;
                m0 = simd_or(on0 ? 1u << lane : 0u);
                m1 = simd_or(on1 ? 1u << lane : 0u);
            }
            if (lane == 0u) {
                mask2[2u * qi] = m0;
                mask2[2u * qi + 1u] = m1;
                atomic_fetch_or_explicit(&parents[0], m0, memory_order_relaxed);
                atomic_fetch_or_explicit(&parents[1], m1, memory_order_relaxed);
                atomic_fetch_add_explicit(&parents[2], popcount(m0) + popcount(m1), memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The candidates, ascending: a selected parent's children (parent 0's from chunk 1), then the orphans.
    uint u0 = atomic_load_explicit(&parents[0], memory_order_relaxed), u1 = atomic_load_explicit(&parents[1], memory_order_relaxed);
    uint chosen = popcount(u0) + popcount(u1);
    bool zero = (u0 & 1u) != 0u;
    uint n_cand = 0u;
    if (two) {
        for (uint i = lidx; i < n2c * ZHA_C; i += 1024u) {
            uint parent = i / ZHA_C, k = i % ZHA_C;
            bool on = parent < 32u ? ((u0 >> parent) & 1u) != 0u : ((u1 >> (parent - 32u)) & 1u) != 0u;
            if (!on || (parent == 0u && k == 0u)) continue;
            uint below = parent < 32u ? popcount(u0 & ((1u << parent) - 1u))
                                      : popcount(u0) + popcount(u1 & ((1u << (parent - 32u)) - 1u));
            cand[below * ZHA_C + k - (zero && (parent > 0u || k > 0u) ? 1u : 0u)] = i;
        }
        uint routed = chosen * ZHA_C - (zero ? 1u : 0u);
        for (uint c = n2c * ZHA_C + lidx; c < n_c; c += 1024u) cand[routed + c - n2c * ZHA_C] = c;
        n_cand = routed + n_c - n2c * ZHA_C;
    } else if (!all) {
        for (uint c = 1u + lidx; c < n_c; c += 1024u) cand[c - 1u] = c;
        n_cand = n_c - 1u;
    }
    // zha_select's union and count for this layer start empty.
    for (uint w = lidx; w < ZHA_MAX_LEAVES / 32u; w += 1024u) sel[zha_bits_at(max_seq) + w] = 0u;
    uint tail_end = (base + steps + ZHA_C - 1u) / ZHA_C;
    if (all) {
        device uint* list = sel + zha_list_at(max_seq);
        for (uint c = lidx; c < tail_end; c += 1024u) list[c] = c;
    }
    if (lidx == 0u) {
        sel[ZHA_H_COUNT] = all ? tail_end : 0u;
        sel[ZHA_H_ROUTED] = 0u;
        sel[ZHA_H_OWN1] = 0u;
        sel[ZHA_H_ALL] = all ? 1u : 0u;
        sel[ZHA_H_NC] = n_c;
        sel[ZHA_H_NCAND] = n_cand;
        sel[ZHA_H_N2C] = two ? n2c : 0u;
        sel[ZHA_H_PARENTS] = chosen;
        sel[ZHA_H_QUERIES] = routed * GROUP_SIZE;
        sel[ZHA_H_OWN2] = atomic_load_explicit(&parents[2], memory_order_relaxed);
    }
}

//! entry zha_score
//! Score the level-1 candidates for the KV head's routed queries on the simdgroup matrices, a simdgroup a candidate.
//! rows-max: 16
// Grid (KV head, block of 8 candidates) over the capacity's leaves.
constant uint ZHA_SB = 8u;
[[max_total_threads_per_threadgroup(256)]]
kernel void zha_score(device const uint* pos [[buffer(0)]],
                      device const uchar* zha_tree [[buffer(1)]],
                      device const half* mtp_rqa [[buffer(2)]],
                      device const uint* zha_sel [[buffer(3)]],
                      device float* zha_scores [[buffer(4)]],
                      constant uint& max_seq [[buffer(5)]],
                      constant uint& verify_rows [[buffer(6)]],
                      constant uint& zha_refs [[buffer(7)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint3 gid [[threadgroup_position_in_grid]]) {
    uint kvh = gid.x, c = gid.y * ZHA_SB + sg;
    device const uint* sel = zha_sel + ulong(kvh) * zha_sel_stride(max_seq);
    if (sel[ZHA_H_ALL] != 0u || c >= sel[ZHA_H_NCAND]) return;
    ZhaTree t = zha_tree_of(const_cast<device uchar*>(zha_tree), max_seq);
    uint node = sel[zha_cand_at(max_seq) + c], active = clamp(zha_refs, 1u, ZHA_R);
    uint queries = sel[ZHA_H_QUERIES], qtiles = (queries + 7u) / 8u;  // only the routing rows' queries
    device const half* q = mtp_rqa + ulong(kvh) * ZHA_Q * HEAD_DIM;  // [96][256], the KV head's queries
    device float* out = zha_scores + ulong(kvh) * ZHA_Q * t.n1 + c;
    ZhaNodeFrag f = zha_node_frag(t, kvh, node, active, lane);
    uint row = zha_frag_row(lane);
    bool writer = (lane & 9u) == 0u;
    if (qtiles == 1u) {  // one routing row: the tile loop known at compile time
        float s = zha_score_tile(f, q, active, lane);
        if (writer && row < queries) out[ulong(row) * t.n1] = s;
        return;
    }
    for (uint qt = 0u; qt < qtiles; ++qt) {
        float s = zha_score_tile(f, q + qt * 8u * HEAD_DIM, active, lane);
        uint qi = qt * 8u + row;
        if (writer && qi < queries) out[ulong(qi) * t.n1] = s;
    }
}

//! entry zha_select
//! One routed query's top-p over its level-1 candidates into the KV head's union; its last query writes the chunk list.
//! rows-max: 16
// Grid (KV head, routed query).
[[max_total_threads_per_threadgroup(256)]]
kernel void zha_select(device const uint* pos [[buffer(0)]],
                       device uint* zha_sel [[buffer(1)]],
                       device const float* zha_scores [[buffer(2)]],
                       constant uint& max_seq [[buffer(3)]],
                       constant uint& verify_rows [[buffer(4)]],
                       constant uint& zha_p [[buffer(5)]],
                       uint lidx [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint3 gid [[threadgroup_position_in_grid]]) {
    uint kvh = gid.x, qi = gid.y, base = pos[0];
    uint steps = min(verify_rows, max_seq - min(base, max_seq));
    device uint* sel = zha_sel + ulong(kvh) * zha_sel_stride(max_seq);
    if (sel[ZHA_H_ALL] != 0u) return;
    uint queries = sel[ZHA_H_QUERIES], takers = max(queries, 1u);  // query 0's threadgroup lists even with no query
    if (qi >= takers) return;
    threadgroup float sc[ZHA_MAX_LEAVES];
    threadgroup float red[8];
    threadgroup atomic_uint mine;
    threadgroup bool last;
    if (qi < queries) {
        device const uint* cand = sel + zha_cand_at(max_seq);
        uint n1 = zha_n1(max_seq), n_cand = sel[ZHA_H_NCAND], n2c = sel[ZHA_H_N2C];
        uint m0 = sel[zha_mask_at(max_seq) + 2u * qi], m1 = sel[zha_mask_at(max_seq) + 2u * qi + 1u];
        device const float* s = zha_scores + (ulong(kvh) * ZHA_Q + qi) * n1;
        if (lidx == 0u) atomic_store_explicit(&mine, 0u, memory_order_relaxed);
        for (uint i = lidx; i < n_cand; i += 256u) {
            uint parent = cand[i] / ZHA_C;
            bool member = n2c == 0u || parent >= n2c || ((parent < 32u ? m0 >> parent : m1 >> (parent - 32u)) & 1u) != 0u;
            sc[i] = member ? s[i] : NEG_INF;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tau = zha_threshold_tg(sc, n_cand, float(zha_p) / 1000.0f, lidx, lane, sg, 256u, 8u, red);
        device atomic_uint* bits = reinterpret_cast<device atomic_uint*>(sel + zha_bits_at(max_seq));
        uint count = 0u;
        for (uint i = lidx; i < n_cand; i += 256u) {
            float v = sc[i];
            if (v > NEG_INF && v >= tau) {
                uint c = cand[i];
                atomic_fetch_or_explicit(&bits[c / 32u], 1u << (c % 32u), memory_order_relaxed);
                ++count;
            }
        }
        count = simd_sum(count);
        if (lane == 0u && count != 0u) atomic_fetch_add_explicit(&mine, count, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lidx == 0u) {
            atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(sel + ZHA_H_OWN1),
                                      atomic_load_explicit(&mine, memory_order_relaxed), memory_order_relaxed);
        }
    }

    // The ticket: the KV head's last query to finish writes the list.
    device atomic_uint* ticket = reinterpret_cast<device atomic_uint*>(sel + ZHA_H_TICKET);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lidx == 0u) {
        uint drawn = atomic_fetch_add_explicit(ticket, 1u, memory_order_relaxed);
        last = drawn == takers - 1u;
        if (last) atomic_store_explicit(ticket, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!last || sg != 0u) return;
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    uint tail_end = (base + steps + ZHA_C - 1u) / ZHA_C;
    device uint* list = sel + zha_list_at(max_seq);
    device const uint* union_bits = sel + zha_bits_at(max_seq);
    uint n_c = sel[ZHA_H_NC];
    uint words[4], mine_bits = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        uint w = 4u * lane + k, v = union_bits[w];
        uint lo = w * 32u;
        if (lo == 0u) v &= ~1u;
        if (lo >= n_c) v = 0u;
        else if (n_c - lo < 32u) v &= (1u << (n_c - lo)) - 1u;
        words[k] = v;
        mine_bits += popcount(v);
    }
    uint sink = n_c > 0u ? 1u : 0u;
    uint at = sink + simd_prefix_exclusive_sum(mine_bits);
    uint routed = simd_sum(mine_bits);
    for (uint k = 0u; k < 4u; ++k) {
        uint v = words[k];
        while (v != 0u) {
            uint b = ctz(v);
            list[at++] = (4u * lane + k) * 32u + b;
            v &= v - 1u;
        }
    }
    if (sink != 0u && lane == 0u) list[0] = 0u;
    for (uint c = n_c + lane; c < tail_end; c += 32u) list[sink + routed + c - n_c] = c;
    if (lane == 0u) {
        sel[ZHA_H_ROUTED] = routed;
        sel[ZHA_H_COUNT] = sink + routed + (tail_end > n_c ? tail_end - n_c : 0u);
    }
}
