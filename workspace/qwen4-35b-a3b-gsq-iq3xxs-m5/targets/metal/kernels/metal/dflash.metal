// The DFlash2 drafter's launches.
#include "dflash.metalh"
#include "lanes.metalh"

// df_select grows a step's rows best first, the drafter's candidates against the copy's next token.
#define DF_RATE 0.2f
constant float DF_STEP_MS[ROWS + 1u] = {0.0f, 14.68f, 15.71f, 16.50f, 17.30f, 18.02f, 18.74f, 19.19f, 19.64f, 21.34f, 21.74f, 22.14f, 22.54f, 22.94f, 23.34f, 23.74f, 24.14f};
#define DF_WARPS 800u  // 80 TGs (4 x 20 M5 cores) x 10 SG: df_best's columns
#define DF_TREE_T 1.3f  // df_select's tree: rows 2.. at this temperature
#define DF_PART (DF_TOP * DF_TOP + DF_TOP)  // df_select's row: its scores, then its sixteen ids
#define LK_MAX 64u
#define LK_OCC 64u
#define LK_AGREE 3u
#define LK_SURE 0.95f
inline uint lk_row(uint m) { return m < 4u ? m - 1u : m < 6u ? 3u : m < 9u ? 4u : m < 16u ? 5u : m < 32u ? 6u : m < 64u ? 7u : 8u; }
constant float LK_ODDS[9][7] = {
    {0.005f, 0.006f, 0.071f, 0.302f, 0.686f, 0.975f, 0.220f},
    {0.011f, 0.010f, 0.074f, 0.444f, 0.750f, 0.980f, 0.419f},
    {0.019f, 0.012f, 0.088f, 0.411f, 0.812f, 0.988f, 0.519f},
    {0.047f, 0.035f, 0.181f, 0.548f, 0.803f, 0.989f, 0.640f},
    {0.123f, 0.093f, 0.373f, 0.654f, 0.815f, 0.991f, 0.735f},
    {0.192f, 0.161f, 0.474f, 0.707f, 0.864f, 0.987f, 0.855f},
    {0.394f, 0.378f, 0.491f, 0.698f, 0.909f, 0.993f, 0.933f},
    {0.858f, 0.604f, 0.850f, 0.861f, 0.982f, 0.995f, 0.990f},
    {0.687f, 0.805f, 0.745f, 0.853f, 0.967f, 0.995f, 0.984f}};
#define DF_LOW32 (DF_DRAFT_ROWS / 32u)  // narrow head: 3,072 tiles of 32 = 98,304 ids
#define SPECIAL_TILES32 (VOCAB / 32u - ADDED_TOKENS_BASE / 32u)  // 9 tiles of 32 = ids 248,032..248,319

//! entry df_tok_copy
//! The drafter's token embedding rows named by `df_tok` into `df_tok_rows`, a word a thread.
//! row-gather: index=df_tok table=token_embd out=df_tok_rows count=2 row_bytes=4096
[[max_total_threads_per_threadgroup(256)]]
kernel void df_tok_copy(device const uint* df_tok [[buffer(0)]], device const uchar* token_embd [[buffer(1)]], device uchar* df_tok_rows [[buffer(2)]],
                        uint w [[thread_position_in_grid]]) {
    const uint i = w / (HIDDEN / 2u);
    if (i >= 2u || df_tok[i] == ~0u) return;
    reinterpret_cast<device uint*>(df_tok_rows)[w] = reinterpret_cast<device const uint*>(token_embd + ulong(df_tok[i]) * (HIDDEN * 2u))[w % (HIDDEN / 2u)];
}

// Grid HIDDEN_BLOCKS, 256 threads: the committed token's embedding and seven masks'.
inline void df_embed_rows(threadgroup DfRows& st, device const ushort* src, ulong committed, ulong mask, device float* df_h,
                          device const ushort* df_first_norm, device const ushort* df_first_kernel, device long* df_dyn,
                          device float* df_ss, device uint* attn_amax, device uint* head_top, uint lid, uint hb) {
    const uint at = hb * 256u + lid, n = HIDDEN_BLOCKS * 256u;
    grid_zero(attn_amax, ROWS * 8u, at, n);  // every row the step may verify, not only the drafter's
    grid_zero(head_top, 2u * ROWS, at, n);
    const uint lane = lid & 31u, wid = lid >> 5;
    const float v = bf16f(src[(wid ? mask : committed) * HIDDEN + hb * HIDDEN_BLOCK + lane]);
    st.v[wid][lane] = v;
    df_h[wid * HIDDEN + hb * HIDDEN_BLOCK + lane] = v;
    df_write<DF_DYN>(st, hb, df_first_norm, df_first_kernel, df_dyn, df_ss, nullptr, lid, 256u);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void df_embed(device const ushort* df_tok_rows [[buffer(0)]], device float* df_h [[buffer(1)]],
                     device const ushort* df_first_norm [[buffer(2)]], device const ushort* df_first_kernel [[buffer(3)]], device long* df_dyn [[buffer(4)]],
                     device float* df_ss [[buffer(5)]], device uint* attn_amax [[buffer(6)]], device uint* head_top [[buffer(7)]],
                     uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DfRows st;
    df_embed_rows(st, df_tok_rows, 0u, 1u, df_h, df_first_norm, df_first_kernel, df_dyn, df_ss, attn_amax, head_top, lid, hb);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void df_embed_direct(device const uint* row_tok [[buffer(0)]], device const ushort* token_embd [[buffer(1)]], device float* df_h [[buffer(2)]],
                            device const ushort* df_first_norm [[buffer(3)]], device const ushort* df_first_kernel [[buffer(4)]], device long* df_dyn [[buffer(5)]],
                            device float* df_ss [[buffer(6)]], device uint* attn_amax [[buffer(7)]], device uint* head_top [[buffer(8)]],
                            uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DfRows st;
    df_embed_rows(st, token_embd, row_tok[0], DF_MASK, df_h, df_first_norm, df_first_kernel, df_dyn, df_ss, attn_amax, head_top, lid, hb);
}

// Grid DF_ROWS, 256 threads.
[[max_total_threads_per_threadgroup(256)]]
kernel void df_stage_attn(device const float* df_h [[buffer(0)]], device const ushort* df_attn_norm [[buffer(1)]], device const ushort* df_attn_base [[buffer(2)]],
                          device const long* df_dyn [[buffer(3)]], device const float* df_ss [[buffer(4)]], device half* df_x [[buffer(5)]],
                          uint lid [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    threadgroup float inv[2];
    df_stage_row(df_x, df_h, df_attn_norm, df_attn_base, df_dyn, df_ss, inv, r, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void df_stage_ffn(device const float* df_h [[buffer(0)]], device const ushort* df_ffn_norm [[buffer(1)]], device const ushort* df_ffn_base [[buffer(2)]],
                         device const long* df_fdyn [[buffer(3)]], device const float* df_fss [[buffer(4)]], device half* df_x [[buffer(5)]],
                         uint lid [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    threadgroup float inv[2];
    df_stage_row(df_x, df_h, df_ffn_norm, df_ffn_base, df_fdyn, df_fss, inv, r, lid);
}

// Grid 28, 256 threads.
[[max_total_threads_per_threadgroup(256)]]
kernel void df_qkv(device const half* df_x [[buffer(0)]], device const uchar* df_qkv_proj [[buffer(1)]],
                   device const ushort* df_q_norm [[buffer(2)]], device const ushort* df_k_norm [[buffer(3)]], device const float* df_c [[buffer(4)]],
                   device const ushort* df_context_norm [[buffer(5)]], device const uint* cursor [[buffer(6)]], device const uint* draft_pos [[buffer(7)]],
                   device const uint* verify_rows [[buffer(8)]], device half* df_q [[buffer(9)]], device half* df_bk [[buffer(10)]],
                   device half* df_bv [[buffer(11)]], device half* df_k [[buffer(12)]], device half* df_v [[buffer(13)]], device long* df_fdyn [[buffer(14)]], device const uint* tree_path [[buffer(15)]],
                   uint lid [[thread_index_in_threadgroup]], uint u [[threadgroup_position_in_grid]]) {
    grid_zero(df_fdyn, DF_ROWS * DF_DYN, u * 256u + lid, 28u * 256u);
    const bool context = u >= 20u, query = u < 16u, key = u >= 16u && ((u - 16u) & 2u) == 0u;
    // Context units 20..23 take the step's verified rows 0..7, units 24..27 rows 8..15 (copied text's).
    const uint group = context ? (u - 20u) >> 2 : 0u, rows = context ? verify_rows[0] : DF_ROWS;
    if (rows <= DF_ROWS * group) return;
    const uint unit = context ? u - 4u : u, p0 = context ? draft_pos[0] : cursor[0];
    threadgroup DfQkvTg sm;
    if (context) {
        uint row[DF_ROWS];
        for (uint r = 0u; r < DF_ROWS; ++r) row[r] = tree_path[DF_ROWS * group + r];
        df_context_kv(df_c, row, rows - DF_ROWS * group, p0 + DF_ROWS * group, u - 4u * group, df_qkv_proj, df_k_norm, df_context_norm, df_k, df_v, sm, lid);
        return;
    }
    const uint lane = lid & 31u, sid = lid >> 5u;
    const A10Mat<FMT_Q40> M(df_qkv_proj, 2560u, HIDDEN);
    const uint t_local = sid >> 1u, p = sid & 1u;
    float4 o[2];
    a10_matrix_dev<FMT_Q40, DF_ROWS>(M, unit * 4u + t_local, const_cast<device half*>(df_x), HIDDEN, (device const float*)nullptr, p * 32u, (p + 1u) * 32u, lane, nullptr, o);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r0 = l32_r0(lane), c0 = l32_c0(lane);
    for (uint e = 0u; e < 4u; ++e) {
        sm.s.part[p][t_local][r0][c0 + e] = o[0][e];
        sm.s.part[p][t_local][r0][c0 + 16u + e] = o[1][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < DF_DIM * DF_ROWS; i += 256u) {
        const uint r = i / DF_DIM, d = i % DF_DIM;
        sm.s.out[d][r] = sm.s.part[0][d >> 5u][r][d & 31u] + sm.s.part[1][d >> 5u][r][d & 31u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < DF_ROWS) {
        const uint r = lid;
        float v = 0.0f;
        for (uint d = 0u; d < DF_DIM; ++d) v += sm.s.out[d][r] * sm.s.out[d][r];
        sm.s.inv_s[r] = rsqrt(v * (1.0f / DF_DIM) + RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const ushort* n = query ? df_q_norm : df_k_norm;
    for (uint i = lid; i < DF_ROWS * 64u; i += 256u) {
        const uint r = i / 64u, d0 = i % 64u, d1 = d0 + 64u, at = p0 + r;
        if (r >= rows) continue;
        float va = sm.s.out[d0][r], vb = sm.s.out[d1][r];
        if (query || key) {
            const float inv = sm.s.inv_s[r];
            va *= inv * bf16f(n[d0]); vb *= inv * bf16f(n[d1]);
            df_rope(at, d0, va, vb);
        }
        for (uint e = 0u; e < 2u; ++e) {
            const uint d = e ? d1 : d0;
            const half v = half(e ? vb : va);
            if (query) { df_q[(u * DF_ROWS + r) * DF_DIM + d] = v; continue; }
            (key ? df_bk : df_bv)[((unit & 1u) * 16u + r) * DF_DIM + d] = v;
        }
    }
}

// Grid DF_QUERY_GROUPS * DF_SPLITS, 256 threads.
#define DF_QUERY_GROUPS 4u
#define DF_SPLITS 8u
[[max_total_threads_per_threadgroup(256)]]
kernel void df_attn(device const half* df_q [[buffer(0)]], device const half* df_bk [[buffer(1)]], device const half* df_bv [[buffer(2)]],
                    device const half* df_k [[buffer(3)]], device const half* df_v [[buffer(4)]], device const uint* cursor [[buffer(5)]],
                    device half* df_ao [[buffer(6)]], device float* df_part_o [[buffer(7)]], device float* df_part_m [[buffer(8)]], device uint* df_attn_ticket [[buffer(9)]],
                    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    constexpr ushort M = 32, OWNED = 4;  // a threadgroup's queries, a simdgroup's
    constexpr uint RANGE = 128u;
    threadgroup float st[M * RANGE];
    threadgroup float shrink[M];
    threadgroup uint flag;
    const uint lane = lid & 31u, sid = lid >> 5, group = tg / DF_SPLITS, kv = group >> 1, split = tg % DF_SPLITS, a = cursor[0], to_f = tg * M;
    device half* k = const_cast<device half*>(df_k) + ulong(kv) * DF_RING * DF_DIM;
    device half* v = const_cast<device half*>(df_v) + ulong(kv) * DF_RING * DF_DIM;
    device const half* q = df_q + group * M * DF_DIM;
    auto qt = tensor(const_cast<device half*>(q), dextents<int, 2>{int(DF_DIM), int(M)}, array<int, 2>{1, int(DF_DIM)}).slice<128, M>(0, 0);
    auto ss = tensor(&st[0], dextents<int, 2>{int(RANGE), int(M)}, array<int, 2>{1, int(RANGE)}).slice<16, M>(int(16u * sid), 0);
    auto sp = tensor(reinterpret_cast<threadgroup half*>(&st[0]), dextents<int, 2>{int(RANGE), int(M)}, array<int, 2>{1, int(2u * RANGE)}).slice<128, M>(0, 0);
    auto kt = tensor(k, dextents<int, 2>{int(DF_DIM), int(DF_RING)}, array<int, 2>{1, int(DF_DIM)});
    auto vt = tensor(v, dextents<int, 2>{int(DF_DIM), int(DF_RING)}, array<int, 2>{1, int(DF_DIM)});
    auto v0 = vt.slice<16, 128>(int(16u * sid), 0);
    constexpr auto qk_desc = matmul2d_descriptor(M, 16, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(M, 16, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<1>> qk;
    matmul2d<pv_desc, execution_simdgroups<1>> pv;
    auto o = pv.get_destination_cooperative_tensor<decltype(sp), decltype(v0), float>();
    const ushort cap = ushort(o.get_capacity());
    uchar of[M], dim[M];
    for (ushort i = 0; i < cap; ++i) {
        o[i] = 0.0f;
        const auto at = o.get_multidimensional_index(i);
        of[i] = uchar(at[1]); dim[i] = uchar(at[0]);
    }
    float top[OWNED], mass[OWNED];
    for (uint i = 0u; i < OWNED; ++i) { top[i] = DF_MASKED; mass[i] = 0.0f; }
    // A range's scores of query i under the maximum so far: -> its weights.
    auto weigh = [&](uint i, float4 s) {
        const float t = fmax(top[i], simd_max(fmax(fmax(s.x, s.y), fmax(s.z, s.w)))), c = top[i] > DF_MASKED ? fast::exp(top[i] - t) : 1.0f;
        const float4 p = select(fast::exp(s - t), float4(0.0f), s <= DF_MASKED);
        mass[i] = mass[i] * c + simd_sum(dot(p, float4(1.0f)));
        top[i] = t;
        if (lane == 0u) shrink[sid * OWNED + i] = c;
        return half4(p);
    };
    for (uint first = split * RANGE; first < min(a, DF_RING); first += DF_SPLITS * RANGE) {  // slots the sequence has reached
        auto ks = kt.slice<128, 16>(0, int(first + 16u * sid));
        auto vs = vt.slice<16, 128>(int(16u * sid), int(first));
        qk.run(qt, ks, ss);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        half4 w[OWNED];
        const uint slot = first + 4u * lane;
        const uint4 back = (a - 1u - (slot + uint4(0u, 1u, 2u, 3u))) % DF_RING;  // a slot's position is a - 1 - back
        for (uint i = 0u; i < OWNED; ++i) {
            const uint f = sid * OWNED + i;
            w[i] = weigh(i, select(float4(DF_MASKED), *reinterpret_cast<threadgroup const float4*>(st + f * RANGE + 4u * lane) * 0.08838834764831845f,
                                   back < min(a, DF_WINDOW)));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < OWNED; ++i) *reinterpret_cast<threadgroup half4*>(reinterpret_cast<threadgroup half*>(st + (sid * OWNED + i) * RANGE) + 4u * lane) = w[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < cap; ++i) o[i] *= shrink[of[i]];
        pv.run(sp, vs, o);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (split == 0u) {  // the block's own rows
        device const half* bk = df_bk + kv * 16u * DF_DIM;
        device const half* bv = df_bv + kv * 16u * DF_DIM;
        half4 w[OWNED];
        for (uint i = 0u; i < OWNED; ++i) {
            const float4 x = float4(*reinterpret_cast<device const half4*>(q + (sid * OWNED + i) * DF_DIM + 4u * lane));
            float4 s[2];
            for (uint j = 0u; j < DF_ROWS; ++j) s[j >> 2][j & 3u] = dot(x, float4(*reinterpret_cast<device const half4*>(bk + j * DF_DIM + 4u * lane)));
            s[0] = simd_sum(s[0]) * 0.08838834764831845f; s[1] = simd_sum(s[1]) * 0.08838834764831845f;
            w[i] = weigh(i, lane < 2u ? select(float4(DF_MASKED), s[lane], 4u * lane + uint4(0u, 1u, 2u, 3u) <= (sid * OWNED + i) % DF_ROWS) : float4(DF_MASKED));
            if (lane < 2u) *reinterpret_cast<threadgroup half4*>(reinterpret_cast<threadgroup half*>(st + (sid * OWNED + i) * RANGE) + 4u * lane) = w[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i = 0; i < cap; ++i) {
            float x = o[i] * shrink[of[i]];
            threadgroup const half* p = reinterpret_cast<threadgroup const half*>(st + of[i] * RANGE);
            for (uint j = 0u; j < DF_ROWS; ++j) x += float(p[j]) * float(bv[j * DF_DIM + 16u * sid + dim[i]]);
            o[i] = x;
        }
    }
    o.store(tensor(df_part_o + to_f * DF_DIM, dextents<int, 2>{int(DF_DIM), int(M)}, array<int, 2>{1, int(DF_DIM)}).slice<16, M>(int(16u * sid), 0));
    if (lane == 0u) for (uint i = 0u; i < OWNED; ++i) *reinterpret_cast<device float2*>(df_part_m + (to_f + sid * OWNED + i) * 2u) = float2(top[i], mass[i]);
    if (!last_arriver(df_attn_ticket + group, DF_SPLITS, flag, lid)) return;
    for (uint i = 0u; i < OWNED; ++i) {
        const uint f = sid * OWNED + i;
        float2 m[DF_SPLITS];
        float t = DF_MASKED, s = 0.0f;
        for (uint j = 0u; j < DF_SPLITS; ++j) { m[j] = *reinterpret_cast<device const float2*>(df_part_m + ((group * DF_SPLITS + j) * M + f) * 2u); t = fmax(t, m[j].x); }
        float4 x = 0.0f;
        for (uint j = 0u; j < DF_SPLITS; ++j) {
            const float c = m[j].y == 0.0f ? 0.0f : fast::exp(m[j].x - t);
            s += c * m[j].y;
            x += c * *reinterpret_cast<device const float4*>(df_part_o + ((group * DF_SPLITS + j) * M + f) * DF_DIM + 4u * lane);
        }
        *reinterpret_cast<device half4*>(df_ao + f % DF_ROWS * HIDDEN + (group * (M / DF_ROWS) + f / DF_ROWS) * DF_DIM + 4u * lane) = half4(x / s);
    }
}

// Grid HIDDEN_BLOCKS (64), 256 threads (8 SG split-K).
struct DfOutTg {
    struct {
        float4 part[8 * 32 * 2];
        float out[DF_ROWS][HIDDEN_BLOCK];
        DfRows st;
    } s;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void df_out(device const half* df_ao [[buffer(0)]], device const uchar* df_out_proj [[buffer(1)]], device const ushort* df_attn_base [[buffer(2)]],
                   device const long* df_dyn [[buffer(3)]], device const float* df_ss [[buffer(4)]], device float* df_h [[buffer(5)]],
                   device const ushort* df_ffn_norm [[buffer(6)]], device const ushort* df_ffn_kernel [[buffer(7)]], device long* df_fdyn [[buffer(8)]],
                   device float* df_fss [[buffer(9)]], uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup DfOutTg sm;
    const uint lane = lid & 31u, sid = lid >> 5u;
    const A10Mat<FMT_Q40> M(df_out_proj, HIDDEN, HIDDEN);
    float4 o[2];
    a10_matrix_dev<FMT_Q40, DF_ROWS>(M, hb, const_cast<device half*>(df_ao), HIDDEN, (device const float*)nullptr, sid * 8u, (sid + 1u) * 8u, lane, nullptr, o);
    a10_reduce<DF_ROWS>(sid, lane, sm.s.part, o, 0u, 8u);
    if (sid == 0u) {
        const uint r0 = l32_r0(lane), c0 = l32_c0(lane);
        for (uint e = 0u; e < 4u; ++e) {
            sm.s.out[r0][c0 + e] = o[0][e];
            sm.s.out[r0][c0 + 16u + e] = o[1][e];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    df_residual(sm.s.st, sm.s.out, hb, df_h, df_attn_base, df_dyn, df_ss, lid, 256u);
    df_write<DF_DYN>(sm.s.st, hb, df_ffn_norm, df_ffn_kernel, df_fdyn, df_fss, nullptr, lid, 256u);
}

struct DfGuTg {
    struct {
        float g[DF_ROWS][128];
        float u[DF_ROWS][128];
    } s;
};
[[max_total_threads_per_threadgroup(256)]]
kernel void df_gate_up(device const half* df_x [[buffer(0)]], device const uchar* df_gu_proj [[buffer(1)]],
                       device uchar* df_mid [[buffer(2)]], device float* df_mid_d [[buffer(3)]], device long* df_dyn [[buffer(4)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    grid_zero(df_dyn, DF_ROWS * DF_DYN, tg * 256u + lid, 48u * 256u);
    threadgroup DfGuTg sm;
    const uint lane = lid & 31u, sid = lid >> 5u;
    const A10Mat<FMT_Q40> M(df_gu_proj, 12288u, HIDDEN);
    const uint t = (sid < 4u ? 0u : 192u) + tg * 4u + (sid & 3u);
    float4 o[2];
    a10_matrix_dev<FMT_Q40, DF_ROWS>(M, t, const_cast<device half*>(df_x), HIDDEN, (device const float*)nullptr, 0u, HIDDEN / 32u, lane, nullptr, o);
    const uint r0 = l32_r0(lane), c0 = l32_c0(lane), base = (sid & 3u) * 32u;
    if (sid < 4u) {
        for (uint e = 0u; e < 4u; ++e) { sm.s.g[r0][base + c0 + e] = o[0][e]; sm.s.g[r0][base + c0 + 16u + e] = o[1][e]; }
    } else {
        for (uint e = 0u; e < 4u; ++e) { sm.s.u[r0][base + c0 + e] = o[0][e]; sm.s.u[r0][base + c0 + 16u + e] = o[1][e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Simdgroup r owns all 128 channels of row r (4 channels per lane).
    const uint r = sid;
    float v[4];
    float m = 0.0f;
    for (uint k = 0u; k < 4u; ++k) {
        const uint j = k * 32u + lane;
        v[k] = silu(sm.s.g[r][j]) * sm.s.u[r][j];
        m = fmax(m, fabs(v[k]));
    }
    for (ushort x = 16u; x; x >>= 1) m = fmax(m, simd_shuffle_xor(m, x));
    const float sc = m > 16384.0f ? m * (1.0f / 16384.0f) : 1.0f;
    const float inv = m > 16384.0f ? precise::divide(1.0f, sc) : 1.0f;
    device half* dst = reinterpret_cast<device half*>(df_mid) + r * 6144u + tg * 128u;
    for (uint k = 0u; k < 4u; ++k) dst[k * 32u + lane] = half(v[k] * inv);
    if (lane == 0u) df_mid_d[tg * DF_ROWS + r] = sc;
}

// Grid HIDDEN_BLOCKS (64), 256 threads.
template <uint OUT>
inline void df_down_body(device const uchar* df_mid, device const float* df_mid_d, device const uchar* df_down_proj, device const ushort* df_ffn_base,
                         device const long* df_fdyn, device const float* df_fss, device float* df_h, device const ushort* norm, device const ushort* project,
                         device long* df_dyn, device float* df_ss, device uint* amax, threadgroup float4* part,
                         threadgroup float (*out)[HIDDEN_BLOCK], threadgroup DfRows& st, uint lid, uint hb) {
    const uint lane = lid & 31u, sid = lid >> 5u;
    const uint c0 = l32_c0(lane), c1 = c0 + 16u, r0 = l32_r0(lane);
    const A10Mat<FMT_Q40> M(df_down_proj, HIDDEN, 6144u);
    device half* x = reinterpret_cast<device half*>(const_cast<device uchar*>(df_mid));
    constexpr auto desc = matmul2d_descriptor(DF_ROWS, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a = tensor(x, dextents<int, 2>{6144, int(DF_ROWS)}, array<int, 2>{1, 6144});
    auto a0 = a.template slice<32, DF_ROWS>(0, 0);
    auto b = a10_right<FMT_Q40>(op);
    auto c = a10_dest<FMT_Q40, decltype(a0)>(op, b);
    float4 o0 = 0.0f, o1 = 0.0f;
    const uint g0 = sid * 6u, g1 = g0 + 6u;
    A10<FMT_Q40>::Raw w = A10<FMT_Q40>::fetch(M, hb, g0 * 4u, lane);
    for (uint grp = g0; grp < g1; ++grp) {
        for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
        for (uint sub = 0u; sub < 4u; ++sub) {
            const uint kk = grp * 4u + sub;
            const A10<FMT_Q40>::Raw next = kk + 1u < g1 * 4u ? A10<FMT_Q40>::fetch(M, hb, kk + 1u, lane) : w;
            A10<FMT_Q40>::operand(b, w.W);
            auto ak = a.template slice<32, DF_ROWS>(int(kk * 32u), 0);
            op.run(ak, b, c);
            w = next;
        }
        const float sc = df_mid_d[grp * DF_ROWS + r0];
        const float4 k0 = A10<FMT_Q40>::g128_coef(M, hb, grp, c0) * sc;
        const float4 k1 = A10<FMT_Q40>::g128_coef(M, hb, grp, c1) * sc;
        o0 = fma(l32_quad(c, 0), k0, o0);
        o1 = fma(l32_quad(c, 8), k1, o1);
    }
    if (!a10_ok<FMT_Q40>(b, c, lane, 1u)) o0 = o1 = float4(as_type<float>(0x7fc00000u));  // the lane map the operand assumes (lanes.metalh)
    {
        float4 o[2] = {o0, o1};
        a10_reduce<DF_ROWS>(sid, lane, part, o, 0u, 8u);
        o0 = o[0]; o1 = o[1];
    }
    if (sid == 0u) {
        for (uint e = 0u; e < 4u; ++e) { out[r0][c0 + e] = o0[e]; out[r0][c1 + e] = o1[e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    df_residual(st, out, hb, df_h, df_ffn_base, df_fdyn, df_fss, lid, 256u);
    df_write<OUT>(st, hb, norm, project, df_dyn, df_ss, amax, lid, 256u);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void df_down(device const uchar* df_mid [[buffer(0)]], device const float* df_mid_d [[buffer(1)]], device const uchar* df_down_proj [[buffer(2)]],
                    device const ushort* df_ffn_base [[buffer(3)]], device const long* df_fdyn [[buffer(4)]], device const float* df_fss [[buffer(5)]],
                    device float* df_h [[buffer(6)]], device const ushort* df_next_norm [[buffer(7)]], device const ushort* df_next_kernel [[buffer(8)]],
                    device long* df_dyn [[buffer(9)]], device float* df_ss [[buffer(10)]],
                    uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup float4 part[8 * 32 * 2];
    threadgroup float out[DF_ROWS][HIDDEN_BLOCK];
    threadgroup DfRows st;
    df_down_body<DF_DYN>(df_mid, df_mid_d, df_down_proj, df_ffn_base, df_fdyn, df_fss, df_h, df_next_norm, df_next_kernel, df_dyn, df_ss, nullptr, part, out, st, lid, hb);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void df_down_last(device const uchar* df_mid [[buffer(0)]], device const float* df_mid_d [[buffer(1)]], device const uchar* df_down_proj [[buffer(2)]],
                         device const ushort* df_ffn_base [[buffer(3)]], device const long* df_fdyn [[buffer(4)]], device const float* df_fss [[buffer(5)]],
                         device float* df_h [[buffer(6)]], device const ushort* df_output_norm [[buffer(7)]], device const ushort* df_gate_proj [[buffer(8)]],
                         device long* df_dyn [[buffer(9)]], device float* df_ss [[buffer(10)]], device uint* df_amax [[buffer(11)]],
                         uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup float4 part[8 * 32 * 2];
    threadgroup float out[DF_ROWS][HIDDEN_BLOCK];
    threadgroup DfRows st;
    df_down_body<256u>(df_mid, df_mid_d, df_down_proj, df_ffn_base, df_fdyn, df_fss, df_h, df_output_norm, df_gate_proj, df_dyn, df_ss, df_amax, part, out, st, lid, hb);
}

// Grid DF_ROWS, 256 threads.
[[max_total_threads_per_threadgroup(256)]]
kernel void df_stage_head(device const float* df_h [[buffer(0)]], device const ushort* df_output_norm [[buffer(1)]], device const float* df_ss [[buffer(2)]],
                          device half* df_x [[buffer(3)]], uint lid [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    threadgroup float inv;
    if (lid == 0u) inv = df_inv(df_ss, r);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float irms = inv;
    for (uint w = lid; w < HIDDEN / 4u; w += 256u) {
        const uint i = r * (HIDDEN / 4u) + w;
        const float4 x = reinterpret_cast<device const float4*>(df_h)[i] * irms;
        const float4 n = float4(bf16f(df_output_norm[4u * w]), bf16f(df_output_norm[4u * w + 1u]), bf16f(df_output_norm[4u * w + 2u]), bf16f(df_output_norm[4u * w + 3u]));
        reinterpret_cast<device half4*>(df_x)[i] = half4(x * n);
    }
}

// The model's output projection over the staged rows `df_x` (df_stage_head's), in the head's two passes (dflash.metalh).
inline HeadTiles df_tiles(uint wide) {
    return wide ? HeadTiles{HEAD_TILES, HEAD_TILES, 0u} : HeadTiles{DF_LOW32 + SPECIAL_TILES32, DF_LOW32, HEAD_TILES - SPECIAL_TILES32 - DF_LOW32};
}
// Grid 160 (8 x 20 M5 cores), 320 threads: the rough pass.
[[max_total_threads_per_threadgroup(320)]]
kernel void df_vocab_rough(device const half* df_x [[buffer(0)]], device const uchar* output_proj [[buffer(1)]], device half* head_tiles [[buffer(2)]],
                           device uint* head_top [[buffer(3)]], device float* df_c [[buffer(4)]], device const uint* df_wide [[buffer(5)]],
                           uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint ngrid [[threadgroups_per_grid]]) {
    grid_zero(df_c, ROWS * HIDDEN, tg * 320u + lid, ngrid * 320u);  // the verified rows' (gdn_in_tap adds into it)
    head_rough<DF_ROWS>(df_x, output_proj, df_tiles(df_wide[0]), head_tiles, reinterpret_cast<device atomic_uint*>(head_top) + ROWS, DF_ROWS,
                        lid & 31u, tg * OUT_WARPS_V + (lid >> 5u), ngrid * OUT_WARPS_V);
}
// Grid DF_ROWS - 1, 256 threads.
[[max_total_threads_per_threadgroup(256)]]
kernel void df_vocab_cut(device const half* head_tiles [[buffer(0)]], device uint* head_top [[buffer(1)]], device const uint* df_wide [[buffer(2)]],
                         uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    constexpr uint BINS = 128u;
    threadgroup atomic_uint bins[BINS];
    const uint row = tg + 1u, lane = lid & 31u;
    const HeadTiles H = df_tiles(df_wide[0]);
    const float top = rank_logit(ulong(head_top[ROWS + row]) << 32);
    if (lid < BINS) atomic_store_explicit(&bins[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < H.n; i += 256u) {
        const float under = (top - float(head_tiles[H.at(i) * ROWS + row])) * 8.0f;
        if (under < float(BINS)) atomic_fetch_add_explicit(&bins[uint(max(under, 0.0f))], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid >= 32u) return;
    uint seen = 0u, last = BINS;
    for (uint b = lane; b < BINS && last == BINS; b += 32u) {
        const uint n = atomic_load_explicit(&bins[b], memory_order_relaxed);
        last = simd_min(seen + simd_prefix_inclusive_sum(n) >= DF_TOP ? b : BINS);
        seen += simd_sum(n);
    }
    if (lane == 0u) head_top[ROWS + row] = order32(top - float(last + 1u) / 8.0f - DF_CUT);
}
// Grid 80, 320 threads (10 simdgroups/TG = 800 = DF_WARPS): the exact pass, a simdgroup's best key a row into `df_best`.
[[max_total_threads_per_threadgroup(320)]]
kernel void df_vocab(device const half* df_x [[buffer(0)]], device const uchar* output_proj [[buffer(1)]], device const half* head_tiles [[buffer(2)]],
                     device const uint* head_top [[buffer(3)]], device long* df_best [[buffer(4)]], device const uint* df_wide [[buffer(5)]],
                     uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, g = tg * OUT_WARPS_V + (lid >> 5u);
    ulong key[1];
    // A simdgroup that read nothing posts an id of its own at DF_MASKED.
    if (!head_exact<DF_ROWS>(df_x, output_proj, df_tiles(df_wide[0]), head_tiles, head_top + ROWS, 0.0f, 1u, DF_ROWS, lane, g, DF_WARPS, key))
        key[0] = rank_key(DF_MASKED, g);
    if (l32_c0(lane) == 0u) reinterpret_cast<device ulong*>(df_best)[l32_r0(lane) * DF_WARPS + g] = key[0];
}

// Grid DF_ROWS - 1, 256 threads.
inline void best16(thread ulong* key, uint count, uint lane, threadgroup ulong* out) {
    for (uint n = 0u; n < DF_TOP; n++) {
        ulong b = 0ul;
        for (uint i = 0u; i < count; i++) b = key[i] > b ? key[i] : b;
        for (ushort x = 16u; x; x >>= 1) { const ulong y = shfl_xor64(b, x); b = y > b ? y : b; }
        for (uint i = 0u; i < count; i++) if (key[i] == b) key[i] = 0ul;
        if (lane == 0u) out[n] = b;
    }
}
inline void eight(uint4 x, thread float (&v)[8]) {
    v[0] = as_type<float>(x.x << 16); v[1] = as_type<float>(x.x & 0xffff0000u); v[2] = as_type<float>(x.y << 16); v[3] = as_type<float>(x.y & 0xffff0000u);
    v[4] = as_type<float>(x.z << 16); v[5] = as_type<float>(x.z & 0xffff0000u); v[6] = as_type<float>(x.w << 16); v[7] = as_type<float>(x.w & 0xffff0000u);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void df_select(device const long* df_best [[buffer(0)]], device long* df_dyn [[buffer(1)]], device const float* df_ss [[buffer(2)]],
                      device uint* df_amax [[buffer(3)]], device const ushort* df_before [[buffer(4)]], device const ushort* df_after [[buffer(5)]],
                      device const uint* cursor [[buffer(6)]], device const uint* generation_end [[buffer(7)]], device uint* row_tok [[buffer(8)]],
                      device uint* verify_rows [[buffer(9)]], device float* df_p [[buffer(10)]], device uint* tree [[buffer(11)]],
                      device float* df_part [[buffer(12)]], device uint* df_ticket [[buffer(13)]],
                      device const uint* seq_tok [[buffer(14)]], device ulong* lk_key [[buffer(15)]],
                      device const uint* gdn_prev [[buffer(16)]], device uint* step_span [[buffer(17)]], device uint* lk_occ [[buffer(18)]],
                      device const float* df_cal [[buffer(19)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup uint ids[DF_ROWS][DF_TOP];
    threadgroup float logit[DF_ROWS][DF_TOP], score[DF_ROWS][DF_TOP * DF_TOP];
    threadgroup ulong cand[2][4][DF_TOP], pick16[2][DF_TOP];
    threadgroup uint4 after_s[DF_TOP][32];
    threadgroup uint flag;
    threadgroup float row_inv;
    device const ulong* keys = reinterpret_cast<device const ulong*>(df_best);
    const uint lane = lid & 31u, w = lid >> 5, row = tg + 1u;
    if (lid == 0u) row_inv = df_inv(df_ss, row);  // read past the next barrier
    // The sixteen best of a row.
    {
        constexpr uint SLICE = (DF_WARPS + 3u) / 4u, PER = (SLICE + 31u) / 32u;
        const uint side = w >> 2, part = w & 3u, k = row - side;
        if (k) {
            ulong key[PER];
            for (uint i = 0u; i < PER; i++) {
                const uint at = i * 32u + lane, j = part * SLICE + at;
                key[i] = at < SLICE && j < DF_WARPS ? keys[k * DF_WARPS + j] : 0ul;
            }
            best16(key, PER, lane, cand[side][part]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((w & 3u) == 0u) {
        const uint side = w >> 2, k = row - side;
        if (k == 0u) { if (lane < DF_TOP) ids[0][lane] = row_tok[0]; }
        else {
            ulong key[2] = {cand[side][lane >> 3][2u * (lane & 7u)], cand[side][lane >> 3][2u * (lane & 7u) + 1u]};
            best16(key, 2u, lane, pick16[side]);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < DF_TOP) { ids[k][lane] = rank_id(pick16[side][lane]); logit[k][lane] = rank_logit(pick16[side][lane]); }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The row's scores: after each of the row before's sixteen (q), each of its own sixteen (c).
    {
        const uint r = row, preds = r == 1u ? 1u : DF_TOP, q = 2u * w;
        for (uint i = lid; i < DF_TOP * 32u; i += 256u)
            after_s[i >> 5][i & 31u] = reinterpret_cast<device const uint4*>(df_after + ulong(ids[r][i >> 5]) * 256u)[i & 31u];
        uint4 before[2];
        for (uint j = 0u; j < 2u; j++) before[j] = reinterpret_cast<device const uint4*>(df_before + ulong(ids[r - 1u][q + j < preds ? q + j : 0u]) * 256u)[lane];
        const float inv = row_inv;
        float gate[8];
        for (uint i = 0u; i < 8u; i++) gate[i] = df_fix_get(df_dyn[r * DF_DYN + 8u * lane + i]) * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q < preds) {
            float it[32];
            for (uint j = 0u; j < 2u; j++) {
                float b[8];
                eight(before[j], b);
                for (uint i = 0u; i < 8u; i++) b[i] *= gate[i];
                for (uint c = 0u; c < DF_TOP; c++) {
                    float a[8];
                    eight(after_s[c][lane], a);
                    float v = 0.0f;
                    for (uint i = 0u; i < 8u; i++) v += b[i] * a[i];
                    it[j * DF_TOP + c] = v;
                }
            }
            for (ushort n = 16u; n; n >>= 1) {  // value i of 32 summed into lane i
                const bool up = (lane & n) != 0u;
                for (uint i = 0u; i < n; i++) { const float keep = up ? it[i + n] : it[i], give = up ? it[i] : it[i + n]; it[i] = keep + simd_shuffle_xor(give, n); }
            }
            df_part[r * DF_PART + q * DF_TOP + lane] = it[0] + logit[r][lane & 15u];
        }
        if (lid < DF_TOP) df_part[r * DF_PART + DF_TOP * DF_TOP + lid] = as_type<float>(ids[r][lid]);
    }
    {
        const uint p = cursor[0], root = seq_tok[p];
        ulong best_key = 0ul;
        for (uint e = tg * 256u + lid; e < p; e += (DF_ROWS - 1u) * 256u) {
            if (seq_tok[e] != root) continue;
            uint k = 1u;
            while (k < LK_MAX && k <= e && seq_tok[e - k] == seq_tok[p - k]) ++k;
            best_key = max(best_key, (ulong(k) << 32) | ulong(e));
            if (k >= 2u) {
                const uint at = atomic_fetch_add_explicit(reinterpret_cast<device atomic_uint*>(lk_occ), 1u, memory_order_relaxed);
                if (at < LK_OCC) lk_occ[1u + at] = e;
            }
        }
        best_key = simd_max64(best_key);
        if ((lid & 31u) == 0u && best_key) atomic_max_explicit(reinterpret_cast<device atomic_ulong*>(lk_key), best_key, memory_order_relaxed);
    }
    if (!last_arriver(df_ticket, DF_ROWS - 1u, flag, lid)) return;
    for (uint i = lid; i < (DF_ROWS - 1u) * DF_PART; i += 256u) {
        const uint k = 1u + i / DF_PART, e = i % DF_PART;
        const float v = df_part[k * DF_PART + e];
        if (e < DF_TOP * DF_TOP) score[k][e] = v;
        else ids[k][e - DF_TOP * DF_TOP] = as_type<uint>(v);
    }
    if (lid < DF_TOP) ids[0][lid] = row_tok[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const ulong found = lk_key[0];  // every threadgroup's maximum, visible past the ticket's fence
    const uint p = cursor[0], room = p < generation_end[0] ? generation_end[0] - p - 1u : 0u;
    const uint root = seq_tok[p];
    if (w == 0u) {
        const float t_inv = 1.0f / DF_TREE_T;
        const uint deepest = min(DF_ROWS - 1u, room);
        auto lse = [&](uint k, uint q) {
            const float v = lane < DF_TOP ? score[k][q * DF_TOP + lane] * (k >= 2u ? t_inv : 1.0f) : -INFINITY;
            float m = v;
            for (ushort x = 16u; x; x >>= 1) m = fmax(m, simd_shuffle_xor(m, x));
            float s = lane < DF_TOP ? fast::exp(v - m) : 0.0f;
            for (ushort x = 16u; x; x >>= 1) s += simd_shuffle_xor(s, x);
            return simd_broadcast(m + fast::log(s), 0);  // lane 0's
        };
        uint cnd[ROWS], depth[ROWS], anc[ROWS], used[ROWS], par[ROWS], n = 1u;
        float lp[ROWS], norm[ROWS];
        cnd[0] = 0u; depth[0] = 0u; anc[0] = 1u; used[0] = 0u; par[0] = 0u; lp[0] = 0.0f; norm[0] = deepest ? lse(1u, 0u) : 0.0f;
        const uint match = uint(found >> 32), from_c = uint(found), reach = found ? min(ROWS - 1u, room) : 0u;
        // `sure`: the depths at which every earlier place still with the copy says its token, LK_AGREE of them at least.
        uint sure = 0u;
        const uint places = lk_occ[0];
        if (match >= 2u && places <= LK_OCC) {
            uint with[2], left[2];  // tokens a place agreed on
            for (uint j = 0u; j < 2u; j++) {
                const uint i = lane + 32u * j;
                with[j] = 0u; left[j] = i < places ? 0u : 2u;
                if (left[j] == 2u) continue;
                const uint x = lk_occ[1u + i];
                for (uint d = 1u; d <= reach && x + d < p; d++) {
                    const uint src = from_c + 1u + (d - 1u) % (p - from_c);
                    if (seq_tok[x + d] != (src == p ? root : seq_tok[src])) { left[j] = 1u; break; }
                    with[j] = d;
                }
            }
            for (uint d = 1u; d <= reach; d++) {
                uint agree = 0u, differ = 0u;
                for (uint j = 0u; j < 2u; j++)
                    if (left[j] != 2u) { agree += uint(with[j] >= d); differ += uint(left[j] == 1u && with[j] == d - 1u); }
                agree = simd_sum(agree); differ = simd_sum(differ);
                if (differ == 0u && agree >= LK_AGREE) sure |= 1u << d;
            }
        }
        uint at = 0u, tok_c = 0u, rank = DF_TOP;
        float lp_c = DF_MASKED;
        auto follow = [&]() {
            const uint d = depth[at] + 1u;
            lp_c = DF_MASKED; rank = DF_TOP;
            if (d > reach) return;
            const uint src = from_c + 1u + (d - 1u) % (p - from_c);
            tok_c = src == p ? root : seq_tok[src];
            uint said = 6u;
            if (cnd[at] < DF_TOP && d <= deepest) {
                rank = ctz(uint(ulong(simd_ballot(lane < DF_TOP && ids[d][min(lane, DF_TOP - 1u)] == tok_c))) | (1u << DF_TOP));
                const float c = rank < DF_TOP ? fast::exp(score[d][cnd[at] * DF_TOP + rank] * (d >= 2u ? t_inv : 1.0f) - norm[at]) : 0.0f;
                said = rank == DF_TOP ? 0u : 1u + uint(c >= 0.02f) + uint(c >= 0.2f) + uint(c >= 0.5f) + uint(c >= 0.8f);
            }
            const float odds = LK_ODDS[lk_row(match + d - 1u)][said];
            lp_c = lp[at] + fast::log((sure >> d) & 1u ? fmax(odds, LK_SURE) : odds);
        };
        follow();
        // The step grows best first to ROWS nodes, the drafter's (at most TREE_ROWS rows of its block) against the copy's next.
        uint keep = 1u, block = 1u;
        float expect = 0.0f, worth = -DF_RATE * DF_STEP_MS[1];
        const float cal = df_cal_log(df_cal[0], df_cal[1]);  // the drafter's odds as this turn's rows found them
        // Path probabilities (`lp`) for their children, and the copy its own odds.
        for (; n < ROWS; n++) {
            float best = DF_MASKED;
            uint from = 0u, pick = 0u;
            for (uint i = 0u; block < TREE_ROWS && i < n; i++) {
                if (cnd[i] == DF_TOP || depth[i] >= deepest) continue;
                const bool open = lane < DF_TOP && !((used[i] >> lane) & 1u) && !(i == at && lane == rank);
                const float v = open ? score[depth[i] + 1u][cnd[i] * DF_TOP + lane] * (depth[i] >= 1u ? t_inv : 1.0f) : DF_MASKED;
                const float m = simd_max(v), x = lp[i] + m - norm[i];
                const uint c = ctz(uint(ulong(simd_ballot(open && v == m))));
                if (m > 0.5f * DF_MASKED && x > best) { best = x; from = i; pick = c; }
            }
            const bool copy = lp_c > 0.5f * DF_MASKED && lp_c >= best + cal;
            if (!copy && best <= 0.5f * DF_MASKED) break;
            if (copy) { best = lp_c; from = at; pick = rank; }
            if (pick < DF_TOP) used[from] |= 1u << pick;
            cnd[n] = pick; depth[n] = depth[from] + 1u; anc[n] = anc[from] | (1u << n); used[n] = 0u; par[n] = from; lp[n] = best;
            norm[n] = pick < DF_TOP && depth[n] < deepest ? lse(depth[n] + 1u, pick) : 0.0f;
            block += depth[n] < DF_ROWS ? 1u : 0u;
            const float node_p = fast::exp(copy ? best : best + cal);
            if (lane == 0u) { row_tok[n] = copy ? tok_c : ids[depth[n]][pick]; tree[n] = tree_word(anc[n], depth[n], from); df_p[n] = copy ? -node_p : fast::exp(best); }
            if (copy) { at = n; follow(); }
            expect += node_p;
            const float net = expect - DF_RATE * DF_STEP_MS[n + 1u];
            if (net > worth) { worth = net; keep = n + 1u; }
        }
        if (lane == 0u) { tree[0] = 1u; verify_rows[0] = keep; step_span[0] = max(keep, p - gdn_prev[0]); }
    }
    for (uint i = lid; i < DF_ROWS * DF_DYN; i += 256u) df_dyn[i] = 0;
    if (lid < DF_ROWS * 8u) df_amax[lid] = 0u;
    threadgroup_barrier(mem_flags::mem_device);
    if (lid == 0u) { lk_key[0] = 0ul; lk_occ[0] = 0u; }
}
