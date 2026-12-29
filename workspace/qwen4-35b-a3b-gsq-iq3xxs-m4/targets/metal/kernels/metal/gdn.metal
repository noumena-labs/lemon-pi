// Gated DeltaNet, one layer, ROWS token rows on Apple10 matmul2d (lanes.metalh).
#include "gdn.metalh"

inline void hc_up_gdn_body(device const uint* verify_rows, device const float* attn_lo, device const float* res,
                           device const float* hc_attn_norm, device const uchar* hc_attn_up, device const uchar* ssm_beta_alpha,
                           device float* hc_gains, device long* ba_sum,
                           device long* router_sum,
                           device half* mix_h, device float* mix_xsum,
                           device const uint* cursor, device const uint* gdn_prev, device const uint* tree_path,
                           device float* gdn_conv, device float* gdn_k, device float* gdn_d, device float* gdn_l,
                           threadgroup UpShared& sh, uint lid, uint tg) {
    const uint at = tg * HC_THREADS + lid, threads = HIDDEN_BLOCKS * HC_THREADS;
    auto move = [&](uint e, uint from, uint to) {
        from %= RING; to %= RING;
        if (e < 8192u) gdn_conv[to * 8192u + e] = gdn_conv[from * 8192u + e];
        else if (e < 10240u) gdn_k[to * 2048u + e - 8192u] = gdn_k[from * 2048u + e - 8192u];
        else if (e < 14336u) gdn_d[to * 4096u + e - 10240u] = gdn_d[from * 4096u + e - 10240u];
        else gdn_l[to * 32u + e - 14336u] = gdn_l[from * 32u + e - 14336u];
    };
    tree_moves(cursor, gdn_prev, tree_path, 8192u + 2048u + 4096u + 32u, at, threads, move);
    const uint rows = verify_rows[0];
    clear_for_attn(router_sum, rows, at, threads);
    auto emit = [&](uint r, uint c, float4 x, thread const auto& sum8) {
        const float v = sum8(dot(float4(half4(x)), float4(1.0f)));
        if (c == 0u) mix_xsum[tg * ROWS + r] = v;
    };
    BY_ROWS(rows, (hc_up<UP_GDN, false, R>(sh, rows, tg, attn_lo, res, hc_attn_norm, hc_attn_up, ssm_beta_alpha, mix_h, hc_gains, ba_sum, lid, emit)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void hc_up_gdn_q4k(device const uint* verify_rows [[buffer(0)]], device const float* attn_lo [[buffer(1)]],
                 device const float* res [[buffer(2)]], device const float* hc_attn_norm [[buffer(3)]], device const uchar* hc_attn_up [[buffer(4)]],
                 device const uchar* ssm_beta_alpha [[buffer(5)]], device float* hc_gains [[buffer(6)]], device long* ba_sum [[buffer(7)]],
                 device long* router_sum [[buffer(8)]], device half* mix_h [[buffer(9)]],
                 device float* mix_xsum [[buffer(10)]], device const uint* cursor [[buffer(11)]], device const uint* gdn_prev [[buffer(12)]],
                 device const uint* tree_path [[buffer(13)]], device float* gdn_conv [[buffer(14)]], device float* gdn_k [[buffer(15)]],
                 device float* gdn_d [[buffer(16)]], device float* gdn_l [[buffer(17)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup UpShared sh;
    hc_up_gdn_body(verify_rows, attn_lo, res, hc_attn_norm, hc_attn_up, ssm_beta_alpha, hc_gains, ba_sum,
                   router_sum, mix_h, mix_xsum, cursor, gdn_prev, tree_path, gdn_conv, gdn_k, gdn_d, gdn_l, sh, lid, tg);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void hc_up_gdn_q5k(device const uint* verify_rows [[buffer(0)]], device const float* attn_lo [[buffer(1)]],
                 device const float* res [[buffer(2)]], device const float* hc_attn_norm [[buffer(3)]], device const uchar* hc_attn_up [[buffer(4)]],
                 device const uchar* ssm_beta_alpha [[buffer(5)]], device float* hc_gains [[buffer(6)]], device long* ba_sum [[buffer(7)]],
                 device long* router_sum [[buffer(8)]], device half* mix_h [[buffer(9)]],
                 device float* mix_xsum [[buffer(10)]], device const uint* cursor [[buffer(11)]], device const uint* gdn_prev [[buffer(12)]],
                 device const uint* tree_path [[buffer(13)]], device float* gdn_conv [[buffer(14)]], device float* gdn_k [[buffer(15)]],
                 device float* gdn_d [[buffer(16)]], device float* gdn_l [[buffer(17)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup UpShared sh;
    hc_up_gdn_body(verify_rows, attn_lo, res, hc_attn_norm, hc_attn_up, ssm_beta_alpha, hc_gains, ba_sum,
                   router_sum, mix_h, mix_xsum, cursor, gdn_prev, tree_path, gdn_conv, gdn_k, gdn_d, gdn_l, sh, lid, tg);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void hc_up_gdn_iq4xs(device const uint* verify_rows [[buffer(0)]], device const float* attn_lo [[buffer(1)]],
                 device const float* res [[buffer(2)]], device const float* hc_attn_norm [[buffer(3)]], device const uchar* hc_attn_up [[buffer(4)]],
                 device const uchar* ssm_beta_alpha [[buffer(5)]], device float* hc_gains [[buffer(6)]], device long* ba_sum [[buffer(7)]],
                 device long* router_sum [[buffer(8)]], device half* mix_h [[buffer(9)]],
                 device float* mix_xsum [[buffer(10)]], device const uint* cursor [[buffer(11)]], device const uint* gdn_prev [[buffer(12)]],
                 device const uint* tree_path [[buffer(13)]], device float* gdn_conv [[buffer(14)]], device float* gdn_k [[buffer(15)]],
                 device float* gdn_d [[buffer(16)]], device float* gdn_l [[buffer(17)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup UpShared sh;
    hc_up_gdn_body(verify_rows, attn_lo, res, hc_attn_norm, hc_attn_up, ssm_beta_alpha, hc_gains, ba_sum,
                   router_sum, mix_h, mix_xsum, cursor, gdn_prev, tree_path, gdn_conv, gdn_k, gdn_d, gdn_l, sh, lid, tg);
}

template <uint F> constexpr uint gdn_in_ks() { return F == FMT_Q5K ? 2u : 1u; }
template <uint F, uint NT>  // NT tiles a threadgroup
struct GdnInShared {
    float conv[NT][ROWS][32];  // a tile's transpose
    A10Tab<A10<F>::TAB> tab;
};
template <uint F, bool TAP, uint NT, ushort R>
inline void gdn_in_rows(threadgroup GdnInShared<F, NT>& sh, device const uint* verify_rows, device const half* mix_h,
                        device const float* mix_xsum, device const uchar* attn_qkv_gate, device const float* ssm_conv1d,
                        device const uint* cursor, device float* gdn_conv, device float* co, device float* gz,
                        device const uchar* df_fc, device float* df_c, device const uint* tree, uint lid, uint tg) {
    constexpr uint KS = gdn_in_ks<F>(), KB = 64u / KS;
    const uint lane = lid & 31u, sid = lid >> 5u, pr = sid / KS, kh = sid % KS, blk0 = KB * kh;
    if constexpr (A10<F>::TAB > 0u) {
        A10<F>::table(sh.tab.ptr(), lid, NT * KS * 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint tile = tg + pr * 80u;
    const uint nrows = verify_rows[0];
    const bool fc = TAP && tile >= 384u && tile < 448u;
    float4 o[A10_O(R)];
    if (fc) {
        const A10Mat<FMT_Q40> Mfc(df_fc, HIDDEN, HIDDEN);
        a10_matrix_dev<FMT_Q40, R>(Mfc, tile - 384u, const_cast<device half*>(mix_h), HIDDEN, (device const float*)nullptr, blk0, blk0 + KB, lane, nullptr, o);
    } else if (tile < 384u) {
        const typename A10MatOf<F>::T M(attn_qkv_gate, QKVZ, HIDDEN);
        a10_matrix_dev<F, R>(M, tile, const_cast<device half*>(mix_h), HIDDEN, mix_xsum, blk0, blk0 + KB, lane, sh.tab.ptr(), o, ROWS);
    }
    if constexpr (KS > 1u) {
        threadgroup float4* part = a10_slot<R>(reinterpret_cast<threadgroup float4*>(&sh.conv[pr][0][0]), 0u, lane);
        if (kh) for (uint i = 0u; i < A10_O(R); ++i) part[i] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kh) return;
        for (uint i = 0u; i < A10_O(R); ++i) o[i] += part[i];
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tile >= (TAP ? 448u : 384u)) return;
    if (fc) {
        auto put = [&](uint r, uint c, float v) { if (r < nrows) df_c[r * HIDDEN + (tile - 384u) * 32u + c] += v; };
        a10_each<R>(o, lane, put);
        return;
    }
    if (tile >= 256u) {
        auto put = [&](uint r, uint c, float v) { if (r < nrows) gz[r * (VHEADS * HEAD) + (tile - 256u) * 32u + c] = sigmoidf(v); };
        a10_each<R>(o, lane, put);
        return;
    }
    // Transpose the tile's R x 32 through sh.conv[pr], then each lane owns one channel for the 4-tap conv1d + SiLU.
    {
        auto put = [&](uint r, uint c, float v) { sh.conv[pr][r][c] = v; };
        a10_each<R>(o, lane, put);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint base = cursor[0], ch = tile * 32u + lane;
    const float4 h = reinterpret_cast<device const float4*>(ssm_conv1d)[ch];
    float ring[3];
    for (uint j = 0u; j < 3u; ++j)
        ring[j] = gdn_conv[((base + RING - 3u + j) % RING) * CONV_DIM + ch];
    for (uint r = 0u; r < nrows; ++r) {
        const uint dep = tree_depth(tree, r);
        float w[3];
        uint at = r;
        for (uint b = 1u; b <= 3u; ++b) {
            float v;
            if (b <= dep) {
                at = tree_parent(tree, at);
                v = sh.conv[pr][at][lane];
            } else {
                v = ring[3u - (b - dep)];
            }
            w[3u - b] = v;
        }
        const float self = sh.conv[pr][r][lane];
        gdn_conv[((base + r) % RING) * CONV_DIM + ch] = self;
        co[r * CONV_DIM + ch] = silu(w[0] * h.x + w[1] * h.y + w[2] * h.z + self * h.w);
    }
}
template <uint F, bool TAP, uint NT>
inline void gdn_in_body(threadgroup GdnInShared<F, NT>& sh, device const uint* verify_rows, device const half* mix_h,
                        device const float* mix_xsum, device const uchar* attn_qkv_gate, device const float* ssm_conv1d,
                        device const uint* cursor, device float* gdn_conv, device float* co, device float* gz,
                        device const uchar* df_fc, device float* df_c, device const uint* tree, uint lid, uint tg) {
    BY_ROWS(verify_rows[0], (gdn_in_rows<F, TAP, NT, R>(sh, verify_rows, mix_h, mix_xsum, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, df_fc, df_c, tree, lid, tg)));
}
[[max_total_threads_per_threadgroup(160)]]
kernel void gdn_in_q4k(device const uint* verify_rows [[buffer(0)]], device const half* mix_h [[buffer(1)]], device const float* mix_xsum [[buffer(2)]],
                 device const uchar* attn_qkv_gate [[buffer(3)]], device const float* ssm_conv1d [[buffer(4)]], device const uint* cursor [[buffer(5)]],
                 device float* gdn_conv [[buffer(6)]], device float* co [[buffer(7)]], device float* gz [[buffer(8)]], device const uint* tree [[buffer(9)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup GdnInShared<FMT_Q4K, 5u> sh;
    gdn_in_body<FMT_Q4K, false, 5u>(sh, verify_rows, mix_h, mix_xsum, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, nullptr, nullptr, tree, lid, tg);
}
[[max_total_threads_per_threadgroup(320)]]
kernel void gdn_in_q5k(device const uint* verify_rows [[buffer(0)]], device const half* mix_h [[buffer(1)]], device const float* mix_xsum [[buffer(2)]],
                 device const uchar* attn_qkv_gate [[buffer(3)]], device const float* ssm_conv1d [[buffer(4)]], device const uint* cursor [[buffer(5)]],
                 device float* gdn_conv [[buffer(6)]], device float* co [[buffer(7)]], device float* gz [[buffer(8)]], device const uint* tree [[buffer(9)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup GdnInShared<FMT_Q5K, 5u> sh;
    gdn_in_body<FMT_Q5K, false, 5u>(sh, verify_rows, mix_h, mix_xsum, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, nullptr, nullptr, tree, lid, tg);
}
[[max_total_threads_per_threadgroup(160)]]
kernel void gdn_in_iq4xs(device const uint* verify_rows [[buffer(0)]], device const half* mix_h [[buffer(1)]], device const float* mix_xsum [[buffer(2)]],
                 device const uchar* attn_qkv_gate [[buffer(3)]], device const float* ssm_conv1d [[buffer(4)]], device const uint* cursor [[buffer(5)]],
                 device float* gdn_conv [[buffer(6)]], device float* co [[buffer(7)]], device float* gz [[buffer(8)]], device const uint* tree [[buffer(9)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup GdnInShared<FMT_IQ4XS, 5u> sh;
    gdn_in_body<FMT_IQ4XS, false, 5u>(sh, verify_rows, mix_h, mix_xsum, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, nullptr, nullptr, tree, lid, tg);
}
[[max_total_threads_per_threadgroup(384)]]
kernel void gdn_in_tap_q5k(device const uint* verify_rows [[buffer(0)]], device const half* mix_h [[buffer(1)]], device const float* mix_xsum [[buffer(2)]],
                 device const uchar* attn_qkv_gate [[buffer(3)]], device const float* ssm_conv1d [[buffer(4)]], device const uint* cursor [[buffer(5)]],
                 device float* gdn_conv [[buffer(6)]], device float* co [[buffer(7)]], device float* gz [[buffer(8)]], device const uchar* df_fc [[buffer(9)]],
                 device float* df_c [[buffer(10)]], device const uint* tree [[buffer(11)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup GdnInShared<FMT_Q5K, 6u> sh;
    gdn_in_body<FMT_Q5K, true, 6u>(sh, verify_rows, mix_h, mix_xsum, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, df_fc, df_c, tree, lid, tg);
}
[[max_total_threads_per_threadgroup(192)]]
kernel void gdn_in_tap_iq4xs(device const uint* verify_rows [[buffer(0)]], device const half* mix_h [[buffer(1)]], device const float* mix_xsum [[buffer(2)]],
                 device const uchar* attn_qkv_gate [[buffer(3)]], device const float* ssm_conv1d [[buffer(4)]], device const uint* cursor [[buffer(5)]],
                 device float* gdn_conv [[buffer(6)]], device float* co [[buffer(7)]], device float* gz [[buffer(8)]], device const uchar* df_fc [[buffer(9)]],
                 device float* df_c [[buffer(10)]], device const uint* tree [[buffer(11)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup GdnInShared<FMT_IQ4XS, 6u> sh;
    gdn_in_body<FMT_IQ4XS, true, 6u>(sh, verify_rows, mix_h, mix_xsum, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, df_fc, df_c, tree, lid, tg);
}

// gdn_step: grid VHEADS, 352 threads, a threadgroup a value head.
#define GDN_SG 8u  // state simdgroups
#define GDN_GRAM 3u  // gram simdgroups: ceil(R (R + 2) / 32) batches at R = 8
#define STATE_ROUNDS (HEAD / (4u * GDN_SG))  // rounds of four state rows a simdgroup
static_assert((GDN_SG + GDN_GRAM) * 32u == 352u, "gdn_step declares 352 threads");
// A step's pending rows are the step before's accepted path: up to ROWS after a lookup chain.
template <uint R>
struct StepShared {
    using kq = metal::conditional_t<(R > 8u), half4, float4>;
    using kqs = metal::conditional_t<(R > 8u), half, float>;  // a k/q element (GM's matmul2d operand)
    kq k[R][32];  // shared k[r] across all SGs
    kq q[R][32];  // shared q[r]
    union {
        kq pk[R][32];  // 4 KiB
        float4 cf[2][R][R / 4u];
    };
    float uw[HEAD * (2u * R + 1u) + 32u];  // [state row][u_0.., w_0..]: S k_r, S q_r
    float gram[R > 8u ? R * 2u * R + R : (R * (R + 2u) + 31u) / 32u * 32u];  // past 8 rows: [k_n][k_t, q_t], then q_n q_n
    float decay[R], beta[R], ps[R];
    float cum[R];  // a row's decay to the step's start
    float ik[R], iq[R];  // a row's 1 / |k|, 1 / |q|
    float scale;
};
inline void gdn_norm_row(uint r, uint rows, uint h, uint lane, device float* gated, device half* gated_h, device float* gated_xsum,
                         device const float* gz, device const float* ssm_norm) {
    device half4* hrow = reinterpret_cast<device half4*>(gated_h + r * (VHEADS * HEAD)) + h * 32u + lane;
    device float* xs = gated_xsum + (h * 4u + (lane >> 3u)) * ROWS + r;
    if (r >= rows) {
        hrow[0] = half4(0.0h);
        if ((lane & 7u) == 0u) xs[0] = 0.0f;
        return;
    }
    device float4* prow = reinterpret_cast<device float4*>(gated + r * (VHEADS * HEAD)) + h * 32u + lane;
    const float4 x = prow[0];
    const float sq = xor_sum(fma(x.w, x.w, fma(x.z, x.z, fma(x.y, x.y, x.x * x.x))));
    const float inv = rsqrt(sq * (1.0f / (HEAD * HEAD)) + RMS_EPS) * 0.08838834764831845f;
    const float4 gate = reinterpret_cast<device const float4*>(gz + r * (VHEADS * HEAD))[h * 32u + lane];
    const float4 v = x * inv * reinterpret_cast<device const float4*>(ssm_norm)[lane] * gate;
    prow[0] = v;
    const half4 hv = half4(v);
    hrow[0] = hv;
    const float4 fv = float4(hv);
    float sum = (fv.x + fv.y) + (fv.z + fv.w);
    sum += simd_shuffle_xor(sum, 1u);
    sum += simd_shuffle_xor(sum, 2u);
    sum += simd_shuffle_xor(sum, 4u);
    if ((lane & 7u) == 0u) xs[0] = sum;
}
template <uint R>
inline void step_part(threadgroup StepShared<R>& sh, uint rows, device const float* co, device const float* gz, device const long* ba_sum,
                      device const float* ssm_a, device const float* ssm_dt, device const float* ssm_norm, device const uint* cursor,
                      device const uint* gdn_prev, device float* gdn_s, device float* gdn_k, device float* gdn_d, device float* gdn_l,
                      device float* gated, device half* gated_h, device float* gated_xsum, device const uint* tree,
                      uint lid, uint tg) {
    constexpr uint GRAM_ITEMS = R * (R + 2u), UWS = 2u * R + 1u;  // pending <= R: the step routes on step_span
    const uint lane = lid & 31u, wid = lid >> 5, h = tg, kh = h % KHEADS;
    const uint round0 = wid * STATE_ROUNDS;
    const uint p0 = cursor[0], prev = gdn_prev[0], pending = p0 - prev;
    device float4* s = reinterpret_cast<device float4*>(gdn_s) + ulong(h) * HEAD * 32u;
    using kq = typename StepShared<R>::kq;
    threadgroup float* uw = sh.uw;
    auto qv = [&](uint r) { return float4(sh.q[r][lane]); };
    auto kv = [&](uint r) { return float4(sh.k[r][lane]); };
    for (uint w = wid; w < R; w += GDN_SG + GDN_GRAM) {
        sh.q[w][lane] = kq(w < rows ? reinterpret_cast<device const float4*>(co + w * CONV_DIM)[kh * 32u + lane] : float4(0.0f));
        sh.k[w][lane] = kq(w < rows ? reinterpret_cast<device const float4*>(co + w * CONV_DIM + KHEADS * HEAD)[kh * 32u + lane] : float4(0.0f));
        const uint at = (prev + w) % RING;
        sh.pk[w][lane] = kq(w < pending ? reinterpret_cast<device const float4*>(gdn_k + at * (KHEADS * HEAD))[kh * 32u + lane] : float4(0.0f));
        reinterpret_cast<threadgroup float4*>(uw + w * HEAD)[lane] = w < pending ? reinterpret_cast<device const float4*>(gdn_d + at * (VHEADS * HEAD))[h * 32u + lane] : float4(0.0f);
    }
    if (lid < rows) {
        const float a = fix_get(ba_sum[lid * BA_OUT + VHEADS + h], FIX) + ssm_dt[h];
        sh.decay[lid] = gdn_decay(ssm_a[h], a);
        sh.beta[lid] = sigmoidf(fix_get(ba_sum[lid * BA_OUT + h], FIX));
    }
    if (wid == GDN_SG + GDN_GRAM - 1u) {
        const float l = lane < R && lane < pending ? gdn_l[((prev + lane) % RING) * VHEADS + h] : 1.0f;
        float sc = 1.0f;
        for (uint i = R; i-- > 0u;) {
            if (lane == 0u) sh.ps[i] = sc;
            if (i < pending) sc *= simd_shuffle(l, ushort(i));
        }
        if (lane == 0u) sh.scale = sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = sh.scale;
    if constexpr (R <= 8u)
    for (uint b = 0u; b < GRAM_ITEMS; b += 32u) {
        if (wid < GDN_SG || (b / 32u) % GDN_GRAM != wid - GDN_SG) continue;
        float it[32];
        for (uint jj = 0u; jj < 32u; ++jj) {
            const uint n = b + jj, i = n / (R + 1u), c = n % (R + 1u);
            it[jj] = n >= GRAM_ITEMS ? 0.0f : n >= R * (R + 1u) ? fdot4(qv((n - R * (R + 1u)) % R), qv((n - R * (R + 1u)) % R))
                     : c > i ? fdot4(kv(i % R), kv((c - 1u) % R)) : fdot4(kv((R - 1u - i) % R), qv((R - 1u - c) % R));
        }
        sh.gram[b + lane] = scatter32(it, lane);
    }
    // A simdgroup folds its 16 state rows: the pending keys into `s`, written back.
    if (wid < GDN_SG) {
        for (uint jr = 0u; jr < STATE_ROUNDS; ++jr) {
            if (!pending) break;
            // Past 8 rows the pending deltas in passes of 8.
            constexpr uint PB = R > 8u ? 8u : R;
            for (uint nb = 0u; nb < R; nb += PB) {
                if (nb >= pending) break;
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    const uint sidx = ((round0 + jr) * 4u + i) * 32u + lane;
                    float4 x = nb == 0u ? s[sidx] * scale : s[sidx];
                    #pragma clang loop unroll(full)
                    for (uint n = 0u; n < PB; ++n)
                        if (nb + n < pending) x += (sh.ps[nb + n] * uw[(nb + n) * HEAD + (round0 + jr) * 4u + i]) * float4(sh.pk[nb + n][lane]);
                    s[sidx] = x;
                }
            }
        }
    }
    // The folded rows, written by the lanes, are the product's operand in device memory.
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (wid == GDN_SG) {
        if constexpr (R > 8u) {
            constexpr uint XT = 2u * R / 8u, KT = R / 8u;  // X's row tiles; the k rows' tiles
            threadgroup const half* x = reinterpret_cast<threadgroup const half*>(&sh.k[0][0]);
            simdgroup_float8x8 g[KT][XT], gq[XT - KT];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < KT; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < XT; ++j) g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < XT - KT; ++i) gq[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma clang loop unroll(full)
            for (uint kk = 0u; kk < HEAD; kk += 8u) {
                simdgroup_half8x8 a[XT], b[XT];
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < XT; ++j) {
                    simdgroup_load(a[j], x + 8u * j * HEAD + kk, HEAD);
                    simdgroup_load(b[j], x + 8u * j * HEAD + kk, HEAD, ulong2(0, 0), true);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < KT; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < XT; ++j) simdgroup_multiply_accumulate(g[i][j], a[i], b[j], g[i][j]);
                #pragma clang loop unroll(full)
                for (uint i = KT; i < XT; ++i) simdgroup_multiply_accumulate(gq[i - KT], a[i], b[i], gq[i - KT]);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < KT; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < XT; ++j) simdgroup_store(g[i][j], &sh.gram[8u * i * 2u * R + 8u * j], 2u * R);
            const uint er = a9_row(lane), ec = a9_col(lane);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < XT - KT; ++i)
                #pragma clang loop unroll(full)
                for (uint e = 0u; e < 2u; ++e)
                    if (er == ec + e) sh.gram[R * 2u * R + 8u * i + er] = gq[i].thread_elements()[e];
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto gkk = [&](uint n, uint t) { return R > 8u ? sh.gram[n * 2u * R + t] : sh.gram[n * (R + 1u) + t + 1u]; };
        auto gkq = [&](uint n, uint t) { return R > 8u ? sh.gram[n * 2u * R + R + t] : sh.gram[(R - 1u - n) * (R + 1u) + R - 1u - t]; };
        auto cf = [&](uint m, uint t, uint n) -> threadgroup float& { return reinterpret_cast<threadgroup float*>(&sh.cf[m][0][0])[t * R + n]; };
        const uint t = lane;
        if (t < R && t < rows) {
            sh.ik[t] = rsqrt(gkk(t, t) + L2_EPS);
            sh.iq[t] = rsqrt((R > 8u ? sh.gram[R * 2u * R + t] : sh.gram[R * (R + 1u) + t]) + L2_EPS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (t < R && t < rows) {
            const uint anc = tree_anc(tree, t);
            const float ikt = sh.ik[t], iqt = sh.iq[t];
            float cum = 1.0f;
            for (uint n = 0u; n <= t; ++n) if ((anc >> n) & 1u) cum *= sh.decay[n];
            sh.cum[t] = cum;
            for (uint n = t; n < R; ++n) { cf(0u, t, n) = 0.0f; cf(1u, t, n) = 0.0f; }
            float f = 1.0f;
            uint after = t;
            for (uint n = t; n-- > 0u;) {
                float cy = 0.0f, cz = 0.0f;
                if ((anc >> n) & 1u) {
                    f = f * sh.decay[after];
                    after = n;
                    cy = f * ((gkk(n, t) * sh.ik[n]) * ikt);
                    cz = f * ((gkq(n, t) * sh.ik[n]) * iqt);
                }
                cf(0u, t, n) = cy;
                cf(1u, t, n) = cz;
            }
            cf(1u, t, t) = (gkq(t, t) * ikt) * iqt;
        }
    }
    if (wid < GDN_SG) {
        using kqs = typename StepShared<R>::kqs;
        constexpr uint NC = 2u * R / 8u;
        device const float* sa = reinterpret_cast<device const float*>(s + round0 * 4u * 32u);  // [16][HEAD]
        threadgroup const kqs* sb = reinterpret_cast<threadgroup const kqs*>(&sh.k[0][0]);  // [2R][HEAD]: k, then q
        simdgroup_float8x8 c[2][NC];
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NC; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < HEAD; kk += 8u) {
            simdgroup_float8x8 a[2];
            simdgroup_load(a[0], sa + kk, HEAD);
            simdgroup_load(a[1], sa + 8u * HEAD + kk, HEAD);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NC; ++j) {
                simdgroup_float8x8 b;
                if constexpr (R > 8u) {
                    simdgroup_half8x8 bh;
                    simdgroup_load(bh, sb + 8u * j * HEAD + kk, HEAD, ulong2(0, 0), true);
                    b.thread_elements()[0] = float(bh.thread_elements()[0]);
                    b.thread_elements()[1] = float(bh.thread_elements()[1]);
                } else {
                    simdgroup_load(b, sb + 8u * j * HEAD + kk, HEAD, ulong2(0, 0), true);
                }
                simdgroup_multiply_accumulate(c[0][j], a[0], b, c[0][j]);
                simdgroup_multiply_accumulate(c[1][j], a[1], b, c[1][j]);
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 2u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < NC; ++j) simdgroup_store(c[i][j], uw + (round0 * 4u + 8u * i) * UWS + 8u * j, UWS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The rows' recurrence, a thread a state row, the rows in order.
    if (lid < HEAD) {
        const uint row = lid, col = h * HEAD + row;
        threadgroup const float* u = uw + row * UWS;
        device const float* v = co + 2u * KHEADS * HEAD + col;
        float d[R];
        #pragma clang loop unroll(full)
        for (uint n = 0u; n < R; ++n) d[n] = 0.0f;
        float vt = rows > 0u ? v[0] : 0.0f;
        #pragma clang loop unroll(disable)
        for (uint t = 0u; t < rows; ++t) {
            const float vn = t + 1u < rows ? v[(t + 1u) * CONV_DIM] : 0.0f;  // the next row's v, ahead of this row's stores
            const float cum = sh.cum[t];
            float y = cum * (u[t] * sh.ik[t]), z = cum * (u[R + t] * sh.iq[t]);
            #pragma clang loop unroll(full)
            for (uint q = 0u; q < R / 4u; ++q) {
                const float4 cy = sh.cf[0][t][q], cz = sh.cf[1][t][q];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    y = fma(cy[i], d[4u * q + i], y);
                    z = fma(cz[i], d[4u * q + i], z);
                }
            }
            const float dt = sh.beta[t] * (vt - y);
            const float o = fma(dt, reinterpret_cast<threadgroup const float*>(&sh.cf[1][t][0])[t], z);
            #pragma clang loop unroll(full)
            for (uint n = 0u; n < R; ++n) d[n] = n == t ? dt : d[n];
            gdn_d[((p0 + t) % RING) * (VHEADS * HEAD) + col] = dt;
            gated[t * (VHEADS * HEAD) + col] = o;
            vt = vn;
        }
    }
    for (uint r = wid; r < R; r += GDN_SG + GDN_GRAM) {
        if (r >= rows) continue;
        const uint at = (p0 + r) % RING;
        if (lane == 0u) gdn_l[at * VHEADS + h] = sh.decay[r];
        if (h < KHEADS) {
            const float4 x = reinterpret_cast<device const float4*>(co + r * CONV_DIM + KHEADS * HEAD)[kh * 32u + lane];
            reinterpret_cast<device float4*>(gdn_k + at * (KHEADS * HEAD))[kh * 32u + lane] = x * sh.ik[r];
        }
    }
    // The head's norm and gdn_out's half image (`gated_h` + `gated_xsum`).
    threadgroup_barrier(mem_flags::mem_device);
    for (uint r = wid; r < TILE_ROWS(R); r += GDN_SG + GDN_GRAM) gdn_norm_row(r, rows, h, lane, gated, gated_h, gated_xsum, gz, ssm_norm);
}
// One launch for every step.
#define GDN_STEP_PASS sh, rows, co, gz, ba_sum, ssm_a, ssm_dt, ssm_norm, cursor, gdn_prev, gdn_s, gdn_k, gdn_d, gdn_l, gated, gated_h, gated_xsum, tree, lid, tg
//! entry gdn_step
//! The layer's recurrence over a step's rows and pending rows: the 4-, 8- or 16-row tile by `step_span` and the rows.
[[max_total_threads_per_threadgroup(352)]]
kernel void gdn_step(device const uint* verify_rows [[buffer(0)]], device const float* co [[buffer(1)]], device const float* gz [[buffer(2)]],
                     device const long* ba_sum [[buffer(3)]], device const float* ssm_a [[buffer(4)]], device const float* ssm_dt [[buffer(5)]],
                     device const float* ssm_norm [[buffer(6)]], device const uint* cursor [[buffer(7)]], device const uint* gdn_prev [[buffer(8)]],
                     device float* gdn_s [[buffer(9)]], device float* gdn_k [[buffer(10)]], device float* gdn_d [[buffer(11)]],
                     device float* gdn_l [[buffer(12)]], device float* gated [[buffer(13)]], device half* gated_h [[buffer(14)]],
                     device float* gated_xsum [[buffer(15)]], device const uint* tree [[buffer(16)]], device const uint* step_span [[buffer(17)]],
                     uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup union { StepShared<4u> f; StepShared<8u> n; StepShared<ROWS> w; } shu;
    const uint rows = verify_rows[0];
    if (step_span[0] > 8u) { threadgroup StepShared<ROWS>& sh = shu.w; step_part<ROWS>(GDN_STEP_PASS); }
    else if (rows <= 4u && cursor[0] - gdn_prev[0] <= 4u) { threadgroup StepShared<4u>& sh = shu.f; step_part<4u>(GDN_STEP_PASS); }
    else { threadgroup StepShared<8u>& sh = shu.n; step_part<8u>(GDN_STEP_PASS); }
}
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_out_q4k(device const uint* verify_rows [[buffer(0)]], device const half* gated_h [[buffer(1)]], device const float* gated_xsum [[buffer(2)]],
                 device const uchar* ssm_out [[buffer(3)]], device float* hc_gains [[buffer(4)]], device float* res [[buffer(5)]],
                 device const float* hc_ffn_norm [[buffer(6)]], device half* hc_y [[buffer(7)]],
                 device float* ffn_ss [[buffer(8)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup OutShared<FMT_Q4K> sh;
    BY_ROWS(verify_rows[0], (mixer_out<FMT_Q4K, R>(sh, gated_h, gated_xsum, ssm_out, hc_gains, res, hc_ffn_norm, hc_y, ffn_ss, verify_rows[0], tg, lid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_out_q5k(device const uint* verify_rows [[buffer(0)]], device const half* gated_h [[buffer(1)]], device const float* gated_xsum [[buffer(2)]],
                 device const uchar* ssm_out [[buffer(3)]], device float* hc_gains [[buffer(4)]], device float* res [[buffer(5)]],
                 device const float* hc_ffn_norm [[buffer(6)]], device half* hc_y [[buffer(7)]],
                 device float* ffn_ss [[buffer(8)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup OutShared<FMT_Q5K> sh;
    BY_ROWS(verify_rows[0], (mixer_out<FMT_Q5K, R>(sh, gated_h, gated_xsum, ssm_out, hc_gains, res, hc_ffn_norm, hc_y, ffn_ss, verify_rows[0], tg, lid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_out_q6k(device const uint* verify_rows [[buffer(0)]], device const half* gated_h [[buffer(1)]], device const float* gated_xsum [[buffer(2)]],
                 device const uchar* ssm_out [[buffer(3)]], device float* hc_gains [[buffer(4)]], device float* res [[buffer(5)]],
                 device const float* hc_ffn_norm [[buffer(6)]], device half* hc_y [[buffer(7)]],
                 device float* ffn_ss [[buffer(8)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup OutShared<FMT_Q6K> sh;
    BY_ROWS(verify_rows[0], (mixer_out<FMT_Q6K, R>(sh, gated_h, gated_xsum, ssm_out, hc_gains, res, hc_ffn_norm, hc_y, ffn_ss, verify_rows[0], tg, lid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_out_iq4xs(device const uint* verify_rows [[buffer(0)]], device const half* gated_h [[buffer(1)]], device const float* gated_xsum [[buffer(2)]],
                 device const uchar* ssm_out [[buffer(3)]], device float* hc_gains [[buffer(4)]], device float* res [[buffer(5)]],
                 device const float* hc_ffn_norm [[buffer(6)]], device half* hc_y [[buffer(7)]],
                 device float* ffn_ss [[buffer(8)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup OutShared<FMT_IQ4XS> sh;
    BY_ROWS(verify_rows[0], (mixer_out<FMT_IQ4XS, R>(sh, gated_h, gated_xsum, ssm_out, hc_gains, res, hc_ffn_norm, hc_y, ffn_ss, verify_rows[0], tg, lid)));
}
