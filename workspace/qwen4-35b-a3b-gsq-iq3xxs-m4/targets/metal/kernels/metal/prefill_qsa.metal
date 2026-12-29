// The prompt pass, an attention layer between its dense projections.
#include "prefill_qsa.metalh"

// BF16 indexer_kq (640 x 2048: 128 K + 512 Q) via split-K=4 native BF16 matmul2d.
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_mix_attn(device const half* pmix [[buffer(0)]], device const uint* cursor [[buffer(1)]], device const uint* rows [[buffer(2)]],
                        device const ushort* indexer_kq [[buffer(3)]], device const float* idx_raw [[buffer(4)]],
                        device float* pidx [[buffer(5)]],
                        uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup PfBfSplitShared sh;
    const uint lane = lid & 31u, sid = lid >> 5u, n_rows = rows[0], p0 = cursor[0], bands = (n_rows + 31u) / 32u;
    if (tg >= 20u * bands) {
        const uint back = tg == 20u * bands ? 1u + sid : 4u;
        if (back <= 3u && back <= p0)
            reinterpret_cast<device float4*>(pidx + (3u - back) * PIDX)[lane] = reinterpret_cast<device const float4*>(idx_raw + raw_at(p0 - back))[lane];
        return;
    }
    const uint tile = tg / bands, row0 = (tg % bands) * 32u;
    const uint m = row0 < n_rows ? min(32u, n_rows - row0) : 0u;
    if (m == 0u || (tile >= 4u && (p0 + row0 + m) / POOL <= KEPT)) return;  // the indexer's queries: rows that select only
    const uint r0 = l32_r0(lane), c0 = l32_c0(lane), c1 = c0 + 16u;
    if (m <= 8u) {
        float4 tot[2];
        const bool lead = pf_bf16_split4<8u>(indexer_kq, PIDX, HIDDEN, tile, pmix, row0, n_rows, sh, tot, lid);
        if (lead && r0 < m) {
            device float* dst = pidx + ulong(3u + row0 + r0) * PIDX + tile * 32u;
            for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] = tot[0][i]; dst[c1 + i] = tot[1][i]; }
        }
    } else {
        float4 tot[8];
        const bool lead = pf_bf16_split4<32u>(indexer_kq, PIDX, HIDDEN, tile, pmix, row0, n_rows, sh, tot, lid);
        if (lead) {
            for (uint rg = 0u; rg < 4u; ++rg) {
                const uint rr = rg * 8u + r0;
                if (rr >= m) continue;
                device float* dst = pidx + ulong(3u + row0 + rr) * PIDX + tile * 32u;
                for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] = tot[2u * rg][i]; dst[c1 + i] = tot[2u * rg + 1u][i]; }
            }
        }
    }
}

// What a chunk leaves in the caches, then its queries.
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_qkv(device const half* y [[buffer(0)]], device const float* pidx [[buffer(1)]], device const float* prope [[buffer(2)]],
                   device const uint* cursor [[buffer(3)]], device const uint* rows [[buffer(4)]], device const float* attn_q_norm [[buffer(5)]],
                   device const float* attn_k_norm [[buffer(6)]], device const float* indexer_q_norm [[buffer(7)]], device const float* indexer_k_norm [[buffer(8)]],
                   device char* paq [[buffer(9)]], device float* paq_d [[buffer(10)]], device char* kv_k [[buffer(11)]], device char* kv_v [[buffer(12)]],
                   device float* kv_d [[buffer(13)]], device float* idx_raw [[buffer(14)]], device half* idx_pool [[buffer(15)]], device half* piq [[buffer(16)]],
                   device const half* pyg [[buffer(17)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, n_rows = rows[0], p0 = cursor[0], b0 = p0 >> 2, blocks = ((p0 + n_rows + 3u) >> 2) - b0;
    device const float2* cs = reinterpret_cast<device const float2*>(prope);  // row i
    uint unit = tg * 4u + (lid >> 5);
    constexpr uint RAW = PROMPT_TAIL + 3u;
    const uint edge = 2u * n_rows + 3u * blocks + RAW;
    if (unit < 2u * n_rows || (unit >= edge && unit < edge + AHEADS * n_rows)) {
        const bool key = unit < 2u * n_rows;
        if (!key) unit -= edge;
        const uint r = key ? unit >> 1 : unit >> 4, h = key ? unit & 1u : unit & 15u, at = p0 + r;
        device const half* src = (key ? y + ulong(r) * KV_COLS + h * HEAD_DIM : pyg + ulong(r) * GROUP_COLS + h * 2u * HEAD_DIM) + 8u * lane;
        const float4 x0 = half4_at(src), x1 = half4_at(src + 4);
        float v[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w}, sq = 0.0f;
        for (uint i = 0u; i < 8u; ++i) sq += v[i] * v[i];
        const float inv = rsqrt(xor_sum(sq) * (1.0f / HEAD_DIM) + RMS_EPS);
        device const float* n = (key ? attn_k_norm : attn_q_norm) + 8u * lane;
        for (uint i = 0u; i < 8u; ++i) v[i] *= inv * n[i];
        rotate8(v, cs + (r + 3u) * 32u, lane);
        float a = 0.0f;
        for (uint i = 0u; i < 8u; ++i) a = fmax(a, fabs(v[i]));
        a = xor_max(a);
        const float s = q8_inv(as_type<uint>(a));
        device char* o = key ? kv_k + kv_at(at, h) + 8u * lane : paq + ((ulong(h >> 3) * PT + r) * 8u + (h & 7u)) * HEAD_DIM + 8u * lane;
        *reinterpret_cast<device uint2*>(o) = uint2(q8_word(float4(v[0], v[1], v[2], v[3]), s), q8_word(float4(v[4], v[5], v[6], v[7]), s));
        if (lane == 0u) *(key ? kv_d + kv_step(at, h) : paq_d + (ulong(h >> 3) * PT + r) * 8u + (h & 7u)) = a * (1.0f / 127.0f);
        return;
    }
    if (unit < 2u * n_rows + 2u * blocks) {
        unit -= 2u * n_rows;
        const uint blk = b0 + (unit >> 1), kv = unit & 1u;
        for (uint n = 0u; n < POOL; ++n) {
            const int r = int(blk * POOL + n) - int(p0);
            if (r < 0 || r >= int(n_rows)) continue;
            device const half* src = y + ulong(r) * KV_COLS + KVALUE + kv * HEAD_DIM + 8u * lane;
            const float4 v0 = half4_at(src), v1 = half4_at(src + 4);
            float a = fmax(fmax(fmax(fabs(v0.x), fabs(v0.y)), fmax(fabs(v0.z), fabs(v0.w))), fmax(fmax(fabs(v1.x), fabs(v1.y)), fmax(fabs(v1.z), fabs(v1.w))));
            a = xor_max(a);
            const float s = q8_inv(as_type<uint>(a));
            const uint p = blk * POOL + n;
            *reinterpret_cast<device uint2*>(kv_v + kv_at(p, kv) + 8u * lane) = uint2(q8_word(v0, s), q8_word(v1, s));
            if (lane == 0u) kv_d[kv_step(p, kv) + 1u] = a * (1.0f / 127.0f);
        }
        return;
    }
    const auto read = [&](uint row, uint head) { return reinterpret_cast<device const float4*>(pidx + ulong(row) * PIDX + head * IDX_DIM)[lane]; };
    if (unit < edge - RAW) {
        unit -= 2u * n_rows + 2u * blocks;
        const uint blk = b0 + unit, first = blk * POOL;
        if (first + 3u >= p0 + n_rows) return;  // the chunk does not complete it
        float4 a = float4(0.0f);
        for (uint n = POOL; n-- > 0u;) a += read(first + 3u + n - p0, 0u);
        a *= 0.25f;
        a = idx_finish4(a, indexer_k_norm, cs + (first + 3u - p0) * 32u, lane);
        reinterpret_cast<device half4*>(idx_pool + pool_at(blk))[lane] = half4(a);
        return;
    }
    if (unit < edge) {
        const uint back = edge - unit;
        if (back <= n_rows) reinterpret_cast<device float4*>(idx_raw + raw_at(p0 + n_rows - back))[lane] = read(3u + n_rows - back, 0u);
        return;
    }
    unit -= edge + AHEADS * n_rows;
    if (unit >= 4u * n_rows) return;
    const uint r = unit >> 2, h = unit & 3u;
    if ((p0 + min(r | 31u, n_rows - 1u) + 1u) / POOL <= KEPT) return;  // as pf_mix_attn: a band of 32 rows none of which selects
    const float4 a = idx_finish4(read(3u + r, 1u + h), indexer_q_norm, cs + (r + 3u) * 32u, lane);
    reinterpret_cast<device half4*>(piq + (ulong(r) * 4u + h) * IDX_DIM)[lane] = half4(a);
}

// The scores pf_qsa_select reads, into pscore.
#define SCORE_R 16u  // rows a tile
#define SCORE_B 32u  // blocks a tile
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_qsa_score(device const half* piq [[buffer(0)]], device const half* idx_pool [[buffer(1)]], device const uint* cursor [[buffer(2)]],
                         device const uint* rows [[buffer(3)]], constant uint& max_seq [[buffer(4)]], device ushort* pscore [[buffer(5)]],
                         uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint tgs [[threadgroups_per_grid]]) {
    const uint n_rows = rows[0], p0 = cursor[0];
    const uint first = (KEPT + 1u) * POOL - 1u;  // the first position that sees KEPT + 1 blocks
    if (p0 + n_rows <= first) return;
    const uint b0 = (p0 >= first ? 0u : first - p0) / SCORE_R, bands = (n_rows + SCORE_R - 1u) / SCORE_R, live = bands - b0;
    const uint tiles = ((p0 + n_rows) / POOL + SCORE_B - 1u) / SCORE_B, stride = score_stride(max_seq);
    const uint sgs = tgs * 8u, lane = lid & 31u, er = a9_row(lane), ec = a9_col(lane);
    for (uint item = tg * 8u + (lid >> 5); item < live * tiles; item += sgs) {
        const uint r0 = (b0 + item % live) * SCORE_R, mine = min(SCORE_R, n_rows - r0);
        const uint blocks = (p0 + r0 + mine) / POOL, k0 = item / live * SCORE_B;  // complete at the band's last row
        if (k0 >= blocks) continue;
        const uint nb = min(SCORE_B, blocks - k0);
        device const half* qb = piq + ulong(r0) * 4u * IDX_DIM;
        // S^T = K Q^T a head.
        simdgroup_float8x8 lo[4][2], hi[4][2];
        for (uint head = 0u; head < 4u; ++head) {
            simdgroup_float8x8 c[4][2];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < IDX_DIM; kk += 8u) {
                simdgroup_half8x8 ka[4], qt[2];
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i) {
                    if (8u * i + 8u <= nb) {  // uniform: a whole subtile, one tile load
                        simdgroup_load(ka[i], idx_pool + pool_at(k0 + 8u * i) + kk, IDX_DIM);
                    } else {
                        const half2 x = 8u * i + er < nb ? *reinterpret_cast<device const half2*>(idx_pool + pool_at(k0 + 8u * i + er) + kk + ec)
                                                         : half2(0.0h);
                        ka[i].thread_elements()[0] = x.x;
                        ka[i].thread_elements()[1] = x.y;
                    }
                }
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j)
                    #pragma clang loop unroll(full)
                    for (uint e = 0u; e < 2u; ++e) {
                        const uint r = 8u * j + ec + e;
                        qt[j].thread_elements()[e] = r < mine ? qb[r * 4u * IDX_DIM + head * IDX_DIM + kk + er] : 0.0h;
                    }
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 4u; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(c[i][j], ka[i], qt[j], c[i][j]);
            }
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 2u; ++j)
                    #pragma clang loop unroll(full)
                    for (uint e = 0u; e < 2u; ++e) {
                        const float x = fmax(c[i][j].thread_elements()[e], 0.0f);
                        if (head == 0u) lo[i][j].thread_elements()[e] = x;
                        else if (head == 1u) lo[i][j].thread_elements()[e] += x;
                        else if (head == 2u) hi[i][j].thread_elements()[e] = x;
                        else hi[i][j].thread_elements()[e] += x;
                    }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 2u; ++j)
                #pragma clang loop unroll(full)
                for (uint e = 0u; e < 2u; ++e) {
                    const uint row = 8u * j + ec + e, col = 8u * i + er;
                    if (row < mine && col < nb)
                        pscore[ulong(r0 + row) * stride + k0 + col] = as_type<ushort>(half(lo[i][j].thread_elements()[e] + hi[i][j].thread_elements()[e]));
                }
    }
}

// A row's blocks (decode's selection, kv.metalh).
[[max_total_threads_per_threadgroup(1024)]]
kernel void pf_qsa_select(device const ushort* pscore [[buffer(0)]], device const uint* cursor [[buffer(1)]], device const uint* rows [[buffer(2)]],
                          constant uint& max_seq [[buffer(3)]], device uint* pkeep [[buffer(4)]],
                          uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup SelectStage st;
    const uint r = tg, n_rows = rows[0], seen = cursor[0] + r + 1u, visible = seen / POOL;
    if (r >= n_rows || (cursor[0] + n_rows) / POOL <= KEPT) return;
    device uint* out = pkeep + ulong(r) * KEEP_ROW;
    device uint* list = out + 1;
    const bool tail = (seen & 3u) != 0u;
    const uint kept = min(visible, KEPT);
    if (lid == 0u) {
        out[0] = kept + (tail ? 1u : 0u);
        if (tail) list[kept] = visible;
    }
    if (visible <= KEPT) {
        for (uint i = lid; i < visible; i += SELECT_THREADS) list[i] = i;
        return;
    }
    device const ushort* keys = pscore + ulong(r) * score_stride(max_seq);
    find_cut(st, keys, visible, lid);
    list_kept(st, keys, visible, list, lid);
}

// The attention of a tile.
#define ATT_R 8u  // rows a tile: a simdgroup a row builds the union
#define ATT_N 32u  // positions a step
#define ATT_M (8u * ATT_R)  // fused rows (ATT_R rows x 8 heads)
#define ATT_T (32u * ATT_R)  // threads
#define ATT_W ATT_T  // blocks a window: a thread a block in the compaction
#define ATT_BPW (32u / ATT_R)  // blocks a word of the membership bits
#define ATT_KS (HEAD_DIM + 16u)  // a staged key's bytes
struct AttnTile {
    char k[ATT_N * ATT_KS];
    half p[ATT_M * ATT_N];
    float ks[ATT_N], vs[ATT_N];
    float scale[ATT_M];
    uint list[ATT_W];  // a window's blocks
    ushort mask[ATT_W];  // their rows (bit i: row row0 + i keeps the block)
    atomic_uint bits[ATT_W / ATT_BPW];
    uint part[ATT_R];
    uint rescale;
};
inline uint attn_window(threadgroup AttnTile& st, device const uint* A, uint na, thread uint& cur, uint w0, uint row_last, uint tile_last,
                        bool all, bool mine, uint sid, uint lane, uint lid) {
    if (lid < ATT_W / ATT_BPW) atomic_store_explicit(&st.bits[lid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint w1 = min(w0 + ATT_W, tile_last / POOL + 1u), bit = 1u << sid;
    if (all) {
        if (mine) for (uint b = w0 + lane; b < w1 && b <= row_last / POOL; b += 32u)
            atomic_fetch_or_explicit(&st.bits[(b - w0) / ATT_BPW], bit << (ATT_R * ((b - w0) % ATT_BPW)), memory_order_relaxed);
    } else {
        uint j = cur;
        for (; j < na; j += 32u) {
            const uint at = j + lane;
            const uint b = at < na ? A[at] : 0xffffffffu;
            if (b < w1) atomic_fetch_or_explicit(&st.bits[(b - w0) / ATT_BPW], bit << (ATT_R * ((b - w0) % ATT_BPW)), memory_order_relaxed);
            if (simd_any(b >= w1)) { j += simd_sum(uint(b < w1)); break; }
        }
        cur = min(j, na);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint m = (atomic_load_explicit(&st.bits[lid / ATT_BPW], memory_order_relaxed) >> (ATT_R * (lid % ATT_BPW))) & ((1u << ATT_R) - 1u);
    const uint keep = m != 0u && w0 + lid < w1 ? 1u : 0u, before = simd_prefix_exclusive_sum(keep);
    if (lane == 31u) st.part[sid] = before + keep;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint off = 0u, total = 0u;
    for (uint i = 0u; i < ATT_R; ++i) { off += i < sid ? st.part[i] : 0u; total += st.part[i]; }
    if (keep) { st.list[off + before] = w0 + lid; st.mask[off + before] = ushort(m); }
    const uint padded = (total + ATT_N / POOL - 1u) / (ATT_N / POOL) * (ATT_N / POOL);
    if (lid >= total && lid < padded) { st.list[lid] = 0u; st.mask[lid] = 0; }
    return padded;
}
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_attn(device const char* paq [[buffer(0)]], device const float* paq_d [[buffer(1)]], device const char* kv_k [[buffer(2)]],
                    device const char* kv_v [[buffer(3)]], device const float* kv_d [[buffer(4)]], device const uint* pkeep [[buffer(5)]],
                    device const half* pyg [[buffer(6)]], device const uint* cursor [[buffer(7)]], device const uint* rows [[buffer(8)]],
                    device half* xq [[buffer(9)]],
                    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    static_assert(ATT_M * ATT_N * 4u <= ATT_N * ATT_KS, "S lies over K's bytes");
    threadgroup AttnTile st;
    threadgroup float* const st_s = reinterpret_cast<threadgroup float*>(st.k);  // S over K, dead after Q K^T
    constexpr uint D = HEAD_DIM, NP = ATT_N / 8u, OA = ATT_M / 8u;  // a simdgroup: Q K^T NP tiles of positions, O OA x 4 tiles
    const uint lane = lid & 31u, sid = lid >> 5u, n_rows = rows[0], groups = (n_rows + ATT_R - 1u) / ATT_R, p0 = cursor[0];
    if (tg >= 2u * groups) return;
    const uint kv = tg / groups, row0 = (groups - 1u - tg % groups) * ATT_R, rows_here = min(ATT_R, n_rows - row0);
    const bool all = (p0 + n_rows) / POOL <= KEPT;
    const uint tile_last = p0 + row0 + rows_here - 1u;
    // The union's builder: simdgroup sid marks row row0 + sid.
    const uint my_row = row0 + sid;
    device const uint* A = pkeep + ulong(my_row) * KEEP_ROW;
    const uint na = (!all && sid < rows_here) ? A[0] : 0u;
    uint cur = 0u;
    A += 1;
    // The softmax's lanes: fused row f, positions c .. c + 7 of a step.
    const uint f = lid >> 2, c = (lid & 3u) * (ATT_N / 4u), fi = f >> 3, frow = row0 + fi, flast = p0 + frow;
    const bool fvalid = fi < rows_here;
    const float dq = fvalid ? paq_d[(ulong(kv) * PT + frow) * 8u + (f & 7u)] * 0.0625f : 0.0f;
    float top = MASKED, mass = 0.0f;

    device const char* qbase = paq + (ulong(kv) * PT + row0) * 8u * HEAD_DIM;
    const uint er = a9_row(lane), ec = a9_col(lane);
    half4 qa[D / 32u], qz[D / 32u];
    for (uint g = 0u; g < D / 32u; ++g) {
        qa[g] = half4(*reinterpret_cast<device const char4*>(qbase + (8u * sid + ec) * HEAD_DIM + 32u * g + 4u * er));
        qz[g] = half4(*reinterpret_cast<device const char4*>(qbase + (8u * sid + ec + 1u) * HEAD_DIM + 32u * g + 4u * er));
    }
    const uint db = 32u * sid + 4u * ec;  // O: o[a][b] is fused row 8 a + er, dims db + 2 b, + 1
    float2 o[OA][4];
    for (uint a = 0u; a < OA; ++a) for (uint b = 0u; b < 4u; ++b) o[a][b] = 0.0f;

    for (uint w0 = 0u; w0 <= tile_last / POOL; w0 += ATT_W) {
        const uint count = attn_window(st, A, na, cur, w0, p0 + my_row, tile_last, all, sid < rows_here, sid, lane, lid);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the list
        for (uint at = 0u; at < count; at += ATT_N / POOL) {
            for (uint i = lid; i < ATT_N * HEAD_DIM / 16u; i += ATT_T) {
                const uint blk = st.list[at + (i >> 6)];
                *reinterpret_cast<threadgroup uint4*>(st.k + (i >> 4) * ATT_KS + (i & 15u) * 16u) = reinterpret_cast<device const uint4*>(kv_k + kv_at(blk * POOL, kv))[i & 63u];
            }
            if (lid < ATT_N) {
                const uint blk = st.list[at + (lid >> 2)];
                const float2 d = *reinterpret_cast<device const float2*>(kv_d + kv_step(blk * POOL + (lid & 3u), kv));
                st.ks[lid] = d.x; st.vs[lid] = d.y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                float2 sa[NP];
                for (uint a = 0u; a < NP; ++a) sa[a] = 0.0f;
                threadgroup const char* kb = st.k + er * ATT_KS + 4u * ec;
                #pragma clang loop unroll(full)
                for (uint g = 0u; g < D / 32u; ++g) {
                    half4 ka[NP], kz[NP];
                    #pragma clang loop unroll(full)
                    for (uint a = 0u; a < NP; ++a) {
                        const uint2 x = *reinterpret_cast<threadgroup const uint2*>(kb + 8u * a * ATT_KS + 32u * g);
                        ka[a] = half4(as_type<char4>(x.x)); kz[a] = half4(as_type<char4>(x.y));
                    }
                    #pragma clang loop unroll(full)
                    for (uint t = 0u; t < 4u; ++t)
                        #pragma clang loop unroll(full)
                        for (uint a = 0u; a < NP; ++a) a9_mma(sa[a], half2(ka[a][t], kz[a][t]), half2(qa[g][t], qz[g][t]));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);  // K is read
                if (lid == 0u) st.rescale = 0u;
                for (uint a = 0u; a < NP; ++a) for (uint e = 0u; e < 2u; ++e) st_s[(8u * sid + ec + e) * ATT_N + 8u * a + er] = sa[a][e];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc[ATT_N / 4u], most = MASKED;
            for (uint j = 0u; j < ATT_N / 4u; ++j) {
                const uint k = c + j, pos = st.list[at + (k >> 2)] * POOL + (k & 3u);
                const bool live = fvalid && ((st.mask[at + (k >> 2)] >> fi) & 1u) && pos <= flast;
                sc[j] = live ? st_s[f * ATT_N + k] * (st.ks[k] * dq) : MASKED;
                most = fmax(most, sc[j]);
            }
            most = fmax(most, simd_shuffle_xor(most, 1u));
            most = fmax(most, simd_shuffle_xor(most, 2u));
            // The running maximum moves only when a step exceeds it by more than 4.
            const bool grow = most > top + 4.0f;
            const float w = grow && top > MASKED ? fast::exp(top - most) : 1.0f;
            if (grow) { mass *= w; top = most; }
            for (uint j = 0u; j < ATT_N / 4u; ++j) {
                const float e = sc[j] > MASKED ? fast::exp(sc[j] - top) : 0.0f;
                st.p[f * ATT_N + c + j] = half(e * st.vs[c + j]);
                mass += e;
            }
            if ((lid & 3u) == 0u) st.scale[f] = w;
            if (w != 1.0f) st.rescale = 1u;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (st.rescale) {
                for (uint a = 0u; a < OA; ++a) {
                    const float w = st.scale[8u * a + er];
                    for (uint b = 0u; b < 4u; ++b) o[a][b] *= w;
                }
            }
            {  // column j of group t: position 4 j + t
                half4 pa[OA], pz[OA];
                threadgroup const half4* pp = reinterpret_cast<threadgroup const half4*>(st.p) + er * (ATT_N / 4u) + ec;
                #pragma clang loop unroll(full)
                for (uint a = 0u; a < OA; ++a) { pa[a] = pp[a * 2u * ATT_N]; pz[a] = pp[a * 2u * ATT_N + 1u]; }
                device const char* vp = kv_v + kv_at(st.list[at + er] * POOL, kv) + db;
                #pragma clang loop unroll(full)
                for (uint t = 0u; t < 4u; ++t) {
                    const uint2 x = *reinterpret_cast<device const uint2*>(vp + t * HEAD_DIM);
                    const half4 x0 = half4(as_type<char4>(x.x)), x1 = half4(as_type<char4>(x.y));
                    const half2 vb[4] = {x0.xy, x0.zw, x1.xy, x1.zw};
                    #pragma clang loop unroll(full)
                    for (uint a = 0u; a < OA; ++a)
                        #pragma clang loop unroll(full)
                        for (uint b = 0u; b < 4u; ++b) a9_mma(o[a][b], half2(pa[a][t], pz[a][t]), vb[b]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the window's list is read before the next is written
    }
    mass += simd_shuffle_xor(mass, 1u);
    mass += simd_shuffle_xor(mass, 2u);
    if ((lid & 3u) == 0u) st.scale[f] = 1.0f / mass;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint a = 0u; a < OA; ++a) {
        const uint ff = 8u * a + er, r = row0 + (ff >> 3), head = kv * 8u + (ff & 7u);
        if ((ff >> 3) >= rows_here) continue;
        device const half4* g = reinterpret_cast<device const half4*>(pyg + ulong(r) * GROUP_COLS + head * 2u * HEAD_DIM + HEAD_DIM + db);
        device half4* out = reinterpret_cast<device half4*>(xq + ulong(r) * (AHEADS * HEAD_DIM) + head * HEAD_DIM + db);
        const float inv = st.scale[ff];
        for (uint e = 0u; e < 2u; ++e) {
            const float4 z = float4(g[e]);
            out[e] = half4(float4(o[a][2u * e], o[a][2u * e + 1u]) * (inv * float4(sigmoidf(z.x), sigmoidf(z.y), sigmoidf(z.z), sigmoidf(z.w))));
        }
    }
}
