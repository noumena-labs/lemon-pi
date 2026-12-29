// The mixture of experts (the bodies of moe.cu) as two launches.
#pragma once
#include "codes.cuh"

// One warp: the row's eight best experts, best first (the lower id on a tie), and their softmax over the eight.
__device__ __forceinline__ void route(const i64* sums, u8* ids, float* p) {
    const u32 lane = threadIdx.x & 31u;
    float v[8];
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) v[j] = fix_get(sums[8u * lane + j], FIX);
    float top = 0.0f, w = 0.0f, total = 0.0f;
    #pragma unroll
    for (u32 k = 0u; k < EXPERTS_USED; k++) {
        float b = v[0];
        #pragma unroll
        for (u32 j = 1u; j < 8u; j++) b = fmaxf(b, v[j]);
        // The warp's largest in one instruction: a float's order-preserving key (sign flips the rest), back to the float after.
        const u32 kb = __float_as_uint(b), key = __reduce_max_sync(0xffffffffu, kb ^ ((u32)((i32)kb >> 31) | 0x80000000u));
        const float m = __uint_as_float(key & 0x80000000u ? key ^ 0x80000000u : ~key);
        const u32 src = __ffs(__ballot_sync(0xffffffffu, b == m)) - 1u;
        u32 j0 = 8u;
        #pragma unroll
        for (u32 j = 8u; j-- > 0u;) if (v[j] == m) j0 = j;
        if (lane == src) v[j0] = -3.402823466e38f;
        j0 = __shfl_sync(0xffffffffu, j0, src);
        if (k == 0u) top = m;
        const float e = __expf(m - top);
        total += e;
        if (lane == k) { w = e; ids[k] = (u8)(8u * src + j0); }
    }
    if (lane < EXPERTS_USED) p[lane] = w / total;
    if (lane == EXPERTS_USED) p[EXPERTS_USED] = sigmoidf(fix_get(sums[EXPERTS], FIX));
}

// A warp's table of the step's distinct experts.
#define NO_CHOICE 0xffffffffu
#define CHOICES (ROWS * EXPERTS_USED)
#define CHOICE_WORDS ((CHOICES + 31u) / 32u)
struct Choices {
    u32 expert[CHOICE_WORDS], slots[CHOICE_WORDS], rank[CHOICE_WORDS], total;
    // `ids`: a row's eight experts as bytes, of the first `live` rows.
    __device__ __forceinline__ Choices(const uint2* ids, u32 live) {
        const u32 lane = threadIdx.x & 31u;
        uint2 b[ROWS];
        #pragma unroll
        for (u32 r = 0u; r < ROWS; r++) b[r] = ids[r];
        total = 0u;
        #pragma unroll
        for (u32 c = 0u; c < CHOICE_WORDS; c++) {
            const u32 n = 32u * c + lane, row = n >> 3;
            const bool on = row < live;
            const u32 e = on ? reinterpret_cast<const u8*>(ids)[n] : 0u, m = e * 0x01010101u;
            u32 nibbles = 0u;
            bool first = on;
            #pragma unroll
            for (u32 r = 0u; r < ROWS; r++) {  // a row's experts are distinct
                const u32 x = b[r].x ^ m, y = b[r].y ^ m, zx = (x - 0x01010101u) & ~x & 0x80808080u, zy = (y - 0x01010101u) & ~y & 0x80808080u;
                const u32 slot = r >= live ? 15u : zx ? (__ffs(zx) - 1u) >> 3 : zy ? 4u + ((__ffs(zy) - 1u) >> 3) : 15u;
                nibbles |= slot << (4u * r);
                if (r < row && slot != 15u) first = false;
            }
            const u32 marks = __ballot_sync(0xffffffffu, first);
            expert[c] = e; slots[c] = nibbles;
            rank[c] = first ? total + __popc(marks & ((1u << lane) - 1u)) : NO_CHOICE;
            total += __popc(marks);
        }
    }
    // Entry u of the table, for the whole warp: {expert, slots}.
    __device__ __forceinline__ uint2 at(u32 u) const {
        u32 c = CHOICE_WORDS;
        #pragma unroll
        for (u32 i = 0u; i < CHOICE_WORDS; i++) if (rank[i] == u) c = i;
        const u32 src = __ffs(__ballot_sync(0xffffffffu, c < CHOICE_WORDS)) - 1u, w = c == 1u ? 1u % CHOICE_WORDS : 0u;
        return make_uint2(__shfl_sync(0xffffffffu, expert[w], src), __shfl_sync(0xffffffffu, slots[w], src));
    }
    // The table for `down`: the entries, then NO_CHOICE up to CHOICES.
    __device__ __forceinline__ void write(uint2* out) const {
        #pragma unroll
        for (u32 c = 0u; c < CHOICE_WORDS; c++) {
            const u32 n = 32u * c + (threadIdx.x & 31u);
            if (n >= total && n < CHOICES) out[n].x = NO_CHOICE;
            if (rank[c] != NO_CHOICE) out[rank[c]] = make_uint2(expert[c], slots[c]);
        }
    }
    __device__ __forceinline__ static u32 slot(const uint2& entry, u32 r) { return (entry.y >> (4u * r)) & 15u; }
};

// Launch-time shared memory of every gate/up and down entry.
#define GU_SHARED 62056u
#define DOWN_SHARED 56768u
#define GU_WARPS 16u
// The shared expert's weights are Q8_0.
struct ShexpQ8 {
    uint2 b;
    float x0, x1;
    __device__ __forceinline__ ShexpQ8(const float* __restrict__ row, bool on) {
        const u32 t = threadIdx.x & 3u;
        const float4 v0 = on ? __ldcg(reinterpret_cast<const float4*>(row) + 2u * t) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 v1 = on ? __ldcg(reinterpret_cast<const float4*>(row) + 2u * t + 1u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float a = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))), fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1u));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2u));
        const float inv = a > 0.0f ? 127.0f / a : 0.0f, dx = a * (1.0f / 127.0f);
        b = make_uint2(q8_word(v0, inv), q8_word(v1, inv));
        x0 = __shfl_sync(0xffffffffu, dx, 8u * t);
        x1 = __shfl_sync(0xffffffffu, dx, 8u * t + 4u);
    }
    __device__ __forceinline__ void mul(const Tile8& w, u32 j, float (&acc)[4]) const {
        float c[4];
        mma_s8_float(c, w.q[j], b.x, b.y);
        const float d0 = w.d(0u, j), d1 = w.d(1u, j);
        acc[0] += (d0 * x0) * c[0]; acc[1] += (d0 * x1) * c[1]; acc[2] += (d1 * x0) * c[2]; acc[3] += (d1 * x1) * c[3];
    }
};
#define SH_TILES 32u  // 16-row tiles of an expert's gate, and of its up
#define GU_LANES (ROWS > 4u ? 32u : 16u)
#define GU_UNITS (ROWS * EXPERTS_USED * SH_TILES)
template<u32 F> struct GateUpStage {  // launch-time shared memory
    static constexpr u32 MAX = GU_UNITS / 80u + 2u;
    ActStage<ROWS, 8u> act;
    uint2 ids[ROWS];
    float p[ROWS][EXPERT_SLOTS];
    float dense[8][2][GU_LANES][4];  // the lanes whose output columns are rows
    float part[MAX][2][GU_LANES][4];
    CodeBook<F> book;
};

// Rows x 9 slots x 512 SwiGLU mids, and their superblocks' absolute maxima.
template<u32 F> __device__ __forceinline__ void gate_up(const u32* __restrict__ verify_rows, const i64* __restrict__ router_sum, const u8* __restrict__ mix_q8, const float* __restrict__ mix,
                                                                const u8* __restrict__ w, const u8* __restrict__ ws, uint2* __restrict__ moe_ids,
                                                                float* __restrict__ moe_p, float* __restrict__ mid, u32* __restrict__ mid_amax) {
    constexpr u32 MATRIX = 8u * EXPERT_TILE<F>, COST = 16u;
    constexpr u32 TILE = 37u;
    extern __shared__ __align__(16) u8 moe_shared[];
    GateUpStage<F>& st = *reinterpret_cast<GateUpStage<F>*>(moe_shared);
    const u32 live = verify_rows[0];
    static_assert(sizeof(st) <= GU_SHARED, "gen_reflection.py DYNAMIC");
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, c = blockIdx.x, t = lane & 3u, g = lane >> 2, keep = ROWS > 4u ? lane : 2u * g + (t & 1u);
    const bool out = ROWS > 4u || t < 2u;  // the lane's output columns are rows
    const bool shared_tile = c < SH_TILES;
    Tile8 tg, tu;
    const bool mine = shared_tile && wid < 8u;
    if (mine) {
        tg.load(ws + (size_t)(c * 8u + wid) * Tile8::BYTES, lane);
        tu.load(ws + (size_t)((SH_TILES + c) * 8u + wid) * Tile8::BYTES, lane);
    }
    static_assert(sizeof(st.act) % 16u == 0u, "a uint4 copy");
    if (wid < ROWS) {
        if (wid < live) route(router_sum + wid * (EXPERTS + 1u), reinterpret_cast<u8*>(st.ids + wid), st.p[wid]);
        else if (lane < EXPERT_SLOTS) st.p[wid][lane] = 0.0f;
    } else {  // the other warps copy the stage and the codebook
        const u32 th = threadIdx.x - 32u * ROWS, n = blockDim.x - 32u * ROWS;
        for (u32 i = th; i < sizeof(st.act) / 16u; i += n) reinterpret_cast<uint4*>(&st.act)[i] = __ldcg(reinterpret_cast<const uint4*>(mix_q8) + i);
        st.book.stage(th, n);
    }
    __syncthreads();
    if (c == 0u) {
        if (threadIdx.x < ROWS * EXPERT_SLOTS) moe_p[threadIdx.x] = st.p[threadIdx.x / EXPERT_SLOTS][threadIdx.x % EXPERT_SLOTS];
    }
    const Choices table(st.ids, live);
    if (c == 0u && wid == 0u) table.write(moe_ids);
    const u32 all = table.total * SH_TILES * COST + SH_TILES * TILE, b0 = all * c / gridDim.x, b1 = all * (c + 1u) / gridDim.x;
    const u32 s0 = min(c, SH_TILES) * TILE, s1 = min(c + 1u, SH_TILES) * TILE;
    const u32 from = b0 > s0 ? (b0 - s0 + COST - 1u) / COST : 0u, to = b1 > s1 ? (b1 - s1 + COST - 1u) / COST : 0u, n = to - from;
    const Cols cols = Cols::plain(ROWS);
    if (mine) {  // superblock wid of the shared expert's tile c, gate and up
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f}, au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            const ShexpQ8 x(mix + (size_t)g * HIDDEN + wid * 256u + j * 32u, g < live);
            x.mul(tg, j, ag);
            x.mul(tu, j, au);
        }
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) if (out) { st.dense[wid][0][keep][i] = ag[i]; st.dense[wid][1][keep][i] = au[i]; }
    }
    for (u32 task = shared_tile ? (wid < 8u ? wid + GU_WARPS - 8u : wid - 8u) : wid; task < n * 2u; task += GU_WARPS) {
        const u32 unit = from + task / 2u, x = task % 2u;
        const u8* q = w + ((size_t)table.at(unit / SH_TILES).x * SH_TILES + unit % SH_TILES) * (2u * MATRIX) + x * MATRIX;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        expert_rows<F>(q, st.book, st.act, cols, acc);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) if (out) st.part[task / 2u][x][keep][i] = acc[i];
    }
    __syncthreads();
    // Unit u of the CTA's, the shared expert's tile last.
    for (u32 u = wid; u < n + (shared_tile ? 1u : 0u); u += GU_WARPS) {
        const bool sh = u == n;
        const uint2 entry = sh ? make_uint2(0u, 0u) : table.at((from + u) / SH_TILES);
        const u32 tile = sh ? c : (from + u) % SH_TILES;
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            const u32 r = 2u * t + i;
            const u32 slot = sh ? EXPERTS_USED : r < ROWS ? Choices::slot(entry, r) : 15u, at = r * EXPERT_SLOTS + slot;
            const bool on = r < live && slot != 15u;
            float a = 0.0f;
            #pragma unroll
            for (u32 e = 0u; e < 2u; e++) {
                float vg = 0.0f, vu = 0.0f;
                if (sh) {
                    #pragma unroll
                    for (u32 s = 0u; s < 8u; s++) { vg += st.dense[s][0][keep][2u * e + i]; vu += st.dense[s][1][keep][2u * e + i]; }
                } else {
                    vg = st.part[u][0][keep][2u * e + i]; vu = st.part[u][1][keep][2u * e + i];
                }
                const float m = silu(vg) * vu;
                if (on) mid[at * EXPERT_WIDTH + tile * 16u + g + 8u * e] = m;
                a = fmaxf(a, fabsf(m));
            }
            #pragma unroll
            for (u32 x = 4u; x < 32u; x <<= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, x));
            if (lane < 4u && on) amax_put(mid_amax + at * 2u + (tile >> 4), a);
        }
    }
}

// `part` and `dense` XOR-swizzled: hc_write's reads fall in distinct banks, 8-way conflicts unswizzled.
#define DOWN_SWZ(h, l, e) ((((l) * 4u + (e)) ^ ((((l) >> 3) & 3u) << 2)) ^ (h))
template<u32 F, bool BF> struct DownStage {  // launch-time shared memory
    uint2 table[CHOICES];
    float part[2][8][GU_LANES][4], dense[2][2][GU_LANES][4];
    ActStage<ROWS * EXPERT_SLOTS, 2u> act;
    HcStage<ROWS, BF> hc;
    CodeBook<F> book;
};
#define DOWN_WARPS 20u  // 16 the experts', four the shared expert's
// A CTA owns hidden block hb of every row.
template<u32 F, bool COLS = true, bool BF = false> __device__ __forceinline__ void down(const u32* __restrict__ verify_rows, const uint2* __restrict__ moe_ids, const float* __restrict__ moe_p,
                                                             const float* __restrict__ mid, const u32* __restrict__ mid_amax,
                                                             const u8* __restrict__ w, const u8* __restrict__ ws,
                                                             const float* __restrict__ gains, float* __restrict__ res,
                                                             const float* __restrict__ norm_next, const u8* __restrict__ down_next,
                                                             i64* __restrict__ lo, i64* __restrict__ ss) {
    extern __shared__ __align__(16) u8 moe_shared[];
    DownStage<F, BF>& st = *reinterpret_cast<DownStage<F, BF>*>(moe_shared);
    const u32 live = verify_rows[0];
    static_assert(sizeof(st) <= DOWN_SHARED, "gen_reflection.py DYNAMIC");
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, hb = blockIdx.x, t = lane & 3u, g = lane >> 2, keep = ROWS > 4u ? lane : 2u * g + (t & 1u);
    const bool out_lane = ROWS > 4u || t < 2u, routed = wid < 16u;
    const u32 half_ = routed ? wid >> 3 : (wid & 3u) >> 1, dsb = wid & 1u;
    const auto unit = [&](u32 expert, u32 sb) { return w + ((size_t)(expert * (HIDDEN / 16u) + 2u * hb + half_) * 2u + sb) * EXPERT_TILE<F>; };
    uint2 e = routed ? moe_ids[wid & 7u] : make_uint2(NO_CHOICE, 0u);
    ExpertUnit<F> u;
    Tile8 ts;
    if (routed) { if (e.x != NO_CHOICE) u.load(unit(e.x, 0u), lane); }
    else ts.load(ws + (size_t)((2u * hb + half_) * 2u + dsb) * Tile8::BYTES, lane);
    constexpr u32 LINES = (EXPERT_TILE<F> + 127u) / 128u;
    for (u32 i = threadIdx.x; i < 8u * 4u * LINES; i += blockDim.x) {
        const u32 k = 8u + i / (4u * LINES), q = i % (4u * LINES), tile = q / LINES;
        const uint2 ent = k < CHOICES ? moe_ids[k] : make_uint2(NO_CHOICE, 0u);
        if (ent.x == NO_CHOICE) continue;
        const u8* a = w + ((size_t)(ent.x * (HIDDEN / 16u) + 2u * hb + (tile >> 1)) * 2u + (tile & 1u)) * EXPERT_TILE<F> + (q % LINES) * 128u;
        asm volatile("prefetch.global.L2 [%0];" :: "l"(a));
    }
    for (u32 i = threadIdx.x; i < CHOICES; i += blockDim.x) st.table[i] = moe_ids[i];
    st.book.stage();
    st.act.load(mid, mid_amax, threadIdx.x, blockDim.x, live * EXPERT_SLOTS);
    __syncthreads();
    const auto row_of = [&](u32 r, u32 slot) { return r < live && slot != 15u ? r * EXPERT_SLOTS + slot : 0u; };
    if (routed) {
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (u32 k = wid & 7u; e.x != NO_CHOICE; k += 8u) {
            const uint2 after = k + 8u < CHOICES ? st.table[k + 8u] : make_uint2(NO_CHOICE, 0u);
            const u32 s0 = 2u * t < ROWS ? Choices::slot(e, 2u * t) : 15u, s1 = 2u * t + 1u < ROWS ? Choices::slot(e, 2u * t + 1u) : 15u;
            const Cols cols = {row_of(g, g < ROWS ? Choices::slot(e, g) : 15u), row_of(2u * t, s0), row_of(2u * t + 1u, s1)};
            const float p0 = s0 != 15u ? moe_p[cols.r0] : 0.0f, p1 = s1 != 15u ? moe_p[cols.r1] : 0.0f;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            ExpertUnit<F> next;
            next.load(unit(e.x, 1u), lane);
            u.mul(st.book, st.act, 0u, cols, acc);
            if (after.x != NO_CHOICE) u.load(unit(after.x, 0u), lane);
            next.mul(st.book, st.act, 1u, cols, acc);
            sum[0] += p0 * acc[0]; sum[1] += p1 * acc[1]; sum[2] += p0 * acc[2]; sum[3] += p1 * acc[3];
            e = after;
        }
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) if (out_lane) (&st.part[half_][wid & 7u][0][0])[DOWN_SWZ(half_, keep, i)] = sum[i];
    } else {
        const Cols cols = {row_of(g, EXPERTS_USED), row_of(2u * t, EXPERTS_USED), row_of(2u * t + 1u, EXPERTS_USED)};
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) ShexpQ8(mid + (size_t)cols.b * EXPERT_WIDTH + dsb * 256u + j * 32u, g < live).mul(ts, j, acc);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) if (out_lane) (&st.dense[half_][dsb][0][0])[DOWN_SWZ(half_, keep, i)] = acc[i] * moe_p[(i & 1u) ? cols.r1 : cols.r0];
    }
    HcAhead<ROWS, DOWN_WARPS, COLS, BF> ahead;
    ahead.load(0u, hb, gains, res, norm_next, down_next);
    __syncthreads();
    const auto out = [&](u32 r, u32, u32 i) {
        const u32 l = (i & 7u) * (ROWS > 4u ? 4u : 2u) + (r >> 1), e = ((i >> 3) & 1u) * 2u + (r & 1u);
        const u32 o = DOWN_SWZ(i >> 4, l, e);
        float v = (&st.dense[i >> 4][0][0][0])[o] + (&st.dense[i >> 4][1][0][0])[o];
        #pragma unroll
        for (u32 k = 0u; k < 8u; k++) v += (&st.part[i >> 4][k][0][0])[o];
        return v;
    };
    hc_write<ROWS, DOWN_WARPS, COLS, decltype(out), BF>(out, 0u, hb, res, lo, ss, st.hc, ahead);
}
