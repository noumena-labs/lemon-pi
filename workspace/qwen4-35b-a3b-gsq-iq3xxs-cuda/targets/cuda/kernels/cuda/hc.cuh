// The hyper-connection residual: four streams a row, read by a low-rank mixer and written by every block.
#pragma once
#include "qwen4.cuh"

#define HC_TILES 17u  // 260 outputs in 16-row tiles, the last padded with zero rows
#define HC_TILE_BYTES 544u  // [32 lanes uint4] A fragments of mma.m16n8k32, [16 half] d
#define HC_UNITS (STREAMS * HC_TILES)
#define HC_LO (STREAMS * HC_OUT)  // the sums a row: stream s, output j at s * 260 + j

__device__ __forceinline__ void mma_s8(i32 (&c)[4], const uint4& a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}

// 16-bit tensor-core products: halves or BF16, accumulated in fp32.
template<bool BF> __device__ __forceinline__ void mma_16(float (&c)[4], const uint4& a, const uint2& b) {
    if constexpr (BF) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }
}
__device__ __forceinline__ u32 bf16(float v) { const u32 i = __float_as_uint(v); return (i + 0x7fffu + ((i >> 16) & 1u)) >> 16; }

// The CTA's staging for T token rows.
template<u32 T, bool BF = false> struct HcStage {
    u32 q[T][STREAMS][8];
    float dx[T][STREAMS];
};
template<u32 T> struct HcStage<T, true> {
    u32 q[T][STREAMS][16];  // [k-pair]: values 2 k, 2 k + 1
};
#define HC_BF_TILE_BYTES 1024u  // BF16 `down` (the output's mixer in this checkpoint)

template<u32 T, u32 W, bool COLS = true, bool BF = false> struct HcAhead {
    static constexpr u32 TILES = COLS ? (HC_UNITS + W - 1u) / W : 1u, STREAM_UNITS = (T * STREAMS + W - 1u) / W;
    uint4 a[TILES][BF ? 2u : 1u];
    half2 d[TILES];
    float r[STREAM_UNITS], n[STREAM_UNITS], g[STREAM_UNITS];
    __device__ __forceinline__ void load(u32 tok0, u32 hb, const float* __restrict__ gains, const float* __restrict__ res,
                                         const float* __restrict__ norm_next, const u8* __restrict__ down_next, u32 rows = T) {
        const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
        #pragma unroll
        for (u32 i = 0u; i < TILES; i++) {
            const u32 u = wid + i * W;
            if (!COLS || u >= HC_UNITS) continue;
            const u8* p = down_next + (size_t)(hb * HC_UNITS + u) * (BF ? HC_BF_TILE_BYTES : HC_TILE_BYTES);
            const u32 g8 = lane >> 2;
            a[i][0] = __ldcs(reinterpret_cast<const uint4*>(p) + lane);
            if constexpr (BF) a[i][BF ? 1u : 0u] = __ldcs(reinterpret_cast<const uint4*>(p + 512u) + lane);
            else d[i] = __halves2half2(__ldcs(reinterpret_cast<const half*>(p + 512u) + g8), __ldcs(reinterpret_cast<const half*>(p + 512u) + g8 + 8u));
        }
        #pragma unroll
        for (u32 i = 0u; i < STREAM_UNITS; i++) {
            const u32 u = wid + i * W;
            if (u >= rows * STREAMS) continue;
            const u32 tok = tok0 + u / STREAMS, s = u % STREAMS, h = hb * HIDDEN_BLOCK + lane;
            r[i] = res ? res[(size_t)(tok * STREAMS + s) * HIDDEN + h] : 0.0f;  // none: the streams start here
            n[i] = COLS ? norm_next[s * HIDDEN + h] : 0.0f;
            g[i] = gains ? gains[tok * STREAMS + s] : 1.0f;  // none: the output is already a stream's
        }
    }
};

// A block's output as it sits in shared memory, [row][32]; a writer may pass any `out(row, stream, i)`.
struct OutRows {
    const float* p;
    __device__ __forceinline__ float operator()(u32 r, u32, u32 i) const { return p[r * HIDDEN_BLOCK + i]; }
};
template<u32 T, u32 W, bool COLS, class Out, bool BF = false> __device__ __forceinline__ void hc_write(const Out& out, u32 tok0, u32 hb, float* __restrict__ res, i64* __restrict__ lo,
                                                                i64* __restrict__ ss, HcStage<T, BF>& st, const HcAhead<T, W, COLS, BF>& w, u32 rows = T) {
    typedef HcAhead<T, W, COLS, BF> A;
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    // Warp unit (row, stream): a lane a hidden value.
    #pragma unroll
    for (u32 i = 0u; i < A::STREAM_UNITS; i++) {
        const u32 u = wid + i * W;
        if (u >= rows * STREAMS) continue;
        const u32 r = u / STREAMS, s = u % STREAMS, tok = tok0 + r;
        const float v = w.r[i] + out(r, s, lane) * w.g[i];
        res[(size_t)(tok * STREAMS + s) * HIDDEN + hb * HIDDEN_BLOCK + lane] = v;
        const float y = v * w.n[i];
        float a = fabsf(y), sq = v * v;
        #pragma unroll
        for (u32 x = 16u; x; x >>= 1) { a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, x)); sq += __shfl_xor_sync(0xffffffffu, sq, x); }
        if (!COLS) { if (lane == 0u) fix_add(ss + tok * STREAMS + s, sq, FIX_SQ); continue; }
        if constexpr (BF) {
            const float y1 = __shfl_down_sync(0xffffffffu, y, 1u);
            if (!(lane & 1u)) st.q[r][s][lane >> 1] = bf16(y) | (bf16(y1) << 16);
            if (lane == 0u) fix_add(ss + tok * STREAMS + s, sq, FIX_SQ);
            continue;
        } else {
        const float inv = a > 0.0f ? 127.0f / a : 0.0f;
        reinterpret_cast<signed char*>(st.q[r][s])[lane] = (signed char)(__float_as_int(y * inv + 12582912.0f) & 255);
        if (lane == 0u) {
            st.dx[r][s] = a * (1.0f / 127.0f);
            fix_add(ss + tok * STREAMS + s, sq, FIX_SQ);
        }
        }
    }
    if (!COLS) return;
    __syncthreads();
    const u32 g = lane >> 2, t = lane & 3u;
    #pragma unroll
    for (u32 i = 0u; i < A::TILES; i++) {
        const u32 u = wid + i * W;
        if (u >= HC_UNITS) continue;
        const u32 s = u / HC_TILES, tile = u % HC_TILES, j = tile * 16u + g;
        if constexpr (BF) {
            #pragma unroll
            for (u32 n = 0u; n < (T + 7u) / 8u; n++) {
                const u32 rb = 8u * n + g, ra = 8u * n + 2u * t;
                float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (u32 k = 0u; k < 2u; k++) mma_16<true>(c, w.a[i][k], rb < rows ? make_uint2(st.q[rb][s][8u * k + t], st.q[rb][s][8u * k + 4u + t]) : make_uint2(0u, 0u));
                #pragma unroll
                for (u32 e = 0u; e < 2u; e++) {
                    if (ra + e >= rows) continue;
                    i64* o = lo + (size_t)(tok0 + ra + e) * HC_LO + s * HC_OUT + j;
                    if (j < HC_OUT) fix_add(o, c[e], FIX);
                    if (j + 8u < HC_OUT) fix_add(o + 8, c[2u + e], FIX);
                }
            }
        } else {
        const float d0 = __half2float(w.d[i].x), d1 = __half2float(w.d[i].y);
        #pragma unroll
        for (u32 n = 0u; n < (T + 7u) / 8u; n++) {
            const u32 rb = 8u * n + g, ra = 8u * n + 2u * t;
            i32 c[4];
            mma_s8(c, w.a[i][0], rb < rows ? st.q[rb][s][2u * t] : 0u, rb < rows ? st.q[rb][s][2u * t + 1u] : 0u);
            #pragma unroll
            for (u32 e = 0u; e < 2u; e++) {
                if (ra + e >= rows) continue;
                i64* o = lo + (size_t)(tok0 + ra + e) * HC_LO + s * HC_OUT + j;
                const float dx = st.dx[ra + e][s];
                if (j < HC_OUT) fix_add(o, (d0 * dx) * (float)c[e], FIX);
                if (j + 8u < HC_OUT) fix_add(o + 8, (d1 * dx) * (float)c[2u + e], FIX);
            }
        }
        }
    }
}
