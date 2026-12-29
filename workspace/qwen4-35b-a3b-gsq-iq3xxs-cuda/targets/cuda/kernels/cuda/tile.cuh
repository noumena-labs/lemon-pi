// The tensor-core walk for matrices every row shares (GDN, attention, mixers, head).
#pragma once
#include "hc.cuh"

#ifndef ACT_BATCH
#define ACT_BATCH 4u
#endif
template<u32 R, u32 S> struct ActStage;
template<u32 R, u32 S> struct ActStage8;
template<u32 HI> struct TileK {
    template<u32 R, u32 S> using Act = ActStage<R, S>;
    static constexpr u32 BYTES = 2304u + 512u * HI;
    static constexpr bool SUPERBLOCK_STEP = true;
    uint4 q[4], h, s[2];
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) q[i] = __ldcs(reinterpret_cast<const uint4*>(p + 512u * i) + lane);
        p += 2048u;
        if constexpr (HI != 0u) { h = __ldcs(reinterpret_cast<const uint4*>(p) + lane); p += 512u; }
        s[0] = __ldcs(reinterpret_cast<const uint4*>(p) + (lane >> 2));
        s[1] = __ldcs(reinterpret_cast<const uint4*>(p) + (lane >> 2) + 8u);
    }
    // Block j's A fragment.
    __device__ __forceinline__ uint4 frag(u32 j) const {
        const u32 w0 = c4(q[j >> 2], j & 3u), w1 = c4(q[2u + (j >> 2)], j & 3u);
        uint4 a = make_uint4(w0 & 0x0f0f0f0fu, w1 & 0x0f0f0f0fu, (w0 >> 4) & 0x0f0f0f0fu, (w1 >> 4) & 0x0f0f0f0fu);
        if constexpr (HI != 0u) {  // row e's bits of blocks 0..3, 4..7: words h[2 e], h[2 e + 1]
            const u32 b0 = c4(h, j >> 2) >> (2u * (j & 3u)), b1 = c4(h, 2u + (j >> 2)) >> (2u * (j & 3u));
            a.x |= (b0 & 0x01010101u) << 4; a.y |= (b1 & 0x01010101u) << 4;
            a.z |= (b0 & 0x02020202u) << 3; a.w |= (b1 & 0x02020202u) << 3;
        }
        return a;
    }
    __device__ __forceinline__ u32 pair12(u32 e, u32 j) const {
        const u32 bit = 12u * j, i = bit >> 5, b = bit & 31u, lo = c4(s[e], i);
        return (b > 20u ? __funnelshift_r(lo, c4(s[e], i + 1u), b) : lo >> b) & 4095u;
    }
    __device__ __forceinline__ float d(u32 e) const { return __half2float(__ushort_as_half((unsigned short)s[e].w)); }
    __device__ __forceinline__ float dmin(u32 e) const { return __half2float(__ushort_as_half((unsigned short)(s[e].w >> 16))); }
};

struct Tile6 {
    template<u32 R, u32 S> using Act = ActStage<R, S>;
    static constexpr u32 BYTES = 3360u;
    static constexpr bool SUPERBLOCK_STEP = true;
    uint4 q[4], h[2], s[2];
    float d[2];
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) q[i] = __ldcs(reinterpret_cast<const uint4*>(p + 512u * i) + lane);
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) h[i] = __ldcs(reinterpret_cast<const uint4*>(p + 2048u + 512u * i) + lane);
        s[0] = __ldcs(reinterpret_cast<const uint4*>(p + 3072u) + 2u * (lane >> 2));
        s[1] = __ldcs(reinterpret_cast<const uint4*>(p + 3072u) + 2u * (lane >> 2) + 1u);
        const u32 x = __ldcs(reinterpret_cast<const u32*>(p + 3328u) + (lane >> 2));
        d[0] = __half2float(__ushort_as_half((unsigned short)x)); d[1] = __half2float(__ushort_as_half((unsigned short)(x >> 16)));
    }
    // Four values of row g + 8 e, as signed bytes q - 32.
    __device__ __forceinline__ u32 word(u32 e, u32 j, u32 half_) const {
        const u32 c = 2u * j + half_, lo = (c4(q[2u * e + (j >> 2)], j & 3u) >> (4u * half_)) & 0x0f0f0f0fu, hi = c4(h[e], c >> 2) >> (2u * (c & 3u));
        return (((hi & 0x03030303u) << 4 | lo) + 0x60606060u) ^ 0x80808080u;
    }
    __device__ __forceinline__ i32 scale(u32 e, u32 c) const { return (i32)(c4(s[e], c >> 2) << (24u - 8u * (c & 3u))) >> 24; }
};
// Q8_0: [8 blocks][32 lanes uint4] A fragments of m16n8k32, [8 g][2 e][8 blocks] half d.
struct Tile8 {
    template<u32 R, u32 S> using Act = ActStage8<R, S>;
    static constexpr u32 BYTES = 4352u;
    static constexpr bool SUPERBLOCK_STEP = false;  // a step a 32 values (Q8_0), found by the stage
    uint4 q[8], s[2];
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) q[j] = __ldcs(reinterpret_cast<const uint4*>(p + 512u * j) + lane);
        s[0] = __ldcs(reinterpret_cast<const uint4*>(p + 4096u) + 2u * (lane >> 2));
        s[1] = __ldcs(reinterpret_cast<const uint4*>(p + 4096u) + 2u * (lane >> 2) + 1u);
    }
    __device__ __forceinline__ float d(u32 e, u32 j) const { return __half2float(__ushort_as_half((unsigned short)(c4(s[e], j >> 1) >> (16u * (j & 1u))))); }
};
__device__ __forceinline__ void mma_s8_k16(i32 (&c)[4], u32 a0, u32 a1, u32 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3]) : "r"(a0), "r"(a1), "r"(b), "r"(0), "r"(0), "r"(0), "r"(0));
}
// A block's integers as floats without a conversion.
__device__ __forceinline__ void mma_s8_float(float (&c)[4], const uint4& a, u32 b0, u32 b1) {
    constexpr i32 BIAS = 0x4b400000;
    i32 r[4];
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(BIAS), "r"(BIAS), "r"(BIAS), "r"(BIAS));
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) c[i] = __int_as_float(r[i]) - 12582912.0f;
}

// R token rows of S superblocks in shared memory as B fragments, with each block's activation sum and the Q8_K steps.
template<u32 R, u32 S> struct ActStage {
    static constexpr u32 COUNT = R;
    uint2 b[S * 8u][R][4];  // [block][row][t]
    short bs[S * 8u][R];
    float dx[S][R];
    // One word of row r: value words w = 8 block + k-word, w's eight lanes a block: call with w = threadIdx + i blockDim.
    __device__ __forceinline__ void put(u32 r, u32 w, const float4& v, float inv) {
        const u32 x = q8_word(v, inv), blk = w >> 3, k = w & 7u;
        reinterpret_cast<u32*>(b[blk][r])[k] = x;
        i32 sum = dp4(0x01010101u, x, 0);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1u);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2u);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4u);
        if (k == 0u) bs[blk][r] = (short)sum;
    }
    __device__ __forceinline__ void load(const float* __restrict__ x, const u32* __restrict__ amax, u32 th = threadIdx.x, u32 n = blockDim.x, u32 rows = R) {
        const u32 total = rows * S * 64u;
        for (u32 i0 = th; i0 < total; i0 += ACT_BATCH * n) {
            float4 v[ACT_BATCH];
            u32 m[ACT_BATCH];
            #pragma unroll
            for (u32 b = 0u; b < ACT_BATCH; b++) {
                const u32 i = i0 + b * n;
                if (i < total) { v[b] = reinterpret_cast<const float4*>(x)[i]; m[b] = amax[(i / (S * 64u)) * S + ((i % (S * 64u)) >> 6)]; }
            }
            #pragma unroll
            for (u32 b = 0u; b < ACT_BATCH; b++) {
                const u32 i = i0 + b * n;
                if (i < total) put(i / (S * 64u), i % (S * 64u), v[b], q8_inv(m[b]));
            }
        }
        for (u32 i = th; i < rows * S; i += n) dx[i % S][i / S] = q8_step(amax[i]);
    }
};
// The same rows under Q8_0.
template<u32 R, u32 S> struct ActStage8 {
    static constexpr u32 COUNT = R;
    uint2 b[S * 8u][R][4];
    float dx[S * 8u][R];
    __device__ __forceinline__ void put(u32 r, u32 w, const float4& v) {
        const u32 blk = w >> 3, k = w & 7u;
        float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1u));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2u));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4u));
        reinterpret_cast<u32*>(b[blk][r])[k] = q8_word(v, a > 0.0f ? 127.0f / a : 0.0f);
        if (k == 0u) dx[blk][r] = a * (1.0f / 127.0f);
    }
    __device__ __forceinline__ void load(const float* __restrict__ x, const u32* __restrict__ = nullptr, u32 th = threadIdx.x, u32 n = blockDim.x, u32 rows = R) {
        for (u32 i = th; i < rows * S * 64u; i += n) put(i / (S * 64u), i % (S * 64u), reinterpret_cast<const float4*>(x)[i]);
    }
};

// The staged rows a lane's fragments meet: B column g, and the two columns of its outputs.
struct Cols {
    u32 b, r0, r1;
    __device__ __forceinline__ static Cols plain(u32 rows) {
        const u32 g = (threadIdx.x & 31u) >> 2, t = threadIdx.x & 3u;
        return {g < rows ? g : 0u, 2u * t < rows ? 2u * t : 0u, 2u * t + 1u < rows ? 2u * t + 1u : 0u};
    }
};
// Superblock `sb` of a tile against the staged rows.
template<u32 HI, u32 R, u32 S>
__device__ __forceinline__ void tile_sb(const TileK<HI>& w, const ActStage<R, S>& a, u32 sb, float (&acc)[4], const Cols& m) {
    const u32 t = threadIdx.x & 3u, r0 = m.r0, r1 = m.r1;
    i32 is[4] = {0, 0, 0, 0}, im[4] = {0, 0, 0, 0};
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        const uint4 f = w.frag(j);
        const uint2 b = a.b[sb * 8u + j][m.b][t];
        i32 c[4];
        mma_s8(c, f, b.x, b.y);
        const u32 p0 = w.pair12(0u, j), p1 = w.pair12(1u, j);
        const i32 s0 = a.bs[sb * 8u + j][r0], s1 = a.bs[sb * 8u + j][r1];
        is[0] += (i32)(p0 & 63u) * c[0]; is[1] += (i32)(p0 & 63u) * c[1];
        is[2] += (i32)(p1 & 63u) * c[2]; is[3] += (i32)(p1 & 63u) * c[3];
        im[0] += (i32)(p0 >> 6) * s0; im[1] += (i32)(p0 >> 6) * s1;
        im[2] += (i32)(p1 >> 6) * s0; im[3] += (i32)(p1 >> 6) * s1;
    }
    const float x0 = a.dx[sb][r0], x1 = a.dx[sb][r1];
    acc[0] += x0 * (w.d(0u) * (float)is[0] - w.dmin(0u) * (float)im[0]);
    acc[1] += x1 * (w.d(0u) * (float)is[1] - w.dmin(0u) * (float)im[1]);
    acc[2] += x0 * (w.d(1u) * (float)is[2] - w.dmin(1u) * (float)im[2]);
    acc[3] += x1 * (w.d(1u) * (float)is[3] - w.dmin(1u) * (float)im[3]);
}

template<u32 R, u32 S> __device__ __forceinline__ void tile_sb(const Tile6& w, const ActStage<R, S>& a, u32 sb, float (&acc)[4], const Cols& m) {
    const u32 t = threadIdx.x & 3u;
    i32 is[4] = {0, 0, 0, 0};
    #pragma unroll
    for (u32 c = 0u; c < 16u; c++) {
        const u32 j = c >> 1, h = c & 1u;
        i32 r[4];
        mma_s8_k16(r, w.word(0u, j, h), w.word(1u, j, h), reinterpret_cast<const u32*>(a.b[sb * 8u + j][m.b])[4u * h + t]);
        const i32 s0 = w.scale(0u, c), s1 = w.scale(1u, c);
        is[0] += s0 * r[0]; is[1] += s0 * r[1]; is[2] += s1 * r[2]; is[3] += s1 * r[3];
    }
    const float x0 = a.dx[sb][m.r0], x1 = a.dx[sb][m.r1];
    acc[0] += (w.d[0] * x0) * (float)is[0]; acc[1] += (w.d[0] * x1) * (float)is[1];
    acc[2] += (w.d[1] * x0) * (float)is[2]; acc[3] += (w.d[1] * x1) * (float)is[3];
}
template<u32 R, u32 S> __device__ __forceinline__ void tile_sb(const Tile8& w, const ActStage8<R, S>& a, u32 sb, float (&acc)[4], const Cols& m) {
    const u32 t = threadIdx.x & 3u;
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        const uint2 b = a.b[sb * 8u + j][m.b][t];
        float c[4];
        mma_s8_float(c, w.q[j], b.x, b.y);
        const float d0 = w.d(0u, j), d1 = w.d(1u, j), x0 = a.dx[sb * 8u + j][m.r0], x1 = a.dx[sb * 8u + j][m.r1];
        acc[0] += (d0 * x0) * c[0]; acc[1] += (d0 * x1) * c[1]; acc[2] += (d1 * x0) * c[2]; acc[3] += (d1 * x1) * c[3];
    }
}
template<class W, class A> __device__ __forceinline__ void tile_sb(const W& w, const A& a, u32 sb, float (&acc)[4]) { tile_sb(w, a, sb, acc, Cols::plain(A::COUNT)); }

// A mixer's 2048 x 4096 output projection into the streams (Q8_0).
#define OUT_WARPS 16u
template<class W> struct __align__(16) OutShared {
    typename W::template Act<ROWS, 16u> act;
    float part[OUT_WARPS][144];  // [32][4] with four floats more after every eight lanes
    HcStage<ROWS> st;
};
template<class W> __device__ __forceinline__ void mixer_out(OutShared<W>& sh, const float* __restrict__ gated, const u8* __restrict__ weights,
                                                           const float* __restrict__ gains, float* __restrict__ res,
                                                           const float* __restrict__ norm_next, const u8* __restrict__ down_next,
                                                           i64* __restrict__ lo, i64* __restrict__ ss, u32 rows, const u8* __restrict__ image = nullptr,
                                                           const u8* __restrict__ pf0 = nullptr, u32 pf0_bytes = 0u, const u8* __restrict__ pf1 = nullptr, u32 pf1_bytes = 0u) {
    auto& act = sh.act;
    auto& part = sh.part;
    auto& st = sh.st;
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, hb = blockIdx.x % HIDDEN_BLOCKS;
    const u8* p = weights + ((size_t)(2u * hb + (wid >> 3)) * 16u + 2u * (wid & 7u)) * W::BYTES;
    W a, b;
    a.load(p, lane);
    b.load(p + W::BYTES, lane);
    if (image) {
        for (u32 i = threadIdx.x; i < sizeof(act) / 16u; i += blockDim.x) reinterpret_cast<uint4*>(&act)[i] = __ldcg(reinterpret_cast<const uint4*>(image) + i);
    } else {
        act.load(gated, nullptr, threadIdx.x, blockDim.x, rows);
    }
    HcAhead<ROWS, OUT_WARPS> ahead;
    ahead.load(0u, hb, gains, res, norm_next, down_next, rows);
    __syncthreads();
    for (u32 o = threadIdx.x * 128u; o < pf0_bytes; o += blockDim.x * 128u) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf0 + o));
    for (u32 o = threadIdx.x * 128u; o < pf1_bytes; o += blockDim.x * 128u) asm volatile("prefetch.global.L2 [%0];" :: "l"(pf1 + o));
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    tile_sb(a, act, 2u * (wid & 7u), acc);
    tile_sb(b, act, 2u * (wid & 7u) + 1u, acc);
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) part[wid][lane * 4u + (lane >> 3) * 4u + i] = acc[i];
    __syncthreads();
    const auto out = [&](u32 r, u32, u32 i) {  // row i of the block
        const u32 l = (i & 7u) * 4u + (r >> 1), c = ((i >> 3) & 1u) * 2u + (r & 1u), at = (i >> 4) * 8u;
        const u32 o = l * 4u + (l >> 3) * 4u + c;
        float v = part[at][o];
        #pragma unroll
        for (u32 j = 1u; j < 8u; j++) v += part[at + j][o];
        return v;
    };
    hc_write<ROWS, OUT_WARPS, true>(out, 0u, hb, res, lo, ss, st, ahead, rows);
}

// The drafter's GPTQ tiles (dflash.cuh).
struct TileG {
    template<u32 R, u32 S> using Act = ActStage8<R, S>;
    static constexpr u32 BYTES = 2112u;
    uint4 q[4];
    float d[2][2];  // [e][group], over 16
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) q[i] = __ldcs(reinterpret_cast<const uint4*>(p + 512u * i) + lane);
        const uint2 x = __ldcs(reinterpret_cast<const uint2*>(p + 2048u) + (lane >> 2));
        d[0][0] = __half2float(__ushort_as_half((unsigned short)x.x)) * 0.0625f; d[0][1] = __half2float(__ushort_as_half((unsigned short)(x.x >> 16))) * 0.0625f;
        d[1][0] = __half2float(__ushort_as_half((unsigned short)x.y)) * 0.0625f; d[1][1] = __half2float(__ushort_as_half((unsigned short)(x.y >> 16))) * 0.0625f;
    }
    __device__ __forceinline__ uint4 frag(u32 j) const {
        const u32 w0 = c4(q[j >> 2], j & 3u), w1 = c4(q[2u + (j >> 2)], j & 3u);
        return make_uint4((w0 << 4) & 0xf0f0f0f0u, (w1 << 4) & 0xf0f0f0f0u, w0 & 0xf0f0f0f0u, w1 & 0xf0f0f0f0u);
    }
};
template<u32 R, u32 S> __device__ __forceinline__ void tile_sb(const TileG& w, const ActStage8<R, S>& a, u32 sb, float (&acc)[4], const Cols& m) {
    const u32 t = threadIdx.x & 3u;
    #pragma unroll
    for (u32 k = 0u; k < 2u; k++) {
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 j = 4u * k; j < 4u * k + 4u; j++) {
            const uint2 b = a.b[sb * 8u + j][m.b][t];
            float c[4];
            mma_s8_float(c, w.frag(j), b.x, b.y);
            const float x0 = a.dx[sb * 8u + j][m.r0], x1 = a.dx[sb * 8u + j][m.r1];
            s[0] += x0 * c[0]; s[1] += x1 * c[1]; s[2] += x0 * c[2]; s[3] += x1 * c[3];
        }
        acc[0] += w.d[0][k] * s[0]; acc[1] += w.d[0][k] * s[1]; acc[2] += w.d[1][k] * s[2]; acc[3] += w.d[1][k] * s[3];
    }
}
// The same against the model's own Q8_K stage.
template<u32 R, u32 S> __device__ __forceinline__ void tile_sb(const TileG& w, const ActStage<R, S>& a, u32 sb, float (&acc)[4], const Cols& m) {
    const u32 t = threadIdx.x & 3u;
    const float x0 = a.dx[sb][m.r0], x1 = a.dx[sb][m.r1];
    #pragma unroll
    for (u32 k = 0u; k < 2u; k++) {
        i32 s[4] = {0, 0, 0, 0};
        #pragma unroll
        for (u32 j = 4u * k; j < 4u * k + 4u; j++) {
            const uint2 b = a.b[sb * 8u + j][m.b][t];
            i32 c[4];
            mma_s8(c, w.frag(j), b.x, b.y);
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) s[i] += c[i];
        }
        acc[0] += (w.d[0][k] * x0) * (float)s[0]; acc[1] += (w.d[0][k] * x1) * (float)s[1];
        acc[2] += (w.d[1][k] * x0) * (float)s[2]; acc[3] += (w.d[1][k] * x1) * (float)s[3];
    }
}
