// Prefill: up to PT rows at a time through tensor-core products.
#pragma once
#include "dense.cuh"

#define PT 4096u  // a chunk's rows at most: the stride of every buffer
#define PROMPT_TAIL 8u  // a prompt's last rows, pending when it ends
#define XGROUP (1u << 20)  // the activations a group of bands shares, bytes (`raster`)
#define NT 16u  // 8-row tiles a band
#define BAND (8u * NT)
#define PBANDS (PT / BAND)

// A grid of (step of tiles) x bands, a group of bands at a time.
struct Place2 { u32 step, band; };
__device__ __forceinline__ Place2 raster(u32 bands, u32 steps, u32 G) {
    const u32 i = blockIdx.x / (steps * G), r = blockIdx.x - i * steps * G, b = min(G, bands > i * G ? bands - i * G : 1u);
    return {r / b, i * G + r % b};
}
template<u32 N> struct Count { static constexpr u32 value = N; };
template<u32 MAX, class Body> __device__ __forceinline__ void by_count(u32 nt, const Body& body) {
    if constexpr (MAX > 8u) { if (nt > 8u) { body(Count<16u>{}); return; } }
    if (nt > 4u) body(Count<8u>{});
    else if (nt > 1u) body(Count<4u>{});
    else body(Count<1u>{});
}
__device__ __forceinline__ u32 h2(float a, float b) { return (u32)__half_as_ushort(__float2half_rn(a)) | ((u32)__half_as_ushort(__float2half_rn(b)) << 16); }
__device__ __forceinline__ float lo16(u32 x) { return __half2float(__ushort_as_half((unsigned short)x)); }
__device__ __forceinline__ float hi16(u32 x) { return __half2float(__ushort_as_half((unsigned short)(x >> 16))); }
__device__ __forceinline__ float4 half4(const half* p) { const uint2 v = *reinterpret_cast<const uint2*>(p); return make_float4(lo16(v.x), hi16(v.x), lo16(v.y), hi16(v.y)); }
__device__ __forceinline__ float4 bf4(const unsigned short* p) { const uint2 v = *reinterpret_cast<const uint2*>(p); return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u)); }
__device__ __forceinline__ void put_half4(half* p, const float4& v) { *reinterpret_cast<uint2*>(p) = make_uint2(h2(v.x, v.y), h2(v.z, v.w)); }
__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (u32 x = 16u; x; x >>= 1) v += __shfl_xor_sync(0xffffffffu, v, x);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (u32 x = 16u; x; x >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, x));
    return v;
}

// Q8_K Block j's sum, in the order a lane of the mins' product reads: (64 hi, 64 hi', lo, lo') of blocks 2 t, 2 t + 1.
__device__ __forceinline__ void put_sum(half* p, u32 j, i32 s) {
    const i32 hi = (s + 32) >> 6;
    p += (j >> 1) * 4u + (j & 1u);
    p[0] = __float2half_rn((float)(64 * hi));
    p[2] = __float2half_rn((float)(s - 64 * hi));
}
// One warp, a row's superblock, lane l the eight values from 8 l.
__device__ __forceinline__ void put_sb(const float (&v)[8], u32 sb, u32 row, u32 stride, u8* xq, half* xs, float* xd, u8* xr = nullptr) {
    const u32 lane = threadIdx.x & 31u;
    float a = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 8u; i++) a = fmaxf(a, fabsf(v[i]));
    a = warp_max(a);
    const float inv = a > 0.0f ? 127.0f / a : 0.0f;
    const uint2 q = make_uint2(q8_word(make_float4(v[0], v[1], v[2], v[3]), inv), q8_word(make_float4(v[4], v[5], v[6], v[7]), inv));
    if (xq) *reinterpret_cast<uint2*>(xq + ((size_t)(sb * 8u + (lane >> 2)) * stride + row) * 32u + 8u * (lane & 3u)) = q;
    if (xr) *(reinterpret_cast<uint2*>(xr) + lane) = q;
    if (xs) {
        i32 s = dp4(0x01010101u, q.y, dp4(0x01010101u, q.x, 0));
        s += __shfl_xor_sync(0xffffffffu, s, 1u);
        s += __shfl_xor_sync(0xffffffffu, s, 2u);
        if ((lane & 3u) == 0u) put_sum(xs + ((size_t)sb * stride + row) * 16u, lane >> 2, s);
    }
    if (lane == 0u) xd[(size_t)sb * stride + row] = a * (1.0f / 127.0f);
}
// The same superblock under Q8_0: a step a 32 values, the four lanes that have them.
__device__ __forceinline__ void put_q80(const float (&v)[8], u32 sb, u32 row, u8* xq, float* xd) {
    const u32 lane = threadIdx.x & 31u;
    float a = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 8u; i++) a = fmaxf(a, fabsf(v[i]));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1u));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2u));
    const float inv = a > 0.0f ? 127.0f / a : 0.0f;
    const size_t at = (size_t)(sb * 8u + (lane >> 2)) * PT + row;
    *reinterpret_cast<uint2*>(xq + at * 32u + 8u * (lane & 3u)) = make_uint2(q8_word(make_float4(v[0], v[1], v[2], v[3]), inv), q8_word(make_float4(v[4], v[5], v[6], v[7]), inv));
    if ((lane & 3u) == 0u) xd[at] = a * (1.0f / 127.0f);
}

// The dense engine: tile x K against a band.
template<u32 HI, u32 N> __device__ __forceinline__ void band_sb(const TileK<HI>& a, u32 sb, u32 row0, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, float (&c)[N][4]) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    i32 s[N][4];
    #pragma unroll
    for (u32 n = 0u; n < N; n++) { s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0; }
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        const uint4 q = a.frag(j);
        const i32 s0 = a.pair12(0u, j) & 63u, s1 = a.pair12(1u, j) & 63u;
        const u8* b = xq + ((size_t)(sb * 8u + j) * PT + row0 + g) * 32u + 8u * t;
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            const uint2 v = *reinterpret_cast<const uint2*>(b + n * 256u);
            i32 r[4];
            mma_s8(r, q, v.x, v.y);
            s[n][0] += s0 * r[0]; s[n][1] += s0 * r[1]; s[n][2] += s1 * r[2]; s[n][3] += s1 * r[3];
        }
    }
    // The mins against the block sums: eight blocks by (64 hi, lo), sixteen k-slots of a half product.
    const auto mn = [&](u32 e, u32 k) { return (float)(a.pair12(e, k) >> 6); };
    const u32 m0 = h2(mn(0u, 2u * t), mn(0u, 2u * t + 1u)), m1 = h2(mn(1u, 2u * t), mn(1u, 2u * t + 1u));
    const float d0 = a.d(0u), d1 = a.d(1u), f0 = a.dmin(0u), f1 = a.dmin(1u);
    const half* q = xs + ((size_t)sb * PT + row0 + g) * 16u + 4u * t;
    const float* d = xd + (size_t)sb * PT + row0 + 2u * t;
    #pragma unroll
    for (u32 n = 0u; n < N; n++) {
        const uint2 v = *reinterpret_cast<const uint2*>(q + n * 128u);
        const float2 x = *reinterpret_cast<const float2*>(d + 8u * n);
        float r[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_16<false>(r, make_uint4(m0, m1, m0, m1), v);
        c[n][0] += x.x * (d0 * (float)s[n][0] - f0 * r[0]); c[n][1] += x.y * (d0 * (float)s[n][1] - f0 * r[1]);
        c[n][2] += x.x * (d1 * (float)s[n][2] - f1 * r[2]); c[n][3] += x.y * (d1 * (float)s[n][3] - f1 * r[3]);
    }
}
template<u32 N> __device__ __forceinline__ void band_sb(const Tile8& a, u32 sb, u32 row0, const u8* __restrict__ xq, const half*, const float* __restrict__ xd, float (&c)[N][4]) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        const size_t at = (size_t)(sb * 8u + j) * PT + row0;
        const float d0 = a.d(0u, j), d1 = a.d(1u, j);
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            const uint2 v = *reinterpret_cast<const uint2*>(xq + (at + 8u * n + g) * 32u + 8u * t);
            const float2 x = *reinterpret_cast<const float2*>(xd + at + 8u * n + 2u * t);
            float r[4];
            mma_s8_float(r, a.q[j], v.x, v.y);
            c[n][0] += (d0 * x.x) * r[0]; c[n][1] += (d0 * x.y) * r[1]; c[n][2] += (d1 * x.x) * r[2]; c[n][3] += (d1 * x.y) * r[3];
        }
    }
}
// Q6_K: sixteen products of k16 a superblock, a scale each (tile.cuh `Tile6`).
template<u32 N> __device__ __forceinline__ void band_sb(const Tile6& a, u32 sb, u32 row0, const u8* __restrict__ xq, const half*, const float* __restrict__ xd, float (&c)[N][4]) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    i32 s[N][4];
    #pragma unroll
    for (u32 n = 0u; n < N; n++) { s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0; }
    #pragma unroll
    for (u32 k = 0u; k < 16u; k++) {
        const u32 j = k >> 1, h = k & 1u, w0 = a.word(0u, j, h), w1 = a.word(1u, j, h);
        const i32 s0 = a.scale(0u, k), s1 = a.scale(1u, k);
        const u8* b = xq + ((size_t)(sb * 8u + j) * PT + row0 + g) * 32u + 16u * h + 4u * t;
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            i32 r[4];
            mma_s8_k16(r, w0, w1, *reinterpret_cast<const u32*>(b + n * 256u));
            s[n][0] += s0 * r[0]; s[n][1] += s0 * r[1]; s[n][2] += s1 * r[2]; s[n][3] += s1 * r[3];
        }
    }
    const float* d = xd + (size_t)sb * PT + row0 + 2u * t;
    #pragma unroll
    for (u32 n = 0u; n < N; n++) {
        const float2 x = *reinterpret_cast<const float2*>(d + 8u * n);
        c[n][0] += (a.d[0] * x.x) * (float)s[n][0]; c[n][1] += (a.d[0] * x.y) * (float)s[n][1];
        c[n][2] += (a.d[1] * x.x) * (float)s[n][2]; c[n][3] += (a.d[1] * x.y) * (float)s[n][3];
    }
}
// IQ4_XS (dense.cuh `TileI4`): a block product a scale, no mins.
template<u32 N> __device__ __forceinline__ void band_sb(const TileI4& a, u32 sb, u32 row0, const u8* __restrict__ xq, const half*, const float* __restrict__ xd, float (&c)[N][4]) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    const CodeBook<FMT_IQ4XS> none{};
    i32 s[N][4];
    #pragma unroll
    for (u32 n = 0u; n < N; n++) { s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0; }
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        const uint4 f = a.frag(none, j);
        const u8* b = xq + ((size_t)(sb * 8u + j) * PT + row0 + g) * 32u + 8u * t;
        #pragma unroll
        for (u32 n = 0u; n < N; n++) block_add(static_cast<const Codes<FMT_IQ4XS>&>(a), f, j, *reinterpret_cast<const uint2*>(b + n * 256u), s[n]);
    }
    const float* d = xd + (size_t)sb * PT + row0 + 2u * t;
    #pragma unroll
    for (u32 n = 0u; n < N; n++) {
        const float2 x = *reinterpret_cast<const float2*>(d + 8u * n);
        c[n][0] += (a.d[0] * x.x) * (float)s[n][0]; c[n][1] += (a.d[0] * x.y) * (float)s[n][1];
        c[n][2] += (a.d[1] * x.x) * (float)s[n][2]; c[n][3] += (a.d[1] * x.y) * (float)s[n][3];
    }
}
template<class W, u32 SB, u32 N> __device__ __forceinline__ void dense_n(const u8* __restrict__ p, u32 row0, const u8* __restrict__ xq, const half* __restrict__ xs,
                                                                        const float* __restrict__ xd, half* __restrict__ o, u32 width) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    W a;
    a.load(p, lane);
    float c[N][4];
    #pragma unroll
    for (u32 n = 0u; n < N; n++) { c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f; }
    #pragma unroll 1
    for (u32 sb = 0u; sb < SB; sb++) {
        W next = a;
        if (sb + 1u < SB) next.load(p + (sb + 1u) * W::BYTES, lane);
        band_sb(a, sb, row0, xq, xs, xd, c);
        a = next;
    }
    #pragma unroll
    for (u32 n = 0u; n < N; n++) {
        half* q = o + (size_t)(n * 8u + 2u * t) * width + g;
        q[0] = __float2half_rn(c[n][0]); q[width] = __float2half_rn(c[n][1]); q[8] = __float2half_rn(c[n][2]); q[width + 8u] = __float2half_rn(c[n][3]);
    }
}

// `width`: y's row stride, its tiles' columns by default.
template<class W, u32 SB> __device__ __forceinline__ void dense(const u8* __restrict__ w, u32 tiles, const u8* __restrict__ xq, const half* __restrict__ xs,
                                                               const float* __restrict__ xd, half* __restrict__ y, u32 rows, u32 width = 0u) {
    const u32 bands = (rows + BAND - 1u) / BAND;
    const Place2 at = raster(bands, tiles / (blockDim.x >> 5), max(1u, XGROUP / (SB * 256u * BAND)));
    const u32 tile = at.step * (blockDim.x >> 5) + (threadIdx.x >> 5), row0 = at.band * BAND;
    if (tile >= tiles || row0 >= rows) return;
    if (!width) width = tiles * 16u;
    by_count<NT>((rows - row0 + 7u) / 8u, [&](auto n) { dense_n<W, SB, decltype(n)::value>(w + (size_t)tile * (SB * W::BYTES), row0, xq, xs, xd, y + (size_t)row0 * width + tile * 16u, width); });
}

// A Q8_0 tile (hc.cuh) against half activations: the mixers' `down` and GDN's beta/alpha.
struct Frag80 {
    uint4 a;
    float d[2];
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        a = __ldcs(reinterpret_cast<const uint4*>(p) + lane);
        d[0] = half_at(reinterpret_cast<const half*>(p + 512u), lane >> 2);
        d[1] = half_at(reinterpret_cast<const half*>(p + 512u), (lane >> 2) + 8u);
    }
    // Product i (0, 1) takes the lane's values 4 i .. 4 i + 3 of its eight.
    __device__ __forceinline__ uint4 frag(u32 i, const float4& n) const {
        const u32 x = i ? a.z : a.x, y = i ? a.w : a.y;
        const auto v = [](u32 w, u32 b) { return (float)(signed char)(w >> (8u * b)); };
        return make_uint4(h2(v(x, 0u) * (d[0] * n.x), v(x, 1u) * (d[0] * n.y)), h2(v(y, 0u) * (d[1] * n.x), v(y, 1u) * (d[1] * n.y)),
                          h2(v(x, 2u) * (d[0] * n.z), v(x, 3u) * (d[0] * n.w)), h2(v(y, 2u) * (d[1] * n.z), v(y, 3u) * (d[1] * n.w)));
    }
};
template<u32 N> __device__ __forceinline__ void put_band(const float (&c)[N][4], float* o, u32 width) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    #pragma unroll
    for (u32 n = 0u; n < N; n++) {
        float* q = o + (size_t)(n * 8u + 2u * t) * width + g;
        q[0] = c[n][0]; q[width] = c[n][1]; q[8] = c[n][2]; q[width + 8u] = c[n][3];
    }
}

__device__ __forceinline__ float inv_rms(float sq) { return rsqrtf(sq * (1.0f / HIDDEN) + RMS_EPS); }
// What a block reads.
__device__ __forceinline__ bool mix_q8(const half* __restrict__ pmix, u32 n_rows, u8* __restrict__ xq, half* __restrict__ xs, float* __restrict__ xd, u32& unit, u8* __restrict__ xr = nullptr,
                                      u8* __restrict__ x0q = nullptr, float* __restrict__ x0d = nullptr) {
    const u32 lane = threadIdx.x & 31u;
    if (blockIdx.x >= 2u * n_rows) { unit = blockIdx.x - 2u * n_rows; return false; }
    unit = blockIdx.x * 4u + (threadIdx.x >> 5);
    const u32 r = unit >> 3, sb = unit & 7u;
    const uint4 q = *(reinterpret_cast<const uint4*>(pmix + (size_t)r * HIDDEN + sb * 256u) + lane);
    const float v[8] = {lo16(q.x), hi16(q.x), lo16(q.y), hi16(q.y), lo16(q.z), hi16(q.z), lo16(q.w), hi16(q.w)};
    if (xs) put_sb(v, sb, r, PT, xq, xs, xd, xr ? xr + (size_t)r * HIDDEN + sb * 256u : nullptr);
    else put_q80(v, sb, r, xq, xd);
    if (x0q) put_q80(v, sb, r, x0q, x0d);
    return true;
}
// The four parts of a product, added in warp 0: true there.
template<u32 N> __device__ __forceinline__ bool add_parts(float (&c)[N][4]) {
    __shared__ float4 part[3][N][32];
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    if (wid) {
        #pragma unroll
        for (u32 n = 0u; n < N; n++) part[wid - 1u][n][lane] = make_float4(c[n][0], c[n][1], c[n][2], c[n][3]);
    }
    __syncthreads();
    if (wid) return false;
    #pragma unroll
    for (u32 n = 0u; n < N; n++) {
        #pragma unroll
        for (u32 w = 0u; w < 3u; w++) { const float4 v = part[w][n][lane]; c[n][0] += v.x; c[n][1] += v.y; c[n][2] += v.z; c[n][3] += v.w; }
    }
    return true;
}

// A block's output into the residual and the next mixer's `down` (Q8_0, 260 x 8192) of it, as the decode step's hc_write.
#define RN 4u  // 8-row tiles a CTA
#define RROWS (8u * RN)
// The parts the hidden blocks are cut in: the most, up to RPARTS, that leave a part of a band an SM of its own.
#define RPARTS 8u
#define RFILL 64u
__device__ __forceinline__ u32 res_bands(u32 n_rows) { return (n_rows + RROWS - 1u) / RROWS; }
__device__ __forceinline__ u32 res_parts(u32 n_rows) { u32 p = 2u; while (p < RPARTS && 2u * p * res_bands(n_rows) <= RFILL) p *= 2u; return p; }
#define RES_SHARED sizeof(ResStage)
struct NoOut {
    struct Raw {};
    __device__ __forceinline__ Raw load(u32) const { return {}; }
    __device__ __forceinline__ float4 value(const Raw&) const { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
};
struct DenseOut {  // the dense engine's y
    const half* y;
    typedef uint2 Raw;
    __device__ __forceinline__ DenseOut(const half* p, u32 row) : y(p + (size_t)row * HIDDEN) {}
    __device__ __forceinline__ Raw load(u32 i) const { return *reinterpret_cast<const uint2*>(y + i); }
    __device__ __forceinline__ float4 value(const Raw& v) const { return make_float4(lo16(v.x), hi16(v.x), lo16(v.y), hi16(v.y)); }
};
struct ResStage {
    u8 col[2][HC_UNITS * HC_TILE_BYTES];  // [hidden block's parity]
    u8 act[2][STREAMS][RROWS][32];
    float dx[2][STREAMS][RROWS];
};
// The row a thread updates, -1 when the chunk has no such row.
__device__ __forceinline__ i32 res_row(u32 n_rows) {
    const u32 r = blockIdx.x / res_parts(n_rows) * RROWS + 4u * (threadIdx.x >> 5) + ((threadIdx.x >> 3) & 3u);
    return r < n_rows ? (i32)r : -1;
}
__device__ __forceinline__ void async_copy16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"((u32)__cvta_generic_to_shared(dst)), "l"(src));
}
// `COLS` false: the residual alone.
template<bool ADD, class Out, bool COLS = true> __device__ __forceinline__ void res_down(ResStage& st, const Out& out, i32 row, const u32* __restrict__ rows, const float* __restrict__ pgain, const float* __restrict__ norm,
                                                                       const u8* __restrict__ down, half* __restrict__ pres, float* __restrict__ plo, float* __restrict__ psq) {
    const u32 th = threadIdx.x, lane = th & 31u, g = lane >> 2, t = lane & 3u, wid = th >> 5;
    u32 parts = res_parts(rows[0]), part = blockIdx.x % parts, row0 = blockIdx.x / parts * RROWS;
    const u32 i4 = lane & 7u, rr = 4u * wid + (lane >> 3), r = row < 0 ? row0 : (u32)row, hb0 = part * (HIDDEN_BLOCKS / parts), hb1 = hb0 + HIDDEN_BLOCKS / parts;
    const bool on = row >= 0;
    struct Raw { uint2 v[STREAMS]; float4 nm[STREAMS]; typename Out::Raw o; };
    const auto load = [&](u32 hb) {
        Raw a;
        #pragma unroll
        for (u32 s = 0u; s < STREAMS; s++) {
            a.v[s] = *reinterpret_cast<const uint2*>(pres + (((size_t)hb * STREAMS + s) * PT + r) * 32u + 4u * i4);
            a.nm[s] = COLS ? reinterpret_cast<const float4*>(norm + s * HIDDEN)[8u * hb + i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        a.o = out.load(32u * hb + 4u * i4);
        if (COLS) for (u32 i = th; i < HC_UNITS * HC_TILE_BYTES / 16u; i += blockDim.x) async_copy16(st.col[hb & 1u] + 16u * i, down + (size_t)hb * (HC_UNITS * HC_TILE_BYTES) + 16u * i);
        asm volatile("cp.async.commit_group;");
        return a;
    };
    float gain[STREAMS], sq[STREAMS];
    #pragma unroll
    for (u32 s = 0u; s < STREAMS; s++) { gain[s] = ADD && on ? pgain[r * STREAMS + s] : 0.0f; sq[s] = 0.0f; }
    const auto stage = [&](u32 hb, const Raw& a) {
        const u32 par = hb & 1u;
        const float4 o = out.value(a.o);
        #pragma unroll
        for (u32 s = 0u; s < STREAMS; s++) {
            float4 v = make_float4(lo16(a.v[s].x), hi16(a.v[s].x), lo16(a.v[s].y), hi16(a.v[s].y));
            if constexpr (ADD) {
                v.x += gain[s] * o.x; v.y += gain[s] * o.y; v.z += gain[s] * o.z; v.w += gain[s] * o.w;
                if (on) put_half4(pres + (((size_t)hb * STREAMS + s) * PT + r) * 32u + 4u * i4, v);
            }
            sq[s] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            if (!COLS) continue;
            v.x *= a.nm[s].x; v.y *= a.nm[s].y; v.z *= a.nm[s].z; v.w *= a.nm[s].w;
            float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1u)); m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2u)); m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4u));
            *reinterpret_cast<u32*>(&st.act[par][s][rr][4u * i4]) = q8_word(v, m > 0.0f ? 127.0f / m : 0.0f);
            if (i4 == 0u) st.dx[par][s][rr] = on ? m * (1.0f / 127.0f) : 0.0f;
        }
        asm volatile("cp.async.wait_group 0;");
    };
    // The warp's column tiles: streams 0-3 of tiles wid and wid + 8, then the gates' of stream wid.
    const u32 units = wid < STREAMS ? 9u : 8u;
    const auto stream_of = [&](u32 u) { return u < 8u ? u & 3u : wid; };
    const auto tile_of = [&](u32 u) { return u < 8u ? wid + 8u * (u >> 2) : 16u; };
    float c[9][RN][4];
    #pragma unroll
    for (u32 u = 0u; u < 9u; u++) {
        #pragma unroll
        for (u32 n = 0u; n < RN; n++) { c[u][n][0] = c[u][n][1] = c[u][n][2] = c[u][n][3] = 0.0f; }
    }
    Raw raw = load(hb0);
    stage(hb0, raw);
    __syncthreads();
    #pragma unroll 1
    for (u32 hb = hb0; hb < hb1; hb++) {
        const u32 par = hb & 1u;
        if (hb + 1u < hb1) raw = load(hb + 1u);
        #pragma unroll
        for (u32 u = 0u; u < 9u; u++) {
            if (!COLS || u >= units) break;
            const u32 s = stream_of(u);
            const u8* p = st.col[par] + (s * HC_TILES + tile_of(u)) * HC_TILE_BYTES;
            const uint4 a = reinterpret_cast<const uint4*>(p)[lane];
            const half* d = reinterpret_cast<const half*>(p + 512u) + g;
            const float d0 = __half2float(d[0]), d1 = __half2float(d[8]);
            #pragma unroll
            for (u32 n = 0u; n < RN; n++) {
                const uint2 b = *reinterpret_cast<const uint2*>(&st.act[par][s][8u * n + g][8u * t]);
                const float2 x = *reinterpret_cast<const float2*>(&st.dx[par][s][8u * n + 2u * t]);
                i32 v[4];
                mma_s8(v, a, b.x, b.y);
                c[u][n][0] += (d0 * x.x) * (float)v[0]; c[u][n][1] += (d0 * x.y) * (float)v[1]; c[u][n][2] += (d1 * x.x) * (float)v[2]; c[u][n][3] += (d1 * x.y) * (float)v[3];
            }
        }
        if (hb + 1u < hb1) stage(hb + 1u, raw);
        __syncthreads();
    }
    const u32 n = *const_cast<const volatile u32*>(rows), stride = res_bands(n) * RROWS;
    parts = res_parts(n); part = blockIdx.x % parts; row0 = blockIdx.x / parts * RROWS;
    #pragma unroll
    for (u32 u = 0u; u < 9u; u++) {
        if (!COLS || u >= units) break;
        put_band(c[u], plo + (((size_t)part * STREAMS + stream_of(u)) * stride + row0) * 272u + tile_of(u) * 16u, 272u);
    }
    #pragma unroll
    for (u32 s = 0u; s < STREAMS; s++) {
        float a = sq[s];
        a += __shfl_xor_sync(0xffffffffu, a, 1u); a += __shfl_xor_sync(0xffffffffu, a, 2u); a += __shfl_xor_sync(0xffffffffu, a, 4u);
        if (i4 == 0u && on) psq[((size_t)part * stride + r) * STREAMS + s] = a;
    }
}
// The halves together: the streams' 1 / rms, the rank's 256 values, SiLU and Q8_0, and the streams' gains.
__device__ __forceinline__ void res_lo(const float* __restrict__ plo, const float* __restrict__ psq, const u32* __restrict__ rows, float* __restrict__ pirms, u8* __restrict__ lq,
                                       float* __restrict__ ld, float* __restrict__ pgain) {
    const u32 lane = threadIdx.x & 31u, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows[0]) return;
    const u32 parts = res_parts(rows[0]), stride = res_bands(rows[0]) * RROWS;
    float k[STREAMS];
    #pragma unroll
    for (u32 s = 0u; s < STREAMS; s++) {
        float a = 0.0f;
        #pragma unroll 1
        for (u32 p = 0u; p < parts; p++) a += psq[((size_t)p * stride + r) * STREAMS + s];
        k[s] = inv_rms(a);
    }
    if (lane < STREAMS) pirms[r * STREAMS + lane] = k[lane & 3u];
    float v[8] = {}, gate = 0.0f;
    #pragma unroll 8
    for (u32 h = 0u; h < parts * STREAMS; h++) {
        const float* at = plo + ((size_t)h * stride + r) * 272u;
        const float4 a = reinterpret_cast<const float4*>(at)[2u * lane], b = reinterpret_cast<const float4*>(at)[2u * lane + 1u];
        const float w = 0.25f * k[h & 3u];
        v[0] += w * a.x; v[1] += w * a.y; v[2] += w * a.z; v[3] += w * a.w; v[4] += w * b.x; v[5] += w * b.y; v[6] += w * b.z; v[7] += w * b.w;
        if (lane < STREAMS) gate += w * at[HC_RANK + lane];
    }
    #pragma unroll
    for (u32 i = 0u; i < 8u; i++) v[i] = silu(v[i]);
    put_q80(v, 0u, r, lq, ld);
    if (lane < STREAMS) pgain[r * STREAMS + lane] = 2.0f * sigmoidf(gate);
}
// `up` (8192 x 256, Q8_0) against the rank, and the mixture of the streams it gates.
template<class UP> __device__ __forceinline__ void up_kernel(const u8* __restrict__ lq, const float* __restrict__ ld, const half* __restrict__ pres,
                                 const float* __restrict__ pirms, const u32* __restrict__ rows, const float* __restrict__ hc_norm, const u8* __restrict__ hc_up, half* __restrict__ pmix) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, n_rows = rows[0], bands = (n_rows + BAND - 1u) / BAND;
    if (!n_rows) return;
    const u32 tile = blockIdx.x / bands * (blockDim.x >> 5) + (threadIdx.x >> 5), row0 = blockIdx.x % bands * BAND, nt = min(NT, (n_rows - row0 + 7u) / 8u);
    if (tile >= 512u) return;
    UP a;
    a.load(hc_up + (size_t)tile * UP::BYTES, lane);
    const u32 h = 4u * tile + (g & 3u), hb = h >> 5, s0 = g >> 2;
    const float nm[2] = {hc_norm[s0 * HIDDEN + h], hc_norm[(s0 + 2u) * HIDDEN + h]};
    by_count<NT>(nt, [&](auto count) {
    constexpr u32 N = decltype(count)::value;
    float c[N][4];
    #pragma unroll
    for (u32 n = 0u; n < N; n++) { c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f; }
    band_sb(a, 0u, row0, lq, nullptr, ld, c);
    #pragma unroll
    for (u32 n = 0u; n < N; n++) {
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            const u32 at = row0 + 8u * n + 2u * t + i;
            float v = 0.0f;
            #pragma unroll
            for (u32 e = 0u; e < 2u; e++) {
                const float x = __half2float(pres[(((size_t)hb * STREAMS + s0 + 2u * e) * PT + at) * 32u + (h & 31u)]);
                v += x * nm[e] * pirms[at * STREAMS + s0 + 2u * e] * sigmoidf(c[n][2u * e + i]);
            }
            v = 0.25f * (v + __shfl_xor_sync(0xffffffffu, v, 16u));
            if (g < 4u) pmix[(size_t)at * HIDDEN + h] = __float2half_rn(v);
        }
    }
    });
}
