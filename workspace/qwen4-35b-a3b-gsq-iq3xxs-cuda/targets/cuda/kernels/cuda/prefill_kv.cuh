// Prefill: what an attention layer leaves in its caches (kv.cuh has their layouts).
#pragma once
#include "prefill.cuh"
#include "kv.cuh"
#include "rope.cuh"

#define AHEADS 16u
#define AQKV 9216u  // 36 units of 256: 16 queries, 16 gates, 2 keys, 2 values

__device__ __forceinline__ u32 octet_dim(u32 o) { return o < 8u ? (o >> 1) + 4u * (o & 1u) : o; }  // in octets

// The mix under Q8_K (Q8_0 without `xs`), and the indexer's products (BF16 weights) in halves.
__device__ __forceinline__ void mix_attn_kernel(const half* __restrict__ pmix, const u32* __restrict__ cursor, const u32* __restrict__ rows, const u8* __restrict__ indexer_kq,
                                       u8* __restrict__ xq, half* __restrict__ xs, float* __restrict__ xd, const float* __restrict__ idx_raw, float* __restrict__ pidx) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, n_rows = rows[0];
    u32 unit;
    if (mix_q8(pmix, n_rows, xq, xs, xd, unit)) return;
    const u32 bands = (n_rows + 31u) / 32u, tile = unit / bands, row0 = unit % bands * 32u;
    if (unit >= 40u * bands) {
        const u32 back = unit == 40u * bands ? 1u + (threadIdx.x >> 5) : 4u, dim = 8u * octet_dim(lane >> 1) + 4u * (lane & 1u);
        if (back <= 3u && back <= cursor[0]) *reinterpret_cast<float4*>(pidx + (3u - back) * 640u + 4u * lane) = *reinterpret_cast<const float4*>(idx_raw + ((cursor[0] - back) % RING) * IDX_DIM + dim);
        return;
    }
    if (tile >= ((cursor[0] + min(n_rows, row0 + 32u)) / 4u > KEPT ? 40u : 8u)) return;  // no query is read of a row that keeps every block
    constexpr u32 N = 4u, AHEAD = 4u;
    const uint4* w = reinterpret_cast<const uint4*>(indexer_kq + (size_t)(tile * 128u) * 512u) + lane;
    const half* b = pmix + (size_t)(row0 + g) * HIDDEN + 2u * t;
    const u32 i0 = (threadIdx.x >> 5) * 32u;
    float c[N][4];
    #pragma unroll
    for (u32 n = 0u; n < N; n++) { c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f; }
    const auto two = [](u32 x) { return h2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u)); };  // two BF16 as halves
    #pragma unroll 1
    for (u32 i = i0; i < i0 + 32u; i += AHEAD) {
        uint4 a[AHEAD];
        uint2 q[AHEAD][N];
        #pragma unroll
        for (u32 j = 0u; j < AHEAD; j++) {
            a[j] = __ldcs(w + (i + j) * 32u);
            #pragma unroll
            for (u32 n = 0u; n < N; n++) {
                const u32* z = reinterpret_cast<const u32*>(b + (size_t)(8u * n) * HIDDEN + 16u * (i + j));
                q[j][n] = make_uint2(z[0], z[4]);
            }
        }
        #pragma unroll
        for (u32 j = 0u; j < AHEAD; j++) {
            const uint4 f = make_uint4(two(a[j].x), two(a[j].y), two(a[j].z), two(a[j].w));
            #pragma unroll
            for (u32 n = 0u; n < N; n++) mma_16<false>(c[n], f, q[j][n]);
        }
    }
    if (add_parts<N>(c)) put_band(c, pidx + (size_t)(3u + row0) * 640u + tile * 16u, 640u);
}

__device__ __forceinline__ void rotate(float (&v)[8], const float2* __restrict__ cs, u32 lane, bool rotated) {
    float w[8];
    #pragma unroll
    for (u32 i = 0u; i < 8u; i++) w[i] = __shfl_xor_sync(0xffffffffu, v[i], 1u);
    if (!rotated) return;
    const u32 at = 8u * (lane >> 1);
    #pragma unroll
    for (u32 i = 0u; i < 8u; i++) {
        const float2 a = cs[at + i];
        v[i] = lane & 1u ? w[i] * a.y + v[i] * a.x : v[i] * a.x - w[i] * a.y;
    }
}

// What a chunk leaves in the caches, then its queries.
__device__ __forceinline__ void qkv_kernel(const half* __restrict__ y, const float* __restrict__ pidx, const float2* __restrict__ prope, const u32* __restrict__ cursor, const u32* __restrict__ rows,
                                  const float* __restrict__ attn_q_norm, const float* __restrict__ attn_k_norm, const float* __restrict__ indexer_q_norm,
                                  const float* __restrict__ indexer_k_norm, u8* __restrict__ paq, float* __restrict__ paq_d, u8* __restrict__ kv_k, u8* __restrict__ kv_v, float* __restrict__ kv_d,
                                  float* __restrict__ idx_raw, half* __restrict__ idx_pool, half* __restrict__ piq) {
    const u32 lane = threadIdx.x & 31u, n_rows = rows[0], p0 = cursor[0], b0 = p0 >> 2, blocks = ((p0 + n_rows + 3u) >> 2) - b0;
    u32 unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const u32 d8 = octet_dim(lane);
    constexpr u32 KV0 = 32u, WIDTH = (KV0 + 4u) * HEAD_DIM;  // the products: queries, gates, keys, values
    constexpr u32 RAW = PROMPT_TAIL + 3u;  // the raw keys the ring keeps
    const u32 edge = 2u * n_rows + 3u * blocks + RAW;
    if (unit < 2u * n_rows || (unit >= edge && unit < edge + 16u * n_rows)) {
        const bool key = unit < 2u * n_rows;
        if (!key) unit -= edge;
        const u32 r = key ? unit >> 1 : unit >> 4, h = key ? unit & 1u : unit & 15u, at = p0 + r;
        const uint4 x = *reinterpret_cast<const uint4*>(y + (size_t)r * WIDTH + (key ? KV0 + h : h) * HEAD_DIM + 8u * lane);
        float v[8] = {lo16(x.x), hi16(x.x), lo16(x.y), hi16(x.y), lo16(x.z), hi16(x.z), lo16(x.w), hi16(x.w)}, sq = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 8u; i++) sq += v[i] * v[i];
        const float inv = rsqrtf(warp_sum(sq) * (1.0f / HEAD_DIM) + RMS_EPS);
        const float* n = (key ? attn_k_norm : attn_q_norm) + 8u * d8;
        #pragma unroll
        for (u32 i = 0u; i < 8u; i++) v[i] *= inv * n[i];
        rotate(v, prope + (size_t)(r + 3u) * 32u, lane, lane < 8u);
        float a = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 8u; i++) a = fmaxf(a, fabsf(v[i]));
        a = warp_max(a);
        const float s = a > 0.0f ? 127.0f / a : 0.0f;
        u8* o = key ? kv_k + kv_at(at >> 2, h) + (d8 >> 2) * 128u + (at & 3u) * 32u : paq + ((size_t)h * PT + r) * HEAD_DIM + (d8 >> 2) * 32u;
        *reinterpret_cast<uint2*>(o + (d8 & 3u) * 8u) = make_uint2(q8_word(make_float4(v[0], v[1], v[2], v[3]), s), q8_word(make_float4(v[4], v[5], v[6], v[7]), s));
        if (lane == 0u) *(key ? kv_d + kv_step(at >> 2, h) + 2u * (at & 3u) : paq_d + (size_t)h * PT + r) = a * (1.0f / 127.0f);
        return;
    }
    if (unit < 2u * n_rows + 2u * blocks) {
        // Dims of slice l >> 1, four of its eight columns by both halves, by the block's positions: whole sectors.
        unit -= 2u * n_rows;
        const u32 blk = b0 + (unit >> 1), kv = unit & 1u, s = lane >> 1, g = 4u * (lane & 1u);
        uint4* o = reinterpret_cast<uint4*>(kv_v + kv_at(blk, kv) + s * 64u + g * 8u);
        u32 b[4][2] = {}, keep = 0u;
        #pragma unroll
        for (u32 n = 0u; n < 4u; n++) {
            const i32 r = (i32)(blk * 4u + n) - (i32)p0;
            if (r < 0 || r >= (i32)n_rows) { keep |= 1u << n; continue; }
            const half* q = y + (size_t)r * WIDTH + (KV0 + 2u + kv) * HEAD_DIM + s * 16u + g;
            const float4 v[2] = {half4(q), half4(q + 8)};
            float a = 0.0f;
            #pragma unroll
            for (u32 e = 0u; e < 2u; e++) a = fmaxf(a, fmaxf(fmaxf(fabsf(v[e].x), fabsf(v[e].y)), fmaxf(fabsf(v[e].z), fabsf(v[e].w))));
            a = warp_max(a);
            #pragma unroll
            for (u32 e = 0u; e < 2u; e++) b[n][e] = q8_word(v[e], a > 0.0f ? 127.0f / a : 0.0f) ^ 0x80808080u;
            if (lane == 0u) kv_d[kv_step(blk, kv) + 2u * n + 1u] = a * (1.0f / 127.0f);
        }
        uint4 old[2] = {};
        if (keep) { old[0] = o[0]; old[1] = o[1]; }
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            u32 w[4];
            #pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                const u32 at = 8u * (2u * i + (j >> 1)), n = 2u * (j & 1u), k = ((keep >> n) & 1u ? 0x0000ffffu : 0u) | ((keep >> (n + 1u)) & 1u ? 0xffff0000u : 0u);
                const u32 x = ((b[n][0] >> at) & 255u) | ((b[n][1] >> at) & 255u) << 8 | ((b[n + 1u][0] >> at) & 255u) << 16 | ((b[n + 1u][1] >> at) & 255u) << 24;
                w[j] = (x & ~k) | (c4(old[i], j) & k);
            }
            o[i] = make_uint4(w[0], w[1], w[2], w[3]);
        }
        return;
    }
    // The indexer's: 128 dims, four a lane, which keeps one of eight-dim octet l >> 1.
    const u32 o8 = octet_dim(lane >> 1), dim = 8u * o8 + 4u * (lane & 1u), m = 4u * lane;
    const auto read = [&](u32 r, u32 head) { return *reinterpret_cast<const float4*>(pidx + (size_t)r * 640u + head * IDX_DIM + m); };
    const bool turned = lane < 16u;
    const auto finish = [&](float4 a, const float* gain, const float2* cs) {
        const float inv = rsqrtf(warp_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w) * (1.0f / IDX_DIM) + RMS_EPS);
        const float4 n = *reinterpret_cast<const float4*>(gain + dim);
        a.x *= inv * n.x; a.y *= inv * n.y; a.z *= inv * n.z; a.w *= inv * n.w;
        const float4 b = make_float4(__shfl_xor_sync(0xffffffffu, a.x, 2u), __shfl_xor_sync(0xffffffffu, a.y, 2u), __shfl_xor_sync(0xffffffffu, a.z, 2u), __shfl_xor_sync(0xffffffffu, a.w, 2u));
        if (!turned) return a;
        const float2* e = cs + 8u * (lane >> 2) + 4u * (lane & 1u);
        const auto turn = [&](float v, float w, float2 q) { return lane & 2u ? w * q.y + v * q.x : v * q.x - w * q.y; };
        return make_float4(turn(a.x, b.x, e[0]), turn(a.y, b.y, e[1]), turn(a.z, b.z, e[2]), turn(a.w, b.w, e[3]));
    };
    if (unit < edge - RAW) {
        unit -= 2u * n_rows + 2u * blocks;
        const u32 blk = b0 + unit, first = blk * 4u;
        if (first + 3u >= p0 + n_rows) return;  // the chunk does not complete it
        float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (u32 n = 4u; n-- > 0u;) {
            const float4 v = read(first + 3u + n - p0, 0u);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
        }
        a.x *= 0.25f; a.y *= 0.25f; a.z *= 0.25f; a.w *= 0.25f;
        a = finish(a, indexer_k_norm, prope + (size_t)(first + 3u - p0) * 32u);
        u32* o = reinterpret_cast<u32*>(idx_pool + (size_t)((blk >> 4) * 8u + (dim >> 4)) * 256u + (blk & 7u) * 32u + ((blk >> 3) & 1u) * 2u + (o8 & 1u) * 4u);
        o[2u * (lane & 1u) * 4u] = h2(a.x, a.y);
        o[2u * (lane & 1u) * 4u + 4u] = h2(a.z, a.w);
        return;
    }
    if (unit < edge) {
        const u32 back = edge - unit;
        if (back <= n_rows) *reinterpret_cast<float4*>(idx_raw + ((p0 + n_rows - back) % RING) * IDX_DIM + dim) = read(3u + n_rows - back, 0u);
        return;
    }
    unit -= edge + 16u * n_rows;
    if (unit >= 4u * n_rows || (p0 + n_rows) / 4u <= KEPT) return;
    const u32 r = unit >> 2, h = unit & 3u;
    if ((p0 + min(n_rows, (r | 31u) + 1u)) / 4u <= KEPT) return;  // as pf_mix_attn's bands
    const float4 a = finish(read(3u + r, 1u + h), indexer_q_norm, prope + (size_t)(r + 3u) * 32u);
    u32* o = reinterpret_cast<u32*>(piq + (size_t)((r >> 1) * 8u + (dim >> 4)) * 128u + ((r & 1u) * 4u + h) * 16u + (o8 & 1u) * 2u);
    o[2u * (lane & 1u) * 2u] = h2(a.x, a.y);
    o[2u * (lane & 1u) * 2u + 2u] = h2(a.z, a.w);
}
