// The Pi adapter beside the weights.
#pragma once
#include "qwen38_ud_common.cuh"

#define LORA_RANK 32u
#define LORA_SCALE 2.0f  // alpha / rank; the packer holds the file to it
#define LORA_QKV_RANKS 96u  // q, then k, then v
#define LORA_FFN_RANKS 64u  // gate, then up

__device__ __forceinline__ void lora_mma(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// Four int8 activations as two f16 pairs, dequantized.
__device__ __forceinline__ uint2 lora_pairs(u32 w, float d) {
    const __half2 lo = __floats2half2_rn((float)(i32)(signed char)w * d, (float)(i32)(signed char)(w >> 8u) * d);
    const __half2 hi = __floats2half2_rn((float)(i32)(signed char)(w >> 16u) * d, (float)((i32)w >> 24) * d);
    return make_uint2(*reinterpret_cast<const u32*>(&lo), *reinterpret_cast<const u32*>(&hi));
}

// A projection's share of the adapter: B at its first output row, and its A x over `rows` rows.
struct LoraOut {
    const __half* b;
    const u32* x;
    u32 rows;
    // A x taken from the rows before their RMS norm (`lora_in_raw`) is short each row's norm factor.
    const float* r = nullptr;
    __device__ __forceinline__ LoraOut at(u32 row, u32 projection) const {
        return {b + (size_t)row * LORA_RANK, x + (size_t)projection * rows * (LORA_RANK / 2u), rows, r};
    }
    struct Rows { uint4 lo, hi; };
    __device__ __forceinline__ Rows load(u32 row0) const {
        const u32 lane = threadIdx.x & 31u;
        const uint4* w = reinterpret_cast<const uint4*>(b) + (size_t)row0 * 4u + lane;
        return {w[0], w[32]};
    }
    __device__ __forceinline__ void add(float (&c)[4], const Rows& w, u32 x0) const {
        const u32 lane = threadIdx.x & 31u;
        const bool live = x0 + (lane >> 2u) < rows;
        uint4 v = live ? reinterpret_cast<const uint4*>(x)[(size_t)x0 * 4u + lane] : make_uint4(0u, 0u, 0u, 0u);
        if (r != nullptr && live) {
            const __half2 f = __float2half2_rn(r[x0 + (lane >> 2u)]);
            u32* h = reinterpret_cast<u32*>(&v);
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                const __half2 p = __hmul2(*reinterpret_cast<const __half2*>(&h[i]), f);
                h[i] = *reinterpret_cast<const u32*>(&p);
            }
        }
        lora_mma(c, w.lo.x, w.hi.x, w.lo.y, w.hi.y, v.x, v.y);
        lora_mma(c, w.lo.z, w.hi.z, w.lo.w, w.hi.w, v.z, v.w);
    }
};

// (alpha / rank) A x of rank tile `tile` (16 ranks) and the 8 NT rows from x0.
template<u32 P, u32 NT>
__device__ __forceinline__ void lora_fold(float (&acc)[NT][4], u32 tile, u32 x0, u32 rows, const float* on, u32* out, float* parts, u32 S,
                                          u32 slice, u32* at, float (&slots)[P][NT * 4u][32]);

template<u32 P, u32 NT, bool RUN, class Units>
__device__ __forceinline__ void lora_in(const __half* a, u32 K, u32 tile, u32 x0, u32 rows, const float* on, u32* out, float* parts, u32* ticket,
                                        float (&slots)[P][NT * 4u][32], Units&& units) {
    static_assert(P >= 4u, "parts 0-3 finish the four fragment elements");
    const u32 lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u, c = threadIdx.x >> 5u, U = K / 64u;
    const u32 S = gridDim.z, slice = blockIdx.z, part = slice * P + c;
    const __half* row = a + (size_t)(16u * tile + g) * K + (RUN ? 16u : 4u) * t;
    float acc[NT][4];
    #pragma unroll
    for (u32 n = 0u; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    #pragma unroll 1
    for (u32 u = part * U / (P * S); u < (part + 1u) * U / (P * S); u++) {
        u32 w[NT][4];
        float d[NT][2];
        uint2 lo[4], hi[4];
        if (RUN) {
            #pragma unroll
            for (u32 j = 0u; j < 4u; j += 2u) {
                const uint4 l = *reinterpret_cast<const uint4*>(row + 64u * u + 4u * j);
                const uint4 h = *reinterpret_cast<const uint4*>(row + 8u * (size_t)K + 64u * u + 4u * j);
                lo[j] = make_uint2(l.x, l.y); lo[j + 1u] = make_uint2(l.z, l.w);
                hi[j] = make_uint2(h.x, h.y); hi[j + 1u] = make_uint2(h.z, h.w);
            }
        } else {
            #pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                lo[j] = *reinterpret_cast<const uint2*>(row + 64u * u + 16u * j);
                hi[j] = *reinterpret_cast<const uint2*>(row + 8u * (size_t)K + 64u * u + 16u * j);
            }
        }
        #pragma unroll
        for (u32 n = 0u; n < NT; n++) units(u, n, w[n], d[n]);
        #pragma unroll
        for (u32 j = 0u; j < 4u; j++)
            #pragma unroll
            for (u32 n = 0u; n < NT; n++) {
                const uint2 b = lora_pairs(w[n][j], d[n][j >> 1u]);
                lora_mma(acc[n], lo[j].x, hi[j].x, lo[j].y, hi[j].y, b.x, b.y);
            }
    }
    lora_fold<P, NT>(acc, tile, x0, rows, on, out, parts, S, slice, ticket + (size_t)blockIdx.y * (LORA_QKV_RANKS / 16u) + tile, slots);
}

template<u32 P, u32 NT>
__device__ __forceinline__ void lora_fold(float (&acc)[NT][4], u32 tile, u32 x0, u32 rows, const float* on, u32* out, float* parts, u32 S,
                                          u32 slice, u32* at, float (&slots)[P][NT * 4u][32]) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u, c = threadIdx.x >> 5u;
    #pragma unroll
    for (u32 i = 0u; i < NT * 4u; i++) slots[c][i][lane] = acc[i >> 2u][i & 3u];
    __syncthreads();
    if (c >= 4u && S == 1u) return;
    const u32 rank = 16u * (tile & 1u) + g + 8u * (c >> 1u), row0 = x0 + 2u * t + (c & 1u);
    const size_t first = (size_t)(tile >> 1u) * rows;
    float v[NT];
    if (c < 4u) {
        #pragma unroll
        for (u32 n = 0u; n < NT; n++) {
            v[n] = slots[0][n * 4u + c][lane];
            #pragma unroll
            for (u32 p = 1u; p < P; p++) v[n] += slots[p][n * 4u + c][lane];
        }
    }
    if (S > 1u) {
        const size_t stride = (size_t)LORA_QKV_RANKS * rows;  // a slice's sums of every projection
        if (c < 4u)
            #pragma unroll
            for (u32 n = 0u; n < NT; n++)
                if (row0 + 8u * n < rows) parts[slice * stride + (first + row0 + 8u * n) * LORA_RANK + rank] = v[n];
        __syncthreads();
        u32* arrived = reinterpret_cast<u32*>(&slots[0][0][0]);
        if (threadIdx.x == 0u) {
            __threadfence();
            const u32 before = atomicAdd(at, 1u);
            if (before == S - 1u) *at = 0u;
            *arrived = before;
        }
        __syncthreads();
        if (*arrived != S - 1u || c >= 4u) return;
        #pragma unroll
        for (u32 n = 0u; n < NT; n++) {
            if (row0 + 8u * n >= rows) continue;
            const float* from = parts + (first + row0 + 8u * n) * LORA_RANK + rank;
            float sum = __ldcg(from);
            for (u32 i = 1u; i < S; i++) sum += __ldcg(from + i * stride);
            v[n] = sum;
        }
    }
    #pragma unroll
    for (u32 n = 0u; n < NT; n++)
        if (row0 + 8u * n < rows) reinterpret_cast<__half*>(out)[(first + row0 + 8u * n) * LORA_RANK + rank] = __float2half_rn(LORA_SCALE * on[row0 + 8u * n] * v[n]);
}

// lora_in over activations the caller hands as f16, in the RUN order.
template<u32 P, u32 NT, class Units>
__device__ __forceinline__ void lora_in_raw(const __half* a, u32 K, u32 tile, u32 x0, u32 rows, const float* on, u32* out, float* parts, u32 S,
                                            u32 slice, u32* at, float (&slots)[P][NT * 4u][32], Units&& units) {
    static_assert(P >= 4u, "parts 0-3 finish the four fragment elements");
    const u32 lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u, c = threadIdx.x >> 5u, U = K / 64u, part = slice * P + c;
    const __half* row = a + (size_t)(16u * tile + g) * K + 16u * t;
    float acc[NT][4];
    #pragma unroll
    for (u32 n = 0u; n < NT; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    #pragma unroll 1
    for (u32 u = part * U / (P * S); u < (part + 1u) * U / (P * S); u++) {
        uint2 lo[4], hi[4], b[NT][4];
        #pragma unroll
        for (u32 j = 0u; j < 4u; j += 2u) {
            const uint4 l = *reinterpret_cast<const uint4*>(row + 64u * u + 4u * j);
            const uint4 h = *reinterpret_cast<const uint4*>(row + 8u * (size_t)K + 64u * u + 4u * j);
            lo[j] = make_uint2(l.x, l.y); lo[j + 1u] = make_uint2(l.z, l.w);
            hi[j] = make_uint2(h.x, h.y); hi[j + 1u] = make_uint2(h.z, h.w);
        }
        #pragma unroll
        for (u32 n = 0u; n < NT; n++) units(u, n, b[n]);
        #pragma unroll
        for (u32 j = 0u; j < 4u; j++)
            #pragma unroll
            for (u32 n = 0u; n < NT; n++) lora_mma(acc[n], lo[j].x, hi[j].x, lo[j].y, hi[j].y, b[n][j].x, b[n][j].y);
    }
    lora_fold<P, NT>(acc, tile, x0, rows, on, out, parts, S, slice, at, slots);
}
