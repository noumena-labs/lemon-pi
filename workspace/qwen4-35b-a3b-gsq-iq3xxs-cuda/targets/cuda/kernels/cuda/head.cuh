// The output projection and its argmax.
#pragma once
#include "tile.cuh"

#define VOCAB 248320u
#define VOCAB_TILES (VOCAB / 16u)
#define DF_DRAFT_ROWS 98304u
#define ADDED_TOKENS_BASE 248044u
#define DF_WIDE_STEPS 64u

// A row's best id in one order-free maximum.
__device__ __forceinline__ u64 rank_key(float v, u32 id) {
    const u32 x = __float_as_uint(v);
    return ((u64)(x ^ ((x >> 31) ? 0xffffffffu : 0x80000000u)) << 32) | (u32)~id;
}
__device__ __forceinline__ u32 rank_id(u64 k) { return ~(u32)k; }

// Persistent grid, 320 threads: a warp walks every (grid x 10)-th 16-row tile of the 248320 x 2048 Q6_K projection.
#define OUT_WARPS_V 10u
__device__ __forceinline__ void vocab_walk(u32 rows, const float* __restrict__ mix, const u32* __restrict__ mix_amax, const u8* __restrict__ output,
                                           u64* __restrict__ best, float* __restrict__ logits) {
    __shared__ ActStage<ROWS, 8u> act;
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    act.load(mix, mix_amax, threadIdx.x, blockDim.x, rows);
    __syncthreads();
    float top[2] = {-INFINITY, -INFINITY};
    u32 id[2] = {0u, 0u};
    #pragma unroll 1
    for (u32 n = blockIdx.x * OUT_WARPS_V + (threadIdx.x >> 5); n < VOCAB_TILES; n += gridDim.x * OUT_WARPS_V) {
        const u8* p = output + (size_t)n * (8u * Tile6::BYTES);
        Tile6 w;
        w.load(p, lane);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (u32 s = 0u; s < 8u; s++) {
            Tile6 next = w;
            if (s < 7u) next.load(p + (s + 1u) * Tile6::BYTES, lane);
            tile_sb(w, act, s, acc);
            w = next;
        }
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            const u32 v = n * 16u + g + 8u * (i >> 1);
            if (acc[i] > top[i & 1u] || (acc[i] == top[i & 1u] && v < id[i & 1u])) { top[i & 1u] = acc[i]; id[i & 1u] = v; }
            if (logits && 2u * t + (i & 1u) < ROWS) logits[(size_t)(2u * t + (i & 1u)) * VOCAB + v] = acc[i];
        }
    }
    #pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        u64 k = rank_key(top[i], id[i]);
        #pragma unroll
        for (u32 x = 4u; x < 32u; x <<= 1) { const u64 y = __shfl_xor_sync(0xffffffffu, k, x); k = y > k ? y : k; }
        if (g == 0u && 2u * t + i < ROWS) atomicMax(best + 2u * t + i, k);
    }
}
