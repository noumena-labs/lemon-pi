// What decode (qsa.cuh) and the prompt pass (prefill_kv.cuh, prefill_qsa.cu) share of an attention layer.
#pragma once
#include "hc.cuh"

#define RING 16u
#define KV_HEADS 2u
#define HEAD_DIM 256u
#define IDX_DIM 128u
#define POOL 4u
#define KEPT 512u
#define MASKED (-1e30f)

__device__ __forceinline__ size_t kv_at(u32 block, u32 kv) { return (size_t)(block * KV_HEADS + kv) * 1024u; }
__device__ __forceinline__ size_t kv_step(u32 block, u32 kv) { return (size_t)(block * KV_HEADS + kv) * 8u; }  // floats
__device__ __forceinline__ u32 kv_v_byte(u32 d, u32 n) { return (d >> 4) * 64u + (d & 7u) * 8u + (n >> 1) * 4u + (n & 1u) * 2u + ((d >> 3) & 1u); }
// Two bytes as halves: setting bits makes a byte the half 1024 + byte, and what is too much comes off both at once.
__device__ __forceinline__ u32 value_halves(u32 x) {
    const half2 v = __hsub2(*reinterpret_cast<const half2*>(&x), __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480)));
    return *reinterpret_cast<const u32*>(&v);
}
__device__ __forceinline__ u32 value_g(u32 x) { return value_halves((x & 0x00ff00ffu) | 0x64006400u); }  // two positions of dim g
__device__ __forceinline__ u32 value_g8(u32 x) { return value_halves(((x >> 8) & 0x00ff00ffu) | 0x64006400u); }  // of dim g + 8

__device__ __forceinline__ void mma_s8_add(i32 (&c)[4], const uint4& a, const uint2& b) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// The KEPT best of a row's `visible` blocks, 1024 threads.
__device__ __forceinline__ u32 score_stride(u32 max_seq) { return (max_seq + 127u) / 128u * 32u; }  // blocks, whole words of a bitmap
struct SelectStage {
    u32 hist[2048];
    u32 before[2][32];
    u32 cut, need;  // the score of the last block kept, how many at that score
};
// The exact cut, from two histogram passes over the scores' bits: 2048 bins, then the 16 values of one of them.
__device__ __forceinline__ void find_cut(SelectStage& st, const unsigned short* __restrict__ keys, u32 visible) {
    const u32 th = threadIdx.x, lane = th & 31u, wid = th >> 5;
    if (th == 0u) { st.cut = 0u; st.need = KEPT; }
    #pragma unroll 1
    for (u32 pass = 0u; pass < 2u; pass++) {
        st.hist[th] = 0u;
        st.hist[1024u + th] = 0u;
        __syncthreads();
        const u32 fixed = st.cut;
        u32 zeros = 0u;  // the blocks no head of the row likes
        for (u32 i = 8u * th; i < visible; i += 8u * blockDim.x) {
            const uint4 v = *reinterpret_cast<const uint4*>(keys + i);
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                const u32 k = (c4(v, j >> 1) >> (16u * (j & 1u))) & 0xffffu;
                if (i + j >= visible) continue;
                if (pass == 0u ? k < 16u : fixed == 0u && k == 0u) zeros++;
                else if (pass == 0u || (k >> 4) == (fixed >> 4)) atomicAdd(&st.hist[pass == 0u ? k >> 4 : k & 15u], 1u);
            }
        }
        if (zeros) atomicAdd(&st.hist[0], zeros);
        __syncthreads();
        // The bin from the top where the count reaches `need`: warp totals of 64 bins, then inside one warp's share.
        const u32 b0 = wid * 64u + lane * 2u;
        u32 sum = st.hist[b0] + st.hist[b0 + 1u];
        #pragma unroll
        for (u32 x = 16u; x; x >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, x);
        if (lane == 0u) st.before[0][wid] = sum;
        __syncthreads();
        if (wid == 0u) {
            u32 s = st.before[0][31u - lane];
            #pragma unroll
            for (u32 x = 1u; x < 32u; x <<= 1) { const u32 y = __shfl_up_sync(0xffffffffu, s, x); if (lane >= x) s += y; }
            const u32 n = st.need, l = __ffs(__ballot_sync(0xffffffffu, s >= n)) - 1u;
            const u32 over = l ? __shfl_sync(0xffffffffu, s, l - 1u) : 0u, base = (31u - l) * 64u;
            u32 c = st.hist[base + 63u - 2u * lane], d = st.hist[base + 62u - 2u * lane], z = c + d;  // its 64 bins, the highest first
            #pragma unroll
            for (u32 x = 1u; x < 32u; x <<= 1) { const u32 y = __shfl_up_sync(0xffffffffu, z, x); if (lane >= x) z += y; }
            const u32 k = __ffs(__ballot_sync(0xffffffffu, over + z >= n)) - 1u;
            if (lane == k) {
                const u32 top = over + z - c - d;
                const bool first = top + c >= n;
                st.cut = fixed | ((base + 63u - 2u * k - (first ? 0u : 1u)) << (pass == 0u ? 4u : 0u));
                st.need = n - (first ? top : top + c);
            }
        }
        __syncthreads();
    }
}
// The sum of `n` over the threads before this one; `total` over all.
__device__ __forceinline__ u32 scan_1024(u32 n, u32 (&before)[32], u32& total) {
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    u32 s = n;
    #pragma unroll
    for (u32 x = 1u; x < 32u; x <<= 1) { const u32 y = __shfl_up_sync(0xffffffffu, s, x); if (lane >= x) s += y; }
    if (lane == 31u) before[wid] = s;
    __syncthreads();
    u32 q = before[lane];
    #pragma unroll
    for (u32 x = 1u; x < 32u; x <<= 1) { const u32 y = __shfl_up_sync(0xffffffffu, q, x); if (lane >= x) q += y; }
    total = __shfl_sync(0xffffffffu, q, 31u);
    return s - n + (wid ? __shfl_sync(0xffffffffu, q, wid - 1u) : 0u);
}
// The kept blocks 32 w .. 32 w + 31 as bits, w = th + 1024 i.
__device__ __forceinline__ u32 kept_word(SelectStage& st, const unsigned short* __restrict__ keys, u32 visible, u32 w, u32& tied) {
    const u32 cut = st.cut, need = st.need;
    u32 above = 0u, equal = 0u, total;
    if (32u * w < visible) {
        const u32 valid = visible - 32u * w >= 32u ? 0xffffffffu : (1u << (visible - 32u * w)) - 1u;
        #pragma unroll
        for (u32 j = 0u; j < 32u; j += 8u) {
            const uint4 v = *reinterpret_cast<const uint4*>(keys + 32u * w + j);
            #pragma unroll
            for (u32 i = 0u; i < 8u; i++) {
                const u32 k = (c4(v, i >> 1) >> (16u * (i & 1u))) & 0xffffu;
                above |= (k > cut ? 1u : 0u) << (i + j);
                equal |= (k == cut ? 1u : 0u) << (i + j);
            }
        }
        above &= valid; equal &= valid;
    }
    const u32 n = __popc(equal), at = tied + scan_1024(n, st.before[0], total), room = need > at ? need - at : 0u;
    tied += total;
    if (room < n) {
        #pragma unroll 1
        for (u32 i = n - room; i; i--) equal &= ~(0x80000000u >> __clz(equal));
    }
    return above | equal;
}

// A block's score for a row: the positive parts of its four query heads against the block's pooled key, summed.
__device__ __forceinline__ void score_blocks(const uint4 (&a)[8], const uint2 (&b)[8], half* __restrict__ row0, size_t stride, u32 grp) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) mma_16<false>(c, a[j], b[j]);
    float v[2] = {fmaxf(c[0], 0.0f) + fmaxf(c[1], 0.0f), fmaxf(c[2], 0.0f) + fmaxf(c[3], 0.0f)};
    v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1u);
    v[1] += __shfl_xor_sync(0xffffffffu, v[1], 1u);
    row0[(t >> 1) * stride + grp * 16u + g + 8u * (t & 1u)] = __float2half_rn(v[t & 1u]);
}
