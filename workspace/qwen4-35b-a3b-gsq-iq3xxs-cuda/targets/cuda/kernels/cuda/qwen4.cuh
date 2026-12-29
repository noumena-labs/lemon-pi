// Qwen4-35B-A3B on CUDA: the model's constants, the weight walkers and the order-free reductions every phase shares.
#pragma once
#include "iq_tables.cuh"
#include "planes.cuh"
#include <cuda_fp16.h>
#include <stddef.h>

typedef unsigned int u32;
typedef int i32;
typedef long long i64;
typedef unsigned long long u64;
typedef unsigned char u8;

#ifndef STEP_ROWS
#define STEP_ROWS 8  // a verified step's rows at most
#endif
#define ROWS STEP_ROWS
#define HIDDEN 2048u
#define STREAMS 4u
#define HC_RANK 256u
#define HC_OUT 260u  // the rank's 256 and a gain a stream
#define EXPERTS 256u
#define EXPERTS_USED 8u
#define EXPERT_SLOTS 9u  // the chosen eight and the shared expert
#define EXPERT_WIDTH 512u
#define HIDDEN_BLOCK 32u  // the hidden values a CTA owns where it writes the residual
#define HIDDEN_BLOCKS (HIDDEN / HIDDEN_BLOCK)
#define RMS_EPS 1e-6f

__device__ __forceinline__ u32 c4(const uint4& v, u32 i) { return i == 0u ? v.x : i == 1u ? v.y : i == 2u ? v.z : v.w; }
__device__ __forceinline__ i32 dp4(u32 a, u32 b, i32 c) { return __dp4a((i32)a, (i32)b, c); }
__device__ __forceinline__ float bf16f(unsigned short x) { return __uint_as_float((u32)x << 16); }
// Four BF16 values, widened exactly: the router's weights are the checkpoint's F32 values, every one BF16-exact.
__device__ __forceinline__ float4 bf16x4(uint2 u) {
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}
__device__ __forceinline__ float half_at(const half* p, u32 i) { return __half2float(__ldcs(p + i)); }
__device__ __forceinline__ u32 rev5(u32 l) { return __brev(l) >> 27; }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + __expf(-x)); }

// Fixed-point sums over a grid.
#define FIX 1073741824.0f
#define FIX_SQ 1073741824.0f
#define FIX_PLE 1048576.0f
__device__ __forceinline__ void fix_add(i64* p, float v, float scale) { atomicAdd(reinterpret_cast<u64*>(p), (u64)__float2ll_rn(v * scale));
}
__device__ __forceinline__ float fix_get(i64 v, float scale) { return __ll2float_rn(v) * (1.0f / scale); }
// Such a sum starts from zero, so a launch between its last reader and its next writer clears it.
template<class T> __device__ __forceinline__ void grid_zero(T* p, u32 n) {
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) p[i] = 0;
}
// Every CTA of the launch past this point before any goes on.
__device__ __forceinline__ void grid_barrier(u32* bar, u32 n) {
    __syncthreads();
    if (threadIdx.x == 0u) {
        u32 gen, now;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(gen) : "l"(bar + 1) : "memory");
        __threadfence();
        if (atomicAdd(bar, 1u) == n - 1u) {
            bar[0] = 0u;
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(now) : "l"(bar + 1) : "memory"); } while (now == gen);
        }
    }
    __syncthreads();
}
// The absolute maximum of a 256-value superblock over the grid, as float bits (order-free too): a Q8_K scale.
__device__ __forceinline__ void amax_put(u32* p, float a) { atomicMax(p, __float_as_uint(a)); }

// Activations: ggml's Q8_K contract (`quantize_row_q8_K_ref`), one scale a 256-value superblock.
__device__ __forceinline__ float q8_inv(u32 amax_bits) {  // by value: a subnormal maximum flushes to zero
    const float a = __uint_as_float(amax_bits);
    return a > 0.0f ? 127.0f / a : 0.0f;
}
__device__ __forceinline__ float q8_step(u32 amax_bits) { return __uint_as_float(amax_bits) * (1.0f / 127.0f); }
__device__ __forceinline__ u32 q8_word(const float4& v, float inv) {
    const u32 a = __float_as_uint(v.x * inv + 12582912.0f), b = __float_as_uint(v.y * inv + 12582912.0f);
    const u32 c = __float_as_uint(v.z * inv + 12582912.0f), d = __float_as_uint(v.w * inv + 12582912.0f);
    return (a & 255u) | ((b & 255u) << 8) | ((c & 255u) << 16) | (d << 24);
}

// The formats
#define FMT_IQ3XXS 0u
#define FMT_IQ3S 1u
#define FMT_IQ4XS 2u
#define FMT_IQ1M 3u
#define FMT_IQ2XXS 4u
#define FMT_IQ2XS 5u
#define FMT_IQ2S 6u
