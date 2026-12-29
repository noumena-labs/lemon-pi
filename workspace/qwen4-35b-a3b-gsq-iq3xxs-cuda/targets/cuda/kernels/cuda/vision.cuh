// The image tower
#pragma once
#include "qwen4.cuh"

#define VE 1152u
#define V_HEADS 16u
#define V_DIM 72u
#define V_FF 4352u  // 4,304, filled with zeros to a whole tile
#define V_ROWS 128u  // patches a CTA
#define V_GRID 48u  // the learned positions' side

#define V_WARPS 8u
#define V_OUT (16u * V_WARPS)  // outputs a CTA
// Bytes of a matrix in the slot.
#define V_MAT(out, in) ((size_t)(out) * (in) * 2u)
// A block's slot: the four matrices, then its floats.
#define V_AT_OUT V_MAT(3456u, VE)
#define V_AT_UP (V_AT_OUT + V_MAT(VE, VE))
#define V_AT_DOWN (V_AT_UP + V_MAT(V_FF, VE))
#define V_AT_F (V_AT_DOWN + V_MAT(VE, V_FF))
#define V_F_LN1 0u  // weight, bias
#define V_F_QKV (2u * VE)
#define V_F_OUT (V_F_QKV + 3456u)
#define V_F_LN2 (V_F_OUT + VE)
#define V_F_UP (V_F_LN2 + 2u * VE)
#define V_F_DOWN (V_F_UP + V_FF)
#define V_FLOATS (V_F_DOWN + VE)

// A picture's shape, from its size in pixels (multiples of 32).
struct VShape {
    u32 gh, gw, P, ST, M;
    __device__ __forceinline__ VShape(u32 height, u32 width) : gh(height / 16u), gw(width / 16u), P(gh * gw), ST((gh * gw + 127u) / 128u * 128u), M(gh * gw / 4u) {}
};
// A block's weights as the arena holds them: the four matrices' BF16 halves, then the floats.
#define V_LAYER_HALVES ((3456u + VE + V_FF) * VE + VE * V_FF)
#define V_MERGE_UP_HALVES (4608u * 4608u)
#define V_MERGE_DOWN_HALVES (2048u * 4608u)

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint4& a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16_8(float (&c)[4], u32 a0, u32 a1, u32 b) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ u32 half_pair(float a, float b) { const half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<const u32*>(&h); }
__device__ __forceinline__ float v_gelu(float x) { return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x))); }
// The row and column of patch p: 2 x 2 squares in rows, a square's patches in rows.
__device__ __forceinline__ uint2 v_place(u32 p, u32 grid_w) {
    const u32 sq = p >> 2, w2 = grid_w >> 1;
    return make_uint2((sq / w2) * 2u + ((p >> 1) & 1u), (sq % w2) * 2u + (p & 1u));
}

#define V_PLAIN 0u
#define V_GELU 1u
#define V_QKV 2u
// Y = act(W x + b) for `rows` patches.
template<u32 IN, u32 OUT, u32 MODE> __device__ __forceinline__ void v_dense(const half* __restrict__ x, const u8* __restrict__ w, const float* __restrict__ bias,
                                                                           half* __restrict__ y, u32 rows, u32 grid_w, u32 stride) {
    constexpr u32 Q = 2u, STEPS = IN / (16u * Q), TILES = V_ROWS / 8u;  // Q weight tiles a step
    __shared__ union { uint4 x[2][TILES][2u * Q][8]; half y[V_ROWS][V_OUT]; } st;
    const u32 th = threadIdx.x, lane = th & 31u, wid = th >> 5, g = lane >> 2, t = lane & 3u;
    const u32 tb = (rows + V_ROWS - 1u) / V_ROWS, p0 = (blockIdx.x % tb) * V_ROWS, ob = blockIdx.x / tb, tile = ob * V_WARPS + wid;
    const uint4* wt = reinterpret_cast<const uint4*>(w) + (size_t)tile * (IN / 16u) * 32u + lane;
    const uint4* xs = reinterpret_cast<const uint4*>(x + (size_t)p0 * IN);
    uint4 nx[Q], a[Q];
    const auto fetch = [&](u32 s) {  // a step's columns of the 128 patches
        #pragma unroll
        for (u32 i = 0u; i < Q; i++) {
            const u32 j = th + i * 256u;
            nx[i] = xs[(j / (2u * Q)) * (IN / 8u) + s * 2u * Q + j % (2u * Q)];
        }
    };
    const auto weights = [&](u32 s) {
        #pragma unroll
        for (u32 i = 0u; i < Q; i++) a[i] = wt[(s * Q + i) * 32u];
    };
    const auto stage = [&](u32 b) {
        #pragma unroll
        for (u32 i = 0u; i < Q; i++) {
            const u32 j = th + i * 256u;
            st.x[b][j / (16u * Q)][j % (2u * Q)][(j / (2u * Q)) & 7u] = nx[i];
        }
    };
    float c[TILES][4] = {};
    fetch(0u); weights(0u); stage(0u);
    for (u32 s = 0u; s < STEPS; s++) {
        if (s + 1u < STEPS) fetch(s + 1u);
        __syncthreads();
        const uint4 b[Q] = {a[0], a[1]};
        if (s + 1u < STEPS) { stage((s + 1u) & 1u); weights(s + 1u); }
        const u32* q = reinterpret_cast<const u32*>(st.x[s & 1u]) + lane;
        #pragma unroll
        for (u32 i = 0u; i < Q; i++) {  // every patch tile before the next columns
            #pragma unroll
            for (u32 n = 0u; n < TILES; n++) mma_f16(c[n], b[i], q[(n * 2u * Q + 2u * i) * 32u], q[(n * 2u * Q + 2u * i + 1u) * 32u]);
        }
    }
    __syncthreads();
    const u32 o = tile * 16u + 2u * g;  // this lane's two outputs
    const float b0 = bias[o], b1 = bias[o + 1u];
    #pragma unroll
    for (u32 n = 0u; n < TILES; n++) {
        #pragma unroll
        for (u32 e = 0u; e < 2u; e++) {
            const u32 r = n * 8u + 2u * t + e;
            float u = c[n][e] + b0, v = c[n][2u + e] + b1;
            if constexpr (MODE == V_GELU) { u = v_gelu(u); v = v_gelu(v); }
            if constexpr (MODE == V_QKV) {
                if (ob < 18u) {
                    const u32 d = (o >> 1) % 36u;
                    const uint2 at = v_place(p0 + r, grid_w);
                    float sn, cs;
                    sincosf((float)(d < 18u ? at.x : at.y) * __expf((float)(d % 18u) * -0.5116855762f), &sn, &cs);  // ln(1e4) / 18
                    const float k = u * cs - v * sn;
                    v = v * cs + u * sn;
                    u = k;
                }
            }
            reinterpret_cast<u32*>(st.y[r])[(wid * 16u + 2u * g) >> 1] = half_pair(u, v);
        }
    }
    __syncthreads();
    for (u32 i = th; i < V_ROWS * V_OUT / 8u; i += 256u) {
        if constexpr (MODE == V_QKV) {
            const u32 e8 = i & 15u, r = i >> 4, u8_ = ob * 16u + e8;  // eight outputs of a patch; a head is nine such
            if (ob < 18u) {
                reinterpret_cast<uint4*>(y)[((size_t)(u8_ / 9u) * stride + p0 + r) * 9u + u8_ % 9u] = reinterpret_cast<const uint4*>(st.y[r])[e8];
            } else {  // eight patches of one output
                const u32 d = i & 127u, r8 = (i >> 7) * 8u, u = ob * V_OUT + d;
                half h[8];
                #pragma unroll
                for (u32 j = 0u; j < 8u; j++) h[j] = st.y[r8 + j][d];
                reinterpret_cast<uint4*>(y)[(((size_t)(u / V_DIM) * stride + ((p0 + r8) & ~15u)) * V_DIM + (u % V_DIM) * 16u + ((p0 + r8) & 15u)) / 8u] = *reinterpret_cast<const uint4*>(h);
            }
        } else {
            reinterpret_cast<uint4*>(y)[(size_t)(p0 + (i >> 4)) * (OUT / 8u) + ob * 16u + (i & 15u)] = reinterpret_cast<const uint4*>(st.y[i >> 4])[i & 15u];
        }
    }
}
