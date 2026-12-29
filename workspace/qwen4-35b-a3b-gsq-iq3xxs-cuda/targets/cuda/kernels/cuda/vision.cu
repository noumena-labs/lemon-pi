// The image tower's entries (vision.cuh).
#include "vision.cuh"

// One block of the tower from host memory into the slot.
__device__ __forceinline__ void v_load(const u8* __restrict__ src, u8* __restrict__ v_slot, u32 halves, u32 floats) {
    const uint4* s = reinterpret_cast<const uint4*>(src);
    uint4* d = reinterpret_cast<uint4*>(v_slot);
    const u32 nh = halves / 8u, n = nh + (floats + 3u) / 4u;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint4 v = __ldcs(s + i);
        if (i < nh) {
            const auto two = [](u32 w) { return half_pair(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u)); };
            v = make_uint4(two(v.x), two(v.y), two(v.z), two(v.w));
        }
        d[i] = v;
    }
}

//! entry v_load_layer
//! A block of the tower into the slot. Grid 512.
extern "C" __global__ void v_load_layer(const u8* __restrict__ v_layer, u8* __restrict__ v_slot) { v_load(v_layer, v_slot, V_LAYER_HALVES, V_FLOATS); }
extern "C" __global__ void v_load_merge_up(const u8* __restrict__ v_merge_up_w, u8* __restrict__ v_slot) { v_load(v_merge_up_w, v_slot, V_MERGE_UP_HALVES, 4608u); }
extern "C" __global__ void v_load_merge_down(const u8* __restrict__ v_merge_down_w, u8* __restrict__ v_slot) { v_load(v_merge_down_w, v_slot, V_MERGE_DOWN_HALVES, 2048u); }

// The patches' product into the slot.
extern "C" __global__ void v_load_patch(const float* __restrict__ v_patch_w, u8* __restrict__ v_slot) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < VE * 768u) {
        const u32 j = i & 7u, lane = (i >> 3) & 31u, k16 = (i >> 8) % 48u, tile = (i >> 8) / 48u, g = lane >> 2, t = lane & 3u;
        const u32 row = tile * 16u + 2u * g + ((j >> 1) & 1u), col = k16 * 16u + (j >> 2) * 8u + 2u * t + (j & 1u);
        reinterpret_cast<half*>(v_slot)[i] = __float2half_rn(v_patch_w[row * 768u + col] + v_patch_w[VE * 768u + row * 768u + col]);
    } else if (i < VE * 768u + VE) {
        reinterpret_cast<float*>(v_slot + V_MAT(VE, 768u))[i - VE * 768u] = v_patch_w[2u * VE * 768u + i - VE * 768u];
    }
}

// The picture as the patches' product reads it.
extern "C" __global__ void v_pixels(const u8* __restrict__ image_pixels, u32 request_image_height, u32 request_image_width, half* __restrict__ v_px) {
    const VShape v(request_image_height, request_image_width);
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x, p = i / 96u, e = (i % 96u) * 8u, c = e >> 8, y = (e >> 4) & 15u, x0 = e & 15u;
    if (p >= v.ST) return;
    u32 w[4] = {0u, 0u, 0u, 0u};
    if (p < v.P) {
        const uint2 at = v_place(p, v.gw);
        const u8* row = image_pixels + ((size_t)(at.x * 16u + y) * request_image_width + at.y * 16u + x0) * 3u + c;
        #pragma unroll
        for (u32 j = 0u; j < 4u; j++) w[j] = half_pair(row[6u * j] * (2.0f / 255.0f) - 1.0f, row[6u * j + 3u] * (2.0f / 255.0f) - 1.0f);
    }
    reinterpret_cast<uint4*>(v_px)[i] = make_uint4(w[0], w[1], w[2], w[3]);
}

// X += y (the block before), then its layer norm as halves.
__device__ __forceinline__ void v_norm(const half* __restrict__ y, const float* __restrict__ pos, const float* __restrict__ ln, float* __restrict__ x, half* __restrict__ xn, u32 rows,
                                       u32 grid_h, u32 grid_w) {
    const u32 lane = threadIdx.x & 31u, p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= rows) return;
    float v[36], sum = 0.0f, sq = 0.0f;
    u32 i0[4] = {};
    float f[4] = {};
    if (pos) {
        const uint2 at = v_place(p, grid_w);
        const float a = grid_h > 1u ? at.x * (float)(V_GRID - 1u) / (float)(grid_h - 1u) : 0.0f, b = grid_w > 1u ? at.y * (float)(V_GRID - 1u) / (float)(grid_w - 1u) : 0.0f;
        const u32 r = min((u32)a, V_GRID - 1u), c = min((u32)b, V_GRID - 1u), r1 = min(r + 1u, V_GRID - 1u), c1 = min(c + 1u, V_GRID - 1u);
        const float u = a - r, w = b - c;
        i0[0] = r * V_GRID + c; i0[1] = r * V_GRID + c1; i0[2] = r1 * V_GRID + c; i0[3] = r1 * V_GRID + c1;
        f[0] = (1.0f - u) * (1.0f - w); f[1] = (1.0f - u) * w; f[2] = u * (1.0f - w); f[3] = u * w;
    }
    #pragma unroll
    for (u32 i = 0u; i < 9u; i++) {  // four neighbours a lane, nine times
        const u32 e = (i * 32u + lane) * 4u;
        const uint2 h = *reinterpret_cast<const uint2*>(y + (size_t)p * VE + e);
        const half2 h0 = *reinterpret_cast<const half2*>(&h.x), h1 = *reinterpret_cast<const half2*>(&h.y);
        float4 a = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
        if (pos) {
            #pragma unroll
            for (u32 j = 0u; j < 4u; j++) {
                const float4 q = *reinterpret_cast<const float4*>(pos + (size_t)i0[j] * VE + e);
                a.x += f[j] * q.x; a.y += f[j] * q.y; a.z += f[j] * q.z; a.w += f[j] * q.w;
            }
        } else {
            const float4 q = *reinterpret_cast<const float4*>(x + (size_t)p * VE + e);
            a.x += q.x; a.y += q.y; a.z += q.z; a.w += q.w;
        }
        *reinterpret_cast<float4*>(x + (size_t)p * VE + e) = a;
        v[4u * i] = a.x; v[4u * i + 1u] = a.y; v[4u * i + 2u] = a.z; v[4u * i + 3u] = a.w;
        sum += a.x + a.y + a.z + a.w;
    }
    #pragma unroll
    for (u32 k = 16u; k; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
    const float mean = sum * (1.0f / VE);
    #pragma unroll
    for (u32 i = 0u; i < 36u; i++) { v[i] -= mean; sq += v[i] * v[i]; }
    #pragma unroll
    for (u32 k = 16u; k; k >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, k);
    const float inv = rsqrtf(sq * (1.0f / VE) + 1e-6f);
    #pragma unroll
    for (u32 i = 0u; i < 9u; i++) {
        const u32 e = (i * 32u + lane) * 4u;
        const float4 w = *reinterpret_cast<const float4*>(ln + e), b = *reinterpret_cast<const float4*>(ln + VE + e);
        *reinterpret_cast<uint2*>(xn + (size_t)p * VE + e) = make_uint2(half_pair(v[4u * i] * inv * w.x + b.x, v[4u * i + 1u] * inv * w.y + b.y),
                                                                         half_pair(v[4u * i + 2u] * inv * w.z + b.z, v[4u * i + 3u] * inv * w.w + b.w));
    }
}
#define SLOT_F(at) (reinterpret_cast<const float*>(v_slot + V_AT_F) + (at))

#define V_SHAPE const VShape v(request_image_height, request_image_width)
// The patches' product plus the learned position, bilinear over the 48 x 48 table, into x.
extern "C" __global__ void v_first(half* __restrict__ v_y, const float* __restrict__ v_pos, float* __restrict__ v_x, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    const u32 lane = threadIdx.x & 31u, p = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (p >= v.P) return;
    const uint2 at = v_place(p, v.gw);
    const float a = v.gh > 1u ? at.x * (float)(V_GRID - 1u) / (float)(v.gh - 1u) : 0.0f, b = v.gw > 1u ? at.y * (float)(V_GRID - 1u) / (float)(v.gw - 1u) : 0.0f;
    const u32 r = min((u32)a, V_GRID - 1u), c = min((u32)b, V_GRID - 1u), r1 = min(r + 1u, V_GRID - 1u), c1 = min(c + 1u, V_GRID - 1u);
    const float u = a - r, w = b - c;
    const u32 i0[4] = {r * V_GRID + c, r * V_GRID + c1, r1 * V_GRID + c, r1 * V_GRID + c1};
    const float f[4] = {(1.0f - u) * (1.0f - w), (1.0f - u) * w, u * (1.0f - w), u * w};
    #pragma unroll
    for (u32 i = 0u; i < 9u; i++) {
        const u32 e = (i * 32u + lane) * 4u;
        uint2* yp = reinterpret_cast<uint2*>(v_y + (size_t)p * VE + e);
        const uint2 h = *yp;
        const half2 h0 = *reinterpret_cast<const half2*>(&h.x), h1 = *reinterpret_cast<const half2*>(&h.y);
        float4 o = make_float4(__low2float(h0), __high2float(h0), __low2float(h1), __high2float(h1));
        #pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            const float4 q = *reinterpret_cast<const float4*>(v_pos + (size_t)i0[j] * VE + e);
            o.x += f[j] * q.x; o.y += f[j] * q.y; o.z += f[j] * q.z; o.w += f[j] * q.w;
        }
        *reinterpret_cast<float4*>(v_x + (size_t)p * VE + e) = o;
        *yp = make_uint2(0u, 0u);
    }
}
extern "C" __global__ void v_norm1(const half* __restrict__ v_y, const u8* __restrict__ v_slot, float* __restrict__ v_x, half* __restrict__ v_xn, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_norm(v_y, nullptr, SLOT_F(V_F_LN1), v_x, v_xn, v.P, 0u, 0u);
}
extern "C" __global__ void v_norm2(const half* __restrict__ v_y, const u8* __restrict__ v_slot, float* __restrict__ v_x, half* __restrict__ v_xn, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_norm(v_y, nullptr, SLOT_F(V_F_LN2), v_x, v_xn, v.P, 0u, 0u);
}
extern "C" __global__ void v_norm_last(const half* __restrict__ v_y, const float* __restrict__ v_post_ln, float* __restrict__ v_x, half* __restrict__ v_xn, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_norm(v_y, nullptr, v_post_ln, v_x, v_xn, v.P, 0u, 0u);
}

extern "C" __global__ void v_qkv(const half* __restrict__ v_xn, const u8* __restrict__ v_slot, half* __restrict__ v_qkv_out, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_dense<VE, 3456u, V_QKV>(v_xn, v_slot, SLOT_F(V_F_QKV), v_qkv_out, v.P, v.gw, v.ST);
}
extern "C" __global__ void v_out(const half* __restrict__ v_a, const u8* __restrict__ v_slot, half* __restrict__ v_y, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_dense<VE, VE, V_PLAIN>(v_a, v_slot + V_AT_OUT, SLOT_F(V_F_OUT), v_y, v.P, 0u, 0u);
}
extern "C" __global__ void v_up(const half* __restrict__ v_xn, const u8* __restrict__ v_slot, half* __restrict__ v_ff, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_dense<VE, V_FF, V_GELU>(v_xn, v_slot + V_AT_UP, SLOT_F(V_F_UP), v_ff, v.P, 0u, 0u);
}
extern "C" __global__ void v_down(const half* __restrict__ v_ff, const u8* __restrict__ v_slot, half* __restrict__ v_y, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_dense<V_FF, VE, V_PLAIN>(v_ff, v_slot + V_AT_DOWN, SLOT_F(V_F_DOWN), v_y, v.P, 0u, 0u);
}

// Attention, every patch to every patch: CTA (head, 128 queries) walks all keys 64 at a time, a warp 16 queries.
#define V_KEYS 64u
extern "C" __global__ void v_attn(const half* __restrict__ v_qkv_out, half* __restrict__ v_a, u32 request_image_height, u32 request_image_width) {
    const VShape shape(request_image_height, request_image_width);
    const u32 rows = shape.P, stride = shape.ST;
    __shared__ union { struct { uint4 k[V_KEYS / 8u][9][8], v[V_KEYS / 16u][9][2][8]; } s[2]; half y[V_ROWS][V_DIM]; } st;
    const u32 th = threadIdx.x, lane = th & 31u, wid = th >> 5, g = lane >> 2, t = lane & 3u;
    const u32 tb = (rows + V_ROWS - 1u) / V_ROWS, p0 = (blockIdx.x % tb) * V_ROWS, head = blockIdx.x / tb, steps = (rows + V_KEYS - 1u) / V_KEYS;
    const half *q = v_qkv_out + ((size_t)head * stride + p0 + wid * 16u) * V_DIM, *k = v_qkv_out + (size_t)(V_HEADS + head) * stride * V_DIM, *v = k + (size_t)V_HEADS * stride * V_DIM;
    uint4 a[4];
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        const auto at = [&](u32 r, u32 d) { return *reinterpret_cast<const u32*>(q + (g + r) * V_DIM + i * 16u + d + 2u * t); };
        a[i] = make_uint4(at(0u, 0u), at(8u, 0u), at(0u, 8u), at(8u, 8u));
    }
    const u32 a8[2] = {*reinterpret_cast<const u32*>(q + g * V_DIM + 64u + 2u * t), *reinterpret_cast<const u32*>(q + (g + 8u) * V_DIM + 64u + 2u * t)};
    constexpr u32 V16 = V_KEYS * V_DIM / 8u, N16 = (2u * V16 + 255u) / 256u;  // 16-byte pieces of the keys, then as many of the values
    uint4 nx[N16];
    const auto fetch = [&](u32 s) {
        #pragma unroll
        for (u32 i = 0u; i < N16; i++) {
            const u32 j = th + i * 256u;
            if (j < 2u * V16) nx[i] = reinterpret_cast<const uint4*>(j < V16 ? k : v)[(size_t)s * V16 + (j < V16 ? j : j - V16)];
        }
    };
    const auto stage = [&](u32 b) {
        #pragma unroll
        for (u32 i = 0u; i < N16; i++) { const u32 j = th + i * 256u;
            if (j < V16) st.s[b].k[j / 72u][j % 9u][(j / 9u) & 7u] = nx[i];
            else if (j < 2u * V16) { const u32 d = (j - V16) % 144u; st.s[b].v[(j - V16) / 144u][d >> 4][d & 1u][(d >> 1) & 7u] = nx[i]; }
        }
    };
    float c[9][4] = {}, top[2] = {-1e30f, -1e30f}, sum[2] = {0.0f, 0.0f};
    fetch(0u); stage(0u);
    for (u32 s = 0u; s < steps; s++) {
        if (s + 1u < steps) fetch(s + 1u);
        __syncthreads();
        if (s + 1u < steps) stage((s + 1u) & 1u);
        const auto& S = st.s[s & 1u];
        float e[V_KEYS / 8u][4] = {}, m[2] = {top[0], top[1]};
        const u32* b = reinterpret_cast<const u32*>(S.k) + lane;
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            #pragma unroll
            for (u32 n = 0u; n < V_KEYS / 8u; n++) mma_f16(e[n], a[i], b[n * 288u + i * 64u], b[n * 288u + i * 64u + 32u]);
        }
        #pragma unroll
        for (u32 n = 0u; n < V_KEYS / 8u; n++) {
            mma_f16_8(e[n], a8[0], a8[1], b[n * 288u + 256u]);
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                e[n][i] = s * V_KEYS + n * 8u + 2u * t + (i & 1u) < rows ? e[n][i] * 0.11785113f : -1e30f;
                m[i >> 1] = fmaxf(m[i >> 1], e[n][i]);
            }
        }
        #pragma unroll
        for (u32 r = 0u; r < 2u; r++) {
            m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 1u));
            m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffffu, m[r], 2u));
            const float f = __expf(top[r] - m[r]);
            sum[r] *= f;
            #pragma unroll
            for (u32 n = 0u; n < 9u; n++) { c[n][2u * r] *= f; c[n][2u * r + 1u] *= f; }
            top[r] = m[r];
        }
        #pragma unroll
        for (u32 j = 0u; j < V_KEYS / 16u; j++) {
            #pragma unroll
            for (u32 n = 2u * j; n < 2u * j + 2u; n++) {
                #pragma unroll
                for (u32 i = 0u; i < 4u; i++) { e[n][i] = __expf(e[n][i] - top[i >> 1]); sum[i >> 1] += e[n][i]; }
            }
            const uint4 w = make_uint4(half_pair(e[2u * j][0], e[2u * j][1]), half_pair(e[2u * j][2], e[2u * j][3]), half_pair(e[2u * j + 1u][0], e[2u * j + 1u][1]),
                                       half_pair(e[2u * j + 1u][2], e[2u * j + 1u][3]));
            #pragma unroll
            for (u32 n = 0u; n < 9u; n++) { const u32* b = reinterpret_cast<const u32*>(S.v[j][n]) + lane; mma_f16(c[n], w, b[0], b[32]); }
        }
    }
    __syncthreads();
    #pragma unroll
    for (u32 r = 0u; r < 2u; r++) {
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 1u);
        sum[r] += __shfl_xor_sync(0xffffffffu, sum[r], 2u);
        const float f = 1.0f / sum[r];
        #pragma unroll
        for (u32 n = 0u; n < 9u; n++) reinterpret_cast<u32*>(st.y[wid * 16u + g + 8u * r])[n * 4u + t] = half_pair(c[n][2u * r] * f, c[n][2u * r + 1u] * f);
    }
    __syncthreads();
    for (u32 i = th; i < V_ROWS * 9u; i += 256u) reinterpret_cast<uint4*>(v_a + (size_t)(p0 + i / 9u) * VE + head * V_DIM)[i % 9u] = reinterpret_cast<const uint4*>(st.y[i / 9u])[i % 9u];
}

// The patches' own product, and the two of the merger, which sees four patches as one row of 4,608.
extern "C" __global__ void v_patch(const half* __restrict__ v_px, const u8* __restrict__ v_slot, half* __restrict__ v_y, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_dense<768u, VE, V_PLAIN>(v_px, v_slot, reinterpret_cast<const float*>(v_slot + V_MAT(VE, 768u)), v_y, v.P, 0u, 0u);
}
extern "C" __global__ void v_merge_up(const half* __restrict__ v_xn, const u8* __restrict__ v_slot, half* __restrict__ v_ff, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_dense<4608u, 4608u, V_GELU>(v_xn, v_slot, reinterpret_cast<const float*>(v_slot + V_MAT(4608u, 4608u)), v_ff, v.M, 0u, 0u);
}
extern "C" __global__ void v_merge_down(const half* __restrict__ v_ff, const u8* __restrict__ v_slot, half* __restrict__ image_output, u32 request_image_height, u32 request_image_width) {
    V_SHAPE;
    v_dense<4608u, 2048u, V_PLAIN>(v_ff, v_slot, reinterpret_cast<const float*>(v_slot + V_MAT(2048u, 4608u)), image_output, v.M, 0u, 0u);
}
