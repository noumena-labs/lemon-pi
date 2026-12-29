// Prefill's expert kernels.
#pragma once
#include "prefill.cuh"
#include "codes.cuh"

#define PN (8u * PT)
#ifndef GN
#define GN 4u  // 8-row tiles a band
#endif
#define GB (8u * GN)
#ifndef GT
#define GT 16u  // tiles (of both matrices) a CTA of gate and up walks
#endif
#ifndef DW
#define DW 8u
#endif
#ifndef DT
#define DT 8u  // steps of DW tiles a CTA of down walks: 128 tiles an expert
#endif

// `run` at the smallest count of 8-row tiles that holds `k`.
template<class R> __device__ __forceinline__ void band_count(u32 k, const R& run) {
    if (k <= 1u) run(Count<1u>{});
    else if (k <= 2u) run(Count<2u>{});
    else if (k <= 3u) run(Count<3u>{});
    else run(Count<GN>{});
}
// A task: n rows of expert e's list from its row `from`, whose outputs are the positions from `at`.
struct Task { u32 e, from, n, at; };
__device__ __forceinline__ Task task_at(const Task* ptask, u32 i) { const uint4 v = *reinterpret_cast<const uint4*>(ptask + i); return {v.x, v.y, v.z, v.w}; }

// A format with a scale a half block multiplies a block as two m16n8k16 products, one a half block.
template<u32 F> __device__ __forceinline__ uint2 operand_of(uint2 b) {
    if constexpr (!Codes<F>::HALF) return b;
    const u32 y = __shfl_xor_sync(0xffffffffu, b.y, 2u);
    return (threadIdx.x & 2u) ? make_uint2(y, b.x) : make_uint2(b.x, y);
}
// A unit against N tiles of eight rows, operand(j, k) tile k's fragment of block j (`operand_of`).
template<u32 F, u32 N, class B> __device__ __forceinline__ void unit_band(const Codes<F>& c, const CodeBook<F>& bk, const B& operand, i32 (&s)[N][4]) {
    #pragma unroll
    for (u32 k = 0u; k < N; k++) { s[k][0] = s[k][1] = s[k][2] = s[k][3] = 0; }
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        const uint4 f = c.frag(bk, j);
        if constexpr (Codes<F>::HALF) {
            const u32 z = __shfl_xor_sync(0xffffffffu, f.z, 2u), w = __shfl_xor_sync(0xffffffffu, f.w, 2u);
            const bool first = (threadIdx.x & 2u) == 0u;
            const u32 a0 = first ? f.x : z, a1 = first ? f.y : w, b0 = first ? z : f.x, b1 = first ? w : f.y;
            const i32 x0 = c.scale(0u, 2u * j), x1 = c.scale(1u, 2u * j), y0 = c.scale(0u, 2u * j + 1u), y1 = c.scale(1u, 2u * j + 1u);
            #pragma unroll
            for (u32 k = 0u; k < N; k++) {
                const uint2 b = operand(j, k);
                i32 r[4], q[4];
                mma_s8_k16(r, a0, a1, b.x);
                mma_s8_k16(q, b0, b1, b.y);
                s[k][0] += x0 * r[0] + y0 * q[0]; s[k][1] += x0 * r[1] + y0 * q[1]; s[k][2] += x1 * r[2] + y1 * q[2]; s[k][3] += x1 * r[3] + y1 * q[3];
            }
        } else {
            #pragma unroll
            for (u32 k = 0u; k < N; k++) block_add(c, f, j, operand(j, k), s[k]);
        }
    }
}

template<u32 F> struct GuStage {
    CodeBook<F> book;
    float4 part[2][8][GN][32];  // [gate, up][superblock]
    float x[8][GN][8];  // the rows' steps
};
template<u32 F, u32 N> __device__ __forceinline__ void gu_unit(const Codes<F>& c, const CodeBook<F>& bk, const uint2 (&q)[8][N], const float (*x)[8], float4* part) {
    const u32 lane = threadIdx.x & 31u, t = lane & 3u;
    i32 s[N][4];
    unit_band<F, N>(c, bk, [&](u32 j, u32 k) { return q[j][k]; }, s);
    const float d0 = c.d[0] * Codes<F>::D, d1 = c.d[1] * Codes<F>::D;
    #pragma unroll
    for (u32 k = 0u; k < N; k++) {
        const float x0 = x[k][2u * t], x1 = x[k][2u * t + 1u];
        part[k * 32u + lane] = make_float4((d0 * x0) * (float)s[k][0], (d0 * x1) * (float)s[k][1], (d1 * x0) * (float)s[k][2], (d1 * x1) * (float)s[k][3]);
    }
}
__device__ __forceinline__ float4 gu_sum(const float4 (&part)[8][GN][32], u32 n) {
    const u32 lane = threadIdx.x & 31u;
    float4 v = part[0][n][lane];
    #pragma unroll
    for (u32 b = 1u; b < 8u; b++) { const float4 p = part[b][n][lane]; v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w; }
    return v;
}
// Mid = silu(gate) up over an expert's list, a warp a superblock.
template<u32 F> __device__ __forceinline__ void expert_gu(const u32* __restrict__ plist, const Task* __restrict__ ptask, const u8* __restrict__ xr, const float* __restrict__ xd,
                                                          const u8* __restrict__ w, half* __restrict__ pmid) {
    typedef Codes<F> C;
    constexpr u32 MATRIX = 8u * C::BYTES;
    const u32 task = blockIdx.x / (32u / GT), first = blockIdx.x % (32u / GT) * GT;
    if (task >= ptask->e) return;
    __shared__ GuStage<F> st;
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, sb = threadIdx.x >> 5;
    const Task job = task_at(ptask, task + 1u);
    const u32 e = job.e, n = job.n;
    const u32* list = plist + (size_t)e * PT + job.from;
    half* out = pmid + (size_t)job.at * EXPERT_WIDTH;
    st.book.stage();
    band_count((n + 7u) >> 3, [&](auto count) {
        constexpr u32 N = decltype(count)::value;
        const u8* p = w + ((size_t)e * 32u + first) * (2u * MATRIX) + sb * C::BYTES;
        C gate, up;
        gate.load(p, lane);
        up.load(p + MATRIX, lane);
        uint2 q[8][N];
        const auto row = [&](u32 i) { return (size_t)(i < n ? list[i] : list[0]); };
        #pragma unroll
        for (u32 k = 0u; k < N; k++) {
            const size_t r = row(8u * k + g);
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) q[j][k] = operand_of<F>(*reinterpret_cast<const uint2*>(xr + r * HIDDEN + sb * 256u + 32u * j + 8u * t));
            if (lane < 8u) st.x[sb][k][lane] = xd[sb * PT + row(8u * k + lane)];
        }
        __syncthreads();  // the codebook
        #pragma unroll 1
        for (u32 i = 0u; i < GT; i++) {
            gu_unit<F, N>(gate, st.book, q, st.x[sb], &st.part[0][sb][0][0]);
            if (i + 1u < GT) gate.load(p + (size_t)(i + 1u) * 2u * MATRIX, lane);
            gu_unit<F, N>(up, st.book, q, st.x[sb], &st.part[1][sb][0][0]);
            if (i + 1u < GT) up.load(p + (size_t)(i + 1u) * 2u * MATRIX + MATRIX, lane);
            __syncthreads();
            if (sb < N) {  // warp k folds tile k of the band
                const float4 v = gu_sum(st.part[0], sb), u = gu_sum(st.part[1], sb);
                const u32 r = 8u * sb + 2u * t;
                half* o = out + (size_t)r * EXPERT_WIDTH + (first + i) * 16u + g;
                if (r < n) { o[0] = __float2half_rn(silu(v.x) * u.x); o[8] = __float2half_rn(silu(v.z) * u.z); }
                if (r + 1u < n) { o[EXPERT_WIDTH] = __float2half_rn(silu(v.y) * u.y); o[EXPERT_WIDTH + 8u] = __float2half_rn(silu(v.w) * u.w); }
            }
            __syncthreads();
        }
    });
}

// Down of an expert: two superblocks in, 2,048 rows out.
template<u32 F> struct DownStage {
    CodeBook<F> book;
    uint2 b[2][8][GN][32];  // [superblock][block][8 rows]
    float2 x[2][GN][4];
};
// Eo = down(mid).
template<u32 F> __device__ __forceinline__ void expert_down(const Task* __restrict__ ptask, const u8* __restrict__ mq, const float* __restrict__ md, const u8* __restrict__ w, half* __restrict__ eo) {
    typedef Codes<F> C;
    constexpr u32 CTAS = 128u / (DT * DW), STEP = 2u * DW * C::BYTES;
    const u32 task = blockIdx.x / CTAS, first = blockIdx.x % CTAS * DT * DW;
    if (task >= ptask->e) return;
    __shared__ DownStage<F> st;
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, wid = threadIdx.x >> 5;
    const Task job = task_at(ptask, task + 1u);
    const u32 n = job.n, at = job.at;
    band_count((n + 7u) >> 3, [&](auto count) {
        constexpr u32 N = decltype(count)::value;
        const u8* p = w + (((size_t)job.e * 128u + first + wid) * 2u) * C::BYTES;
        C a;
        a.load(p, lane);
        st.book.stage();
        for (u32 i = wid; i < 16u * N; i += blockDim.x >> 5) {
            const u32 sb = i / N >> 3, j = i / N & 7u, k = i % N, r = 8u * k + g;
            st.b[sb][j][k][lane] = operand_of<F>(*reinterpret_cast<const uint2*>(mq + (size_t)(at + (r < n ? r : 0u)) * EXPERT_WIDTH + 256u * sb + 32u * j + 8u * t));
        }
        for (u32 i = threadIdx.x; i < 8u * N; i += blockDim.x) {
            const u32 sb = i / (4u * N), k = i / 4u % N, r = 8u * k + 2u * (i & 3u);
            st.x[sb][k][i & 3u] = make_float2(md[(size_t)sb * PN + at + (r < n ? r : 0u)], md[(size_t)sb * PN + at + (r + 1u < n ? r + 1u : 0u)]);
        }
        __syncthreads();
        #pragma unroll 1
        for (u32 i = 0u; i < DT; i++) {
            C b;
            b.load(p + (size_t)i * STEP + C::BYTES, lane);
            float4 v[N];
            const auto add = [&](const C& c, u32 sb) {
                i32 s[N][4];
                unit_band<F, N>(c, st.book, [&](u32 j, u32 k) { return st.b[sb][j][k][lane]; }, s);
                const float d0 = c.d[0] * C::D, d1 = c.d[1] * C::D;
                #pragma unroll
                for (u32 k = 0u; k < N; k++) {
                    const float2 x = st.x[sb][k][t];
                    const float4 y = make_float4((d0 * x.x) * (float)s[k][0], (d0 * x.y) * (float)s[k][1], (d1 * x.x) * (float)s[k][2], (d1 * x.y) * (float)s[k][3]);
                    v[k] = sb ? make_float4(v[k].x + y.x, v[k].y + y.y, v[k].z + y.z, v[k].w + y.w) : y;
                }
            };
            add(a, 0u);
            if (i + 1u < DT) a.load(p + (size_t)(i + 1u) * STEP, lane);
            add(b, 1u);
            half* o = eo + (size_t)at * HIDDEN + (first + DW * i + wid) * 16u + g;
            #pragma unroll
            for (u32 k = 0u; k < N; k++) {
                const u32 r = 8u * k + 2u * t;
                if (r < n) { o[(size_t)r * HIDDEN] = __float2half_rn(v[k].x); o[(size_t)r * HIDDEN + 8u] = __float2half_rn(v[k].z); }
                if (r + 1u < n) { o[(size_t)(r + 1u) * HIDDEN] = __float2half_rn(v[k].y); o[(size_t)(r + 1u) * HIDDEN + 8u] = __float2half_rn(v[k].w); }
            }
        }
    });
}
