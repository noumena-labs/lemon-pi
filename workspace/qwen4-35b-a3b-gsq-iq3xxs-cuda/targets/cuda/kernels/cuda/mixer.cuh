// The hyper-connection mixer's reading half: the bodies of mixer.cu.
#pragma once
#include "dense.cuh"

#define BA_OUT 64u  // GDN: 32 betas, 32 alphas
#define BA_TILES 4u
#define BA_TILE_BYTES 1024u

#if ROWS > 8
#error "the mixer walk holds eight token rows"
#endif

#define UP_PLAIN 0u
#define UP_ROUTER 1u
#define UP_GDN 2u
template<class UP> struct __align__(16) UpShared {
    typename UP::template Act<ROWS, 1u> act;
    float f[ROWS][HC_RANK];
    float am[8][ROWS];  // a warp's largest of each row
    float irms[ROWS][STREAMS];
    float m[ROWS][HIDDEN_BLOCK];
};
// `rows`: the token rows the step verifies, of ROWS.
template<u32 MODE, class UP> __device__ __forceinline__ void hc_up(UpShared<UP>& sh, u32 rows, const i64* __restrict__ lo, const i64* __restrict__ ss, const float* __restrict__ res,
                                                            const float* __restrict__ norm, const u8* __restrict__ up, const u8* __restrict__ columns,
                                                            float* __restrict__ mix, u32* __restrict__ mix_amax, float* __restrict__ gains,
                                                            i64* __restrict__ sums, u32* __restrict__ bar = nullptr) {
    constexpr bool ROUTER = MODE == UP_ROUTER;
    const unsigned short* router = reinterpret_cast<const unsigned short*>(columns);  // BF16, widened before every product
    constexpr bool Q80 = !UP::SUPERBLOCK_STEP;
    auto& act = sh.act;
    auto& f = sh.f;
    auto& am = sh.am;
    auto& irms = sh.irms;
    auto& m = sh.m;
    const u32 th = threadIdx.x, lane = th & 31u, wid = th >> 5, g = lane >> 2, t = lane & 3u, hb = blockIdx.x;
    const bool on = th < 256u;
    // Everything that does not wait for the prologue is requested first.
    UP w;
    if (on) w.load(up + (size_t)(hb * 8u + wid) * UP::BYTES, lane);
    float4 rw[ROUTER ? 8u : 1u];
    if constexpr (ROUTER) {
        #pragma unroll
        for (u32 i = 0u; i < 8u; i++) rw[i] = on ? bf16x4(__ldcs(reinterpret_cast<const uint2*>(router + (size_t)hb * (EXPERTS + 1u) * HIDDEN_BLOCK) + i * EXPERTS + th)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    uint4 ba[2] = {};
    if constexpr (MODE == UP_GDN) {
        if (wid < BA_TILES) {
            const uint4* p = reinterpret_cast<const uint4*>(columns + (hb * BA_TILES + wid) * BA_TILE_BYTES) + lane;
            ba[0] = __ldcs(p); ba[1] = __ldcs(p + 32u);
        }
    }
    const u32 i4 = hb * HIDDEN_BLOCK + (on ? wid : 0u) * 4u + (g & 3u), s0 = g >> 2;
    const float n0 = norm[s0 * HIDDEN + i4], n1 = norm[(s0 + 2u) * HIDDEN + i4];
    float x[4];  // res of streams s0, s0 + 2 at token rows 2 t, 2 t + 1
    #pragma unroll
    for (u32 e = 0u; e < 4u; e++) {
        const u32 r = 2u * t + (e & 1u);
        x[e] = r < rows ? res[(size_t)(r * STREAMS + s0 + (e & 2u)) * HIDDEN + i4] : 0.0f;
    }
    if (bar) grid_barrier(bar, gridDim.x);
    if (th < rows * STREAMS) irms[th / STREAMS][th % STREAMS] = rsqrtf(fix_get(__ldcg(ss + th), FIX_SQ) * (1.0f / HIDDEN) + RMS_EPS);
    __syncthreads();
    const auto low = [&](u32 r, u32 j) {
        float v = 0.0f;
        #pragma unroll
        for (u32 s = 0u; s < STREAMS; s++) v += fix_get(__ldcg(lo + r * HC_LO + s * HC_OUT + j), FIX) * irms[r][s];
        return v * (1.0f / STREAMS);
    };
    if constexpr (Q80 && ROUTER) {  // the FFN mixer's 512 threads, every row at once
        #pragma unroll
        for (u32 k = 0u; k < ROWS; k++) {
            const u32 i = th + k * blockDim.x, r = i >> 8, c = i & 255u;
            if (r < rows) f[r][c] = silu(low(r, c));
        }
    }
    #pragma unroll
    for (u32 r = 0u; r < ROWS; r++) {  // a thread one of the 256, for every row
        if ((Q80 && ROUTER) || r >= rows || !on) break;
        const float v = silu(low(r, th));
        f[r][th] = v;
        if constexpr (!Q80) {
            float a = fabsf(v);
            #pragma unroll
            for (u32 x = 16u; x; x >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, x));
            if (lane == 0u) am[wid][r] = a;
        }
    }
    if (gains && hb == 0u && th < rows * STREAMS) gains[th] = 2.0f * sigmoidf(low(th / STREAMS, HC_RANK + th % STREAMS));
    __syncthreads();
    const auto amax = [&](u32 r) {
        float a = am[0][r];
        #pragma unroll
        for (u32 i = 1u; i < 8u; i++) a = fmaxf(a, am[i][r]);
        return __float_as_uint(a);
    };
    for (u32 i = th; i < rows * 64u; i += blockDim.x) {
        const u32 r = i >> 6, k = i & 63u;
        const float4 v = make_float4(f[r][4u * k], f[r][4u * k + 1u], f[r][4u * k + 2u], f[r][4u * k + 3u]);
        if constexpr (Q80) act.put(r, k, v);
        else act.put(r, k, v, q8_inv(amax(r)));
    }
    if constexpr (!Q80) { if (th < rows) act.dx[0][th] = q8_step(amax(th)); }
    __syncthreads();
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (on) tile_sb(w, act, 0u, u);
    #pragma unroll
    for (u32 e = 0u; e < 2u && on; e++) {
        const u32 r = 2u * t + e;
        if (r < rows) {
            u[e] = x[e] * n0 * irms[r][s0] * sigmoidf(u[e]) + x[2u + e] * n1 * irms[r][s0 + 2u] * sigmoidf(u[2u + e]);
        }
        const float v = 0.25f * (u[e] + __shfl_xor_sync(0xffffffffu, u[e], 16u));
        if (g < 4u && r < rows) {
            mix[r * HIDDEN + i4] = v;
            if constexpr (ROUTER || MODE == UP_GDN) m[r][wid * 4u + g] = v;
        }
        if (mix_amax) {
            float a = fabsf(v);
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4u));
            a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 8u));
            if (g == 0u && r < rows) amax_put(mix_amax + r * 8u + (i4 >> 8), a);
        }
    }
    if constexpr (ROUTER) {
        __syncthreads();
        #pragma unroll
        for (u32 r = 0u; r < ROWS; r++) {
            if (r >= rows || !on) break;
            float v = 0.0f;
            #pragma unroll
            for (u32 i = 0u; i < 8u; i++) v += rw[i].x * m[r][4u * i] + rw[i].y * m[r][4u * i + 1u] + rw[i].z * m[r][4u * i + 2u] + rw[i].w * m[r][4u * i + 3u];
            fix_add(sums + r * (EXPERTS + 1u) + th, v, FIX);
        }
        if (th < HIDDEN_BLOCK) {  // output 256, the shared expert's gate
            const float sw = bf16f(__ldcs(router + (hb * (EXPERTS + 1u) + EXPERTS) * HIDDEN_BLOCK + th));
            #pragma unroll
            for (u32 r = 0u; r < ROWS; r++) {
                if (r >= rows) break;
                float v = sw * m[r][th];
                #pragma unroll
                for (u32 k = 16u; k; k >>= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
                if (th == 0u) fix_add(sums + r * (EXPERTS + 1u) + EXPERTS, v, FIX);
            }
        }
    }
    if constexpr (MODE == UP_GDN) {
        __syncthreads();
        if (wid < BA_TILES) {
            const u32 r = g < rows ? g : 0u;
            float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (u32 k = 0u; k < 2u; k++) {
                const uint2 b = g < rows ? make_uint2(bf16(m[r][16u * k + 2u * t]) | (bf16(m[r][16u * k + 2u * t + 1u]) << 16),
                                                      bf16(m[r][16u * k + 8u + 2u * t]) | (bf16(m[r][16u * k + 9u + 2u * t]) << 16)) : make_uint2(0u, 0u);
                mma_16<true>(c, ba[k], b);
            }
            #pragma unroll
            for (u32 e = 0u; e < 2u; e++) {
                const u32 r2 = 2u * t + e;
                if (r2 >= rows) continue;
                i64* o = sums + r2 * BA_OUT + wid * 16u + g;
                fix_add(o, c[e], FIX);
                fix_add(o + 8, c[2u + e], FIX);
            }
        }
    }
}
// The attention half of a layer clears what the FFN half of the layer before consumed.
typedef ActStage<ROWS, 8u> MixQ8;
static_assert(sizeof(MixQ8) == ROWS * 2208u, "planes.cuh mix_q8");
// Superblock sb of every live row into the image, by the same put as ActStage::load.
__device__ __forceinline__ void mix_image(u32 rows, u32 sb, const float* __restrict__ mix, const u32* __restrict__ mix_amax, MixQ8* __restrict__ q) {
    for (u32 i = threadIdx.x; i < rows * 64u; i += blockDim.x) {  // whole warps: rows * 64 words
        const u32 r = i >> 6, w = sb * 64u + (i & 63u);
        q->put(r, w, __ldcg(reinterpret_cast<const float4*>(mix + (size_t)r * HIDDEN) + w), q8_inv(__ldcg(mix_amax + r * 8u + sb)));
    }
    if (threadIdx.x < rows) q->dx[sb][threadIdx.x] = q8_step(__ldcg(mix_amax + threadIdx.x * 8u + sb));
}
__device__ __forceinline__ void mix_tail(u32 rows, const float* __restrict__ mix, const u32* __restrict__ mix_amax, MixQ8* __restrict__ q,
                                         u32* __restrict__ ticket) {
    __shared__ u32 last;
    const u32 sb = blockIdx.x / (256u / HIDDEN_BLOCK);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        last = atomicAdd(ticket + sb, 1u) == 256u / HIDDEN_BLOCK - 1u;
        if (last) ticket[sb] = 0u;
    }
    __syncthreads();
    if (last) mix_image(rows, sb, mix, mix_amax, q);
}

__device__ __forceinline__ void clear_for_attn(i64* ffn_lo, i64* ffn_ss, i64* router_sum, u32* mid_amax, u32* ffn_amax) {
    grid_zero(ffn_lo, ROWS * HC_LO); grid_zero(ffn_ss, ROWS * STREAMS); grid_zero(router_sum, ROWS * (EXPERTS + 1u));
    grid_zero(mid_amax, ROWS * EXPERT_SLOTS * 2u); grid_zero(ffn_amax, ROWS * 8u);
}
__device__ __forceinline__ void clear_for_ffn(i64* lo, i64* ss, i64* ba_sum, u32* attn_amax, u32* qsa_max) {
    grid_zero(lo, ROWS * HC_LO); grid_zero(ss, ROWS * STREAMS); grid_zero(ba_sum, ROWS * BA_OUT); grid_zero(attn_amax, ROWS * 8u);
    grid_zero(qsa_max, ROWS * 16u);
}

// The FFN half's input as the second phase of the launch whose out-projection wrote the streams (gdn_out, qsa_out).
__device__ __forceinline__ void ffn_up(UpShared<Tile8>& sh, u32 rows, const i64* __restrict__ ffn_lo, const i64* __restrict__ ffn_ss,
                                       const float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_up,
                                       const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                       float* __restrict__ hc_gains, i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss,
                                       i64* __restrict__ ba_sum, u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8,
                                       u32* __restrict__ ffn_ticket, u32* __restrict__ grid_bar) {
    clear_for_ffn(attn_lo, attn_ss, ba_sum, attn_amax, qsa_max);
    hc_up<UP_ROUTER, Tile8>(sh, rows, ffn_lo, ffn_ss, res, hc_ffn_norm, hc_ffn_up, ffn_router, mix, ffn_amax, hc_gains, router_sum, grid_bar);
    mix_tail(rows, mix, ffn_amax, reinterpret_cast<MixQ8*>(mix_q8), ffn_ticket);
}
