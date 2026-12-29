// Prefill, the drafter's context (dflash.cuh).
#include "prefill.cuh"
#include "dflash.cuh"

template<u32 N> __device__ __forceinline__ void band_sb(const TileG& a, u32 sb, u32 row0, const u8* __restrict__ xq, const float* __restrict__ xd, float (&c)[N][4]) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    const float* d = xd + (size_t)sb * PT + row0 + 2u * t;
    float s[N][2][4] = {};
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        const uint4 q = a.frag(j);
        const u8* b = xq + ((size_t)(sb * 8u + j) * PT + row0 + g) * 32u + 8u * t;
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            const uint2 v = *reinterpret_cast<const uint2*>(b + n * 256u);
            float r[4];
            mma_s8_float(r, q, v.x, v.y);
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) s[n][j >> 2][i] += r[i];
        }
    }
    #pragma unroll
    for (u32 n = 0u; n < N; n++) {
        const float2 x = *reinterpret_cast<const float2*>(d + 8u * n);
        c[n][0] += x.x * (a.d[0][0] * s[n][0][0] + a.d[0][1] * s[n][1][0]); c[n][1] += x.y * (a.d[0][0] * s[n][0][1] + a.d[0][1] * s[n][1][1]);
        c[n][2] += x.x * (a.d[1][0] * s[n][0][2] + a.d[1][1] * s[n][1][2]); c[n][3] += x.y * (a.d[1][0] * s[n][0][3] + a.d[1][1] * s[n][1][3]);
    }
}
// Grid 32 bands, 128 threads: a warp a 16-row tile by a band, as the dense engine's.
extern "C" __global__ void pf_df_fc(const u8* __restrict__ df_fc, const u8* __restrict__ xq, const float* __restrict__ xd, const u32* __restrict__ cursor, const u32* __restrict__ rows,
                                    float* __restrict__ pdc, u32 request_run_last_prompt_position) {
    const u32 bands = (rows[0] + BAND - 1u) / BAND, tile = blockIdx.x / bands * 4u + (threadIdx.x >> 5), row0 = blockIdx.x % bands * BAND, lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u;
    if (tile >= 128u || cursor[0] + row0 + BAND + DF_RING <= request_run_last_prompt_position) return;
    by_count<NT>((rows[0] - row0 + 7u) / 8u, [&](auto count) {
        constexpr u32 N = decltype(count)::value;
        const u8* p = df_fc + (size_t)tile * 8u * TileG::BYTES;
        TileG a;
        a.load(p, lane);
        float c[N][4] = {};
        #pragma unroll 1
        for (u32 sb = 0u; sb < 8u; sb++) {
            TileG next = a;
            if (sb < 7u) next.load(p + (sb + 1u) * TileG::BYTES, lane);
            band_sb(a, sb, row0, xq, xd, c);
            a = next;
        }
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            float* q = pdc + (size_t)(row0 + n * 8u + 2u * t) * HIDDEN + tile * 16u + g;
            q[0] += c[n][0]; q[HIDDEN] += c[n][1]; q[8] += c[n][2]; q[HIDDEN + 8u] += c[n][3];
        }
    });
}

// Grid 4 ceil(rows / 8), 256 threads.
extern "C" __global__ void pf_df_kv(const float* __restrict__ pdc, u32 tokens, u32 request_last_prompt_position, const u8* __restrict__ df_qkv_proj, const unsigned short* __restrict__ df_k_norm,
                                    const unsigned short* __restrict__ df_context_norm, half* __restrict__ df_k, half* __restrict__ df_v, u32 request_run_last_prompt_position) {
    const u32 r = blockIdx.x / 4u * 8u, p = request_last_prompt_position + 1u - tokens + r;  // the request's bounds
    if (r >= tokens || p + 8u + DF_RING <= request_run_last_prompt_position) return;
    df_qkv_unit(20u + blockIdx.x % 4u, min(8u, tokens - r), p, nullptr, nullptr, nullptr, nullptr, nullptr, df_qkv_proj, nullptr, df_k_norm, pdc + (size_t)r * HIDDEN, df_context_norm, nullptr, nullptr, nullptr, df_k, df_v);
}
