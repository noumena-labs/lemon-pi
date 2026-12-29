// Prefill, the n-gram memory, between layer 0 and layer 1's mixer.
#include "prefill.cuh"
#include "embed.cuh"

// What a launch overwrites, whatever its buffers held (prefill.cu).
//! entry pf_ple_ids
//! The rows' n-gram table rows, by number.
//! produces: pple_idx
//! entry pf_ple_copy
//! The n-gram table's rows.
//! produces: pple_rows
//! entry pf_ple_fetch
//! The table's rows as BF16 pairs.
//! produces: pemb
//! entry pf_ple_dense
//! The n-gram keys and values.
//! produces: y
//! entry pf_ple_gate
//! The n-gram memory's gates.
//! produces: pgate, phist
#define PLE_RING 32u
#define PLE_WIDTH 10240u

// Grid rows, 32 threads: the 16 table rows of each row, by number into `pple_idx`.
extern "C" __global__ void pf_ple_ids(const u32* __restrict__ seq_tok, const u32* __restrict__ cursor, const u32* __restrict__ rows, u32* __restrict__ pple_idx) {
    const u32 h = threadIdx.x, r = blockIdx.x, at = cursor[0] + r;
    if (h >= 16u || r >= rows[0]) return;
    u64 ctx[3];
    ple_ids(seq_tok + at, seq_tok, at, 0u, ctx);
    const u64 two = ctx[0] * PLE_MULT[0] ^ ctx[1] * PLE_MULT[1], three = two ^ ctx[2] * PLE_MULT[2];
    pple_idx[r * 16u + h] = (u32)((h < 8u ? two : three) % PLE_SIZE[h]) + PLE_OFFSET[h];
}

// The rows `pf_ple_ids` named, into `pple_rows`: a word a thread, grid 2 x rows, 272 threads: 8 rows of 34 words a CTA.
extern "C" __global__ void pf_ple_copy(const u32* __restrict__ pple_idx, const u8* __restrict__ ngram_embd, u8* __restrict__ pple_rows) {
    const u32 w = blockIdx.x * blockDim.x + threadIdx.x, i = w / (NGRAM_ROW / 4u);
    if (i >= PT * 16u) return;
    reinterpret_cast<u32*>(pple_rows)[w] = reinterpret_cast<const u32*>(ngram_embd + (size_t)pple_idx[i] * NGRAM_ROW)[w % (NGRAM_ROW / 4u)];
}

// Grid rows, 256 threads: the copied rows as BF16 pairs, 1,024 a row (16 rows of 128 values), four a thread.
extern "C" __global__ void pf_ple_fetch(const u32* __restrict__ rows, const u8* __restrict__ pple_rows, u32* __restrict__ pemb) {
    const u32 r = blockIdx.x;
    if (r >= rows[0]) return;
    const u8* m = pple_rows + (size_t)r * (16u * NGRAM_ROW);
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) {
        const u32 k = 2u * (threadIdx.x + 256u * i);
        pemb[(size_t)r * 1024u + (k >> 1)] = ngram_pair(m, k);
    }
}

// 640 tiles of 16 outputs by 2048, BF16 by BF16.
extern "C" __global__ void pf_ple_dense(const u32* __restrict__ pemb, const u32* __restrict__ rows, const u8* __restrict__ ple_kv, half* __restrict__ y) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, n_rows = rows[0], bands = (n_rows + BAND - 1u) / BAND;
    const u32 tile = blockIdx.x / bands * (blockDim.x >> 5) + (threadIdx.x >> 5), row0 = blockIdx.x % bands * BAND;
    if (tile >= PLE_WIDTH / 16u) return;
    const uint4* w = reinterpret_cast<const uint4*>(ple_kv + (size_t)tile * 65536u) + lane;
    by_count<NT>((n_rows - row0 + 7u) / 8u, [&](auto count) {
        constexpr u32 N = decltype(count)::value;
        const u32* m = pemb + (size_t)(row0 + g) * 1024u + t;
        float c[N][4];
        #pragma unroll
        for (u32 n = 0u; n < N; n++) { c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f; }
        #pragma unroll 1
        for (u32 i = 0u; i < 128u; i += 2u) {
            uint4 a[2];
            uint2 b[2][N];
            #pragma unroll
            for (u32 j = 0u; j < 2u; j++) {
                a[j] = __ldcs(w + (i + j) * 32u);
                #pragma unroll
                for (u32 n = 0u; n < N; n++) { const u32* z = m + (size_t)(8u * n) * 1024u + 8u * (i + j); b[j][n] = make_uint2(z[0], z[4]); }
            }
            #pragma unroll
            for (u32 j = 0u; j < 2u; j++) {
                #pragma unroll
                for (u32 n = 0u; n < N; n++) mma_16<true>(c[n], a[j], b[j][n]);
            }
        }
        half* o = y + (size_t)row0 * PLE_WIDTH + tile * 16u;
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            half* q = o + (size_t)(n * 8u + 2u * t) * PLE_WIDTH + g;
            q[0] = __float2half_rn(c[n][0]); q[PLE_WIDTH] = __float2half_rn(c[n][1]); q[8] = __float2half_rn(c[n][2]); q[PLE_WIDTH + 8u] = __float2half_rn(c[n][3]);
        }
    });
}

// Grid rows + 9 (the last nine stage the history), 512 threads, four hidden values a thread.
extern "C" __global__ void pf_ple_gate(const half* __restrict__ y, const half* __restrict__ pres, const float* __restrict__ pirms, const u32* __restrict__ rows,
                                       const float* __restrict__ ple_norm_key, const float* __restrict__ ple_norm_query,
                                       const u32* __restrict__ cursor, const float* __restrict__ ple_hist, float2* __restrict__ pgate, float* __restrict__ phist) {
    __shared__ float part[16][9];
    const u32 th = threadIdx.x, lane = th & 31u, wid = th >> 5, r = blockIdx.x;
    if (r >= rows[0]) {
        const u32 back = 1u + r - rows[0];
        if (back > 9u || back > cursor[0]) return;
        #pragma unroll
        for (u32 s = 0u; s < STREAMS; s++) {
            const u32 ch = s * HIDDEN + 4u * th;
            *reinterpret_cast<float4*>(phist + (back - 1u) * (STREAMS * HIDDEN) + ch) = *reinterpret_cast<const float4*>(ple_hist + (size_t)((cursor[0] - back) % PLE_RING) * (STREAMS * HIDDEN) + ch);
        }
        return;
    }
    #pragma unroll
    for (u32 s = 0u; s < STREAMS; s++) {
        const float4 k = half4(y + (size_t)r * PLE_WIDTH + s * HIDDEN + 4u * th), q = half4(pres + (((size_t)(th >> 3) * STREAMS + s) * PT + r) * 32u + 4u * (th & 7u));
        const float4 a = *reinterpret_cast<const float4*>(ple_norm_key + s * HIDDEN + 4u * th), b = *reinterpret_cast<const float4*>(ple_norm_query + s * HIDDEN + 4u * th);
        const float sq = warp_sum(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w);
        const float kr = warp_sum(k.x * q.x * a.x * b.x + k.y * q.y * a.y * b.y + k.z * q.z * a.z * b.z + k.w * q.w * a.w * b.w);
        if (lane == 0u) { part[wid][s] = sq; part[wid][4u + s] = kr; }
    }
    const float4 v = half4(y + (size_t)r * PLE_WIDTH + 4u * HIDDEN + 4u * th);
    const float vv = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if (lane == 0u) part[wid][8] = vv;
    __syncthreads();
    if (th >= STREAMS) return;
    const auto sum = [&](u32 c) { float a = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < 16u; i++) a += part[i][c];
        return a; };
    const float x = sum(4u + th) * rsqrtf(sum(th) * (1.0f / HIDDEN) + RMS_EPS) * pirms[r * STREAMS + th] * 0.022097086912079608f;  // / sqrt(2048)
    const float z = sigmoidf(copysignf(sqrtf(fmaxf(fabsf(x), 1e-6f)), x) * (x != 0.0f ? 1.0f : 0.0f));
    pgate[r * STREAMS + th] = make_float2(z, z * rsqrtf(z * z * sum(8u) * (1.0f / HIDDEN) + RMS_EPS));
}

// Res += gated + silu(conv), four taps three positions apart.
extern "C" __global__ void pf_ple_out(const half* __restrict__ y, const float2* __restrict__ pgate, const u32* __restrict__ cursor, const u32* __restrict__ rows,
                                      const float* __restrict__ ple_norm_conv, const unsigned short* __restrict__ ple_conv1d, const float* __restrict__ phist, float* __restrict__ ple_hist,
                                      half* __restrict__ pres, float* __restrict__ pirms) {
    __shared__ float part[16][STREAMS];
    const u32 th = threadIdx.x, lane = th & 31u, r = blockIdx.x, at = cursor[0] + r;
    if (r >= rows[0]) return;
    float4 v[4];
    #pragma unroll
    for (u32 k = 0u; k < 4u; k++) v[k] = r >= 3u * k ? half4(y + (size_t)(r - 3u * k) * PLE_WIDTH + 4u * HIDDEN + 4u * th) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (u32 s = 0u; s < STREAMS; s++) {
        const u32 ch = s * HIDDEN + 4u * th;
        const float4 n = *reinterpret_cast<const float4*>(ple_norm_conv + ch);
        const unsigned short* c = ple_conv1d + ch * 4u;  // BF16 [channel][tap], the last tap the row's own
        const float4 w[4] = {bf4(c), bf4(c + 4), bf4(c + 8), bf4(c + 12)};
        float4 y4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            if (at < 3u * k) continue;  // before the first position: zero
            float4 x;
            if (r >= 3u * k) {
                const float g = pgate[(r - 3u * k) * STREAMS + s].y;
                x = make_float4(v[k].x * n.x * g, v[k].y * n.y * g, v[k].z * n.z * g, v[k].w * n.w * g);
            } else {
                x = *reinterpret_cast<const float4*>(phist + (size_t)(3u * k - r - 1u) * (STREAMS * HIDDEN) + ch);
            }
            const auto tap = [&](const float4& q) { return reinterpret_cast<const float*>(&q)[3u - k]; };
            y4.x += x.x * tap(w[0]); y4.y += x.y * tap(w[1]); y4.z += x.z * tap(w[2]); y4.w += x.w * tap(w[3]);
            if (k == 0u && r + PROMPT_TAIL + 9u >= rows[0]) *reinterpret_cast<float4*>(ple_hist + (size_t)(at % PLE_RING) * (STREAMS * HIDDEN) + ch) = x;
        }
        const float g = pgate[r * STREAMS + s].x;
        half* p = pres + (((size_t)(th >> 3) * STREAMS + s) * PT + r) * 32u + 4u * (th & 7u);
        float4 o = half4(p);
        o.x += v[0].x * g + silu(y4.x); o.y += v[0].y * g + silu(y4.y); o.z += v[0].z * g + silu(y4.z); o.w += v[0].w * g + silu(y4.w);
        put_half4(p, o);
        const float sq = warp_sum(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w);
        if (lane == 0u) part[th >> 5][s] = sq;
    }
    __syncthreads();
    if (th >= STREAMS) return;
    float a = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 16u; i++) a += part[i][th];
    pirms[r * STREAMS + th] = inv_rms(a);
}
