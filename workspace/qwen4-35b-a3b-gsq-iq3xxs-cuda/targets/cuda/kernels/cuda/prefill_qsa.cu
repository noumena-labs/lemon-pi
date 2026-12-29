// Prefill, an attention layer between its dense projections.
#include "prefill_kv.cuh"

// What a launch overwrites, whatever its buffers held (prefill.cu).
//! entry pf_mix_attn
//! The mix quantized; the indexer's keys and queries.
//! produces: xq, xs, xd, pidx
//! entry pf_qkv
//! An attention layer's queries, keys and values, normalized and turned, into its caches.
//! produces: paq, paq_d, piq
//! entry pf_qsa_score
//! The blocks' scores.
//! produces: pscore
//! entry pf_qsa_score_1
//! The blocks' scores, of rows 2048 on.
//! produces: pscore
//! entry pf_qsa_select
//! The rows' kept blocks (the later launches add theirs).
//! produces: pkeep
//! entry pf_attn
//! The heads' output, gated and quantized.
//! produces: xq, xs, xd

__device__ __forceinline__ u32 keep_stride(u32 max_seq) { return (max_seq + 127u) / 128u; }

// Grid 2 rows + 40 ceil(rows / 32) + 1, 128 threads.
extern "C" __global__ void pf_mix_attn(const half* __restrict__ pmix, const u32* __restrict__ cursor, const u32* __restrict__ rows, const u8* __restrict__ indexer_kq,
                                       const float* __restrict__ idx_raw, u8* __restrict__ xq, half* __restrict__ xs, float* __restrict__ xd, float* __restrict__ pidx) {
    mix_attn_kernel(pmix, cursor, rows, indexer_kq, xq, xs, xd, idx_raw, pidx);  // Q8_K: attn_q is a K-quant or IQ4_XS
}
// Grid ceil((22 rows + 3 (ceil(rows / 4) + 1) + 3) / 4), 128 threads.
extern "C" __global__ void pf_qkv(const half* __restrict__ y, const float* __restrict__ pidx, const float2* __restrict__ prope, const u32* __restrict__ cursor, const u32* __restrict__ rows,
                                  const float* __restrict__ attn_q_norm, const float* __restrict__ attn_k_norm, const float* __restrict__ indexer_q_norm,
                                  const float* __restrict__ indexer_k_norm, u8* __restrict__ paq, float* __restrict__ paq_d, u8* __restrict__ kv_k, u8* __restrict__ kv_v, float* __restrict__ kv_d,
                                  float* __restrict__ idx_raw, half* __restrict__ idx_pool, half* __restrict__ piq) {
    qkv_kernel(y, pidx, prope, cursor, rows, attn_q_norm, attn_k_norm, indexer_q_norm, indexer_k_norm, paq, paq_d, kv_k, kv_v, kv_d, idx_raw, idx_pool, piq);
}

// Every complete block's score for every row (kv.cuh `score_blocks`).
#define SCORE_PAIRS 16u
#define SLICE 2048u
template <u32 S> __device__ __forceinline__ void qsa_score(const half* __restrict__ piq, const half* __restrict__ idx_pool, const u32* __restrict__ cursor, const u32* __restrict__ rows, u32 max_seq, half* __restrict__ pscore) {
    __shared__ uint2 q[SCORE_PAIRS][256];
    const u32 th = threadIdx.x, lane = th & 31u, at = cursor[0], n = min(rows[0], (S + 1u) * SLICE), pairs = (n + 1u) / 2u;
    if (n <= S * SLICE || (at + n) / 4u <= KEPT) return;
    // A row selects once more than KEPT blocks are complete at it.
    const u32 first = max(S * SLICE / (2u * SCORE_PAIRS), at + 1u >= 4u * (KEPT + 1u) ? 0u : (4u * (KEPT + 1u) - 1u - at) / (2u * SCORE_PAIRS)), slabs = (pairs + SCORE_PAIRS - 1u) / SCORE_PAIRS - first, parts = gridDim.x / slabs;
    if (blockIdx.x >= slabs * parts) return;
    const u32 p0 = (first + blockIdx.x % slabs) * SCORE_PAIRS, blocks = (at + min(n, 2u * (p0 + SCORE_PAIRS))) / 4u, mine = min(SCORE_PAIRS, pairs - p0);
    #pragma unroll
    for (u32 p = 0u; p < SCORE_PAIRS; p++) if (p < mine) q[p][th] = reinterpret_cast<const uint2*>(piq)[(size_t)(p0 + p) * 256u + th];
    __syncthreads();
    #pragma unroll 1
    for (u32 grp = blockIdx.x / slabs * 8u + (th >> 5); grp < (blocks + 15u) / 16u; grp += 8u * parts) {
        const uint4* k = reinterpret_cast<const uint4*>(idx_pool) + (size_t)grp * 256u + lane;
        uint4 a[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) a[j] = k[32u * j];
        #pragma unroll 2
        for (u32 p = 0u; p < mine; p++) {
            uint2 b[8];
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) b[j] = q[p][32u * j + lane];
            score_blocks(a, b, pscore + (2u * (p0 + p) - S * SLICE) * (size_t)score_stride(max_seq), score_stride(max_seq), grp);
        }
    }
}

extern "C" __global__ void pf_qsa_score(const half* __restrict__ piq, const half* __restrict__ idx_pool, const u32* __restrict__ cursor, const u32* __restrict__ rows, u32 max_seq, half* __restrict__ pscore) { qsa_score<0u>(piq, idx_pool, cursor, rows, max_seq, pscore); }
extern "C" __global__ void pf_qsa_score_1(const half* __restrict__ piq, const half* __restrict__ idx_pool, const u32* __restrict__ cursor, const u32* __restrict__ rows, u32 max_seq, half* __restrict__ pscore) { qsa_score<1u>(piq, idx_pool, cursor, rows, max_seq, pscore); }

// A row's kept blocks as a bitmap: the KEPT best of those complete at it and its tail.
template <u32 S> __device__ __forceinline__ void qsa_select(const half* __restrict__ pscore, const u32* __restrict__ cursor, const u32* __restrict__ rows, u32 max_seq, u32* __restrict__ pkeep) {
    __shared__ SelectStage st;
    const u32 th = threadIdx.x, r = S * SLICE + blockIdx.x, seen = cursor[0] + r + 1u, visible = seen / 4u, words = keep_stride(max_seq);
    if (r >= rows[0] || (cursor[0] + rows[0]) / 4u <= KEPT) return;
    u32* out = pkeep + (size_t)r * words;
    const bool all = visible <= KEPT;  // the positions after the row are masked by themselves
    const unsigned short* keys = reinterpret_cast<const unsigned short*>(pscore) + (size_t)blockIdx.x * score_stride(max_seq);
    if (!all) find_cut(st, keys, visible);
    u32 tied = 0u;
    #pragma unroll 1
    for (u32 w = th; w - th < words; w += 1024u) {
        const u32 b = all ? 0xffffffffu : kept_word(st, keys, visible, w, tied) | (w == (visible >> 5) && (seen & 3u) ? 1u << (visible & 31u) : 0u);
        if (w < words) out[w] = b;
        __syncthreads();  // before the next word's scan
    }
}
extern "C" __global__ void pf_qsa_select(const half* __restrict__ pscore, const u32* __restrict__ cursor, const u32* __restrict__ rows, u32 max_seq, u32* __restrict__ pkeep) { qsa_select<0u>(pscore, cursor, rows, max_seq, pkeep); }
extern "C" __global__ void pf_qsa_select_1(const half* __restrict__ pscore, const u32* __restrict__ cursor, const u32* __restrict__ rows, u32 max_seq, u32* __restrict__ pkeep) { qsa_select<1u>(pscore, cursor, rows, max_seq, pkeep); }

// The last layer, its caches written.
extern "C" __global__ void pf_tail(u32 tokens, u32 request_last_prompt_position, u32 request_run_last_prompt_position, u32* __restrict__ rows, u32* __restrict__ cursor, half* __restrict__ pres,
                                   float* __restrict__ pgain, half* __restrict__ y, u8* __restrict__ paq, float* __restrict__ paq_d, half* __restrict__ piq) {
    const u32 th = threadIdx.x, last = tokens - 1u;
    const bool end = request_last_prompt_position == request_run_last_prompt_position;
    if (th == 0u && blockIdx.x == 64u) { rows[0] = end ? 1u : 0u; cursor[0] = request_last_prompt_position + (end ? 0u : 1u); }
    if (!end || !last) return;
    if (blockIdx.x < 64u) {
        if (th >= 16u) return;
        uint4* p = reinterpret_cast<uint4*>(pres + ((size_t)(blockIdx.x * STREAMS + (th >> 2)) * PT) * 32u) + (th & 3u);
        *p = p[(size_t)last * 4u];
        return;
    }
    uint4* g = reinterpret_cast<uint4*>(y + 16u * HEAD_DIM) + th;  // the gates, 16 heads of 256 halves
    const uint4* s = reinterpret_cast<const uint4*>(y + (size_t)last * AQKV + 16u * HEAD_DIM) + th;
    g[0] = s[0]; g[256] = s[256];
    uint4* q = reinterpret_cast<uint4*>(paq + (size_t)(th >> 4) * PT * HEAD_DIM) + (th & 15u);  // a head's 256 values
    *q = q[(size_t)last * (HEAD_DIM / 16u)];
    if (th < 16u) paq_d[(size_t)th * PT] = paq_d[(size_t)th * PT + last];
    if (th < STREAMS) pgain[th] = pgain[last * STREAMS + th];
    if (th < 64u) reinterpret_cast<uint4*>(piq)[(th >> 3) * 16u + (th & 7u)] = reinterpret_cast<const uint4*>(piq)[(size_t)(last >> 1) * 128u + (th >> 3) * 16u + (last & 1u) * 8u + (th & 7u)];
}

// The blocks either of two rows keeps, in order, with a bit a row that keeps it in the word's top: at most 2 (KEPT + 1).
#define KEPT2 (2u * (KEPT + 1u))
__device__ __forceinline__ u32 kept_blocks(u32* list, const u32* __restrict__ pkeep, u32 stride, u32 row, u32 rows, u32 end, bool all) {
    const u32 lane = threadIdx.x & 31u, blocks = (end + 3u) / 4u, run = (blocks + 1023u) / 1024u;
    const auto word = [&](u32 r, u32 i) {
        const u32 past = 32u * i < blocks ? 0xffffffffu >> (32u - min(32u, blocks - 32u * i)) : 0u;
        return row + r < rows && past ? (all ? past : pkeep[(size_t)(row + r) * stride + i] & past) : 0u;
    };
    u32 n = 0u;
    #pragma unroll 1
    for (u32 i = lane * run; i < (lane + 1u) * run; i++) n += __popc(word(0u, i) | word(1u, i));
    u32 s = n;
    #pragma unroll
    for (u32 x = 1u; x < 32u; x <<= 1) { const u32 y = __shfl_up_sync(0xffffffffu, s, x); if (lane >= x) s += y; }
    const u32 count = __shfl_sync(0xffffffffu, s, 31);
    u32 at = s - n;
    #pragma unroll 1
    for (u32 i = lane * run; i < (lane + 1u) * run; i++) {
        const u32 w0 = word(0u, i), w1 = word(1u, i);
        for (u32 any = w0 | w1; any; any &= any - 1u) {
            const u32 b = (u32)__ffs(any) - 1u;
            list[at++] = (32u * i + b) | ((w0 >> b) & 1u) << 30 | ((w1 >> b) & 1u) << 31;
        }
    }
    if (lane < 16u) list[count + lane] = 0u;  // the last tile's rest: a block that exists, kept by no row
    __syncwarp();
    return count;
}

// The attention of two rows, the eight heads that share a key/value head, a warp.
struct __align__(16) AttnStage { union { u8 bytes[16][256]; u32 list[KEPT2 + 16u]; }; };
extern "C" __global__ void pf_attn(const u8* __restrict__ paq, const float* __restrict__ paq_d, const u8* __restrict__ kv_k, const u8* __restrict__ kv_v, const float* __restrict__ kv_d, const u32* __restrict__ pkeep, const half* __restrict__ y,
                                   const u32* __restrict__ cursor, const u32* __restrict__ rows, u32 max_seq, u8* __restrict__ xq, half* __restrict__ xs, float* __restrict__ xd) {
    __shared__ AttnStage stage[4];
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, n_rows = rows[0], groups = (n_rows + 7u) / 8u;
    if (blockIdx.x >= 2u * groups) return;
    AttnStage& st = stage[threadIdx.x >> 5];
    const u32 kv = blockIdx.x / groups, row0 = (groups - 1u - blockIdx.x % groups) * 8u + 2u * (threadIdx.x >> 5), p0 = cursor[0];
    const bool all = (p0 + n_rows) / 4u <= KEPT;
    const uint2* q0 = reinterpret_cast<const uint2*>(paq + ((size_t)(kv * 8u + g) * PT + row0) * HEAD_DIM) + t;
    const uint2* q1 = q0 + HEAD_DIM / 8u;
    const float dq[2] = {paq_d[(size_t)(kv * 8u + g) * PT + row0] * 0.0625f, paq_d[(size_t)(kv * 8u + g) * PT + row0 + 1u] * 0.0625f};
    float acc[16][2][4], top[2] = {MASKED, MASKED}, mass[2] = {0.0f, 0.0f};
    #pragma unroll
    for (u32 c = 0u; c < 16u; c++) { acc[c][0][0] = acc[c][0][1] = acc[c][0][2] = acc[c][0][3] = acc[c][1][0] = acc[c][1][1] = acc[c][1][2] = acc[c][1][3] = 0.0f; }
    const u32 last[2] = {p0 + row0, p0 + row0 + 1u};
    const u32 count = kept_blocks(st.list, pkeep, keep_stride(max_seq), row0, n_rows, p0 + min(row0 + 2u, n_rows), all);
    #pragma unroll 1
    for (u32 at = 0u; at < count; at += 16u) {
        const u32* e = st.list + at;
        const uint2* k0 = reinterpret_cast<const uint2*>(kv_k) + (g & 3u) * 4u + t;
        const u8* v0 = kv_v + g * 8u + (t & 1u) * 4u;
        const uint2* k[8];
        #pragma unroll
        for (u32 o = 0u; o < 8u; o++) k[o] = k0 + kv_at(e[2u * o + (g >> 2)] & 0x3fffffffu, kv) / 8u;
        i32 z[8][4];
        float s[8][4], dv[8][2];
        #pragma unroll
        for (u32 o = 0u; o < 8u; o++) { z[o][0] = z[o][1] = z[o][2] = z[o][3] = 0; }
        #pragma unroll
        for (u32 c = 0u; c < 8u; c++) {
            const uint2 a0 = q0[4u * c], a1 = q1[4u * c];
            const uint4 a = make_uint4(a0.x, a1.x, a0.y, a1.y);
            #pragma unroll
            for (u32 o = 0u; o < 8u; o++) mma_s8_add(z[o], a, k[o][16u * c]);
        }
        float most[2] = {MASKED, MASKED};
        #pragma unroll
        for (u32 o = 0u; o < 8u; o++) {
            const u32 blk = e[2u * o + (t >> 1)] & 0x3fffffffu, m = e[2u * o + (t >> 1)] >> 30;
            const float4 d = reinterpret_cast<const float4*>(kv_d + kv_step(blk, kv))[t & 1u];  // two positions' steps
            dv[o][0] = d.y; dv[o][1] = d.w;
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                const u32 pos = 4u * blk + 2u * (t & 1u) + (i & 1u);
                s[o][i] = pos <= last[i >> 1] && ((m >> (i >> 1)) & 1u) ? (float)z[o][i] * ((i & 1u ? d.z : d.x) * dq[i >> 1]) : MASKED;
                most[i >> 1] = fmaxf(most[i >> 1], s[o][i]);
            }
        }
        float w[2];
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            most[i] = fmaxf(most[i], __shfl_xor_sync(0xffffffffu, most[i], 1u));
            most[i] = fmaxf(most[i], __shfl_xor_sync(0xffffffffu, most[i], 2u));
            w[i] = most[i] > top[i] ? __expf(top[i] - most[i]) : 1.0f;
        }
        if (__any_sync(0xffffffffu, most[0] > top[0] || most[1] > top[1])) {
            #pragma unroll
            for (u32 c = 0u; c < 16u; c++) {
                #pragma unroll
                for (u32 e = 0u; e < 2u; e++) { acc[c][e][0] *= w[0]; acc[c][e][1] *= w[0]; acc[c][e][2] *= w[1]; acc[c][e][3] *= w[1]; }
            }
            #pragma unroll
            for (u32 i = 0u; i < 2u; i++) { mass[i] *= w[i]; top[i] = fmaxf(top[i], most[i]); }
        }
        uint4 f[4];
        const u8* v[4][2];
        #pragma unroll
        for (u32 n = 0u; n < 4u; n++) {
            v[n][0] = v0 + kv_at(e[4u * n + (t >> 1)] & 0x3fffffffu, kv);
            v[n][1] = v0 + kv_at(e[4u * n + (t >> 1) + 2u] & 0x3fffffffu, kv);
        }
        #pragma unroll
        for (u32 o = 0u; o < 8u; o++) {
            u32 x[2];
            #pragma unroll
            for (u32 i = 0u; i < 2u; i++) {
                const auto e = [&](float v) { return v > MASKED ? __expf(v - top[i]) : 0.0f; };
                const float e0 = e(s[o][2u * i]), e1 = e(s[o][2u * i + 1u]);
                // A masked position weighs 0 whatever its step holds.
                const half a = __float2half_rn(e0 != 0.0f ? e0 * dv[o][0] : 0.0f), b = __float2half_rn(e1 != 0.0f ? e1 * dv[o][1] : 0.0f);
                mass[i] += e0 + e1;
                x[i] = (u32)__half_as_ushort(a) | ((u32)__half_as_ushort(b) << 16);
            }
            if (o & 1u) { f[o >> 1].z = x[0]; f[o >> 1].w = x[1]; } else { f[o >> 1].x = x[0]; f[o >> 1].y = x[1]; }
        }
        #pragma unroll
        for (u32 c = 0u; c < 16u; c++) {
            #pragma unroll
            for (u32 n = 0u; n < 4u; n++) {
                const u32 a = *reinterpret_cast<const u32*>(v[n][0] + c * 64u), b = *reinterpret_cast<const u32*>(v[n][1] + c * 64u);
                mma_16<false>(acc[c][0], f[n], make_uint2(value_g(a), value_g(b)));
                mma_16<false>(acc[c][1], f[n], make_uint2(value_g8(a), value_g8(b)));
            }
        }
    }
    __syncwarp();  // the list's memory takes the outputs
    #pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        mass[i] += __shfl_xor_sync(0xffffffffu, mass[i], 1u);
        mass[i] += __shfl_xor_sync(0xffffffffu, mass[i], 2u);
        mass[i] = 1.0f / mass[i];
        const bool on = row0 + i < n_rows;
        // Under Q8_K (attn_output is a K-quant).
        const auto value = [&](u32 j, u32 x, float (&w)[2]) {
            const u32 c = 2u * j + (x >> 1), e = x & 1u;
            const u32 z = *reinterpret_cast<const u32*>(y + (size_t)(row0 + i) * AQKV + (16u + kv * 8u + g) * HEAD_DIM + c * 16u + e * 8u + 2u * t);
            w[0] = acc[c][e][2u * i] * (mass[i] * sigmoidf(lo16(z))); w[1] = acc[c][e][2u * i + 1u] * (mass[i] * sigmoidf(hi16(z)));
        };
        float a = 0.0f;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            #pragma unroll
            for (u32 x = 0u; x < 4u; x++) { float w[2]; value(j, x, w); a = fmaxf(a, fmaxf(fabsf(w[0]), fabsf(w[1]))); }
        }
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1u));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2u));
        const float inv = a > 0.0f ? 127.0f / a : 0.0f;
        const u32 sb = kv * 8u + g;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {  // 32 dims: two chunks by four lanes
            i32 sum = 0;
            #pragma unroll
            for (u32 x = 0u; x < 4u; x++) {
                float w[2];
                value(j, x, w);
                const u32 q = q8_word(make_float4(w[0], w[1], 0.0f, 0.0f), inv) & 0xffffu;
                sum += (i32)(signed char)q + (i32)(signed char)(q >> 8);
                *reinterpret_cast<unsigned short*>(st.bytes[g + 8u * i] + j * 32u + x * 8u + 2u * t) = (unsigned short)q;
            }
            sum += __shfl_xor_sync(0xffffffffu, sum, 1u);
            sum += __shfl_xor_sync(0xffffffffu, sum, 2u);
            if (t == 0u && on) put_sum(xs + ((size_t)sb * PT + row0 + i) * 16u, j, sum);
        }
        if (t == 0u && on) xd[(size_t)sb * PT + row0 + i] = a * (1.0f / 127.0f);
    }
    __syncwarp();
    // Lane l: half of output l >> 1, four blocks of 32 values.
    const u32 r = lane >> 1, b0 = 4u * (lane & 1u);
    #pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        uint4* o = reinterpret_cast<uint4*>(xq + ((size_t)((kv * 8u + (r & 7u)) * 8u + b0 + j) * PT + row0 + (r >> 3)) * 32u);
        const uint4* v = reinterpret_cast<const uint4*>(st.bytes[r] + (b0 + j) * 32u);
        o[0] = v[0]; o[1] = v[1];
    }
}
