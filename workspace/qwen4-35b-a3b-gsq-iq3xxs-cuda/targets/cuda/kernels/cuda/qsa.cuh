// QSA attention, one layer, ROWS token rows.
#pragma once
#include "dense.cuh"
#include "kv.cuh"
#include "rope.cuh"
#include "tree.cuh"

#define HEADS 16u
#define HEADS_A_KV 8u
#define IDX_HEADS 4u
#define TASKS ((KEPT + 1u + 3u) / 4u)  // 16 positions a task

__device__ __forceinline__ u32 bf2(const float2& v) { return bf16(v.x) | (bf16(v.y) << 16); }
// Where dim d of a B fragment of m16n8k16 sits: column n, k-chunk d >> 4.
__device__ __forceinline__ u32 b_half(u32 n, u32 d) { const u32 x = d & 15u; return n * 16u + (x & 6u) * 2u + (x >> 3) * 2u + (x & 1u); }
// v[q] for a q known only at run time, without sending v to local memory.
__device__ __forceinline__ float row_pick(const float (&v)[ROWS], u32 q) {
    float y = v[0];
    #pragma unroll
    for (u32 x = 1u; x < ROWS; x++) y = q == x ? v[x] : y;
    return y;
}
// Where row r's position `at` lies: the slot of its path's row at that depth (tree.cuh).
__device__ __forceinline__ u32 path_slot(const u32* __restrict__ tree, u32 r, u32 p0, u32 at) {
    const u32 dr = tree_depth(tree, r);
    return at >= p0 && at <= p0 + dr ? p0 + tree_back(tree, r, p0 + dr - at) : at;
}

// Grid 74, 288 threads.
#define QSA_UNITS 36u
#define QSA_QG_CTAS 64u
#define QSA_HEADS_IN 20u  // the units a head's norm or step joins: queries, keys, values
#define IDX_AHEAD 8u
#ifndef KV_AHEAD
#define KV_AHEAD 16u
#endif
// A warp's 16 outputs of a BF16 weight by the rows' mix as BF16, `STEPS` k-steps of 16.
template<u32 STEPS, u32 AHEAD = IDX_AHEAD> __device__ __forceinline__ void bf16_tile(float (&acc)[4], const uint4* __restrict__ w, const float2* __restrict__ m, bool row) {
    #pragma unroll 1
    for (u32 i = 0u; i < STEPS; i += AHEAD) {
        uint4 a[AHEAD];
        float2 bb[AHEAD][2];
        #pragma unroll
        for (u32 j = 0u; j < AHEAD; j++) { a[j] = __ldcs(w + (i + j) * 32u); bb[j][0] = m[(i + j) * 8u]; bb[j][1] = m[(i + j) * 8u + 4u]; }
        #pragma unroll
        for (u32 j = 0u; j < AHEAD; j++) mma_16<true>(acc, a[j], row ? make_uint2(bf2(bb[j][0]), bf2(bb[j][1])) : make_uint2(0u, 0u));
    }
}
// The eight warps that walk a query, gate or indexer tile meet without qsa_in's ninth (a key or value tile's).
__device__ __forceinline__ void bar_walk() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ bool qsa_second(u32* __restrict__ ticket, u32 unit, u32* flag) {
    __threadfence();
    bar_walk();
    if (threadIdx.x == 0u) {
        const bool last = atomicAdd(ticket + unit, 1u) == 1u;
        if (last) ticket[unit] = 0u;
        *flag = last;
    }
    bar_walk();
    return *flag != 0u;
}
template<class W> __device__ __forceinline__ void qsa_in_body(u32 rows, const float* __restrict__ mix, const u8* __restrict__ image, const u8* __restrict__ qkv, const u8* __restrict__ kvw,
                                                        const float* __restrict__ q_norm, const float* __restrict__ k_norm, const u8* __restrict__ index,
                                                        const float* __restrict__ iq_norm, const float* __restrict__ ik_norm, const u32* __restrict__ pos, u32 shift,
                                                        u8* __restrict__ aq, float* __restrict__ aq_d, float* __restrict__ agz, u8* __restrict__ kv_k, u8* __restrict__ kv_v, float* __restrict__ kv_d,
                                                        float* __restrict__ idx_raw, half* __restrict__ idx_pool, half* __restrict__ idx_vpool, half* __restrict__ idx_q, float4* __restrict__ qsa_part,
                                                        u32* __restrict__ qsa_ticket, const u32* __restrict__ tree, const u32* __restrict__ gdn_prev) {
    __shared__ typename W::template Act<ROWS, 8u> act;
    __shared__ float ssq[16][ROWS + 1u], top[16][ROWS + 1u];
    __shared__ u32 flag, kv_last;
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, x = threadIdx.x >> 5, b = blockIdx.x, p0 = pos[0];
    if (b < QSA_QG_CTAS) {
        // Head u's finish, by the eight walking warps once its tiles are all in `qsa_part`: its norm, rotation and 8-bit step.
        const auto finish = [&](u32 u) {
        const bool query = u < HEADS, key = u >= 32u && u < 34u;
        const u32 unit = query ? u : u - 16u;
        float v4[2][4];  // tiles x (half 0) and x + 8 (half 1)
        #pragma unroll
        for (u32 k = 0u; k < 2u; k++) {
            const float4 q = __ldcg(qsa_part + ((unit * 2u + k) * 8u + x) * 32u + lane);
            v4[k][0] = q.x; v4[k][1] = q.y; v4[k][2] = q.z; v4[k][3] = q.w;
        }
        // The packer orders the 64 rotated rows so that a lane holds both values of a pair: dims i and i + 32.
        u32 d0[2], d1[2];
        #pragma unroll
        for (u32 k = 0u; k < 2u; k++) {
            const u32 X = x + 8u * k;
            const bool rotated = (query || key) && X < 4u;
            d0[k] = rotated ? 8u * X + g : 16u * X + g;
            d1[k] = rotated ? d0[k] + 32u : d0[k] + 8u;
        }
        if (query || key) {
            #pragma unroll
            for (u32 k = 0u; k < 2u; k++) {
                #pragma unroll
                for (u32 i = 0u; i < 2u; i++) {
                    float v = v4[k][i] * v4[k][i] + v4[k][2u + i] * v4[k][2u + i];
                    v += __shfl_xor_sync(0xffffffffu, v, 4u);
                    v += __shfl_xor_sync(0xffffffffu, v, 8u);
                    v += __shfl_xor_sync(0xffffffffu, v, 16u);
                    if (g == 0u && 2u * t + i < ROWS) ssq[x + 8u * k][2u * t + i] = v;
                }
            }
            bar_walk();
        }
        #pragma unroll
        for (u32 k = 0u; k < 2u; k++) {
            const u32 X = x + 8u * k;
            const bool rotated = (query || key) && X < 4u;
            #pragma unroll
            for (u32 i = 0u; i < 2u; i++) {
                const u32 r = min(2u * t + i, ROWS);  // ROWS: a lane without a row, which still meets the shuffles
                float a = v4[k][i], c = v4[k][2u + i];
                const u32 at = p0 + (r < ROWS ? tree_depth(tree, r) : 0u);  // the row's position
                if (query || key) {
                    float v = 0.0f;
                    #pragma unroll
                    for (u32 j = 0u; j < 16u; j++) v += r < ROWS ? ssq[j][r] : 0.0f;
                    const float inv = rsqrtf(v * (1.0f / HEAD_DIM) + RMS_EPS);
                    const float* n = query ? q_norm : k_norm;
                    a *= inv * n[d0[k]]; c *= inv * n[d1[k]];
                    if (rotated) {
                        float cs, sn;
                        rope_cs(at - shift, d0[k], cs, sn);
                        const float y = a * cs - c * sn;
                        c = a * sn + c * cs;
                        a = y;
                    }
                }
                v4[k][i] = a; v4[k][2u + i] = c;
                float y = fmaxf(fabsf(a), fabsf(c));
                y = fmaxf(y, __shfl_xor_sync(0xffffffffu, y, 4u));
                y = fmaxf(y, __shfl_xor_sync(0xffffffffu, y, 8u));
                y = fmaxf(y, __shfl_xor_sync(0xffffffffu, y, 16u));
                if (g == 0u && r < ROWS) top[X][r] = y;
            }
        }
        bar_walk();
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            const u32 r = 2u * t + i, at = p0 + r, n = at & 3u;
            if (r >= rows) continue;
            float y = top[0][r];
            #pragma unroll
            for (u32 j = 1u; j < 16u; j++) y = fmaxf(y, top[j][r]);
            const float inv = y > 0.0f ? 127.0f / y : 0.0f;
            u8* o = query ? aq + (size_t)((u / HEADS_A_KV) * ROWS + r) * 2048u : (key ? kv_k : kv_v) + kv_at(at >> 2, u & 1u);
            #pragma unroll
            for (u32 k = 0u; k < 2u; k++) {
                #pragma unroll
                for (u32 e = 0u; e < 2u; e++) {
                    const u32 d = e ? d1[k] : d0[k], q = __float_as_uint(v4[k][2u * e + i] * inv + 12582912.0f);
                    if (query) o[(d >> 5) * 256u + (u % HEADS_A_KV) * 32u + (d & 31u)] = (u8)q;
                    else if (key) o[(d >> 5) * 128u + n * 32u + (d & 31u)] = (u8)q;
                    else o[kv_v_byte(d, n)] = (u8)(q + 128u);
                }
            }
            if (x == 0u && g == 0u) (query ? aq_d + r * HEADS + u : kv_d + kv_step(at >> 2, u & 1u) + 2u * n + (key ? 0u : 1u))[0] = y * (1.0f / 127.0f);
        }
        };
        if (x == 8u) {  // key or value tile b (unit 32 + b / 16)
            const u32 ku = 32u + b / 16u, kh = (b >> 3) & 1u, kx = b & 7u;
            const uint4* wp = reinterpret_cast<const uint4*>(kvw + (size_t)b * 65536u) + lane;
            const float2* m = reinterpret_cast<const float2*>(mix + (size_t)(g < ROWS ? g : 0u) * HIDDEN) + t;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            bf16_tile<128u, KV_AHEAD>(acc, wp, m, g < ROWS);
            __stcg(qsa_part + (((ku - 16u) * 2u + kh) * 8u + kx) * 32u + lane, make_float4(acc[0], acc[1], acc[2], acc[3]));
            __threadfence();
            __syncwarp();
            if (lane == 0u) {
                const bool last = atomicAdd(qsa_ticket + ku - 16u, 1u) == 15u;
                if (last) qsa_ticket[ku - 16u] = 0u;
                kv_last = last;
            }
            __syncthreads();  // the walking warps learn whether this CTA finishes the head
            return;
        }
        const u32 u = b >> 1, h = b & 1u;  // queries and gates
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const u8* p = qkv + (size_t)(u * 16u + 8u * h + x) * 8u * W::BYTES;
            W w;
            w.load(p, lane);
            for (u32 i = threadIdx.x; i < sizeof(act) / 16u; i += 256u) reinterpret_cast<uint4*>(&act)[i] = __ldcg(reinterpret_cast<const uint4*>(image) + i);
            bar_walk();
            #pragma unroll 1
            for (u32 s = 0u; s < 8u; s++) {
                W next = w;
                if (s < 7u) next.load(p + (s + 1u) * W::BYTES, lane);
                tile_sb(w, act, s, acc);
                w = next;
            }
        }
        if (u >= HEADS) {  // a gate: a tile at a time
            const u32 d0 = 16u * (8u * h + x) + g, d1 = d0 + 8u;
            #pragma unroll
            for (u32 i = 0u; i < 2u; i++) {
                const u32 r = 2u * t + i;
                if (r >= rows) continue;
                agz[(size_t)(r * HEADS + u - HEADS) * HEAD_DIM + d0] = sigmoidf(acc[i]);
                agz[(size_t)(r * HEADS + u - HEADS) * HEAD_DIM + d1] = sigmoidf(acc[2u + i]);
            }
        } else {
            __stcg(qsa_part + ((u * 2u + h) * 8u + x) * 32u + lane, make_float4(acc[0], acc[1], acc[2], acc[3]));
            if (qsa_second(qsa_ticket, u, &flag)) finish(u);
        }
        __syncthreads();  // the key or value warp has taken its ticket
        if (kv_last) finish(32u + b / 16u);
        return;
    }
    // The indexer: eight tiles of 16 outputs by 2048 inputs, two warps a tile, four tiles a half; the ninth warp has none.
    if (x >= 8u) return;
    const u32 c = (b - QSA_QG_CTAS) >> 1, h = (b - QSA_QG_CTAS) & 1u;
    if (c >= 1u && (p0 + ROWS) / POOL <= KEPT) return;
    {
        const u32 tile = 4u * h + (x >> 1), part = x & 1u;
        const uint4* w = reinterpret_cast<const uint4*>(index + (size_t)((c * 8u + tile) * 128u + part * 64u) * 512u) + lane;
        const float2* m = reinterpret_cast<const float2*>(mix + (size_t)(g < ROWS ? g : 0u) * HIDDEN + part * 1024u) + t;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bf16_tile<64u>(acc, w, m, g < ROWS);
        __shared__ float half_sum[4][32][4];
        if (part) {
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) half_sum[x >> 1][lane][i] = acc[i];
        }
        bar_walk();
        if (!part) {
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) acc[i] += half_sum[x >> 1][lane][i];
            __stcg(qsa_part + ((2u * QSA_HEADS_IN + c) * 8u + tile) * 32u + lane, make_float4(acc[0], acc[1], acc[2], acc[3]));
        }
    }
    if (!qsa_second(qsa_ticket, QSA_HEADS_IN + c, &flag)) return;
    // The second half finishes all eight tiles, a warp a tile.
    const u32 tile = x;
    const bool rot = tile < 4u;
    const u32 d0 = rot ? 8u * tile + g : 16u * tile + g, d1 = rot ? d0 + 32u : d0 + 8u;
    float acc[4];
    {
        const float4 q = __ldcg(qsa_part + ((2u * QSA_HEADS_IN + c) * 8u + tile) * 32u + lane);
        acc[0] = q.x; acc[1] = q.y; acc[2] = q.z; acc[3] = q.w;
    }
    // Values a, b of every row: the queries themselves, or the mean of a block's four keys.
    float a[ROWS], bv[ROWS];
    #pragma unroll
    for (u32 r = 0u; r < ROWS; r++) {
        a[r] = __shfl_sync(0xffffffffu, acc[r & 1u], (lane & ~3u) | (r >> 1));
        bv[r] = __shfl_sync(0xffffffffu, acc[2u + (r & 1u)], (lane & ~3u) | (r >> 1));
    }
    u32 vx[2], nv = 0u;
    float va[2] = {0.0f, 0.0f}, vb[2] = {0.0f, 0.0f};
    if (c == 0u) {
        for (u32 X = gdn_prev[1] + 1u; X < p0 && nv < 2u; X++) if ((X & 3u) == 3u) vx[nv++] = X;
        #pragma unroll
        for (u32 v = 0u; v < 2u; v++) {
            if (v >= nv) continue;
            va[v] = idx_raw[(vx[v] % RING) * IDX_DIM + d0];
            vb[v] = idx_raw[(vx[v] % RING) * IDX_DIM + d1];
            #pragma unroll
            for (u32 j = 1u; j < 4u; j++) {
                va[v] += idx_raw[((vx[v] - j) % RING) * IDX_DIM + d0];
                vb[v] += idx_raw[((vx[v] - j) % RING) * IDX_DIM + d1];
            }
            va[v] *= 0.25f;
            vb[v] *= 0.25f;
        }
        __syncwarp();
    }
    if (c == 0u) {
        float ha[3], hb[3];
        #pragma unroll
        for (u32 j = 0u; j < 3u; j++) {
            ha[j] = idx_raw[((p0 + RING - 3u + j) % RING) * IDX_DIM + d0];
            hb[j] = idx_raw[((p0 + RING - 3u + j) % RING) * IDX_DIM + d1];
        }
        if (t == 0u) {
            #pragma unroll
            for (u32 r = 0u; r < ROWS; r++) {
                idx_raw[((p0 + r) % RING) * IDX_DIM + d0] = a[r];
                idx_raw[((p0 + r) % RING) * IDX_DIM + d1] = bv[r];
            }
        }
        float pa[ROWS], pb[ROWS];
        #pragma unroll
        for (u32 r = 0u; r < ROWS; r++) {
            const u32 dr = min(tree_depth(tree, r), r);
            pa[r] = a[r];
            pb[r] = bv[r];
            #pragma unroll
            for (u32 j = 1u; j < 4u; j++) {
                if (dr >= j) {
                    const u32 q = tree_back(tree, r, j) & (ROWS - 1u);
                    pa[r] += row_pick(a, q);
                    pb[r] += row_pick(bv, q);
                } else {
                    pa[r] += ha[3u + dr - j];
                    pb[r] += hb[3u + dr - j];
                }
            }
        }
        #pragma unroll
        for (u32 r = 0u; r < ROWS; r++) {
            a[r] = pa[r] * 0.25f;
            bv[r] = pb[r] * 0.25f;
        }
    }
    float sq[ROWS];
    #pragma unroll
    for (u32 r = 0u; r < ROWS; r++) {
        sq[r] = a[r] * a[r] + bv[r] * bv[r];
        sq[r] += __shfl_xor_sync(0xffffffffu, sq[r], 4u);
        sq[r] += __shfl_xor_sync(0xffffffffu, sq[r], 8u);
        sq[r] += __shfl_xor_sync(0xffffffffu, sq[r], 16u);
        if (lane == 0u) ssq[tile][r] = sq[r];
    }
    bar_walk();
    const float* n = c ? iq_norm : ik_norm;
    #pragma unroll
    for (u32 r = 0u; r < ROWS; r++) {
        if ((r & 3u) != t) continue;
        const u32 dr = min(tree_depth(tree, r), r), at = p0 + dr;
        if (c == 0u && ((at & 3u) != 3u || r >= rows)) continue;  // no block ends here
        float v = ssq[0][r];
        #pragma unroll
        for (u32 j = 1u; j < 8u; j++) v += ssq[j][r];
        const float inv = rsqrtf(v * (1.0f / IDX_DIM) + RMS_EPS);
        float ya = a[r] * inv * n[d0], yb = bv[r] * inv * n[d1];
        if (rot) {
            float cs, sn;
            rope_cs((c ? at : at - 3u) - shift, d0, cs, sn);
            const float y = ya * cs - yb * sn;
            yb = ya * sn + yb * cs;
            ya = y;
        }
        #pragma unroll
        for (u32 e = 0u; e < 2u; e++) {
            const u32 d = e ? d1 : d0, y = d & 15u, blk = at >> 2;
            const half o = __float2half_rn(e ? yb : ya);
            if (c) idx_q[(r >> 1) * 1024u + (d >> 4) * 128u + b_half((r & 1u) * 4u + c - 1u, d)] = o;
            else if (dr) idx_vpool[r * IDX_DIM + d] = o;
            else idx_pool[(size_t)((blk >> 4) * 8u + (d >> 4)) * 256u + (blk & 7u) * 32u + (y & 6u) * 4u + (((blk >> 3) & 1u) + 2u * (y >> 3)) * 2u + (y & 1u)] = o;
        }
    }
    if (c != 0u || nv == 0u) return;
    __shared__ float vsq[8][2];
    #pragma unroll
    for (u32 v = 0u; v < 2u; v++) {
        float q = va[v] * va[v] + vb[v] * vb[v];
        q += __shfl_xor_sync(0xffffffffu, q, 4u);
        q += __shfl_xor_sync(0xffffffffu, q, 8u);
        q += __shfl_xor_sync(0xffffffffu, q, 16u);
        if (lane == 0u) vsq[tile][v] = q;
    }
    bar_walk();
    if (t >= nv) return;
    const u32 at = vx[t];
    float v = vsq[0][t];
    #pragma unroll
    for (u32 j = 1u; j < 8u; j++) v += vsq[j][t];
    const float inv = rsqrtf(v * (1.0f / IDX_DIM) + RMS_EPS);
    float ya = (t ? va[1] : va[0]) * inv * ik_norm[d0], yb = (t ? vb[1] : vb[0]) * inv * ik_norm[d1];
    if (rot) {
        float cs, sn;
        rope_cs(at - 3u - shift, d0, cs, sn);
        const float y = ya * cs - yb * sn;
        yb = ya * sn + yb * cs;
        ya = y;
    }
    #pragma unroll
    for (u32 e = 0u; e < 2u; e++) {
        const u32 d = e ? d1 : d0, y = d & 15u, blk = at >> 2;
        idx_pool[(size_t)((blk >> 4) * 8u + (d >> 4)) * 256u + (blk & 7u) * 32u + (y & 6u) * 4u + (((blk >> 3) & 1u) + 2u * (y >> 3)) * 2u + (y & 1u)] = __float2half_rn(e ? yb : ya);
    }
}

// Every complete block's score for every row (kv.cuh).
__device__ __forceinline__ void idx_score_body(const u32* __restrict__ verify_rows, const half* __restrict__ idx_q, const half* __restrict__ idx_pool, const u32* __restrict__ pos, u32 max_seq,
                                     half* __restrict__ block_score) {
    const u32 lane = threadIdx.x & 31u, blocks = (pos[0] + verify_rows[0]) / POOL, pairs = (verify_rows[0] + 1u) / 2u;
    if (blocks <= KEPT) return;
    uint2 b[(ROWS + 1u) / 2u][8];
    #pragma unroll
    for (u32 p = 0u; p < (ROWS + 1u) / 2u; p++) {
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) b[p][j] = p < pairs ? reinterpret_cast<const uint2*>(idx_q)[(p * 8u + j) * 32u + lane] : make_uint2(0u, 0u);
    }
    #pragma unroll 1
    for (u32 grp = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); grp < (blocks + 15u) / 16u; grp += gridDim.x * (blockDim.x >> 5)) {
        const uint4* k = reinterpret_cast<const uint4*>(idx_pool) + (size_t)grp * 256u + lane;
        uint4 a[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) a[j] = __ldcs(k + 32u * j);
        #pragma unroll
        for (u32 p = 0u; p < (ROWS + 1u) / 2u; p++) { if (p < pairs) score_blocks(a, b[p], block_score + 2u * p * (size_t)score_stride(max_seq), score_stride(max_seq), grp); }
    }
}

// The blocks row blockIdx attends to, in order: the KEPT best of those complete at its position, then its tail.
__device__ __forceinline__ void idx_select_body(const u32* __restrict__ verify_rows, half* __restrict__ block_score, const u32* __restrict__ pos, u32 max_seq, const u32* __restrict__ tree,
                                                const half* __restrict__ idx_q, const half* __restrict__ idx_vpool, u32* __restrict__ qsa_list, u32* __restrict__ qsa_count) {
    __shared__ SelectStage st;
    __shared__ half own[2][16];
    const u32 th = threadIdx.x, r = blockIdx.x, p0 = pos[0];
    u32* list = qsa_list + r * (KEPT + 1u);
    if (r >= verify_rows[0]) {
        if (th == 0u) qsa_count[r] = 0u;
        return;
    }
    const u32 seen = p0 + tree_depth(tree, r) + 1u, visible = seen / POOL;
    const bool tail = (seen & 3u) != 0u;
    const u32 kept = visible < KEPT ? visible : KEPT;
    if (th == 0u) {
        qsa_count[r] = kept + (tail ? 1u : 0u);
        if (tail) list[kept] = visible;
    }
    if (visible <= KEPT) {
        if (th < visible) list[th] = th;
        return;
    }
    const unsigned short* keys = reinterpret_cast<const unsigned short*>(block_score) + (size_t)r * score_stride(max_seq);
    if (th < 32u) {
        const u32 lane = th;
        u32 blk[2], from[2], n = 0u;  // at most two blocks end in a path of eight rows
        #pragma unroll 1
        for (u32 x = r, k = 0u; k < ROWS && tree_depth(tree, x); k++, x = tree_parent(tree, x)) {
            const u32 at = p0 + tree_depth(tree, x);
            if ((at & 3u) == 3u && n < 2u) { blk[n] = at >> 2; from[n] = x; n++; }
        }
        if (n) {
            // The keys as idx_pool lays a group of 16 blocks (qsa_in_body), the row's blocks at m = 0 and 1, the rest zero.
            uint4 a[8];
            uint2 b[8];
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) {
                u32 w4[4];
                #pragma unroll
                for (u32 i = 0u; i < 8u; i += 2u) {
                    unsigned short h2[2];
                    #pragma unroll
                    for (u32 e = 0u; e < 2u; e++) {
                        const u32 o = lane * 8u + i + e, q = o & 31u, w = (q & 7u) >> 1, m = (o >> 5) + 8u * (w & 1u);
                        const u32 y = 8u * (w >> 1) + 2u * (q >> 3) + (q & 1u);
                        h2[e] = m < n ? __half_as_ushort(idx_vpool[from[m < n ? m : 0u] * IDX_DIM + 16u * j + y]) : (unsigned short)0u;
                    }
                    w4[i >> 1] = h2[0] | (u32)h2[1] << 16;
                }
                a[j] = make_uint4(w4[0], w4[1], w4[2], w4[3]);
                b[j] = reinterpret_cast<const uint2*>(idx_q)[((r >> 1) * 8u + j) * 32u + lane];
            }
            score_blocks(a, b, &own[0][0], 16u, 0u);
            __syncwarp();
            if (lane < n) reinterpret_cast<unsigned short*>(block_score)[(size_t)r * score_stride(max_seq) + blk[lane]] = __half_as_ushort(own[r & 1u][lane]);
        }
    }
    find_cut(st, keys, visible);
    u32 tied = 0u, listed = 0u, total;
    #pragma unroll 1
    for (u32 w = th; 32u * (w - th) < visible; w += 1024u) {
        u32 b = kept_word(st, keys, visible, w, tied), at = listed + scan_1024(__popc(b), st.before[1], total);
        listed += total;
        while (b) { list[at++] = w * 32u + __ffs(b) - 1u; b &= b - 1u; }
    }
}

// The scores of 16 positions (four kept blocks) against a row's eight heads of a kv head, one warp and no barrier.
__device__ __forceinline__ void qsa_score_body(const u8* __restrict__ aq, const float* __restrict__ aq_d, const u8* __restrict__ kv_k, const float* __restrict__ kv_d, const u32* __restrict__ qsa_list,
                                     const u32* __restrict__ qsa_count, const u32* __restrict__ pos, float* __restrict__ qsa_s, u32* __restrict__ qsa_max, const u32* __restrict__ tree) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, n4 = g & 3u;
    #pragma unroll 1
    for (u32 i = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); i < 2u * ROWS * TASKS; i += gridDim.x * (blockDim.x >> 5)) {
        const u32 n = i / (2u * ROWS), kv = (i / ROWS) & 1u, r = i % ROWS, count = qsa_count[r];
        if (n * 4u >= count) break;
        const u32* list = qsa_list + r * (KEPT + 1u);
        const u32 p0 = pos[0], dr = tree_depth(tree, r);
        bool live[2];
        const uint2* k[2];
        float dk[2], dq[2];
        #pragma unroll
        for (u32 e = 0u; e < 2u; e++) {
            const u32 at = n * 4u + 2u * e + (g >> 2), blk = list[at < count ? at : 0u], x = blk * 4u + n4;
            live[e] = at < count && x <= p0 + dr;  // a position before the step or on the row's path (tree.cuh)
            const u32 slot = path_slot(tree, r, p0, x);
            k[e] = reinterpret_cast<const uint2*>(kv_k + kv_at(slot >> 2, kv)) + (slot & 3u) * 4u + t;
            dk[e] = kv_d[kv_step(slot >> 2, kv) + 2u * (slot & 3u)];
            dq[e] = aq_d[(r * HEADS + kv * HEADS_A_KV) + 2u * t + e] * 0.0625f;
        }
        const uint2* q = reinterpret_cast<const uint2*>(aq + (size_t)(kv * ROWS + r) * 2048u) + lane;
        uint2 a[2][8], b[8];
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) { a[0][j] = __ldcs(k[0] + 16u * j); a[1][j] = __ldcs(k[1] + 16u * j); b[j] = q[32u * j]; }
        i32 c[4] = {0, 0, 0, 0};
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) mma_s8_add(c, make_uint4(a[0][j].x, a[1][j].x, a[0][j].y, a[1][j].y), b[j]);
        float top[2] = {MASKED, MASKED};
        float* s = qsa_s + (size_t)((kv * ROWS + r) * TASKS + n) * 128u;
        #pragma unroll
        for (u32 e = 0u; e < 2u; e++) {
            #pragma unroll
            for (u32 h = 0u; h < 2u; h++) {
                const float v = live[e] ? (float)c[2u * e + h] * (dk[e] * dq[h]) : MASKED;
                top[h] = fmaxf(top[h], v);
                s[(2u * t + h) * 16u + (g >> 1) * 4u + 2u * e + (g & 1u)] = v;  // head's lane group, position pair, half of k16
            }
        }
        #pragma unroll
        for (u32 h = 0u; h < 2u; h++) {
            float v = top[h];
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4u));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8u));
            v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16u));
            const u32 x = __float_as_uint(v);
            if (g == 0u) atomicMax(qsa_max + (kv * ROWS + r) * 8u + 2u * t + h, x ^ ((x >> 31) ? 0xffffffffu : 0x80000000u));
        }
    }
}

// The weighted values of 16 dims of one row's eight heads of a kv head, over every kept position.
#define VALUE_AHEAD 4u
__device__ __forceinline__ void qsa_value_body(const float* __restrict__ qsa_s, const u32* __restrict__ qsa_max, const u8* __restrict__ kv_v, const float* __restrict__ kv_d, const u32* __restrict__ qsa_list,
                                     const u32* __restrict__ qsa_count, const float* __restrict__ agz, float* __restrict__ gated, u8* __restrict__ gated_q8, u32* __restrict__ ticket,
                                     const u32* __restrict__ pos, const u32* __restrict__ tree) {
    __shared__ float part[8][32][4], mass[8][8];
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, wid = threadIdx.x >> 5;
    const u32 r = blockIdx.x % ROWS, slice = (blockIdx.x / ROWS) & 15u, kv = blockIdx.x / (16u * ROWS), count = qsa_count[r], tasks = (count + 3u) / 4u, p0 = pos[0];
    const u32* list = qsa_list + r * (KEPT + 1u);
    const float4* s = reinterpret_cast<const float4*>(qsa_s) + (size_t)(kv * ROWS + r) * TASKS * 32u + lane;
    const u32 x = qsa_max[(kv * ROWS + r) * 8u + g];
    const float top = __uint_as_float(x ^ ((x >> 31) ? 0x80000000u : 0xffffffffu));
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sum = 0.0f;
    #pragma unroll 1
    for (u32 n = wid; n < tasks; n += 8u * VALUE_AHEAD) {
        float4 sc[VALUE_AHEAD];
        u32 v[VALUE_AHEAD][2];
        float4 d[VALUE_AHEAD][2];  // the steps of two positions, {key, value} twice
        #pragma unroll
        for (u32 j = 0u; j < VALUE_AHEAD; j++) {
            const u32 m = n + 8u * j;
            if (m >= tasks) { sc[j] = make_float4(MASKED, MASKED, MASKED, MASKED); v[j][0] = v[j][1] = 0u; d[j][0] = d[j][1] = make_float4(0.0f, 0.0f, 0.0f, 0.0f); continue; }
            sc[j] = s[m * 32u];
            #pragma unroll
            for (u32 e = 0u; e < 2u; e++) {
                const u32 at = m * 4u + 2u * e + (t >> 1), blk = list[at < count ? at : 0u], x = blk * 4u + 2u * (t & 1u);
                if (x + 1u < p0) {  // both positions before the step: where they lie
                    v[j][e] = reinterpret_cast<const u32*>(kv_v + kv_at(blk, kv) + slice * 64u)[g * 2u + (t & 1u)];
                    d[j][e] = reinterpret_cast<const float4*>(kv_d + kv_step(blk, kv))[t & 1u];
                } else {  // a position of the step is its path row's slot (tree.cuh)
                    const u32 s0 = path_slot(tree, r, p0, x), s1 = path_slot(tree, r, p0, x + 1u);
                    const auto pair = [&](u32 s) { return reinterpret_cast<const unsigned short*>(kv_v + kv_at(s >> 2, kv) + slice * 64u + g * 8u + ((s & 3u) >> 1) * 4u)[s & 1u]; };
                    const auto step = [&](u32 s) { return reinterpret_cast<const float2*>(kv_d + kv_step(s >> 2, kv))[s & 3u]; };
                    v[j][e] = pair(s0) | (u32)pair(s1) << 16;
                    const float2 d0 = step(s0), d1 = step(s1);
                    d[j][e] = make_float4(d0.x, d0.y, d1.x, d1.y);
                }
            }
        }
        #pragma unroll
        for (u32 j = 0u; j < VALUE_AHEAD; j++) {
            const float e0 = __expf(sc[j].x - top), e1 = __expf(sc[j].y - top), e2 = __expf(sc[j].z - top), e3 = __expf(sc[j].w - top);
            // A masked position weighs 0 whatever its step holds.
            const auto wt = [](float e, float d) { return __float2half_rn(e != 0.0f ? e * d : 0.0f); };
            const half w0 = wt(e0, d[j][0].y), w1 = wt(e1, d[j][0].w), w2 = wt(e2, d[j][1].y), w3 = wt(e3, d[j][1].w);
            sum += e0 + e1 + e2 + e3;
            mma_16<false>(c, make_uint4(value_g(v[j][0]), value_g8(v[j][0]), value_g(v[j][1]), value_g8(v[j][1])),
                          make_uint2(__half_as_ushort(w0) | (u32)__half_as_ushort(w1) << 16, __half_as_ushort(w2) | (u32)__half_as_ushort(w3) << 16));
        }
    }
    sum += __shfl_xor_sync(0xffffffffu, sum, 1u);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2u);
    if (t == 0u) mass[wid][g] = sum;
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) part[wid][lane][i] = c[i];
    __syncthreads();
    // qsa_out's stage is Q8_K, a superblock a head.
    __shared__ u32 last;
    if (wid == 0u) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {  // dim g + 8 e, head 2 t + h
            const u32 head = 2u * t + (i & 1u), d = slice * 16u + g + 8u * (i >> 1);
            float v = part[0][lane][i], m = mass[0][head];  // no position, no mass: zero
            #pragma unroll
            for (u32 j = 1u; j < 8u; j++) { v += part[j][lane][i]; m += mass[j][head]; }
            const size_t at = (size_t)(r * HEADS + kv * HEADS_A_KV + head) * HEAD_DIM + d;
            v = count ? v / m * agz[at] : 0.0f;
            gated[at] = v;
        }
        __threadfence();
        if (lane == 0u) { const u32 k = r * 2u + kv; last = atomicAdd(ticket + k, 1u) == 15u; if (last) ticket[k] = 0u; }
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    auto* q8 = reinterpret_cast<ActStage<ROWS, 16u>*>(gated_q8);
    {
        const u32 sb = kv * HEADS_A_KV + wid;
        const float4* row = reinterpret_cast<const float4*>(gated + (size_t)r * HEADS * HEAD_DIM) + sb * 64u;
        const float4 v0 = __ldcg(row + lane), v1 = __ldcg(row + lane + 32u);
        float y = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))), fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        #pragma unroll
        for (u32 k = 16u; k; k >>= 1) y = fmaxf(y, __shfl_xor_sync(0xffffffffu, y, k));
        const u32 bits = __float_as_uint(y);
        q8->put(r, sb * 64u + lane, v0, q8_inv(bits));
        q8->put(r, sb * 64u + lane + 32u, v1, q8_inv(bits));
        if (lane == 0u) q8->dx[sb][r] = q8_step(bits);
    }
}
