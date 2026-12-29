#pragma once
// The hierarchical sparse-attention indexer.

#define ZHA_C 64u  // keys a leaf, children a level-2 node
#define ZHA_R 16u
#define ZHA_MAX_LEAVES 4096u  // 262,144 keys: the model's context
#define ZHA_KB (ZHA_R * HEAD_DIM)  // a node's compressed-key bytes
#define ZHA_NODE_BYTES (4u + ZHA_KB + 8u * ZHA_R + 4u * ZHA_R)
static_assert(ZHA_NODE_BYTES == 4292u, "zha_tree_k's node is 4,292 bytes a KV head: Forge's lower.rs sizes the plane with that constant");

__host__ __device__ __forceinline__ u32 zha_n1(u32 max_seq) { return (max_seq + ZHA_C - 1u) / ZHA_C; }
__host__ __device__ __forceinline__ u32 zha_n2(u32 max_seq) { return (max_seq + ZHA_C * ZHA_C - 1u) / (ZHA_C * ZHA_C); }

struct ZhaTree {
    u32* flags;
    signed char* k8;
    float2* bf;
    float* ks;
    u32 nodes;
    u32 n1;
};
__device__ __forceinline__ ZhaTree zha_tree_of(unsigned char* tree, u32 max_seq) {
    ZhaTree t;
    t.n1 = zha_n1(max_seq);
    t.nodes = t.n1 + zha_n2(max_seq);
    const size_t n = (size_t)KV_HEADS * t.nodes;
    t.flags = reinterpret_cast<u32*>(tree);
    t.k8 = reinterpret_cast<signed char*>(tree + 4u * n);
    t.bf = reinterpret_cast<float2*>(tree + 4u * n + (size_t)ZHA_KB * n);
    t.ks = reinterpret_cast<float*>(tree + 4u * n + (size_t)ZHA_KB * n + 8u * ZHA_R * n);
    return t;
}
// A node's index among the KV head's flags; its keys at slot * ZHA_KB, its (bhat, F) and scales at slot * ZHA_R.
__device__ __forceinline__ size_t zha_slot(const ZhaTree& t, u32 kvh, u32 node) { return (size_t)kvh * t.nodes + node; }
// Reference r's compressed key at dimension d of the node at `slot`.
__device__ __forceinline__ float zha_khat(const ZhaTree& t, size_t slot, u32 r, u32 d) {
    return (float)t.k8[slot * ZHA_KB + r * HEAD_DIM + d] * t.ks[slot * ZHA_R + r];
}

// What a build's CTA shares.
struct ZhaBuildShared {
    union {
        __half keys[ZHA_C * HEAD_DIM];  // a leaf: [key][dim], f16 as cached
        float rotp[ZHA_R * ROT_DIMS];  // a level-2 node
    };
    float w[ZHA_R * ZHA_C];  // each reference's weights over the 64 keys or children
    float lmass[ZHA_R];  // each reference's log mass
    float red[2u * 8u * ZHA_R];  // zha_store_node's two cross-warp reductions
};

// Reference query `ref`'s dimension d rotated to position `pos`.
__device__ __forceinline__ float zha_rot(const __half* ref, u32 d, u32 pos, const float* rope_cos, const float* rope_sin) {
    if (d >= ROT_DIMS) return __half2float(ref[d]);
    const u32 h = ROT_DIMS / 2u, j = d % h;
    const size_t i = (size_t)pos * h + j;
    const float c = rope_cos[i], s = rope_sin[i];
    return d < h ? __half2float(ref[j]) * c - __half2float(ref[j + h]) * s : __half2float(ref[j]) * s + __half2float(ref[j + h]) * c;
}

// Store a node built in f32.
template <typename Ref>
__device__ __forceinline__ void zha_store_node(const ZhaTree& t, size_t slot, const float* acc, const Ref& qref, ZhaBuildShared& sm) {
    const u32 d = threadIdx.x, lane = d & 31u, warp = d >> 5u;
    if (d < HEAD_DIM) {
        for (u32 r = 0u; r < ZHA_R; ++r) {
            const float am = warp_max(fabsf(acc[r]));
            if (lane == 0u) sm.red[warp * ZHA_R + r] = am;
        }
    }
    __syncthreads();
    if (d < HEAD_DIM) {
        for (u32 r = 0u; r < ZHA_R; ++r) {
            float am = 0.0f;
            for (u32 s = 0u; s < 8u; ++s) am = fmaxf(am, sm.red[s * ZHA_R + r]);
            // The scale and its reciprocal are written out correctly rounded: the stored key is the format's value.
            const float scale = __fmul_rn(am, 1.0f / 127.0f), inv = scale > 0.0f ? __fdiv_rn(1.0f, scale) : 0.0f;
            const float q = fminf(fmaxf(rintf(__fmul_rn(acc[r], inv)), -127.0f), 127.0f);
            t.k8[slot * ZHA_KB + r * HEAD_DIM + d] = (signed char)q;
            const float part = warp_sum(qref(r) * (q * scale));
            if (lane == 0u) sm.red[(8u + warp) * ZHA_R + r] = part;
            if (d == 0u) t.ks[slot * ZHA_R + r] = scale;
        }
    }
    __syncthreads();
    if (d < ZHA_R) {
        float dot = 0.0f;
        for (u32 s = 0u; s < 8u; ++s) dot += sm.red[(8u + s) * ZHA_R + d];
        t.bf[slot * ZHA_R + d] = make_float2(sm.lmass[d] - dot, sm.lmass[d]);
    }
}

// Summarize leaf `chunk` of KV head `kvh`.
__device__ __forceinline__ void zha_build_leaf(const ZhaTree& t, const __half* kvq, u32 max_seq, const __half* refq,
                                               const float* rope_cos, const float* rope_sin, u32 kvh, u32 chunk,
                                               ZhaBuildShared& sm) {
    const u32 d = threadIdx.x, lane = d & 31u, warp = d >> 5u;
    const size_t slot = zha_slot(t, kvh, chunk);
    __syncthreads();  // the shared bytes' last user is done
    if (chunk == 0u) {
        if (d < HEAD_DIM) for (u32 i = d; i < ZHA_KB; i += HEAD_DIM) t.k8[slot * ZHA_KB + i] = 0;
        if (d < ZHA_R) {
            t.bf[slot * ZHA_R + d] = make_float2(NEG_INF, NEG_INF);
            t.ks[slot * ZHA_R + d] = 0.0f;
        }
        return;
    }
    const u32 p0 = chunk * ZHA_C, last = p0 + ZHA_C - 1u;
    // The cache's K is dimension-major in groups of four (`k_t_index`).
    if (d < HEAD_DIM) {
        const u32 plane = d & 63u, j0 = (d >> 6u) * 16u;
        const uint2* src = reinterpret_cast<const uint2*>(kvq) + ((size_t)(kvh * HD4 + plane) * max_seq + p0 + j0);
        uint2* dst = reinterpret_cast<uint2*>(sm.keys);
        for (u32 j = 0u; j < 16u; ++j) dst[(size_t)(j0 + j) * HD4 + plane] = src[j];
    }
    __syncthreads();
    if (warp < 8u) {
        for (u32 h = 0u; h < 2u; ++h) {
            const u32 r = warp + 8u * h;
            const __half* ref = refq + (kvh * ZHA_R + r) * HEAD_DIM;
            float qv[8];
            for (u32 e = 0u; e < 8u; ++e) qv[e] = zha_rot(ref, 8u * lane + e, last, rope_cos, rope_sin);
            float l0 = 0.0f, l1 = 0.0f;  // this lane keeps keys lane and lane + 32
            for (u32 j = 0u; j < ZHA_C; ++j) {
                float a = 0.0f;
                for (u32 e = 0u; e < 8u; ++e) a += qv[e] * __half2float(sm.keys[j * HEAD_DIM + 8u * lane + e]);
                a = warp_sum(a);
                if (j == lane) l0 = a;
                if (j == lane + 32u) l1 = a;
            }
            const float m = warp_max(fmaxf(l0, l1));
            const float e0 = expf(l0 - m), e1 = expf(l1 - m);
            const float z = warp_sum(e0 + e1);
            sm.w[r * ZHA_C + lane] = e0 / z;
            sm.w[r * ZHA_C + lane + 32u] = e1 / z;
            if (lane == 0u) sm.lmass[r] = m + logf(z);
        }
    }
    __syncthreads();
    float acc[ZHA_R];
    for (u32 r = 0u; r < ZHA_R; ++r) {
        acc[r] = 0.0f;
        if (d < HEAD_DIM) for (u32 j = 0u; j < ZHA_C; ++j) acc[r] += sm.w[r * ZHA_C + j] * __half2float(sm.keys[j * HEAD_DIM + d]);
    }
    auto qref = [&](u32 r) { return zha_rot(refq + (kvh * ZHA_R + r) * HEAD_DIM, d < HEAD_DIM ? d : 0u, last, rope_cos, rope_sin); };
    zha_store_node(t, slot, acc, qref, sm);
}

// Merge level-2 node `node` of KV head `kvh` from its 64 built leaves.
__device__ __forceinline__ void zha_build_parent(const ZhaTree& t, const __half* refq, const float* rope_cos, const float* rope_sin,
                                                 u32 kvh, u32 node, ZhaBuildShared& sm) {
    const u32 d = threadIdx.x, lane = d & 31u, warp = d >> 5u;
    const u32 last = (node + 1u) * ZHA_C * ZHA_C - 1u;
    const size_t slot = zha_slot(t, kvh, t.n1 + node);
    __syncthreads();
    for (u32 i = d; i < ZHA_R * ROT_DIMS; i += blockDim.x) {
        sm.rotp[i] = zha_rot(refq + (kvh * ZHA_R + i / ROT_DIMS) * HEAD_DIM, i % ROT_DIMS, last, rope_cos, rope_sin);
    }
    __syncthreads();
    if (warp < 8u) {
        for (u32 h = 0u; h < 2u; ++h) {
            const u32 r = warp + 8u * h;
            const __half* ref = refq + (kvh * ZHA_R + r) * HEAD_DIM;
            float s2[2];
            for (u32 k2 = 0u; k2 < 2u; ++k2) {  // this lane keeps children lane and lane + 32
                const u32 c = node * ZHA_C + lane + 32u * k2;
                const size_t cs = zha_slot(t, kvh, c);
                float corr = 0.0f;
                for (u32 e = 0u; e < ROT_DIMS; ++e) {
                    corr += (sm.rotp[r * ROT_DIMS + e] - zha_rot(ref, e, c * ZHA_C + ZHA_C - 1u, rope_cos, rope_sin)) * zha_khat(t, cs, r, e);
                }
                s2[k2] = t.bf[cs * ZHA_R + r].y + corr;
            }
            const float m = warp_max(fmaxf(s2[0], s2[1]));
            const float e0 = expf(s2[0] - m), e1 = expf(s2[1] - m);
            const float z = warp_sum(e0 + e1);
            sm.w[r * ZHA_C + lane] = e0 / z;
            sm.w[r * ZHA_C + lane + 32u] = e1 / z;
            if (lane == 0u) sm.lmass[r] = m + logf(z);
        }
    }
    __syncthreads();
    float acc[ZHA_R];
    for (u32 r = 0u; r < ZHA_R; ++r) {
        acc[r] = 0.0f;
        if (d < HEAD_DIM) {
            for (u32 k = 0u; k < ZHA_C; ++k) acc[r] += sm.w[r * ZHA_C + k] * zha_khat(t, zha_slot(t, kvh, node * ZHA_C + k), r, d);
        }
    }
    auto qref = [&](u32 r) {
        return d < ROT_DIMS ? sm.rotp[r * ROT_DIMS + d] : __half2float(refq[(kvh * ZHA_R + r) * HEAD_DIM + (d < HEAD_DIM ? d : 0u)]);
    };
    zha_store_node(t, slot, acc, qref, sm);
}

// The prompt pass's builds Grid (chunk, KV head) over the capacity.
//! entry zha_build_leaves
//! Summarize every 64-key chunk the prompt's rows have completed that the tree lacks.
extern "C" __global__ __launch_bounds__(WG_SIZE) void zha_build_leaves(
    const __half* __restrict__ kvq, unsigned char* __restrict__ zha_tree_k, const __half* __restrict__ zha_refq,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin, u32 max_seq, u32 request_last_prompt_position
) {
    const u32 chunk = blockIdx.x, kvh = blockIdx.y, end = request_last_prompt_position + 1u;
    const ZhaTree t = zha_tree_of(zha_tree_k, max_seq);
    if (chunk >= t.n1 || (chunk + 1u) * ZHA_C > end || t.flags[zha_slot(t, kvh, chunk)] != 0u) return;
    __shared__ ZhaBuildShared sm;
    zha_build_leaf(t, kvq, max_seq, zha_refq, rope_cos, rope_sin, kvh, chunk, sm);
    __syncthreads();
    if (threadIdx.x == 0u) t.flags[zha_slot(t, kvh, chunk)] = 1u;
}

//! entry zha_build_level
//! Merge every level-2 node the prompt's rows have completed that the tree lacks.
extern "C" __global__ __launch_bounds__(WG_SIZE) void zha_build_level(
    unsigned char* __restrict__ zha_tree_k, const __half* __restrict__ zha_refq,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin, u32 max_seq, u32 request_last_prompt_position
) {
    const u32 node = blockIdx.x, kvh = blockIdx.y, end = request_last_prompt_position + 1u;
    const ZhaTree t = zha_tree_of(zha_tree_k, max_seq);
    if (node >= zha_n2(max_seq) || (node + 1u) * ZHA_C * ZHA_C > end || t.flags[zha_slot(t, kvh, t.n1 + node)] != 0u) return;
    __shared__ ZhaBuildShared sm;
    zha_build_parent(t, zha_refq, rope_cos, rope_sin, kvh, node, sm);
    __syncthreads();
    if (threadIdx.x == 0u) t.flags[zha_slot(t, kvh, t.n1 + node)] = 1u;
}

// The decode router Each decode cycle of the routed graph, per attention layer.
#ifndef MTP_ROWS
#error "qwen38_zha.cuh is included after MTP_ROWS is defined"
#endif
// The verify rows whose queries may route (`zha_rows`, default 8).
#define ZHA_ROUTE_ROWS (MTP_ROWS < 8u ? MTP_ROWS : 8u)
#define ZHA_Q (ZHA_ROUTE_ROWS * GROUP_SIZE)  // routed queries a KV head a cycle, at most
#define ZHA_SEL_HEAD 32u
#define ZHA_POS_INF 3.4e38f
// zha_sel's header words.
#define ZHA_H_COUNT 0u  // the list's length
#define ZHA_H_ALL 1u
#define ZHA_H_NC 2u
#define ZHA_H_NCAND 3u  // level-1 candidates
#define ZHA_H_N2C 4u  // complete level-2 nodes routed (0: one level)
#define ZHA_H_PARENTS 5u  // level-2 nodes any query selected
#define ZHA_H_ROUTED 6u  // routed chunks any query selected
#define ZHA_H_QUERIES 7u  // routed queries (verifier rows x 6)
#define ZHA_H_OWN2 8u  // level-2 selections summed over the queries
#define ZHA_H_OWN1 9u  // level-1 selections summed over the queries
#define ZHA_H_TICKET 10u  // zha_select's last-arriver counter (it resets it)

__host__ __device__ __forceinline__ u32 zha_sel_stride(u32 max_seq) { return ZHA_SEL_HEAD + 2u * zha_n1(max_seq) + 2u + 2u * ZHA_Q + ZHA_MAX_LEAVES / 32u; }
__host__ __device__ __forceinline__ u32 zha_list_at(u32) { return ZHA_SEL_HEAD; }
__host__ __device__ __forceinline__ u32 zha_cand_at(u32 max_seq) { return ZHA_SEL_HEAD + zha_n1(max_seq) + 2u; }
__host__ __device__ __forceinline__ u32 zha_mask_at(u32 max_seq) { return ZHA_SEL_HEAD + 2u * zha_n1(max_seq) + 2u; }
__host__ __device__ __forceinline__ u32 zha_bits_at(u32 max_seq) { return zha_mask_at(max_seq) + 2u * ZHA_Q; }

__device__ __forceinline__ float zha_warp_min(float v) {
    v = fminf(v, __shfl_xor_sync(FULL_MASK, v, 16)); v = fminf(v, __shfl_xor_sync(FULL_MASK, v, 8));
    v = fminf(v, __shfl_xor_sync(FULL_MASK, v, 4)); v = fminf(v, __shfl_xor_sync(FULL_MASK, v, 2));
    return fminf(v, __shfl_xor_sync(FULL_MASK, v, 1));
}

// Scoring a node on tensor cores.
__device__ __forceinline__ void mma_f16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1);
__device__ __forceinline__ void ldsm_x4(u32 (&r)[4], const void* p);
#define ZHA_QTILES ((ZHA_Q + 15u) / 16u)
typedef __half ZhaQueryRow[HEAD_DIM + 8u];  // a staged query, its row padded as the attention's (ldmatrix)
// The KV head's routed queries into `rows` (16 a tile, zero past `queries`); every thread of the CTA calls it.
__device__ __forceinline__ void zha_stage_queries(ZhaQueryRow* rows, const float* mtp_rq, u32 kvh, u32 queries) {
    const u32 qtiles = (queries + 15u) / 16u;
    for (u32 idx = threadIdx.x; idx < qtiles * 16u * (HEAD_DIM / 4u); idx += blockDim.x) {
        const u32 qi = idx / (HEAD_DIM / 4u), d = 4u * (idx % (HEAD_DIM / 4u));
        __half2 lo = __floats2half2_rn(0.0f, 0.0f), hi = lo;
        if (qi < queries) {
            const u32 row = qi / GROUP_SIZE, head = kvh * GROUP_SIZE + qi % GROUP_SIZE;
            const float4 q = *reinterpret_cast<const float4*>(mtp_rq + (size_t)row * 2u * Q_WIDTH + head * 2u * HEAD_DIM + d);
            lo = __halves2half2(__float2half_rn(q.x * 0.0625f), __float2half_rn(q.y * 0.0625f));
            hi = __halves2half2(__float2half_rn(q.z * 0.0625f), __float2half_rn(q.w * 0.0625f));
        }
        *reinterpret_cast<__half2*>(&rows[qi][d]) = lo;
        *reinterpret_cast<__half2*>(&rows[qi][d + 2u]) = hi;
    }
}
// The node at `slot` against the tile `rows`: v[i] is query g + 8 i's score, in every lane of group g.
__device__ __forceinline__ void zha_score_tile(const ZhaTree& t, size_t slot, u32 active, const ZhaQueryRow* rows, float (&v)[2]) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2u, tt = lane & 3u;
    // This lane's columns of C: references 2t, 2t + 1 of each n8 tile, their scales and biases.
    float rs[4], rb[4];
    for (u32 e = 0u; e < 4u; ++e) {
        const u32 r = 8u * (e >> 1u) + 2u * tt + (e & 1u);
        const bool on = r < active;
        rs[e] = on ? t.ks[slot * ZHA_R + r] : 0.0f;
        rb[e] = on ? t.bf[slot * ZHA_R + r].x : NEG_INF;
    }
    const bool two = active > 8u;
    // This lane's rows of B: references g and g + 8, two dimensions at 16 ks + 2t and two at + 8, int8 to f16.
    const signed char* k0 = t.k8 + slot * ZHA_KB + g * HEAD_DIM + 2u * tt;
    const signed char* k1 = k0 + 8u * HEAD_DIM;
    auto pair = [](const signed char* k) {
        const __half2 h = __floats2half2_rn((float)k[0], (float)k[1]);
        return *reinterpret_cast<const u32*>(&h);
    };
    float c0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, c1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 4
    for (u32 ks = 0u; ks < HEAD_DIM / 16u; ++ks) {
        u32 a[4];
        ldsm_x4(a, &rows[lane & 15u][16u * ks + 8u * (lane >> 4u)]);
        mma_f16(c0, a[0], a[1], a[2], a[3], pair(k0 + 16u * ks), pair(k0 + 16u * ks + 8u));
        if (two) mma_f16(c1, a[0], a[1], a[2], a[3], pair(k1 + 16u * ks), pair(k1 + 16u * ks + 8u));
    }
    #pragma unroll
    for (u32 i = 0u; i < 2u; ++i) {
        float x = fmaxf(fmaxf(c0[2u * i] * rs[0] + rb[0], c0[2u * i + 1u] * rs[1] + rb[1]),
                        fmaxf(c1[2u * i] * rs[2] + rb[2], c1[2u * i + 1u] * rs[3] + rb[3]));
        x = fmaxf(x, __shfl_xor_sync(FULL_MASK, x, 1));
        v[i] = fmaxf(x, __shfl_xor_sync(FULL_MASK, x, 2));
    }
}

// zha_score_tile over the first `qtiles` tiles of `rows` at once (QT at most), k-step outermost.
template<u32 QT>
__device__ __forceinline__ void zha_score_tiles(const ZhaTree& t, size_t slot, u32 active, const ZhaQueryRow* rows, u32 qtiles,
                                                float (&v)[QT][2]) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2u, tt = lane & 3u;
    float rs[4], rb[4];
    for (u32 e = 0u; e < 4u; ++e) {
        const u32 r = 8u * (e >> 1u) + 2u * tt + (e & 1u);
        const bool on = r < active;
        rs[e] = on ? t.ks[slot * ZHA_R + r] : 0.0f;
        rb[e] = on ? t.bf[slot * ZHA_R + r].x : NEG_INF;
    }
    const bool two = active > 8u;
    const signed char* k0 = t.k8 + slot * ZHA_KB + g * HEAD_DIM + 2u * tt;
    const signed char* k1 = k0 + 8u * HEAD_DIM;
    auto pair = [](const signed char* k) {
        const unsigned short w = *reinterpret_cast<const unsigned short*>(k);
        const __half2 h = __floats2half2_rn((float)(signed char)(w & 0xffu), (float)(signed char)(w >> 8u));
        return *reinterpret_cast<const u32*>(&h);
    };
    float c0[QT][4], c1[QT][4];
    #pragma unroll
    for (u32 qt = 0u; qt < QT; ++qt)
        #pragma unroll
        for (u32 e = 0u; e < 4u; ++e) { c0[qt][e] = 0.0f; c1[qt][e] = 0.0f; }
    #pragma unroll 4
    for (u32 ks = 0u; ks < HEAD_DIM / 16u; ++ks) {
        const u32 b00 = pair(k0 + 16u * ks), b01 = pair(k0 + 16u * ks + 8u);
        const u32 b10 = two ? pair(k1 + 16u * ks) : 0u, b11 = two ? pair(k1 + 16u * ks + 8u) : 0u;
        #pragma unroll
        for (u32 qt = 0u; qt < QT; ++qt) {
            if (qt >= qtiles) break;
            u32 a[4];
            ldsm_x4(a, &rows[16u * qt + (lane & 15u)][16u * ks + 8u * (lane >> 4u)]);
            mma_f16(c0[qt], a[0], a[1], a[2], a[3], b00, b01);
            if (two) mma_f16(c1[qt], a[0], a[1], a[2], a[3], b10, b11);
        }
    }
    #pragma unroll
    for (u32 qt = 0u; qt < QT; ++qt) {
        #pragma unroll
        for (u32 i = 0u; i < 2u; ++i) {
            float x = fmaxf(fmaxf(c0[qt][2u * i] * rs[0] + rb[0], c0[qt][2u * i + 1u] * rs[1] + rb[1]),
                            fmaxf(c1[qt][2u * i] * rs[2] + rb[2], c1[qt][2u * i + 1u] * rs[3] + rb[3]));
            x = fmaxf(x, __shfl_xor_sync(FULL_MASK, x, 1));
            v[qt][i] = fmaxf(x, __shfl_xor_sync(FULL_MASK, x, 2));
        }
    }
}

__device__ __forceinline__ float zha_threshold64(const float* s, u32 n, float p) {
    const u32 lane = threadIdx.x & 31u;
    const float s0 = lane < n ? s[lane] : NEG_INF, s1 = lane + 32u < n ? s[lane + 32u] : NEG_INF;
    const float m = warp_max(fmaxf(s0, s1));
    if (m <= NEG_INF) return ZHA_POS_INF;
    float lo = zha_warp_min(fminf(s0 > NEG_INF ? s0 : ZHA_POS_INF, s1 > NEG_INF ? s1 : ZHA_POS_INF));
    const float e0 = s0 > NEG_INF ? expf(s0 - m) : 0.0f, e1 = s1 > NEG_INF ? expf(s1 - m) : 0.0f;
    auto mass = [&](float tau) {
        float a = 0.0f;
        if (s0 > NEG_INF && s0 >= tau) a += e0;
        if (s1 > NEG_INF && s1 >= tau) a += e1;
        return warp_sum(a);
    };
    const float target = p * mass(lo);
    float hi = m;
    if (mass(hi) >= target) return hi;
    for (u32 it = 0u; it < 24u; ++it) {
        const float mid = 0.5f * (lo + hi);
        const u32 below = (u32)(__popc(__ballot_sync(FULL_MASK, s0 >= lo && s0 < mid)) + __popc(__ballot_sync(FULL_MASK, s1 >= lo && s1 < mid)));
        const u32 above = (u32)(__popc(__ballot_sync(FULL_MASK, s0 >= mid && s0 < hi)) + __popc(__ballot_sync(FULL_MASK, s1 >= mid && s1 < hi)));
        const bool up = mass(mid) >= target;
        if (up) lo = mid; else hi = mid;
        if ((up ? above : below) <= 1u) break;  // zha_settled
    }
    return lo;
}
__device__ __forceinline__ float zha_threshold_cta(const float* sc, u32 n, float p, float* red) {
    const u32 lidx = threadIdx.x, lane = lidx & 31u, warp = lidx >> 5u, tpg = blockDim.x, warps = tpg >> 5u;
    auto reduce = [&](float v, u32 op) {  // 0 sum, 1 max, 2 min
        v = op == 1u ? warp_max(v) : op == 2u ? zha_warp_min(v) : warp_sum(v);
        __syncthreads();
        if (lane == 0u) red[warp] = v;
        __syncthreads();
        float r = red[0];
        for (u32 s = 1u; s < warps; ++s) r = op == 1u ? fmaxf(r, red[s]) : op == 2u ? fminf(r, red[s]) : r + red[s];
        return r;
    };
    float m = NEG_INF, lo = ZHA_POS_INF;
    for (u32 i = lidx; i < n; i += tpg) {
        const float s = sc[i];
        if (s > NEG_INF) { m = fmaxf(m, s); lo = fminf(lo, s); }
    }
    m = reduce(m, 1u);
    lo = reduce(lo, 2u);
    if (m <= NEG_INF) return ZHA_POS_INF;
    auto mass = [&](float tau) {
        float a = 0.0f;
        for (u32 i = lidx; i < n; i += tpg) {
            const float s = sc[i];
            if (s > NEG_INF && s >= tau) a += expf(s - m);
        }
        return reduce(a, 0u);
    };
    const float target = p * mass(lo);
    float hi = m;
    if (mass(hi) >= target) return hi;
    for (u32 it = 0u; it < 24u; ++it) {
        // One walk a halving: the mass at the midpoint, and the scores on either side of it (zha_settled).
        const float mid = 0.5f * (lo + hi);
        float a = 0.0f;
        u32 below = 0u, above = 0u;
        for (u32 i = lidx; i < n; i += tpg) {
            const float s = sc[i];
            if (s > NEG_INF && s >= mid) a += expf(s - m);
            below += s >= lo && s < mid ? 1u : 0u;
            above += s >= mid && s < hi ? 1u : 0u;
        }
        a = warp_sum(a);
        u32 packed = below + 65536u * above;  // at most 4,096 scores a side
        for (u32 o = 16u; o != 0u; o >>= 1u) packed += __shfl_xor_sync(FULL_MASK, packed, o);
        __syncthreads();
        if (lane == 0u) { red[warp] = a; red[warps + warp] = __uint_as_float(packed); }
        __syncthreads();
        float total = red[0];
        u32 counts = __float_as_uint(red[warps]);
        for (u32 s = 1u; s < warps; ++s) { total += red[s]; counts += __float_as_uint(red[warps + s]); }
        const bool up = total >= target;
        if (up) lo = mid; else hi = mid;
        if ((up ? counts >> 16u : counts & 0xffffu) <= 1u) break;  // zha_settled
    }
    return lo;
}

// A CTA a KV head, 1,024 threads.
#define ZHA_TOP_THREADS 1024u
//! entry zha_route_top
//! Keep the tree current with the committed keys, route the top level, and list the level-1 candidates.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(ZHA_TOP_THREADS) void zha_route_top(
    const u32* __restrict__ pos, const __half* __restrict__ kvq, unsigned char* __restrict__ zha_tree_k,
    const __half* __restrict__ zha_refq, const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    const float* __restrict__ mtp_rq, u32* __restrict__ zha_sel, u32 max_seq,
    u32 zha_p, u32 zha_levels, u32 zha_refs, u32 zha_rows, u32 zha_from
) {
    union TopShared {
        ZhaBuildShared build;
        struct {
            float top[ZHA_Q * ZHA_C];
            ZhaQueryRow q[ZHA_QTILES * 16u];  // the routed queries, staged for the tile scorer
        } route;
    };
    static_assert(sizeof(TopShared) <= 40960u, "the top level's shared bytes stay static (48 KiB with its counters)");
    __shared__ __align__(16) TopShared sm;
    __shared__ u32 pending[65];
    __shared__ u32 parents[3];
    const u32 lidx = threadIdx.x, lane = lidx & 31u, warp = lidx >> 5u;
    const u32 kvh = blockIdx.x, base = pos[0];
    const u32 steps = min(MTP_ROWS, max_seq - min(base, max_seq));
    const u32 routed = min(min(steps, ZHA_ROUTE_ROWS), max(zha_rows, 1u));  // the verify rows whose queries route
    const u32 n_c = min(base / ZHA_C, ZHA_MAX_LEAVES), n2c = n_c / ZHA_C;
    const ZhaTree t = zha_tree_of(zha_tree_k, max_seq);
    u32* sel = zha_sel + (size_t)kvh * zha_sel_stride(max_seq);
    u32* cand = sel + zha_cand_at(max_seq);
    u32* mask2 = sel + zha_mask_at(max_seq);

    // Maintenance: every complete leaf, then every complete level-2 node, that is not built.
    for (u32 level = 1u; level <= 2u; ++level) {
        const u32 complete = level == 1u ? n_c : n2c, first = level == 1u ? 0u : t.n1;
        for (;;) {
            if (lidx == 0u) pending[0] = 0u;
            __syncthreads();
            for (u32 c = lidx; c < complete; c += ZHA_TOP_THREADS) {
                if (t.flags[zha_slot(t, kvh, first + c)] == 0u) {
                    const u32 k = atomicAdd(&pending[0], 1u);
                    if (k < 64u) pending[1u + k] = c;
                }
            }
            __syncthreads();
            const u32 found = pending[0];
            for (u32 k = 0u; k < min(found, 64u); ++k) {
                const u32 c = pending[1u + k];
                if (level == 1u) zha_build_leaf(t, kvq, max_seq, zha_refq, rope_cos, rope_sin, kvh, c, sm.build);
                else zha_build_parent(t, zha_refq, rope_cos, rope_sin, kvh, c, sm.build);
                __syncthreads();
                if (lidx == 0u) t.flags[zha_slot(t, kvh, first + c)] = 1u;
            }
            __syncthreads();
            if (found <= 64u) break;
        }
    }

    // `zha_from` is the selection's gate, which sends a request here once its context reaches it.
    const bool all = zha_p >= 1000u || n_c <= 1u || base < zha_from;
    const bool two = !all && zha_levels >= 2u && n2c > 0u;
    const u32 active = min(max(zha_refs, 1u), ZHA_R);
    const float p = (float)zha_p / 1000.0f;
    const u32 queries = routed * GROUP_SIZE;
    if (lidx < 3u) parents[lidx] = 0u;
    __syncthreads();
    if (two) {
        // The complete level-2 nodes scored for the routed queries, a warp a (node, tile of queries) (zha_score_tile).
        zha_stage_queries(sm.route.q, mtp_rq, kvh, queries);
        __syncthreads();
        const u32 qtiles = (queries + 15u) / 16u, g = lane >> 2u;
        for (u32 item = warp; item < n2c * qtiles; item += ZHA_TOP_THREADS / 32u) {
            const u32 node = item % n2c, qt = item / n2c;
            float v[2];
            zha_score_tile(t, zha_slot(t, kvh, t.n1 + node), active, sm.route.q + 16u * qt, v);
            for (u32 i = 0u; i < 2u; ++i) {
                const u32 qi = 16u * qt + g + 8u * i;
                if ((lane & 3u) == 0u && qi < queries) sm.route.top[qi * n2c + node] = v[i];
            }
        }
        __syncthreads();
        for (u32 qi = warp; qi < queries; qi += ZHA_TOP_THREADS / 32u) {
            const float tau = zha_threshold64(sm.route.top + qi * n2c, n2c, p);
            const bool on0 = lane < n2c && sm.route.top[qi * n2c + lane] >= tau;
            const bool on1 = lane + 32u < n2c && sm.route.top[qi * n2c + lane + 32u] >= tau;
            const u32 m0 = __ballot_sync(FULL_MASK, on0), m1 = __ballot_sync(FULL_MASK, on1);
            if (lane == 0u) {
                mask2[2u * qi] = m0;
                mask2[2u * qi + 1u] = m1;
                atomicOr(&parents[0], m0);
                atomicOr(&parents[1], m1);
                atomicAdd(&parents[2], (u32)(__popc(m0) + __popc(m1)));
            }
        }
        __syncthreads();
    }
    // The candidates, ascending: a selected parent's children (parent 0's from chunk 1), then the orphans.
    const u32 u0 = parents[0], u1 = parents[1];
    const u32 chosen = (u32)(__popc(u0) + __popc(u1));
    const bool zero = (u0 & 1u) != 0u;
    u32 n_cand = 0u;
    if (two) {
        for (u32 i = lidx; i < n2c * ZHA_C; i += ZHA_TOP_THREADS) {
            const u32 parent = i / ZHA_C, k = i % ZHA_C;
            const bool on = parent < 32u ? ((u0 >> parent) & 1u) != 0u : ((u1 >> (parent - 32u)) & 1u) != 0u;
            if (!on || (parent == 0u && k == 0u)) continue;
            const u32 below = parent < 32u ? (u32)__popc(u0 & ((1u << parent) - 1u))
                                           : (u32)(__popc(u0) + __popc(u1 & ((1u << (parent - 32u)) - 1u)));
            cand[below * ZHA_C + k - (zero ? 1u : 0u)] = i;
        }
        const u32 children = chosen * ZHA_C - (zero ? 1u : 0u);
        for (u32 c = n2c * ZHA_C + lidx; c < n_c; c += ZHA_TOP_THREADS) cand[children + c - n2c * ZHA_C] = c;
        n_cand = children + n_c - n2c * ZHA_C;
    } else if (!all) {
        for (u32 c = 1u + lidx; c < n_c; c += ZHA_TOP_THREADS) cand[c - 1u] = c;
        n_cand = n_c - 1u;
    }
    // zha_select's union and count for this layer start empty.
    for (u32 w = lidx; w < ZHA_MAX_LEAVES / 32u; w += ZHA_TOP_THREADS) sel[zha_bits_at(max_seq) + w] = 0u;
    const u32 tail_end = (base + steps + ZHA_C - 1u) / ZHA_C;
    if (all) {
        u32* list = sel + zha_list_at(max_seq);
        for (u32 c = lidx; c < tail_end; c += ZHA_TOP_THREADS) list[c] = c;
    }
    if (lidx == 0u) {
        sel[ZHA_H_COUNT] = all ? tail_end : 0u;
        sel[ZHA_H_ROUTED] = 0u;
        sel[ZHA_H_OWN1] = 0u;
        sel[ZHA_H_ALL] = all ? 1u : 0u;
        sel[ZHA_H_NC] = n_c;
        sel[ZHA_H_NCAND] = n_cand;
        sel[ZHA_H_N2C] = two ? n2c : 0u;
        sel[ZHA_H_PARENTS] = chosen;
        sel[ZHA_H_QUERIES] = queries;
        sel[ZHA_H_OWN2] = parents[2];
    }
}

// Grid (KV head, block of ZHA_SB candidates) over the capacity's leaves.
#define ZHA_SB 8u
//! entry zha_score
//! Score the level-1 candidates for the KV head's routed queries on tensor cores, a warp a candidate.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(WG_SIZE) void zha_score(
    const u32* __restrict__ zha_sel, const unsigned char* __restrict__ zha_tree_k, const float* __restrict__ mtp_rq,
    float* __restrict__ zha_scores, u32 max_seq, u32 zha_refs
) {
    __shared__ __align__(16) ZhaQueryRow sq[ZHA_QTILES * 16u];
    const u32 lane = threadIdx.x & 31u, warp = threadIdx.x >> 5u, g = lane >> 2u;
    const u32 kvh = blockIdx.x, c = blockIdx.y * ZHA_SB + warp;
    const u32* sel = zha_sel + (size_t)kvh * zha_sel_stride(max_seq);
    const u32 n_cand = sel[ZHA_H_NCAND];
    if (sel[ZHA_H_ALL] != 0u || blockIdx.y * ZHA_SB >= n_cand) return;
    const ZhaTree t = zha_tree_of(const_cast<unsigned char*>(zha_tree_k), max_seq);
    const u32 queries = min(sel[ZHA_H_QUERIES], ZHA_Q), active = min(max(zha_refs, 1u), ZHA_R);
    zha_stage_queries(sq, mtp_rq, kvh, queries);
    __syncthreads();
    if (c >= n_cand) return;
    const size_t slot = zha_slot(t, kvh, sel[zha_cand_at(max_seq) + c]);
    float* out = zha_scores + (size_t)kvh * ZHA_Q * t.n1 + c;
    const u32 qtiles = (queries + 15u) / 16u;
    float v[ZHA_QTILES][2];
    zha_score_tiles<ZHA_QTILES>(t, slot, active, sq, qtiles, v);
    #pragma unroll
    for (u32 qt = 0u; qt < ZHA_QTILES; ++qt)
        for (u32 i = 0u; i < 2u; ++i) {
            const u32 qi = 16u * qt + g + 8u * i;
            if ((lane & 3u) == 0u && qt < qtiles && qi < queries) out[(size_t)qi * t.n1] = v[qt][i];
        }
}

// Grid (KV head, routed query).
//! entry zha_select
//! One routed query's top-p over its level-1 candidates into the KV head's union; its last query writes the chunk list.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(WG_SIZE) void zha_select(
    const u32* __restrict__ pos, u32* __restrict__ zha_sel, const float* __restrict__ zha_scores, u32 max_seq, u32 zha_p
) {
    __shared__ float sc[ZHA_MAX_LEAVES];
    __shared__ float red[2u * WG_SIZE / 32u];
    __shared__ u32 mine;
    __shared__ u32 last;
    const u32 lidx = threadIdx.x, lane = lidx & 31u, warp = lidx >> 5u;
    const u32 kvh = blockIdx.x, qi = blockIdx.y, base = pos[0];
    const u32 steps = min(MTP_ROWS, max_seq - min(base, max_seq));
    u32* sel = zha_sel + (size_t)kvh * zha_sel_stride(max_seq);
    if (sel[ZHA_H_ALL] != 0u) return;
    const u32 queries = sel[ZHA_H_QUERIES], takers = max(queries, 1u);
    if (qi >= takers) return;
    if (qi < queries) {
        const u32* cand = sel + zha_cand_at(max_seq);
        const u32 n1 = zha_n1(max_seq), n_cand = sel[ZHA_H_NCAND], n2c = sel[ZHA_H_N2C];
        const u32 m0 = sel[zha_mask_at(max_seq) + 2u * qi], m1 = sel[zha_mask_at(max_seq) + 2u * qi + 1u];
        const float* s = zha_scores + ((size_t)kvh * ZHA_Q + qi) * n1;
        if (lidx == 0u) mine = 0u;
        for (u32 i = lidx; i < n_cand; i += WG_SIZE) {
            const u32 parent = cand[i] / ZHA_C;
            const bool member = n2c == 0u || parent >= n2c || ((parent < 32u ? m0 >> parent : m1 >> (parent - 32u)) & 1u) != 0u;
            sc[i] = member ? s[i] : NEG_INF;
        }
        __syncthreads();
        const float tau = zha_threshold_cta(sc, n_cand, (float)zha_p / 1000.0f, red);
        u32* bits = sel + zha_bits_at(max_seq);
        u32 count = 0u;
        for (u32 i = lidx; i < n_cand; i += WG_SIZE) {
            const float v = sc[i];
            if (v > NEG_INF && v >= tau) {
                const u32 c = cand[i];
                atomicOr(&bits[c / 32u], 1u << (c % 32u));
                ++count;
            }
        }
        if (count != 0u) atomicAdd(&mine, count);
        __syncthreads();
        if (lidx == 0u) atomicAdd(&sel[ZHA_H_OWN1], mine);
    }

    // The ticket: the KV head's last query to finish writes the list.
    __threadfence();
    __syncthreads();
    if (lidx == 0u) {
        const u32 drawn = atomicAdd(&sel[ZHA_H_TICKET], 1u);
        last = drawn == takers - 1u ? 1u : 0u;
        if (last != 0u) atomicExch(&sel[ZHA_H_TICKET], 0u);
    }
    __syncthreads();
    if (last == 0u || warp != 0u) return;
    __threadfence();

    const u32 tail_end = (base + steps + ZHA_C - 1u) / ZHA_C;
    u32* list = sel + zha_list_at(max_seq);
    const u32* union_bits = sel + zha_bits_at(max_seq);
    const u32 n_c = sel[ZHA_H_NC];
    u32 words[4], mine_bits = 0u;
    for (u32 k = 0u; k < 4u; ++k) {
        const u32 w = 4u * lane + k, lo = w * 32u;
        u32 v = union_bits[w];
        if (lo == 0u) v &= ~1u;
        if (lo >= n_c) v = 0u;
        else if (n_c - lo < 32u) v &= (1u << (n_c - lo)) - 1u;
        words[k] = v;
        mine_bits += (u32)__popc(v);
    }
    const u32 sink = n_c > 0u ? 1u : 0u;
    u32 inclusive = mine_bits;
    for (u32 o = 1u; o < 32u; o <<= 1u) {
        const u32 up = __shfl_up_sync(FULL_MASK, inclusive, o);
        if (lane >= o) inclusive += up;
    }
    const u32 routed_chunks = __shfl_sync(FULL_MASK, inclusive, 31);
    u32 at = sink + inclusive - mine_bits;
    for (u32 k = 0u; k < 4u; ++k) {
        u32 v = words[k];
        while (v != 0u) {
            const u32 b = (u32)__ffs((int)v) - 1u;
            list[at++] = (4u * lane + k) * 32u + b;
            v &= v - 1u;
        }
    }
    if (sink != 0u && lane == 0u) list[0] = 0u;
    for (u32 c = n_c + lane; c < tail_end; c += 32u) list[sink + routed_chunks + c - n_c] = c;
    if (lane == 0u) {
        sel[ZHA_H_ROUTED] = routed_chunks;
        sel[ZHA_H_COUNT] = sink + routed_chunks + (tail_end > n_c ? tail_end - n_c : 0u);
    }
}
