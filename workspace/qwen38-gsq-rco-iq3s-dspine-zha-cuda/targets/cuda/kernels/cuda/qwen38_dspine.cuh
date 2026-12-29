#pragma once
// The DSpine block drafter's shape and the helpers both translation units share.
#include "qwen38_ud_common.cuh"

#define DSPINE_MASK_TOKEN 248070u
#define DSPINE_ROWS 16u  // the block
#define DSPINE_LAYERS 5u
#define DSPINE_Q_HEADS 32u
#define DSPINE_KV_HEADS 8u
#define DSPINE_HEAD_DIM 128u
#define DSPINE_Q_WIDTH (DSPINE_Q_HEADS * DSPINE_HEAD_DIM)
#define DSPINE_KV_WIDTH (DSPINE_KV_HEADS * DSPINE_HEAD_DIM)
#define DSPINE_FEATURES (5u * HIDDEN)  // five taps a row
#define DSPINE_CODE 1024u  // the bridge's code
#define DSPINE_RANK 512u  // the bridge's gates, value and message
#define DSPINE_BRIDGE_EPS 1e-6f
#define DSPINE_TOP 16u  // the refinement's candidates a row
#define DSPINE_SHARD 1024u
#define DSPINE_SHARDS ((VOCAB + DSPINE_SHARD - 1u) / DSPINE_SHARD)
// The drafter's head reads a vocabulary prefix.
#define DSPINE_DRAFT_ROWS 98304u
#define DSPINE_WIDE_STEPS 64u
#define DSPINE_TAIL_TILE (ADDED_TOKENS_BASE / 16u)
static_assert(DSPINE_DRAFT_ROWS % DSPINE_SHARD == 0u && DSPINE_DRAFT_ROWS % 16u == 0u, "whole shards and tiles");
#define DSPINE_ROPE_LOG2_THETA 23.253496664211536f  // log2(1e7), RoPE over all 128 dimensions (NeoX pairs)
static_assert(DSPINE_KV_WIDTH == KV_WIDTH, "dspine_ring is priced at the target's kv_width");
// The draft layers whose `attn_v` and `ffn_down` the provider's Q4_K_M file holds at Q6_K (bit l: layer l).
#define DSPINE_Q6K_LAYERS ((1u << 2u) | (1u << 4u))
__device__ __forceinline__ bool dspine_q6k_layer(u32 layer) { return ((DSPINE_Q6K_LAYERS >> layer) & 1u) != 0u; }

// The five tapped target layers.
__device__ __forceinline__ u32 dspine_tap(u32 layer) {
    switch (layer) {
        case 2u: return 0u;
        case 17u: return 1u;
        case 32u: return 2u;
        case 47u: return 3u;
        case 62u: return 4u;
        default: return 5u;
    }
}

// dspine_ring, the drafter's context K/V: a ring of DSPINE_RING slots a draft layer, position p at slot p % DSPINE_RING.
#define DSPINE_RING 8192u
#define DSPINE_WINDOW (DSPINE_RING - 1u)
static_assert((DSPINE_RING & (DSPINE_RING - 1u)) == 0u, "a slot is a mask");
#define DSPINE_RING_PLANE ((size_t)DSPINE_RING * DSPINE_KV_WIDTH)  // one layer's K (then its V): halves
__device__ __forceinline__ u32 ds_slot(u32 position) { return position & (DSPINE_RING - 1u); }
__device__ __forceinline__ u32 ds_k_index(u32 head, u32 dim, u32 position) {
    return 4u * ((head * (DSPINE_HEAD_DIM / 4u) + dim / 4u) * DSPINE_RING + ds_slot(position)) + dim % 4u;
}
__device__ __forceinline__ size_t ds_v_index(u32 head, u32 position) {
    return DSPINE_RING_PLANE + (size_t)ds_slot(position) * DSPINE_KV_WIDTH + head * DSPINE_HEAD_DIM;
}
// The first row of a prompt sub-request whose context the ring keeps.
__device__ __forceinline__ u32 ds_prompt_first(u32 tokens, u32 last, u32 run_last) {
    const u32 keep = run_last - last < DSPINE_RING ? DSPINE_RING - (run_last - last) : 0u;
    return tokens > keep ? tokens - keep : 0u;
}

// One 128-dimensional head in place.
__device__ __forceinline__ void ds_norm_rope_head(float* v, const float* norm, u32 position, float* sg) {
    const u32 d = threadIdx.x;
    const float x = v[d];
    const float s = warp_sum(x * x);
    if ((d & 31u) == 0u) sg[d >> 5u] = s;
    __syncthreads();
    const float scale = rsqrtf((sg[0] + sg[1] + sg[2] + sg[3]) / (float)DSPINE_HEAD_DIM + EPS);
    sg[4u + d] = x * scale * norm[d];
    __syncthreads();
    const u32 i = d & 63u;
    const float freq = exp2f(-(float)(2u * i) / (float)DSPINE_HEAD_DIM * DSPINE_ROPE_LOG2_THETA);
    float sn, cs;
    sincosf((float)position * freq, &sn, &cs);
    const float first = sg[4u + i], second = sg[4u + i + 64u];
    v[d] = d < 64u ? first * cs - second * sn : second * cs + first * sn;
}

// One context row's K head: RMS-norm, RoPE at `position`, f16 into its layer's ring with its V head. 128 threads.
__device__ __forceinline__ void ds_context_commit_head(const float* k, const float* v, const float* k_norm, __half* cache,
                                                       u32 head, u32 position, float* sg) {
    __shared__ float kh[DSPINE_HEAD_DIM];
    const u32 d = threadIdx.x;
    kh[d] = k[d];
    __syncthreads();
    ds_norm_rope_head(kh, k_norm, position, sg);
    cache[ds_k_index(head, d, position)] = __float2half_rn(kh[d]);
    cache[ds_v_index(head, position) + d] = __float2half_rn(v[d]);
}

// A BF16 value as the file holds it: the high half of the f32 with the same bits (exact).
__device__ __forceinline__ float ds_bf16(const unsigned short* w, size_t i) { return __uint_as_float((u32)w[i] << 16u); }
