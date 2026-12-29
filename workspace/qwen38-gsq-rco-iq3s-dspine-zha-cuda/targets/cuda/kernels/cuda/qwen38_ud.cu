#include "qwen38_ud_common.cuh"
#include "qwen38_dspine.cuh"
#include "qwen38_lora.cuh"
#include "qwen38_sample.cuh"

// Head-side global activation quantize.
__device__ __forceinline__ void hidden_quant_core(const float4* x4, const float4* norm, u32* hidden_quantized) {
    __shared__ u32 kq[H4];
    __shared__ i32 ksum[BPR_H];
    __shared__ float kd[BPR_H];
    __shared__ float sg_val[NUM_SG];
    u32 lidx = threadIdx.x;
    float scale = rms_scale(x4, lidx, sg_val);
    stage_norm_k(x4, norm, scale, lidx, kq, ksum, kd);
    for (u32 w = lidx; w < H4; w += WG_SIZE) hidden_quantized[w] = kq[w];
    for (u32 k = lidx; k < BPR_H; k += WG_SIZE) {
        hidden_quantized[8u * BPR_H + k] = (u32)ksum[k];
    }
    for (u32 k = lidx; k < BPR_H; k += WG_SIZE)
        hidden_quantized[9u * BPR_H + k] = __float_as_uint(kd[k]);
}

//! entry hidden_quant
//! Native CUDA hidden_quant launch.

extern "C" __global__ void hidden_quant(
    const float4* __restrict__ x4, const float4* __restrict__ hq_norm, u32* __restrict__ hidden_quantized
) {
    hidden_quant_core(x4, hq_norm, hidden_quantized);
}

// Full-attention layer

// Rows one MTP verification step runs.
#ifndef MTP_ROWS
#define MTP_ROWS 16u
#endif

//! plane mtp_rtree: 16 * 4 * 4 bytes
//! plane mtp_accept: 3 * 4 bytes
// The decode region (qwen38_sample.cuh): the prompt's latest tag as a key, then the live region of the next token.
//! plane sample_region: 3 * 4 bytes
// The conversation's ids by position, what the copy chain (`mtp_d_tree`) searches.
//! plane history_ids: 4 bytes per 1 positions after 16

//! plane lora_rows: 16 * 96 * 2 bytes
//! plane lora_parts: 34 * 16 * 96 * 4 bytes
//! plane lora_ticket: 8 * 4 bytes
//! plane lora_r: 16 * 4 bytes
//! plane lora_rows_on: 16 * 4 bytes
//! plane dspine_block_ids: 16 * 4 bytes
//! plane dspine_hidden: 16 * 5120 * 4 bytes
//! plane dspine_residual: 16 * 5120 * 4 bytes
//! plane dspine_projected: 16 * 5120 * 4 bytes
//! plane dspine_raw: 16 * 5120 * 4 bytes
//! plane dspine_xn: 16 * 5120 * 2 bytes
//! plane dspine_q: 16 * 4096 * 4 bytes
//! plane dspine_k: 16 * 1024 * 4 bytes
//! plane dspine_v: 16 * 1024 * 4 bytes
//! plane dspine_attention_partials: 16 * 32 * 33 * 130 * 4 bytes
//! plane dspine_bridge_rms: 16 * 4 bytes
//! plane dspine_code: 16 * 1024 * 4 bytes
//! plane dspine_code_bf: 16 * 1024 * 2 bytes
//! plane dspine_bridge_q: 16 * 512 * 4 bytes
//! plane dspine_message: 16 * 512 * 2 bytes
//! plane dspine_logits: 16 * 248320 * 4 bytes
//! plane dspine_partial_ids: 16 * 243 * 16 * 4 bytes
//! plane dspine_partial_values: 16 * 243 * 16 * 4 bytes
//! plane dspine_top_ids: 16 * 16 * 4 bytes
//! plane dspine_top_values: 16 * 16 * 4 bytes
//! plane dspine_cand_ids: 16 * 16 * 4 bytes
//! plane dspine_cand_base: 16 * 16 * 4 bytes
//! plane dspine_cand_code: 16 * 16 * 1024 * 2 bytes
//! plane dspine_head_rows: 16 * 16 * 5120 * 4 bytes
//! plane dspine_refine_m: 16 * 16 * 512 * 2 bytes
//! plane dspine_refine_u: 16 * 16 * 5120 * 4 bytes
//! plane dspine_refine_logits: 16 * 16 * 16 * 4 bytes
//! plane mtp_copy: 20 * 4 bytes
//! plane dspine_ring: 5 * 2 * 8192 * 1024 * 2 bytes

// The hierarchical attention indexer: the tree, its builds and the decode router (entries of this module).
#include "qwen38_zha.cuh"
// The rows are a draft tree: row 0 is the committed token and every other row a draft whose parent is an earlier row.
#define TREE_WORDS 4u  // a row
#define TREE_SAVE 1u  // the mixer keeps the state after this row
#define TREE_RESTORE 2u  // the mixer starts this row from the kept state
static_assert(MTP_ROWS <= 16u && DSPINE_ROWS <= 16u, "a root path names its rows in nibbles");
__device__ __forceinline__ u32 tree_token(const u32* tree, u32 row) { return tree[row * TREE_WORDS]; }
__device__ __forceinline__ u32 tree_depth(const u32* tree, u32 row) { return tree[row * TREE_WORDS + 1u] & 255u; }
__device__ __forceinline__ u32 tree_flags(const u32* tree, u32 row) { return tree[row * TREE_WORDS + 1u] >> 8u; }
// The root path (qwen38_ud_common.cuh `path_row`).
__device__ __forceinline__ uint2 tree_path(const u32* tree, u32 row) {
    return make_uint2(tree[row * TREE_WORDS + 2u], tree[row * TREE_WORDS + 3u]);
}
__device__ __forceinline__ u32 tree_parent(const u32* tree, u32 row) { return path_row(tree_path(tree, row), tree_depth(tree, row) - 1u); }
// The region a row selects in (qwen38_sample.cuh's decode regions).
__device__ __forceinline__ u32 tree_region(const u32* tree, u32 row, u32 region) {
    const uint2 path = tree_path(tree, row);
    const u32 depth = tree_depth(tree, row);
    for (u32 d = 0u; d <= depth; d++) region = sample_region_after(region, tree_token(tree, path_row(path, d)));
    return region;
}
// The cache slot of key s of a row at `depth` along `path`.
__device__ __forceinline__ u32 tree_slot(u32 s, u32 seq0, u32 depth, uint2 path) {
    const u32 j = s + 1u - seq0;
    return s < seq0 || j > depth ? s : seq0 - 1u + path_row(path, j);
}

// The six verification projections.
#define TC_NT ((MTP_ROWS + 7u) / 8u)  // n8 tiles of rows: a second mma past eight rows
// The tensor-core path's row count is a template parameter.
template<u32 R> __host__ __device__ constexpr u32 tc_nt() { return (R + 7u) / 8u; }
static_assert(MTP_ROWS % 2u == 0u, "a lane's two activation rows are both present or both absent");
// Fragment rows: R rows of K inputs -- bpr = K / 32 blocks, K / 256 superblocks -- in the row planes' 10 R bpr words.
template<u32 R = MTP_ROWS>
__device__ __forceinline__ u32 frag_word_index(u32 row, u32 block, u32 wd) {
    return (4u * (block >> 3u) + ((block >> 1u) & 3u)) * 16u * R + (row >> 3u) * 128u
         + (4u * (row & 7u) + (wd & 3u)) * 4u + 2u * (block & 1u) + (wd >> 2u);
}
template<u32 R = MTP_ROWS> __device__ __forceinline__ u32 frag_scale_index(u32 row, u32 sb) { return sb * R + row; }
template<u32 R = MTP_ROWS> __device__ __forceinline__ float* frag_scales(u32* rows, u32 bpr) { return reinterpret_cast<float*>(rows + 8u * R * bpr); }
// nearest(iscale x) of a word's four values, each at most 127, as the word's int8 bytes.
__device__ __forceinline__ u32 q8k_pack(float4 v, float iscale) {
    const i32 a = min(127, __float2int_rn(iscale * v.x)), b = min(127, __float2int_rn(iscale * v.y));
    const i32 c = min(127, __float2int_rn(iscale * v.z)), d = min(127, __float2int_rn(iscale * v.w));
    return ((u32)a & 255u) | (((u32)b & 255u) << 8u) | (((u32)c & 255u) << 16u) | (((u32)d & 255u) << 24u);
}
// One superblock of row `row` quantized to Q8_K by the warp that holds it.
template<u32 R = MTP_ROWS>
__device__ __forceinline__ void q8k_quant_sb(float4 v0, float4 v1, u32 row, u32 sb, u32 bpr, u32* rows) {
    const u32 lane = threadIdx.x & 31u;
    const float a0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    const float a1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
    const float amax = __uint_as_float(__reduce_max_sync(FULL_MASK, __float_as_uint(fmaxf(a0, a1))));
    const float iscale = amax != 0.0f ? __fdiv_rn(-127.0f, amax) : 0.0f, d = amax != 0.0f ? __fdiv_rn(1.0f, iscale) : 0.0f;
    const u32 w0 = 64u * sb + 2u * lane, block = w0 >> 3u;
    rows[frag_word_index<R>(row, block, w0 & 7u)] = q8k_pack(v0, iscale);
    rows[frag_word_index<R>(row, block, (w0 & 7u) + 1u)] = q8k_pack(v1, iscale);
    if (lane == 0u) frag_scales<R>(rows, bpr)[frag_scale_index<R>(row, sb)] = d;
}
// The same superblock held by two consecutive warps, a word a thread.
__device__ __forceinline__ void q8k_quant_word_pair(float4 v, u32 row, u32 sb, u32 bpr, u32* rows, float* red) {
    const u32 t = threadIdx.x & 63u, pair = threadIdx.x >> 6u;
    const float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const float wm = __uint_as_float(__reduce_max_sync(FULL_MASK, __float_as_uint(a)));
    if ((t & 31u) == 0u) red[2u * pair + (t >> 5u)] = wm;
    asm volatile("bar.sync %0, 64;" ::"r"(1u + pair) : "memory");
    const float amax = fmaxf(red[2u * pair], red[2u * pair + 1u]);
    asm volatile("bar.sync %0, 64;" ::"r"(1u + pair) : "memory");  // red is free for the pair's next superblock
    const float iscale = amax != 0.0f ? __fdiv_rn(-127.0f, amax) : 0.0f, d = amax != 0.0f ? __fdiv_rn(1.0f, iscale) : 0.0f;
    const u32 w = 64u * sb + t;
    rows[frag_word_index(row, w >> 3u, w & 7u)] = q8k_pack(v, iscale);
    if (t == 0u) frag_scales(rows, bpr)[frag_scale_index(row, sb)] = d;
}
// A row's superblocks walked by a CTA's warps.
template<u32 R = MTP_ROWS, class Value>
__device__ __forceinline__ void q8k_quant_row(u32 bpr, u32 row, u32* rows, u32 warps, Value&& value) {
    const u32 lane = threadIdx.x & 31u;
    for (u32 sb = threadIdx.x >> 5u; sb < bpr / 8u; sb += warps) {
        const u32 w0 = 64u * sb + 2u * lane;
        q8k_quant_sb<R>(value(w0), value(w0 + 1u), row, sb, bpr, rows);
    }
}

// Per-head QK-RMSNorm + partial NEOX RoPE at `position`.
template<bool Q8>
__device__ __forceinline__ void qk_norm_rope_core(
    u32 position, u32 slot, float* q_cur, const float* k_cur, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, void* kvq, u32 max_seq
) {
    __shared__ float sg_val[4];
    __shared__ float red[HEAD_DIM];
    u32 lidx = threadIdx.x;
    u32 sg_lane = lidx & 31u;
    const u32 half_d = HEAD_DIM / 2u;
    const u32 num_sg = half_d / 32u;
    u32 wg_flat = blockIdx.x;
    bool is_q = wg_flat < Q_HEADS;
    u32 head = is_q ? wg_flat : wg_flat - Q_HEADS;
    u32 d = lidx;
    u32 q_base = head * 2u * HEAD_DIM;
    float r0, r1;
    if (is_q) {
        r0 = q_cur[q_base + d];
        r1 = q_cur[q_base + d + half_d];
    } else {
        r0 = k_cur[head * HEAD_DIM + d];
        r1 = k_cur[head * HEAD_DIM + d + half_d];
    }
    float ss = warp_sum(r0 * r0 + r1 * r1);
    if (sg_lane == 0u) sg_val[lidx >> 5u] = ss;
    __syncthreads();
    float rms = 0.0f;
    if (sg_lane == 0u) {
        float total = 0.0f;
        for (u32 j = 0u; j < num_sg; j += 1u) total += sg_val[j];
        rms = rsqrtf(total / (float)HEAD_DIM + EPS);
    }
    rms = bcast0(rms);

    float nw0 = (is_q ? q_norm[d] : k_norm[d]);
    float nw1 = (is_q ? q_norm[d + half_d] : k_norm[d + half_d]);
    red[d] = r0 * rms * nw0;
    red[d + half_d] = r1 * rms * nw1;
    __syncthreads();

    const u32 rot_half = ROT_DIMS / 2u;
    float o0 = red[d];
    if (d < ROT_DIMS) {
        u32 j = d % rot_half;
        u32 ri = position * rot_half + j;
        float c = rope_cos[ri];
        float sn = rope_sin[ri];
        if (d < rot_half) {
            o0 = red[j] * c - red[j + rot_half] * sn;
        } else {
            o0 = red[j] * sn + red[j + rot_half] * c;
        }
    }
    float o1 = red[d + half_d];  // dims 128..255 never rotate
    if (is_q) {
        q_cur[q_base + d] = o0;
        q_cur[q_base + d + half_d] = o1;
    } else if constexpr (Q8) {
        unsigned char* kv8 = static_cast<unsigned char*>(kvq);
        kv8_k(kv8, head, d, slot, max_seq, o0, true);
        kv8_k(kv8, head, d + half_d, slot, max_seq, o1, true);
    } else {
        __half* kvh = static_cast<__half*>(kvq);
        kvh[k_t_index(head * HEAD_DIM + d, slot, max_seq)] = __float2half_rn(o0);
        kvh[k_t_index(head * HEAD_DIM + d + half_d, slot, max_seq)] = __float2half_rn(o1);
    }
}

// Decode attention: the head group's merge The verification attention splits K into blocks.

// One gated attention output word: the split-K blocks of its head merged and the sigmoid output gate applied.
__device__ __forceinline__ float4 attn_combine_blocks(
    u32 w, u32 n_blocks, const float* q_cur, const float* attn_partials, const float4* attn_acc4, u32 max_seq
) {
    u32 head = (w * 4u) / HEAD_DIM;
    u32 dim = (w * 4u) % HEAD_DIM;
    u32 head_blocks = head * ((max_seq + 255u) / 256u);
    float m = NEG_INF;
    for (u32 b = 0u; b < n_blocks; b += 1u)
        m = fmaxf(m, __ldcg(&attn_partials[(head_blocks + b) * 2u]));
    float denom = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 b = 0u; b < n_blocks; b += 1u) {
        u32 md = (head_blocks + b) * 2u;
        float bw = __expf(__ldcg(&attn_partials[md]) - m);
        denom += __ldcg(&attn_partials[md + 1u]) * bw;
        float4 v = __ldcg(&attn_acc4[(head_blocks + b) * HD4 + dim / 4u]);
        acc.x += bw * v.x;
        acc.y += bw * v.y;
        acc.z += bw * v.z;
        acc.w += bw * v.w;
    }
    u32 gb = head * 2u * HEAD_DIM + HEAD_DIM + dim;
    return make_float4(
        (acc.x / denom) * sigmoidf_(q_cur[gb]),
        (acc.y / denom) * sigmoidf_(q_cur[gb + 1u]),
        (acc.z / denom) * sigmoidf_(q_cur[gb + 2u]),
        (acc.w / denom) * sigmoidf_(q_cur[gb + 3u]));
}
__device__ __forceinline__ float4 attn_combine_word(
    u32 w, u32 seq_len, const float* q_cur, const float* attn_partials, const float4* attn_acc4, u32 max_seq,
    u32 bsz = WG_SIZE
) {
    return attn_combine_blocks(w, (seq_len + bsz - 1u) / bsz, q_cur, attn_partials, attn_acc4, max_seq);
}

// Each key/value head's ticket is one 64-bit word.
#define AT_F 1ull
#define AT_S (1ull << 16)
#define AT_E (1ull << 32)
#define AT_C (1ull << 48)
#define ATTN_MERGE_SLICE 128u  // words a slice
static_assert(ATTN_MERGE_SLICE % 64u == 0u && (GROUP_SIZE * HD4) % ATTN_MERGE_SLICE == 0u, "a slice is whole superblocks of one row");
#define ATTN_MERGE_HELPERS 12u
static_assert((GROUP_SIZE * HD4) % ATTN_MERGE_SLICE == 0u, "a head group's words split into whole slices");

__device__ __forceinline__ void attn_start(unsigned long long* tickets, u32 kv_head) {
    if (threadIdx.x == 0u) atomicAdd(&tickets[kv_head], AT_S);
}

// The rows publish fragment rows (`q8k_quant_sb`).
template<class SM, class Blocks>
__device__ __forceinline__ void attn_finish_blocks(
    unsigned long long* tickets, u32 kv_head, u32 units, u32 seq0, u32 rows, const float* rq, const float* partials,
    const float4* acc4, u32 max_seq, u32* aq, const u32* tree, SM& sm, const Blocks& blocks_of
) {
    constexpr u32 row_slices = GROUP_SIZE * HD4 / ATTN_MERGE_SLICE;
    const u32 slices = rows * row_slices;
    __shared__ float q8k_red[2u * (ATTN_MERGE_SLICE / 64u)];
    __syncthreads();
    if (threadIdx.x == 0u) {
        __threadfence();
        unsigned long long seen = *reinterpret_cast<volatile unsigned long long*>(&tickets[kv_head]), was;
        bool helper;
        do {
            was = seen;
            const u32 finished = (u32)(was & 0xFFFFull), started = (u32)(was >> 16) & 0xFFFFu;
            helper = started == units && finished + 1u + ATTN_MERGE_HELPERS > units;
            seen = atomicCAS(&tickets[kv_head], was, was + AT_F + (helper ? AT_E : 0ull));
        } while (seen != was);
        if (helper) {
            while ((u32)(*reinterpret_cast<volatile unsigned long long*>(&tickets[kv_head]) & 0xFFFFull) != units)
                __nanosleep(32);
        }
        sm.last = helper ? 1u : 0u;
    }
    __syncthreads();
    if (sm.last == 0u) return;
    __threadfence();
    const u32 slots = Q_HEADS * ((max_seq + 255u) / 256u);
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            const unsigned long long c = atomicAdd(&tickets[kv_head], AT_C);
            const u32 k = (u32)(c >> 48), helpers = (u32)(c >> 32) & 0xFFFFu;
            if (k >= slices && k + 1u == slices + helpers) atomicExch(&tickets[kv_head], 0ull);
            sm.last = k;
        }
        __syncthreads();
        const u32 k = sm.last;
        if (k >= slices) break;
        // A slice is ATTN_MERGE_SLICE / 64 superblocks, two warps each, a thread a word.
        const u32 r = k / row_slices;
        if (threadIdx.x < ATTN_MERGE_SLICE) {
            const u32 word = kv_head * GROUP_SIZE * HD4 + (k % row_slices) * ATTN_MERGE_SLICE + threadIdx.x;
            const u32 keys = seq0 + tree_depth(tree, r);  // the row's block
            const float4 v = attn_combine_blocks(word, blocks_of(keys), rq + r * 2u * Q_WIDTH, partials + r * slots * 2u,
                                                 acc4 + r * slots * HD4, max_seq);
            q8k_quant_word_pair(v, r, word / 64u, BPR_QW, aq, q8k_red);
        }
    }
}
template<class SM>
__device__ __forceinline__ void attn_finish(
    unsigned long long* tickets, u32 kv_head, u32 units, u32 seq0, u32 rows, const float* rq, const float* partials,
    const float4* acc4, u32 max_seq, u32* aq, const u32* tree, SM& sm, u32 short_keys = 0u
) {
    attn_finish_blocks(tickets, kv_head, units, seq0, rows, rq, partials, acc4, max_seq, aq, tree, sm, [&](u32 keys) {
        const u32 bsz = keys <= short_keys ? 64u : WG_SIZE;
        return (keys + bsz - 1u) / bsz;
    });
}

#define ATC_PAIRS 16u
#define ATC_MTILES (MTP_ROWS * GROUP_SIZE / ATC_PAIRS)
#define ATC_VKEYS 32u
// A short prefix splits into 64-key blocks, so its units fill the grid.
#define ATC_SHORT_KEYS 2048u
static_assert((MTP_ROWS * GROUP_SIZE) % ATC_PAIRS == 0u && WG_SIZE == 256u && HEAD_DIM == 256u,
              "a unit is one m16 tile of pairs, eight warps over a block of up to 256 keys and 256 dims");
// The most keys a row may have and take 64-key blocks.
__device__ __forceinline__ u32 atc_short_keys(u32 max_seq) { return min(ATC_SHORT_KEYS, 64u * ((max_seq + 255u) / 256u)); }
// The step's own keys read the step's slots, seq0 - 1 + row (a row's root path names them).
#define ATC_STEP_SLOTS (8u * TC_NT)
#define ATC_WIDE_TU (ATC_MTILES < 3u ? ATC_MTILES : (TC_NT > 1u ? 2u : 3u))
#define ATC_UNIT_PAIRS (ATC_PAIRS * ATC_WIDE_TU)
static_assert(ATC_MTILES % ATC_WIDE_TU == 0u, "the wide units cover the step's tiles");
// The routed attention's wide units hold three tiles at both widths.
#define ATC_ZHA_TU (ATC_MTILES % 3u == 0u ? 3u : ATC_WIDE_TU)
static_assert(ATC_MTILES % ATC_ZHA_TU == 0u, "the routed wide units cover the step's tiles");
template<u32 UP>  // the unit's pairs: ATC_PAIRS x its widest TU
struct attn_tc_smem_t {
    union {
        __half q[UP][HEAD_DIM + 8u];
        __half p[UP][WG_SIZE + 8u];  // then the f16 probabilities, a block key a column
        struct {  // the q8_0 cache's queries, in the f16 queries' place
            signed char i[UP][HEAD_DIM + 16u];  // q8_0 blocks (rows padded: ldmatrix)
            float d[UP][HEAD_DIM / 32u];  // their scales, times 1 / sqrt(HEAD_DIM)
        } q8;
    };
    __half v[ATC_VKEYS][HEAD_DIM + 8u];  // one staged V chunk, a key a row
    float mx[WG_SIZE / 32u][UP];  // per-warp maxima, then masses
    float st[UP][ATC_STEP_SLOTS];  // every pair's scores against the step's slots
    u32 plen[UP];  // a pair's keys end (0: an absent row)
    uint2 ppath[UP];  // its row's root path
    u32 last;
};
using attn_tc_smem = attn_tc_smem_t<ATC_UNIT_PAIRS>;  // the dense entries'
using attn_zha_smem = attn_tc_smem_t<ATC_PAIRS * ATC_ZHA_TU>;  // the routed entry's
// An entry's dynamic shared bytes, padded to 16.
#define ATC_SHARED_BYTES_FOR(UP) (((UP) * (2u * (HEAD_DIM + 8u) + 4u * (WG_SIZE / 32u) + 4u * ATC_STEP_SLOTS + 12u) \
                                  + ATC_VKEYS * (HEAD_DIM + 8u) * 2u + 4u + 15u) / 16u * 16u)
#define ATC_SHARED_BYTES ATC_SHARED_BYTES_FOR(ATC_UNIT_PAIRS)
#define ATC_ZHA_SHARED_BYTES ATC_SHARED_BYTES_FOR(ATC_PAIRS * ATC_ZHA_TU)
static_assert(sizeof(attn_tc_smem) <= ATC_SHARED_BYTES && ATC_SHARED_BYTES < sizeof(attn_tc_smem) + 16u &&
              sizeof(attn_zha_smem) <= ATC_ZHA_SHARED_BYTES && ATC_ZHA_SHARED_BYTES < sizeof(attn_zha_smem) + 16u,
              "the tensor-core units fit their entries' declared shared bytes");
static_assert(MTP_ROWS != 8u || ATC_SHARED_BYTES == 45904u, "the eight-row unit's bytes are the recorded 45,904");
static_assert(2u * (ATC_SHARED_BYTES + 1024u) <= 102400u && 2u * (ATC_ZHA_SHARED_BYTES + 1024u) <= 102400u,
              "two units an SM (sm_86: 100 KiB, 1 KiB a CTA reserved)");
__device__ __forceinline__ void mma_f16(float (&c)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(u32 (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((u32)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void ldsm_x2_t(u32 (&r)[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"((u32)__cvta_generic_to_shared(p)));
}
// Dims d, d + 1 (d even) of key `key` of head `h` in the cache's dimension-major K: one 4-byte word.
__device__ __forceinline__ u32 k_pair(const __half* kv, u32 h, u32 d, u32 key, u32 max_seq) {
    return *reinterpret_cast<const u32*>(kv + ((size_t)(h * HD4 + d / 4u) * max_seq + key) * 4u + (d & 3u));
}

// The q8_0 cache (`tuning.kv_format = 1`) under the same units.
__device__ __forceinline__ void mma_s8(i32* c, const u32* a, u32 b0, u32 b1);

// One unit of a BS-key block (64 or 256) for tiles mt0 .. mt0 + TU - 1.
template<bool Q8, u32 BS, u32 TU, bool LIST = false, class SM = attn_tc_smem>
__device__ __forceinline__ void attention_tc_unit(u32 seq0, u32 rows, u32 mt0, u32 kv_head, u32 block, const float* rq,
                                                  const void* kvq, float* partials, float4* acc4, u32 max_seq,
                                                  const u32* tree, SM& sm, const u32* zl = nullptr, u32 zn = 0u) {
    static_assert(!LIST || (BS == WG_SIZE && !Q8), "the chunk list drives 256-key units of the f16 cache");
    constexpr u32 NT = BS / 64u, WK = BS / 8u, NP = ATC_PAIRS * TU;
    const u32 lane = threadIdx.x & 31u, w = threadIdx.x >> 5u, g = lane >> 2u, t = lane & 3u;
    const u32 blocks_cap = (max_seq + 255u) / 256u, slots = Q_HEADS * blocks_cap, bs = block * BS;
    const u32 key_end = seq0 + rows - 1u;  // no row has a key at or past this
    // The first key of the unit's 32-key part c: the block's, or the list's chunk's (past the list: no key).
    auto part = [&](u32 c) -> u32 {
        if constexpr (LIST) {
            const u32 e = 4u * block + (c >> 1u);
            return e < zn ? zl[e] * 64u + ATC_VKEYS * (c & 1u) : 0x80000000u;
        } else {
            return bs + ATC_VKEYS * c;
        }
    };
    const u32 wb = LIST ? part(w) : bs + WK * w;  // this warp's first key
    const float scale = rsqrtf((float)HEAD_DIM);
    const __half* kv = static_cast<const __half*>(kvq);  // the f16 cache
    const unsigned char* kv8 = static_cast<const unsigned char*>(kvq);  // the q8_0 cache
    // The unit's pairs (pair pl is the step's 16 mt0 + pl): where their keys end, and their rows' root paths.
    const u32 short_keys = atc_short_keys(max_seq);
    if (threadIdx.x < NP) {
        const u32 r = (ATC_PAIRS * mt0 + threadIdx.x) / GROUP_SIZE, keys = r < rows ? seq0 + tree_depth(tree, r) : 0u;
        sm.plen[threadIdx.x] = LIST || (keys <= short_keys) == (BS == 64u) ? keys : 0u;  // another block size's row: absent
        sm.ppath[threadIdx.x] = r < rows ? tree_path(tree, r) : make_uint2(0u, 0u);
    }
    if constexpr (Q8) {
        // The queries as q8_0 blocks, a warp a (pair, 32-dim block): ggml's quantizer, the keys' own (`q8_0_lane`).
        for (u32 task = w; task < NP * (HEAD_DIM / 32u); task += WG_SIZE / 32u) {
            const u32 pl = task / (HEAD_DIM / 32u), b = task % (HEAD_DIM / 32u), pr = ATC_PAIRS * mt0 + pl, r = pr / GROUP_SIZE;
            const float* q = rq + r * 2u * Q_WIDTH + (kv_head * GROUP_SIZE + pr % GROUP_SIZE) * 2u * HEAD_DIM;
            float d;
            const int qi = q8_0_lane(r < rows ? q[32u * b + lane] : 0.0f, d);
            sm.q8.i[pl][32u * b + lane] = (signed char)qi;
            if (lane == 0u) sm.q8.d[pl][b] = d * scale;
        }
    } else {
        // The queries, scaled and rounded to f16 once.
        for (u32 idx = threadIdx.x; idx < NP * HEAD_DIM / 2u; idx += WG_SIZE) {
            const u32 pl = idx / (HEAD_DIM / 2u), d = 2u * (idx % (HEAD_DIM / 2u)), pr = ATC_PAIRS * mt0 + pl, r = pr / GROUP_SIZE;
            const float* q = rq + r * 2u * Q_WIDTH + (kv_head * GROUP_SIZE + pr % GROUP_SIZE) * 2u * HEAD_DIM;
            *reinterpret_cast<__half2*>(&sm.q[pl][d]) = r < rows ? __floats2half2_rn(q[d] * scale, q[d + 1u] * scale)
                                                                 : __floats2half2_rn(0.0f, 0.0f);
        }
    }
    const bool step = LIST ? zl[min(zn, 4u * block + 4u) - 1u] * 64u + 64u > seq0 : bs + BS > seq0;  // the block holds tree keys
    __syncthreads();

    // Scores: s[u][n][e] is pair 16 u + g + 8 (e >> 1) against key WK w + 8 n + 2 t + (e & 1).
    float s[TU][NT][4];
    #pragma unroll
    for (u32 u = 0u; u < TU; u++)
        #pragma unroll
        for (u32 n = 0u; n < NT; n++) s[u][n][0] = s[u][n][1] = s[u][n][2] = s[u][n][3] = 0.0f;
    if constexpr (Q8) {
        if (bs + WK * w < key_end) {
            #pragma unroll 2
            for (u32 b = 0u; b < HEAD_DIM / 32u; b++) {
                u32 a[TU][4];
                float qd[TU][2];
                #pragma unroll
                for (u32 u = 0u; u < TU; u++) {
                    ldsm_x4(a[u], &sm.q8.i[ATC_PAIRS * u + (lane & 15u)][32u * b + 16u * (lane >> 4u)]);
                    qd[u][0] = sm.q8.d[ATC_PAIRS * u + g][b];
                    qd[u][1] = sm.q8.d[ATC_PAIRS * u + g + 8u][b];
                }
                #pragma unroll
                for (u32 n = 0u; n < NT; n++) {
                    // B: column g's key, dims 32 b + 4 t .. and 32 b + 16 + 4 t ..; C's columns are keys 2 t, 2 t + 1.
                    const u32 key = bs + WK * w + 8u * n + g, kc = bs + WK * w + 8u * n + 2u * t;
                    const u32 b0 = key < max_seq ? k8_word(kv8, kv_head, 8u * b + t, key, max_seq) : 0u;
                    const u32 b1 = key < max_seq ? k8_word(kv8, kv_head, 8u * b + 4u + t, key, max_seq) : 0u;
                    const float kd0 = kc < max_seq ? k8_scale(kv8, kv_head, b, kc, max_seq) : 0.0f;
                    const float kd1 = kc + 1u < max_seq ? k8_scale(kv8, kv_head, b, kc + 1u, max_seq) : 0.0f;
                    #pragma unroll
                    for (u32 u = 0u; u < TU; u++) {
                        i32 c[4];
                        mma_s8(c, a[u], b0, b1);
                        s[u][n][0] += (float)c[0] * (qd[u][0] * kd0);
                        s[u][n][1] += (float)c[1] * (qd[u][0] * kd1);
                        s[u][n][2] += (float)c[2] * (qd[u][1] * kd0);
                        s[u][n][3] += (float)c[3] * (qd[u][1] * kd1);
                    }
                }
            }
        }
    } else if (wb < key_end) {
        #pragma unroll 4
        for (u32 ks = 0u; ks < HEAD_DIM / 16u; ks++) {
            u32 a[TU][4];
            #pragma unroll
            for (u32 u = 0u; u < TU; u++) ldsm_x4(a[u], &sm.q[ATC_PAIRS * u + (lane & 15u)][16u * ks + 8u * (lane >> 4u)]);
            const u32 d = 16u * ks + 2u * t;
            #pragma unroll
            for (u32 n = 0u; n < NT; n++) {
                const u32 key = wb + 8u * n + g;
                const u32 b0 = key < max_seq ? k_pair(kv, kv_head, d, key, max_seq) : 0u;
                const u32 b1 = key < max_seq ? k_pair(kv, kv_head, d + 8u, key, max_seq) : 0u;
                #pragma unroll
                for (u32 u = 0u; u < TU; u++) mma_f16(s[u][n], a[u][0], a[u][1], a[u][2], a[u][3], b0, b1);
            }
        }
    }
    // The step slots' scores.
    if (step) {
        if (w == WG_SIZE / 32u - 1u) {
          #pragma unroll
          for (u32 ns = 0u; ns < TC_NT; ns++) {
            float c[TU][4];
            #pragma unroll
            for (u32 u = 0u; u < TU; u++) c[u][0] = c[u][1] = c[u][2] = c[u][3] = 0.0f;
            const u32 key = seq0 - 1u + 8u * ns + g;
            if constexpr (Q8) {
                const u32 kc = seq0 - 1u + 8u * ns + 2u * t;
                #pragma unroll 2
                for (u32 b = 0u; b < HEAD_DIM / 32u; b++) {
                    const u32 b0 = key < max_seq ? k8_word(kv8, kv_head, 8u * b + t, key, max_seq) : 0u;
                    const u32 b1 = key < max_seq ? k8_word(kv8, kv_head, 8u * b + 4u + t, key, max_seq) : 0u;
                    const float kd0 = kc < max_seq ? k8_scale(kv8, kv_head, b, kc, max_seq) : 0.0f;
                    const float kd1 = kc + 1u < max_seq ? k8_scale(kv8, kv_head, b, kc + 1u, max_seq) : 0.0f;
                    #pragma unroll
                    for (u32 u = 0u; u < TU; u++) {
                        u32 a[4];
                        i32 ci[4];
                        ldsm_x4(a, &sm.q8.i[ATC_PAIRS * u + (lane & 15u)][32u * b + 16u * (lane >> 4u)]);
                        mma_s8(ci, a, b0, b1);
                        const float qd0 = sm.q8.d[ATC_PAIRS * u + g][b], qd1 = sm.q8.d[ATC_PAIRS * u + g + 8u][b];
                        c[u][0] += (float)ci[0] * (qd0 * kd0);
                        c[u][1] += (float)ci[1] * (qd0 * kd1);
                        c[u][2] += (float)ci[2] * (qd1 * kd0);
                        c[u][3] += (float)ci[3] * (qd1 * kd1);
                    }
                }
            } else {
                #pragma unroll 4
                for (u32 ks = 0u; ks < HEAD_DIM / 16u; ks++) {
                    const u32 d = 16u * ks + 2u * t;
                    const u32 b0 = key < max_seq ? k_pair(kv, kv_head, d, key, max_seq) : 0u;
                    const u32 b1 = key < max_seq ? k_pair(kv, kv_head, d + 8u, key, max_seq) : 0u;
                    #pragma unroll
                    for (u32 u = 0u; u < TU; u++) {
                        u32 a[4];
                        ldsm_x4(a, &sm.q[ATC_PAIRS * u + (lane & 15u)][16u * ks + 8u * (lane >> 4u)]);
                        mma_f16(c[u], a[0], a[1], a[2], a[3], b0, b1);
                    }
                }
            }
            #pragma unroll
            for (u32 u = 0u; u < TU; u++) {
                sm.st[ATC_PAIRS * u + g][8u * ns + 2u * t] = c[u][0];
                sm.st[ATC_PAIRS * u + g][8u * ns + 2u * t + 1u] = c[u][1];
                sm.st[ATC_PAIRS * u + g + 8u][8u * ns + 2u * t] = c[u][2];
                sm.st[ATC_PAIRS * u + g + 8u][8u * ns + 2u * t + 1u] = c[u][3];
            }
          }
        }
        __syncthreads();
    }
    // Masks; a tree key's score is its row's path slot's.
    float mloc[TU][2];
    #pragma unroll
    for (u32 u = 0u; u < TU; u++) {
        mloc[u][0] = mloc[u][1] = NEG_INF;
        #pragma unroll
        for (u32 n = 0u; n < NT; n++) {
            #pragma unroll
            for (u32 e = 0u; e < 4u; e++) {
                const u32 i = e >> 1u, pl = ATC_PAIRS * u + g + 8u * i, key = wb + 8u * n + 2u * t + (e & 1u);
                const bool live = key < sm.plen[pl];
                if (live && key >= seq0) s[u][n][e] = sm.st[pl][path_row(sm.ppath[pl], key + 1u - seq0)];
                s[u][n][e] = live ? s[u][n][e] : NEG_INF;
                mloc[u][i] = fmaxf(mloc[u][i], s[u][n][e]);
            }
        }
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            mloc[u][i] = fmaxf(mloc[u][i], __shfl_xor_sync(FULL_MASK, mloc[u][i], 1));
            mloc[u][i] = fmaxf(mloc[u][i], __shfl_xor_sync(FULL_MASK, mloc[u][i], 2));
            if (t == 0u) sm.mx[w][ATC_PAIRS * u + g + 8u * i] = mloc[u][i];
        }
    }
    __syncthreads();  // every warp has read the queries
    float m[TU][2];
    #pragma unroll
    for (u32 u = 0u; u < TU; u++)
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            m[u][i] = NEG_INF;
            for (u32 j = 0u; j < WG_SIZE / 32u; j++) m[u][i] = fmaxf(m[u][i], sm.mx[j][ATC_PAIRS * u + g + 8u * i]);
        }
    // Probabilities: f32 for the mass, rounded to f16 for the blend, every key at its own column.
    float sloc[TU][2];
    #pragma unroll
    for (u32 u = 0u; u < TU; u++) {
        sloc[u][0] = sloc[u][1] = 0.0f;
        #pragma unroll
        for (u32 n = 0u; n < NT; n++) {
            #pragma unroll
            for (u32 e = 0u; e < 4u; e++) {
                const u32 i = e >> 1u, pl = ATC_PAIRS * u + g + 8u * i, col = WK * w + 8u * n + 2u * t + (e & 1u), key = wb + 8u * n + 2u * t + (e & 1u);
                const bool live = key < sm.plen[pl];
                const float p = live ? __expf(s[u][n][e] - m[u][i]) : 0.0f;
                sloc[u][i] += p;
                sm.p[pl][col] = __float2half_rn(p);
            }
        }
    }
    __syncthreads();  // every warp has read the maxima: the masses take their place
    #pragma unroll
    for (u32 u = 0u; u < TU; u++)
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            sloc[u][i] += __shfl_xor_sync(FULL_MASK, sloc[u][i], 1);
            sloc[u][i] += __shfl_xor_sync(FULL_MASK, sloc[u][i], 2);
            if (t == 0u) sm.mx[w][ATC_PAIRS * u + g + 8u * i] = sloc[u][i];
        }
    __syncthreads();
    float mass[TU][2];
    #pragma unroll
    for (u32 u = 0u; u < TU; u++)
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            mass[u][i] = 0.0f;
            for (u32 j = 0u; j < WG_SIZE / 32u; j++) mass[u][i] += sm.mx[j][ATC_PAIRS * u + g + 8u * i];
        }

    // Blend: o[u][n][e] is pair 16 u + g + 8 (e >> 1) at dim 32 w + 8 n + 2 t + (e & 1).
    float o[TU][4][4];
    #pragma unroll
    for (u32 u = 0u; u < TU; u++)
        #pragma unroll
        for (u32 n = 0u; n < 4u; n++) o[u][n][0] = o[u][n][1] = o[u][n][2] = o[u][n][3] = 0.0f;
    const __half* vbase = kv + (size_t)max_seq * KV_WIDTH + kv_head * HEAD_DIM;
    for (u32 c = 0u; c < BS / ATC_VKEYS; c++) {
        const u32 vb = part(c);
        if (vb + 16u > seq0) break;
        #pragma unroll
        for (u32 k = 0u; k < ATC_VKEYS * HEAD_DIM / 8u / WG_SIZE; k++) {
            const u32 idx = threadIdx.x + WG_SIZE * k, kr = idx / (HEAD_DIM / 8u), col = idx % (HEAD_DIM / 8u);
            const u32 key = vb + kr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (key < seq0 && key < max_seq) {
                if constexpr (Q8) v = v8_halves(kv8, kv_head, col, key, max_seq);
                else v = *reinterpret_cast<const uint4*>(vbase + (size_t)key * KV_WIDTH + 8u * col);
            }
            *reinterpret_cast<uint4*>(&sm.v[kr][8u * col]) = v;
        }
        __syncthreads();
        #pragma unroll
        for (u32 kk = 0u; kk < ATC_VKEYS / 16u; kk++) {
            if (vb + 16u * kk + 16u > seq0) break;  // a tree group
            u32 a[TU][4];
            #pragma unroll
            for (u32 u = 0u; u < TU; u++)
                ldsm_x4(a[u], &sm.p[ATC_PAIRS * u + (lane & 15u)][ATC_VKEYS * c + 16u * kk + 8u * (lane >> 4u)]);
            #pragma unroll
            for (u32 n = 0u; n < 4u; n++) {
                u32 b[2];
                ldsm_x2_t(b, &sm.v[16u * kk + (lane & 15u)][32u * w + 8u * n]);
                #pragma unroll
                for (u32 u = 0u; u < TU; u++) mma_f16(o[u][n], a[u][0], a[u][1], a[u][2], a[u][3], b[0], b[1]);
            }
        }
        __syncthreads();
    }
    // The tree groups: from the first group holding a key at or past seq0 to the step's last key, inside this block.
    if (step) {
        const u32 g0 = seq0 > bs ? bs + 16u * ((seq0 - bs) / 16u) : bs;
        const u32 rlo = ATC_PAIRS * mt0 / GROUP_SIZE, rhi = min(rows, (ATC_PAIRS * (mt0 + TU) - 1u) / GROUP_SIZE + 1u);
        for (u32 gi = 0u;; gi++) {
            u32 gs, pcol;  // the group's first key, and its column of P
            if constexpr (LIST) {
                if (gi >= BS / 16u) break;
                gs = part(gi >> 1u) + 16u * (gi & 1u);
                if (gs + 16u <= seq0) continue;  // a committed group
                if (gs >= key_end) break;
                pcol = 16u * gi;
            } else {
                gs = g0 + 16u * gi;
                if (gs >= min(bs + BS, key_end)) break;
                pcol = gs - bs;
            }
            for (u32 r = rlo; r < rhi; r++) {
                const u32 rdep = tree_depth(tree, r);
                const uint2 rpath = tree_path(tree, r);
                if (!LIST && (seq0 + rdep <= short_keys) != (BS == 64u)) continue;  // block-uniform: the row is another unit's
                #pragma unroll
                for (u32 k = 0u; k < 16u * HEAD_DIM / 8u / WG_SIZE; k++) {
                    const u32 idx = threadIdx.x + WG_SIZE * k, kr = idx / (HEAD_DIM / 8u), col = idx % (HEAD_DIM / 8u);
                    const u32 key = gs + kr, slot = tree_slot(key, seq0, rdep, rpath);
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (key < seq0 + rdep && slot < max_seq) {
                        if constexpr (Q8) v = v8_halves(kv8, kv_head, col, slot, max_seq);
                        else v = *reinterpret_cast<const uint4*>(vbase + (size_t)slot * KV_WIDTH + 8u * col);
                    }
                    *reinterpret_cast<uint4*>(&sm.v[kr][8u * col]) = v;
                }
                __syncthreads();
                u32 a[TU][4];
                #pragma unroll
                for (u32 u = 0u; u < TU; u++) {
                    ldsm_x4(a[u], &sm.p[ATC_PAIRS * u + (lane & 15u)][pcol + 8u * (lane >> 4u)]);
                    const bool lo = (ATC_PAIRS * (mt0 + u) + g) / GROUP_SIZE == r;
                    const bool hi = (ATC_PAIRS * (mt0 + u) + g + 8u) / GROUP_SIZE == r;
                    a[u][0] = lo ? a[u][0] : 0u;
                    a[u][2] = lo ? a[u][2] : 0u;
                    a[u][1] = hi ? a[u][1] : 0u;
                    a[u][3] = hi ? a[u][3] : 0u;
                }
                #pragma unroll
                for (u32 n = 0u; n < 4u; n++) {
                    u32 b[2];
                    ldsm_x2_t(b, &sm.v[lane & 15u][32u * w + 8u * n]);
                    #pragma unroll
                    for (u32 u = 0u; u < TU; u++) mma_f16(o[u][n], a[u][0], a[u][1], a[u][2], a[u][3], b[0], b[1]);
                }
                __syncthreads();
            }
        }
    }
    // The partials of every pair with keys in this block.
    #pragma unroll
    for (u32 u = 0u; u < TU; u++)
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            const u32 pl = ATC_PAIRS * u + g + 8u * i, pr = ATC_PAIRS * mt0 + pl;
            if ((LIST ? part(0u) : bs) >= sm.plen[pl]) continue;  // an absent row's end is 0
            const u32 slot = (kv_head * GROUP_SIZE + pr % GROUP_SIZE) * blocks_cap + block;
            if (w == 0u && t == 0u) {
                float* pp = partials + (pr / GROUP_SIZE) * slots * 2u;
                pp[slot * 2u] = m[u][i];
                pp[slot * 2u + 1u] = mass[u][i];
            }
            if constexpr (LIST) {
                // The routed blends: normalized by the block's mass and rounded to f16, half the bytes the merge reads back.
                __half2* acc = reinterpret_cast<__half2*>(acc4 + ((size_t)(pr / GROUP_SIZE) * slots + slot) * HD4);
                const float inv = 1.0f / mass[u][i];
                #pragma unroll
                for (u32 n = 0u; n < 4u; n++)
                    acc[16u * w + 4u * n + t] = __floats2half2_rn(o[u][n][2u * i] * inv, o[u][n][2u * i + 1u] * inv);
            } else {
                float* acc = reinterpret_cast<float*>(acc4 + ((size_t)(pr / GROUP_SIZE) * slots + slot) * HD4);
                #pragma unroll
                for (u32 n = 0u; n < 4u; n++) {
                    acc[32u * w + 8u * n + 2u * t] = o[u][n][2u * i];
                    acc[32u * w + 8u * n + 2u * t + 1u] = o[u][n][2u * i + 1u];
                }
            }
        }
}

// Every live unit of the step strided over the launch, then the merges.
template<bool Q8, u32 R>
__device__ __forceinline__ void attention_rows_tc(u32 seq0, u32 rows, const float* rq, const void* kv, float* partials,
                                                  float4* acc4, unsigned long long* tickets, u32* aq, u32 max_seq,
                                                  const u32* tree) {
    static_assert(R == MTP_ROWS, "the units cover the step's rows");
    extern __shared__ __align__(16) unsigned char attn_shared[];
    attn_tc_smem& sm = *reinterpret_cast<attn_tc_smem*>(attn_shared);
    // Row r has seq0 + depth(r) keys, row 0 the fewest and none more than key_end.
    const u32 short_keys = atc_short_keys(max_seq), key_end = seq0 + rows - 1u;
    const u32 b64 = seq0 <= short_keys ? (min(key_end, short_keys) + 63u) / 64u : 0u;
    const u32 b256 = key_end > short_keys ? (key_end + WG_SIZE - 1u) / WG_SIZE : 0u;
    const bool wide = KV_HEADS * (b64 + b256) * ATC_MTILES > gridDim.x / 2u;
    const u32 tiles = wide ? ATC_MTILES / ATC_WIDE_TU : ATC_MTILES, per_head = (b64 + b256) * tiles, units = KV_HEADS * per_head;
    for (u32 u = blockIdx.x; u < units; u += gridDim.x) {
        const u32 kv_head = u % KV_HEADS, rest = u / KV_HEADS, mt = rest % tiles, b = rest / tiles;
        attn_start(tickets, kv_head);
        if (wide) {
            if (b < b64) attention_tc_unit<Q8, 64u, ATC_WIDE_TU>(seq0, rows, ATC_WIDE_TU * mt, kv_head, b, rq, kv, partials, acc4, max_seq, tree, sm);
            else attention_tc_unit<Q8, WG_SIZE, ATC_WIDE_TU>(seq0, rows, ATC_WIDE_TU * mt, kv_head, b - b64, rq, kv, partials, acc4, max_seq, tree, sm);
        } else {
            if (b < b64) attention_tc_unit<Q8, 64u, 1u>(seq0, rows, mt, kv_head, b, rq, kv, partials, acc4, max_seq, tree, sm);
            else attention_tc_unit<Q8, WG_SIZE, 1u>(seq0, rows, mt, kv_head, b - b64, rq, kv, partials, acc4, max_seq, tree, sm);
        }
        attn_finish(tickets, kv_head, per_head, seq0, rows, rq, partials, acc4, max_seq, aq, tree, sm, short_keys);
    }
}

// The routed attention's units (qwen38_zha.cuh).
template<u32 R>
__device__ __forceinline__ void attention_rows_zha(u32 seq0, u32 rows, const float* rq, const void* kv, float* partials,
                                                   float4* acc4, u32 max_seq, const u32* tree, const u32* zha_sel) {
    static_assert(R == MTP_ROWS, "the units cover the step's rows");
    extern __shared__ __align__(16) unsigned char attn_shared[];
    const u32 stride = zha_sel_stride(max_seq);
    attn_zha_smem& zsm = *reinterpret_cast<attn_zha_smem*>(attn_shared);
    u32 longest = 0u, total = 0u;
    for (u32 h = 0u; h < KV_HEADS; h++) {
        const u32 n = (zha_sel[(size_t)h * stride + ZHA_H_COUNT] + 3u) / 4u;
        longest = max(longest, n);
        total += n;
    }
    const bool wide = total * ATC_MTILES > gridDim.x / 2u;
    const u32 tiles = wide ? ATC_MTILES / ATC_ZHA_TU : ATC_MTILES, units = KV_HEADS * longest * tiles;
    for (u32 u = blockIdx.x; u < units; u += gridDim.x) {
        const u32 kv_head = u % KV_HEADS, rest = u / KV_HEADS, mt = rest % tiles, b = rest / tiles;
        const u32* zl = zha_sel + (size_t)kv_head * stride + zha_list_at(max_seq);
        const u32 zn = zha_sel[(size_t)kv_head * stride + ZHA_H_COUNT], n = (zn + 3u) / 4u;
        if (b >= n) continue;
        if (wide) attention_tc_unit<false, WG_SIZE, ATC_ZHA_TU, true>(seq0, rows, ATC_ZHA_TU * mt, kv_head, b, rq, kv, partials, acc4, max_seq, tree, zsm, zl, zn);
        else attention_tc_unit<false, WG_SIZE, 1u, true>(seq0, rows, mt, kv_head, b, rq, kv, partials, acc4, max_seq, tree, zsm, zl, zn);
        __syncthreads();  // the unit's shared bytes are the next unit's
    }
}
// The partials a row of `keys` keys has in its head's list.
__device__ __forceinline__ u32 zha_merge_blocks(const u32* zl, u32 zn, u32 keys) {
    const u32 n = (zn + 3u) / 4u;
    return n == 0u ? 0u : n - (zl[4u * (n - 1u)] * 64u >= keys ? 1u : 0u);
}

// Shared FFN + head.

// The f16 mid's Q8_K fragment rows of R rows, a warp a (row, superblock).
#define LORA_RAW_PARTS (WG_SIZE / 32u)
#define LORA_QKV_SLICES 10u  // 6 rank tiles
#define LORA_FFN_SLICES 10u  // 4 rank tiles: 40 CTAs past the rows (ffn_norm_ctas)
#define LORA_DOWN_SLICES 34u  // 2 rank tiles
__device__ __forceinline__ void lora_norm_in(const __half* a, u32 slices, u32 e, const float4* x, const float4* norm, const float* on,
                                             u32* lora_rows, float* parts, u32* ticket) {
    __shared__ float slots[LORA_RAW_PARTS][TC_NT * 4u][32];
    const u32 tile = e / slices, slice = e % slices, g = (threadIdx.x & 31u) >> 2u, t = threadIdx.x & 3u;
    lora_in_raw<LORA_RAW_PARTS, TC_NT>(a, HIDDEN, tile, 0u, MTP_ROWS, on, lora_rows, parts, slices, slice, ticket + tile, slots,
                                       [&](u32 u, u32 n, uint2 (&b)[4]) {
        const u32 row = 8u * n + g, k4 = 16u * u + 4u * t;
        #pragma unroll
        for (u32 j = 0u; j < 4u; j++) {
            const float4 v = x[row * H4 + k4 + j], w = norm[k4 + j];
            const __half2 lo = __floats2half2_rn(v.x * w.x, v.y * w.y), hi = __floats2half2_rn(v.z * w.z, v.w * w.w);
            b[j] = make_uint2(*reinterpret_cast<const u32*>(&lo), *reinterpret_cast<const u32*>(&hi));
        }
    });
}

template<u32 R>
__device__ __forceinline__ void ffn_quant_rows(const __half2* mtp_rmid, u32* mtp_rmq) {
    const u32 w = blockIdx.x * 8u + (threadIdx.x >> 5u), lane = threadIdx.x & 31u, row = w % R, sb = w / R;
    if (sb >= INTERMEDIATE / 256u) return;
    const uint4 m = reinterpret_cast<const uint4*>(mtp_rmid + row * (INTERMEDIATE / 2u) + 128u * sb)[lane];
    const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&m.x)), h1 = __half22float2(*reinterpret_cast<const __half2*>(&m.y));
    const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&m.z)), h3 = __half22float2(*reinterpret_cast<const __half2*>(&m.w));
    q8k_quant_sb<R>(make_float4(h0.x, h0.y, h1.x, h1.y), make_float4(h2.x, h2.y, h3.x, h3.y), row, sb, BPR_I, mtp_rmq);
}
// The mid's fragment rows, a launch of their own after gate/up.
//! entry mtp_v_ffn_quant
//! Verification and draft rows: the f16 mid's Q8_K fragment rows, a warp a (row, superblock); past those CTAs, the adapter's A x of the down projection from the f16 mid.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(256) void mtp_v_ffn_quant(const __half2* __restrict__ mtp_rmid, u32* __restrict__ mtp_rmq,
    const __half* __restrict__ lora_down_a, const float* __restrict__ lora_rows_on, u32* __restrict__ lora_rows,
    float* __restrict__ lora_parts, u32* __restrict__ lora_ticket) {
    const u32 quant = gridDim.x - 2u * LORA_DOWN_SLICES;
    if (blockIdx.x < quant) {
        ffn_quant_rows<MTP_ROWS>(mtp_rmid, mtp_rmq);
        return;
    }
    __shared__ float slots[LORA_RAW_PARTS][TC_NT * 4u][32];
    const u32 e = blockIdx.x - quant, tile = e / LORA_DOWN_SLICES, g = (threadIdx.x & 31u) >> 2u, t = threadIdx.x & 3u;
    const uint4* mid = reinterpret_cast<const uint4*>(mtp_rmid);
    lora_in_raw<LORA_RAW_PARTS, TC_NT>(lora_down_a, INTERMEDIATE, tile, 0u, MTP_ROWS, lora_rows_on, lora_rows, lora_parts, LORA_DOWN_SLICES,
                                       e % LORA_DOWN_SLICES, lora_ticket + tile, slots, [&](u32 u, u32 n, uint2 (&b)[4]) {
        const size_t at = ((size_t)(8u * n + g) * INTERMEDIATE + 64u * u + 16u * t) / 8u;
        const uint4 l = mid[at], h = mid[at + 1u];
        b[0] = make_uint2(l.x, l.y); b[1] = make_uint2(l.z, l.w); b[2] = make_uint2(h.x, h.y); b[3] = make_uint2(h.z, h.w);
    });
}

// The checkpoint's first added token (<|endoftext|>, its bos).
#define ADDED_TOKENS_BASE 248044u

// Vocab projection (untied Q1 head), activation from the global hidden_quantized.
__device__ __forceinline__ void vocab_project_core(const uint4* output_weight, const u32* hidden_quantized, uint2* candidates,
                                                   float temp, u32 key, float cap, u32 prefix_rows = ADDED_TOKENS_BASE) {
    __shared__ float sg_val[NUM_SG];
    __shared__ u32 sg_idx[NUM_SG];
    u32 lidx = threadIdx.x;
    u32 sg_lane = lidx & 31u;
    u32 sg_id = lidx >> 5u;
    u32 total_sg = gridDim.x * NUM_SG;

    // Every quad of rows exists (VOCAB is a multiple of four), so no row needs a bound test.
    static_assert(VOCAB % 4u == 0u && ADDED_TOKENS_BASE % 4u == 0u, "whole quads of rows");
    float best_value = NEG_INF;
    u32 best_index = 0xffffffffu;
    const u32 head_tasks = min(prefix_rows, ADDED_TOKENS_BASE) / 4u;
    const u32 tasks = head_tasks + (VOCAB - ADDED_TOKENS_BASE) / 4u;
    for (u32 task = blockIdx.x * NUM_SG + sg_id; task < tasks; task += total_sg) {
        const u32 quad = task < head_tasks ? task : ADDED_TOKENS_BASE / 4u + (task - head_tasks);
        float4 s = mixed_dot4_cache(output_weight, FMT_Q4K_AL, VOCAB, HIDDEN,
                                    4u, quad, sg_lane, hidden_quantized, CONSTANT_CODEBOOKS);
        float4 acc = warp_sum4(s);
        u32 row0 = 4u * quad;
        if (temp != 0.0f) {
            acc.x += temp * sample_gumbel(key, row0, cap);
            acc.y += temp * sample_gumbel(key, row0 + 1u, cap);
            acc.z += temp * sample_gumbel(key, row0 + 2u, cap);
            acc.w += temp * sample_gumbel(key, row0 + 3u, cap);
        }
        if (better_value(acc.x, row0, best_value, best_index)) {
            best_value = acc.x;
            best_index = row0;
        }
        if (better_value(acc.y, row0 + 1u, best_value, best_index)) {
            best_value = acc.y;
            best_index = row0 + 1u;
        }
        if (better_value(acc.z, row0 + 2u, best_value, best_index)) {
            best_value = acc.z;
            best_index = row0 + 2u;
        }
        if (better_value(acc.w, row0 + 3u, best_value, best_index)) {
            best_value = acc.w;
            best_index = row0 + 3u;
        }
    }
    // Per-warp argmax fold, then a lane-0 fold over the block's warps.
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        float ov = __shfl_down_sync(FULL_MASK, best_value, off);
        u32 oi = __shfl_down_sync(FULL_MASK, best_index, off);
        if (better_value(ov, oi, best_value, best_index)) {
            best_value = ov;
            best_index = oi;
        }
    }
    if (sg_lane == 0u) {
        sg_val[sg_id] = best_value;
        sg_idx[sg_id] = best_index;
    }
    __syncthreads();
    if (lidx == 0u) {
        float value = NEG_INF;
        u32 index = 0xffffffffu;
        for (u32 j = 0u; j < NUM_SG; j += 1u) {
            if (better_value(sg_val[j], sg_idx[j], value, index)) {
                value = sg_val[j];
                index = sg_idx[j];
            }
        }
        candidates[blockIdx.x] = make_uint2(__float_as_uint(value), index);
    }
}

//! entry vocab_project
//! Native CUDA vocab_project launch.
extern "C" __global__ void vocab_project(
    const uint4* __restrict__ output_weight, const u32* __restrict__ hidden_quantized,
    uint2* __restrict__ candidates, const u32* __restrict__ pos, const u32* __restrict__ sample_region,
    u32 sample_temp_think, u32 sample_temp_answer, u32 sample_temp_tool, u32 sample_seed, u32 sample_cap
) {
    const float temp = sample_region_temp(sample_prompt_region(sample_region), sample_temp_think, sample_temp_answer, sample_temp_tool);
    vocab_project_core(output_weight, hidden_quantized, candidates, temp, sample_key(sample_seed, pos[0] + 1u),
                       sample_cap_of(sample_cap));
}

// Reduce the per-block argmax candidates to one token id (every lane ends holding it).
__device__ __forceinline__ u32 vocab_reduce_core(const uint2* candidates) {
    __shared__ float sg_val[NUM_SG];
    __shared__ u32 sg_idx[NUM_SG];
    __shared__ u32 red_idx;
    u32 lidx = threadIdx.x;
    u32 sg_lane = lidx & 31u;
    u32 sg_id = lidx >> 5u;
    float bv = NEG_INF;
    u32 bi = 0xffffffffu;
    for (u32 c = lidx; c < NUM_VOCAB_WGS; c += WG_SIZE) {
        uint2 cand = candidates[c];
        float value = __uint_as_float(cand.x);
        if (better_value(value, cand.y, bv, bi)) {
            bv = value;
            bi = cand.y;
        }
    }
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        float ov = __shfl_down_sync(FULL_MASK, bv, off);
        u32 oi = __shfl_down_sync(FULL_MASK, bi, off);
        if (better_value(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (sg_lane == 0u) {
        sg_val[sg_id] = bv;
        sg_idx[sg_id] = bi;
    }
    __syncthreads();
    if (sg_id == 0u) {
        float fv = NEG_INF;
        u32 fi = 0xffffffffu;
        if (sg_lane < NUM_SG) {
            fv = sg_val[sg_lane];
            fi = sg_idx[sg_lane];
        }
        for (u32 off = 16u; off > 0u; off >>= 1u) {
            float ov = __shfl_down_sync(FULL_MASK, fv, off);
            u32 oi = __shfl_down_sync(FULL_MASK, fi, off);
            if (better_value(ov, oi, fv, fi)) {
                fv = ov;
                fi = oi;
            }
        }
        if (sg_lane == 0u) red_idx = fi;
    }
    __syncthreads();
    return red_idx;
}

//! entry vocab_select
//! Native CUDA vocab_select launch.
//! stream: at-next-position
//! cursor-index: 0
extern "C" __global__ void vocab_select(
    u32* __restrict__ all_ids, u32* __restrict__ pos, const uint2* __restrict__ candidates, const uint4* __restrict__ embd_q, float4* __restrict__ x4,
    u32* __restrict__ sample_region, u32* __restrict__ history_ids
) {
    u32 lidx = threadIdx.x;
    u32 token_id = vocab_reduce_core(candidates);
    if (lidx == 0u) {
        u32 p = pos[0];
        all_ids[p + 1u] = token_id;
        history_ids[p + 1u] = token_id;
        pos[0] = p + 1u;
        all_ids[0] = p + 1u;
        // The live region the decode starts in: the prompt's, advanced over the first token (qwen38_sample.cuh).
        sample_region[1] = sample_region_after(sample_prompt_region(sample_region), token_id);
    }
    decode_embedding_row(token_id, lidx, embd_q, x4);
}

// MTP verification rows (multi-row decode).

// Per-row staging
//! entry mtp_v_embed
//! Verification rows: the committed token at `pos` then the draft tree's rows, embedded row-major, and whether the adapter runs on each. Grid [16]: a CTA a row.
//! rows-max: 16
extern "C" __global__ void mtp_v_embed(
    const u32* __restrict__ all_ids, const u32* __restrict__ pos, const u32* __restrict__ mtp_rtree,
    const uint4* __restrict__ embd_q, float4* __restrict__ mtp_rx4, const u32* __restrict__ sample_region,
    float* __restrict__ lora_rows_on, u32 lora_think, u32 lora_answer, u32 lora_tool
) {
    const u32 a = blockIdx.x;
    if (a >= MTP_ROWS) return;
    if (threadIdx.x == 0u)
        lora_rows_on[a] = (float)sample_region_value(tree_region(mtp_rtree, a, sample_region[1]), lora_think, lora_answer, lora_tool);
    decode_embedding_row(a == 0u ? all_ids[pos[0]] : tree_token(mtp_rtree, a), threadIdx.x, embd_q, mtp_rx4 + a * H4);
}

//! entry mtp_v_qk_norm_rope
//! Verification rows: QK-RMSNorm + RoPE of every row at its position.
//! rows-max: 16
extern "C" __global__ void mtp_v_qk_norm_rope(
    const u32* __restrict__ pos, const u32* __restrict__ mtp_rtree, float* __restrict__ mtp_rq, const float* __restrict__ mtp_rk,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin, __half* __restrict__ kvq, u32 max_seq
) {
    const u32 row = blockIdx.y, slot = pos[0] + row;
    if (slot >= max_seq) return;
    qk_norm_rope_core<false>(pos[0] + tree_depth(mtp_rtree, row), slot, mtp_rq + row * 2u * Q_WIDTH, mtp_rk + row * KV_WIDTH,
                             q_norm, k_norm, rope_cos, rope_sin, kvq, max_seq);
}

//! entry mtp_v_qk_norm_rope_q8
//! Verification rows, q8_0 cache: QK-RMSNorm + RoPE of every row, K and V quantized at its position.
//! rows-max: 16
extern "C" __global__ void mtp_v_qk_norm_rope_q8(
    const u32* __restrict__ pos, const u32* __restrict__ mtp_rtree, float* __restrict__ mtp_rq, const float* __restrict__ mtp_rk,
    const float* __restrict__ mtp_rv, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin, unsigned char* __restrict__ kvq8, u32 max_seq
) {
    const u32 row = blockIdx.y, slot = pos[0] + row;
    if (slot >= max_seq) return;
    if (blockIdx.x >= Q_HEADS) kv8_v_head(mtp_rv + row * KV_WIDTH, blockIdx.x - Q_HEADS, slot, kvq8, max_seq);
    qk_norm_rope_core<true>(pos[0] + tree_depth(mtp_rtree, row), slot, mtp_rq + row * 2u * Q_WIDTH, mtp_rk + row * KV_WIDTH,
                            q_norm, k_norm, rope_cos, rope_sin, kvq8, max_seq);
}

// `attention_dispatch_cap` CTAs stride over the live units, two an SM.
//! entry mtp_v_attention
//! Verification rows: grouped split-K attention of every row over the committed keys and its ancestors.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(WG_SIZE, 2) void mtp_v_attention(
    const u32* __restrict__ pos, const u32* __restrict__ mtp_rtree, const float* __restrict__ mtp_rq, __half* __restrict__ kvq,
    float* __restrict__ mtp_rpartials, float4* __restrict__ mtp_racc4, uint2* __restrict__ mtp_aticket,
    u32* __restrict__ mtp_raq, u32 max_seq
) {
    const u32 p = pos[0];
    if (p >= max_seq) return;
    attention_rows_tc<false, MTP_ROWS>(p + 1u, min(MTP_ROWS, max_seq - p), mtp_rq, kvq, mtp_rpartials, mtp_racc4,
                                reinterpret_cast<unsigned long long*>(mtp_aticket), mtp_raq, max_seq, mtp_rtree);
}

// The routed graph's attention (`decode.rows_zha`): the same units over the chunks the indexer's router listed.
//! entry mtp_v_attention_zha
//! Verification rows: grouped attention of every row over the listed chunks of the committed keys and its ancestors.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(WG_SIZE, 2) void mtp_v_attention_zha(
    const u32* __restrict__ pos, const u32* __restrict__ mtp_rtree, const float* __restrict__ mtp_rq, __half* __restrict__ kvq,
    float* __restrict__ mtp_rpartials, float4* __restrict__ mtp_racc4, const u32* __restrict__ zha_sel, u32 max_seq
) {
    const u32 p = pos[0];
    if (p >= max_seq) return;
    attention_rows_zha<MTP_ROWS>(p + 1u, min(MTP_ROWS, max_seq - p), mtp_rq, kvq, mtp_rpartials, mtp_racc4, max_seq,
                                 mtp_rtree, zha_sel);
}

// The routed attention's merge, a launch of its own.
#define ZHA_MERGE_TILE 64u  // blocks staged at a time: one a thread of the head
//! entry mtp_v_attention_zha_merge
//! Verification rows: the routed attention's blocks merged, the output gate applied and the rows quantized as Q8_K fragment rows; a CTA a (128-word slice, row). Grid [Q heads / 2, rows].
//! rows-max: 16
extern "C" __global__ __launch_bounds__(ATTN_MERGE_SLICE) void mtp_v_attention_zha_merge(
    const u32* __restrict__ pos, const u32* __restrict__ mtp_rtree, const float* __restrict__ mtp_rq,
    const float* __restrict__ mtp_rpartials, const float4* __restrict__ mtp_racc4, u32* __restrict__ mtp_raq,
    const u32* __restrict__ zha_sel, u32 max_seq
) {
    static_assert(ATTN_MERGE_SLICE == 128u && HD4 == ZHA_MERGE_TILE && (Q_HEADS * HD4) % ATTN_MERGE_SLICE == 0u,
                  "a slice is two query heads, 64 threads a head");
    __shared__ float q8k_red[2u * (ATTN_MERGE_SLICE / 64u)];
    __shared__ float hmax[4];  // a warp's maximum (two warps a head)
    __shared__ float wm_s[2][ZHA_MERGE_TILE];
    const u32 p = pos[0], r = blockIdx.y;
    if (p >= max_seq || r >= min(MTP_ROWS, max_seq - p)) return;
    const u32 t = threadIdx.x, hl = t / HD4, l = t % HD4;
    const u32 word = blockIdx.x * ATTN_MERGE_SLICE + t, kv_head = word / (GROUP_SIZE * HD4);
    const u32 stride = zha_sel_stride(max_seq);
    const u32* sel = zha_sel + (size_t)kv_head * stride;
    const u32 blocks = zha_merge_blocks(sel + zha_list_at(max_seq), sel[ZHA_H_COUNT], p + 1u + tree_depth(mtp_rtree, r));
    if (blocks == 0u) return;
    const u32 slots = Q_HEADS * ((max_seq + 255u) / 256u);
    const float* pr = mtp_rpartials + r * slots * 2u;
    const float4* ar = mtp_racc4 + r * slots * HD4;
    const u32 head = (word * 4u) / HEAD_DIM, dim = (word * 4u) % HEAD_DIM, head_blocks = head * ((max_seq + 255u) / 256u);
    float m = NEG_INF;
    for (u32 b = l; b < blocks; b += ZHA_MERGE_TILE) m = fmaxf(m, __ldcg(&pr[(head_blocks + b) * 2u]));
    m = warp_max(m);
    if ((t & 31u) == 0u) hmax[t >> 5u] = m;
    __syncthreads();
    m = fmaxf(hmax[2u * hl], hmax[2u * hl + 1u]);
    float denom = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (u32 b0 = 0u; b0 < blocks; b0 += ZHA_MERGE_TILE) {
        if (b0 + l < blocks) {
            const u32 md = (head_blocks + b0 + l) * 2u;
            wm_s[hl][l] = __expf(__ldcg(&pr[md]) - m) * __ldcg(&pr[md + 1u]);
        }
        __syncthreads();
        const u32 nb = min(ZHA_MERGE_TILE, blocks - b0);
        #pragma unroll 8
        for (u32 j = 0u; j < nb; j++) {
            const float wm = wm_s[hl][j];
            denom += wm;
            const uint2 h = __ldcg(reinterpret_cast<const uint2*>(ar + (head_blocks + b0 + j) * HD4) + dim / 4u);
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h.x)), hi = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
            acc.x += wm * lo.x;
            acc.y += wm * lo.y;
            acc.z += wm * hi.x;
            acc.w += wm * hi.y;
        }
        __syncthreads();  // the tile's weights are read before the next tile's
    }
    const float* q_cur = mtp_rq + r * 2u * Q_WIDTH;
    const u32 gb = head * 2u * HEAD_DIM + HEAD_DIM + dim;
    const float4 v = make_float4((acc.x / denom) * sigmoidf_(q_cur[gb]), (acc.y / denom) * sigmoidf_(q_cur[gb + 1u]),
                                 (acc.z / denom) * sigmoidf_(q_cur[gb + 2u]), (acc.w / denom) * sigmoidf_(q_cur[gb + 3u]));
    q8k_quant_word_pair(v, r, word / 64u, BPR_QW, mtp_raq, q8k_red);
}

//! entry mtp_v_attention_q8
//! Verification rows, q8_0 cache: grouped split-K attention of every row over the committed keys and its ancestors.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(WG_SIZE, 2) void mtp_v_attention_q8(
    const u32* __restrict__ pos, const u32* __restrict__ mtp_rtree, const float* __restrict__ mtp_rq,
    const unsigned char* __restrict__ kvq8, float* __restrict__ mtp_rpartials, float4* __restrict__ mtp_racc4,
    uint2* __restrict__ mtp_aticket, u32* __restrict__ mtp_raq, u32 max_seq
) {
    const u32 p = pos[0];
    if (p >= max_seq) return;
    attention_rows_tc<true, MTP_ROWS>(p + 1u, min(MTP_ROWS, max_seq - p), mtp_rq, kvq8, mtp_rpartials, mtp_racc4,
                                      reinterpret_cast<unsigned long long*>(mtp_aticket), mtp_raq, max_seq, mtp_rtree);
}

// Output projections rows
static_assert(MTP_ROWS <= GDN_PEND_ROWS, "a step's rows fit the pending regions");
// The beta/alpha dots arrive as slab partials (`mtp_v_gdn_norm`).
#define BA_ROWS (2u * GDN_VHEADS)
#define BA_SLABS (BPR_H / 8u)
// The dots are prefill's `gdn_ba_slab` a (256-dimension slab, 16 weight rows).
#define BA_TASKS (BA_SLABS * (BA_ROWS / 16u))
#define BA_XBF (BA_SLABS * MTP_ROWS * BA_ROWS)  // floats into `mtp_racc`: the partials come first
static_assert(BA_XBF + MTP_ROWS * 2u * H4 <= MTP_ROWS * (Q_WIDTH > GDN_VDIM ? Q_WIDTH : GDN_VDIM), "partials and rows fit mtp_racc");
__device__ __forceinline__ void ba_mma(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float conv_tap(u32 c, const Pend& slot, u32 depth, uint2 path, u32 i, const float* base, const float* pend,
                                          const float* rconv) {
    if (depth + i >= 3u) return rconv[path_row(path, depth + i - 3u) * CONV_DIM + c];  // 3 - i generations up
    const u32 k = pend_count(slot) + depth + i;
    return k < 3u ? base[c * 3u + k] : pend[pend_row(slot, k - 3u) * CONV_DIM + c];
}
// conv_channel with explicit taps (same expression).
__device__ __forceinline__ float conv_taps(u32 c, float t0, float t1, float t2, float q, const float* w) {
    return t0 * w[c * 4] + t1 * w[c * 4 + 1] + t2 * w[c * 4 + 2] + q * w[c * 4 + 3];
}

// The recurrent rows in two launches.
#define GDN_PREP_Q 0u  // [row][key head][dim]
#define GDN_PREP_K (MTP_ROWS * GDN_KHEADS * GDN_HDIM)  // [row][key head][dim]
#define GDN_PREP_V (2u * MTP_ROWS * GDN_KHEADS * GDN_HDIM)  // [value head][row][dim]; then the outputs
#define GDN_VPK (GDN_VHEADS / GDN_KHEADS)  // the value heads h with h % GDN_KHEADS == kh
static_assert(GDN_PREP_V + GDN_VHEADS * MTP_ROWS * GDN_HDIM <= MTP_ROWS * 2u * Q_WIDTH, "the prep fits mtp_rq");

//! entry mtp_v_gdn_prep
//! Verification rows: the GDN conv and the q and k L2 norms, a CTA a (row, key head); and the beta/alpha dots' slab tasks.
//! rows-max: 16
#define PREP_THREADS (GDN_HDIM + 32u)  // a thread a dimension, then the beta/alpha warp
static_assert(BA_TASKS <= MTP_ROWS * GDN_KHEADS, "a prep CTA a beta/alpha task");
extern "C" __global__ __launch_bounds__(PREP_THREADS) void mtp_v_gdn_prep(
    const float* __restrict__ mtp_rconv, const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    const u32* __restrict__ mtp_slot, const u32* __restrict__ mtp_rtree, float* __restrict__ mtp_rq,
    const uint4* __restrict__ ba_w, float* __restrict__ mtp_racc
) {
    constexpr u32 QW = GDN_HDIM / 32u;
    __shared__ float sg_q[QW];
    __shared__ float sg_k[QW];
    const u32 d = threadIdx.x, sg_lane = d & 31u, wq = d >> 5u, a = blockIdx.x / GDN_KHEADS, kh = blockIdx.x % GDN_KHEADS;
    if (wq == QW) {
        // Task (slab, rb) = (CTA / 6, CTA % 6).
        if (blockIdx.x < BA_TASKS) {
            const u32 slab = blockIdx.x / (BA_ROWS / 16u), rb = blockIdx.x % (BA_ROWS / 16u), g = sg_lane >> 2u, t = sg_lane & 3u;
            constexpr u32 NT = MTP_ROWS / 8u;
            const u32* xb = reinterpret_cast<const u32*>(mtp_racc + BA_XBF) + 128u * slab;
            const u32* wr = reinterpret_cast<const u32*>(ba_w) + (size_t)(16u * rb + g) * (HIDDEN / 2u) + 128u * slab;
            float dd[NT][4] = {};
            #pragma unroll
            for (u32 k = 0u; k < 16u; k++) {
                const u32 c = 8u * k + t;
                const u32 a0 = __ldg(wr + c), a1 = __ldg(wr + 8u * (HIDDEN / 2u) + c), a2 = __ldg(wr + c + 4u), a3 = __ldg(wr + 8u * (HIDDEN / 2u) + c + 4u);
                #pragma unroll
                for (u32 n = 0u; n < NT; n++)
                    ba_mma(dd[n], a0, a1, a2, a3, xb[(8u * n + g) * 2u * H4 + c], xb[(8u * n + g) * 2u * H4 + c + 4u]);
            }
            #pragma unroll
            for (u32 n = 0u; n < NT; n++)
                #pragma unroll
                for (u32 l = 0u; l < 4u; l++)
                    mtp_racc[(slab * MTP_ROWS + 8u * n + 2u * t + (l & 1u)) * BA_ROWS + 16u * rb + 8u * (l >> 1u) + g] = dd[n][l];
        }
        return;
    }
    const Pend slot = pend_load(mtp_slot);
    const u32 dp = tree_depth(mtp_rtree, a);
    const uint2 up = tree_path(mtp_rtree, a);
    const float* cs = conv_state;
    const float* cp = conv_pending(conv_state);
    const u32 cq = kh * GDN_HDIM + d;
    const u32 ck = GDN_KDIM + kh * GDN_HDIM + d;
    const float qd = silu(conv_taps(cq, conv_tap(cq, slot, dp, up, 0u, cs, cp, mtp_rconv), conv_tap(cq, slot, dp, up, 1u, cs, cp, mtp_rconv),
                                    conv_tap(cq, slot, dp, up, 2u, cs, cp, mtp_rconv), mtp_rconv[a * CONV_DIM + cq], conv_w));
    const float kd = silu(conv_taps(ck, conv_tap(ck, slot, dp, up, 0u, cs, cp, mtp_rconv), conv_tap(ck, slot, dp, up, 1u, cs, cp, mtp_rconv),
                                    conv_tap(ck, slot, dp, up, 2u, cs, cp, mtp_rconv), mtp_rconv[a * CONV_DIM + ck], conv_w));
    #pragma unroll
    for (u32 j = 0u; j < GDN_VPK; j += 1u) {
        const u32 h = kh + j * GDN_KHEADS, cv = 2u * GDN_KDIM + h * GDN_HDIM + d;
        mtp_rq[GDN_PREP_V + (h * MTP_ROWS + a) * GDN_HDIM + d] =
            silu(conv_taps(cv, conv_tap(cv, slot, dp, up, 0u, cs, cp, mtp_rconv), conv_tap(cv, slot, dp, up, 1u, cs, cp, mtp_rconv),
                           conv_tap(cv, slot, dp, up, 2u, cs, cp, mtp_rconv), mtp_rconv[a * CONV_DIM + cv], conv_w));
    }
    const float qs2 = warp_sum(qd * qd), ks2 = warp_sum(kd * kd);
    if (sg_lane == 0u) {
        sg_q[wq] = qs2;
        sg_k[wq] = ks2;
    }
    asm volatile("bar.sync 1, %0;" ::"r"(GDN_HDIM) : "memory");
    float qsum = 0.0f;
    float ksum = 0.0f;
    if (sg_lane == 0u) {
        for (u32 j = 0u; j < QW; j += 1u) {
            qsum += sg_q[j];
            ksum += sg_k[j];
        }
    }
    qsum = bcast0(qsum);
    ksum = bcast0(ksum);
    float qs = 1.0f / fmaxf(sqrtf(qsum), EPS) * rsqrtf((float)GDN_HDIM);
    float ks = 1.0f / fmaxf(sqrtf(ksum), EPS);
    mtp_rq[GDN_PREP_Q + (a * GDN_KHEADS + kh) * GDN_HDIM + d] = qd * qs;
    mtp_rq[GDN_PREP_K + (a * GDN_KHEADS + kh) * GDN_HDIM + d] = kd * ks;
}

// A slice is MIX_WARPS recurrence warps and one more.
#define MIX_SLICES 4u
#define MIX_WARPS 8u
#define MIX_THREADS (32u * MIX_WARPS)
#define MIX_CTA_THREADS (MIX_THREADS + 32u)
#define MIX_ROWS (GDN_HDIM / MIX_SLICES)
#define MIX_GROUPS (MIX_THREADS / GDN_HDIM)
static_assert(MIX_ROWS == 4u * MIX_WARPS && MTP_ROWS % MIX_GROUPS == 0u && MTP_ROWS <= 32u,
              "a warp a group of four state rows; whole rows a group; a lane a row's beta");
// Three CTAs an SM.
#define MIX_MIN_CTAS 3u
//! entry mtp_v_gdn_mix
//! Verification rows: beta and exp(g), the accepted rows replayed and every row's delta-rule recurrence, a CTA a (value head, slice of state rows); the head's last slice writes the rows pending, runs the gated norm; the second head of a pair to finish publishes the pair's Q8_K rows.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(MIX_CTA_THREADS, MIX_MIN_CTAS) void mtp_v_gdn_mix(
    float* __restrict__ mtp_rq, const float* __restrict__ mtp_rz, const float* __restrict__ mtp_racc,
    float4* __restrict__ gdn_state, const u32* __restrict__ mtp_slot, const u32* __restrict__ mtp_rtree,
    const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a, const float* __restrict__ ssm_norm,
    u32* __restrict__ mtp_raq, u32* __restrict__ mtp_fticket
) {
    constexpr u32 QW = GDN_HDIM / 32u;
    constexpr u32 MIX_PASS = MIX_ROWS / MIX_WARPS;  // a warp's state rows
    constexpr u32 RPG = MTP_ROWS / MIX_GROUPS;  // a group's rows in the gated norm
    __shared__ __align__(16) float gq[MTP_ROWS * GDN_HDIM];
    __shared__ __align__(16) float gk[MTP_ROWS * GDN_HDIM];
    __shared__ float gv[MTP_ROWS * MIX_ROWS];  // the slice's state rows' v
    __shared__ float sg_o[MTP_ROWS * QW];
    __shared__ float2 gdn_eb[MTP_ROWS];
    __shared__ u32 gflags[MTP_ROWS];  // the rows' tree flags (TREE_SAVE, TREE_RESTORE)
    // The previous step's first MIX_STAGED pending rows, staged once.
    constexpr u32 MIX_STAGED = 8u;
    __shared__ float4 pend_s[MIX_STAGED * GDN_PEND_ROW];
    __shared__ u32 last;
    const u32 lidx = threadIdx.x, sg_lane = lidx & 31u, sg_id = lidx >> 5u;
    const u32 h = blockIdx.x / MIX_SLICES, rbase = (blockIdx.x % MIX_SLICES) * MIX_ROWS, kh = h % GDN_KHEADS;
    const Pend slot = pend_load(mtp_slot);  // the previous step's accepted path
    const u32 cnt = pend_count(slot), staged = min(cnt, MIX_STAGED);
    const u32 cols4 = GDN_HDIM / 4u, src = h * GDN_HDIM * cols4, r0 = rbase + sg_id;
    const bool rec = sg_id < MIX_WARPS;
    float4* pend = gdn_pending(gdn_state, h);
    float* gvh = mtp_rq + GDN_PREP_V + h * MTP_ROWS * GDN_HDIM;  // the head's v; the slice's dims become its outputs
    // The warp's state rows, loaded first: the recurrence's first step waited on them.
    float4 n[MIX_PASS];
    if (rec) {
        #pragma unroll
        for (u32 i = 0u; i < MIX_PASS; i += 1u) n[i] = gdn_state[src + (r0 + i * MIX_WARPS) * cols4 + sg_lane];
    }
    // The head's pending rows in path order: each replay step reads its row's k, v and decay here.
    for (u32 i = lidx; i < staged * GDN_PEND_ROW; i += MIX_CTA_THREADS)
        pend_s[i] = pend[pend_row(slot, i / GDN_PEND_ROW) * GDN_PEND_ROW + i % GDN_PEND_ROW];
    for (u32 i = lidx; i < MTP_ROWS * GDN_HDIM; i += MIX_CTA_THREADS) {
        const u32 a = i / GDN_HDIM, dd = i % GDN_HDIM;
        gq[i] = mtp_rq[GDN_PREP_Q + (a * GDN_KHEADS + kh) * GDN_HDIM + dd];
        gk[i] = mtp_rq[GDN_PREP_K + (a * GDN_KHEADS + kh) * GDN_HDIM + dd];
    }
    for (u32 i = lidx; i < MTP_ROWS * MIX_ROWS; i += MIX_CTA_THREADS) gv[i] = gvh[(i / MIX_ROWS) * GDN_HDIM + rbase + i % MIX_ROWS];
    if (lidx < MTP_ROWS) gflags[lidx] = tree_flags(mtp_rtree, lidx);
    __syncthreads();
    if (!rec) {
        // Beta and exp(g) of row l, lane l: the slab partials (`mtp_v_gdn_norm`) in slab order, the fp64 softplus and exps.
        if (sg_lane < MTP_ROWS) {
            const u32 a = sg_lane;
            float beta_raw = 0.0f;
            float alpha_raw = 0.0f;
            #pragma unroll
            for (u32 sl = 0u; sl < BA_SLABS; sl++) {
                const float* pp = mtp_racc + (sl * MTP_ROWS + a) * BA_ROWS;
                beta_raw += pp[h];
                alpha_raw += pp[GDN_VHEADS + h];
            }
            double alpha = (double)alpha_raw + (double)ssm_dt[h];
            double sp = alpha > 20.0 ? alpha : log(1.0 + exp(alpha));  // ggml softplus
            double g_h = (double)ssm_a[h] * sp;
            gdn_eb[a] = make_float2((float)exp(g_h), (float)(1.0 / (1.0 + exp(-(double)beta_raw))));
        }
    } else if (cnt != 0u) {
        // The accepted rows of the previous step onto the base, then the base written once.
        gdn_replay_rows<MIX_PASS, MIX_WARPS>(n, pend_s, pend_in_order(staged), r0, sg_lane);
        if (cnt > MIX_STAGED) gdn_replay_rows_prefetch<MIX_PASS, MIX_WARPS>(n, pend, slot, r0, sg_lane, MIX_STAGED);
        #pragma unroll
        for (u32 i = 0u; i < MIX_PASS; i += 1u) gdn_state[src + (r0 + i * MIX_WARPS) * cols4 + sg_lane] = n[i];
    }
    __syncthreads();

    if (rec) {
        float4 kept[MIX_PASS];
        #pragma unroll
        for (u32 i = 0u; i < MIX_PASS; i += 1u) kept[i] = n[i];
        #pragma unroll 1
        for (u32 a = 0u; a < MTP_ROWS; a += 1u) {
            const float2 eb = gdn_eb[a];
            const u32 fl = gflags[a];
            if (fl & TREE_RESTORE) {
                #pragma unroll
                for (u32 i = 0u; i < MIX_PASS; i += 1u) n[i] = kept[i];
            }
            const float4 ka = reinterpret_cast<const float4*>(gk + a * GDN_HDIM)[sg_lane];
            const float4 qa = reinterpret_cast<const float4*>(gq + a * GDN_HDIM)[sg_lane];
            #pragma unroll
            for (u32 g = 0u; g < MIX_PASS; g += 4u) {
                float4 s[4];
                #pragma unroll
                for (u32 i = 0u; i < 4u; i += 1u) s[i] = f4_mul(n[g + i], eb.x);
                const float4 sk = warp_sum4_all(make_float4(dot4(s[0], ka), dot4(s[1], ka), dot4(s[2], ka), dot4(s[3], ka)));
                const float* skp = &sk.x;
                #pragma unroll
                for (u32 i = 0u; i < 4u; i += 1u) {
                    const u32 rr = sg_id + (g + i) * MIX_WARPS;  // the row within the slice
                    const float dd = eb.y * (gv[a * MIX_ROWS + rr] - skp[i]);
                    n[g + i] = make_float4(s[i].x + ka.x * dd, s[i].y + ka.y * dd, s[i].z + ka.z * dd, s[i].w + ka.w * dd);
                }
                // Row (g + k)'s output from lane 8k.
                const float o = warp_sum4_scatter(make_float4(dot4(n[g], qa), dot4(n[g + 1u], qa), dot4(n[g + 2u], qa), dot4(n[g + 3u], qa)));
                if ((sg_lane & 7u) == 0u) gvh[a * GDN_HDIM + r0 + (g + (sg_lane >> 3u)) * MIX_WARPS] = o;
            }
            if (fl & TREE_SAVE) {
                #pragma unroll
                for (u32 i = 0u; i < MIX_PASS; i += 1u) kept[i] = n[i];
            }
        }
    }
    // This step's rows pending, the slice's dims of v.
    for (u32 i = lidx; i < MTP_ROWS * MIX_ROWS; i += MIX_CTA_THREADS) {
        const u32 a = i / MIX_ROWS;
        reinterpret_cast<float*>(pend + a * GDN_PEND_ROW + 32u)[rbase + i % MIX_ROWS] = gv[i];
    }
    // The head's last slice to arrive finishes it.
    __threadfence();
    __syncthreads();
    if (lidx == 0u) {
        last = atomicAdd(&mtp_fticket[h], 1u) + 1u == MIX_SLICES ? 1u : 0u;
        if (last) mtp_fticket[h] = 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    // This step's rows pending: normalized k, exp(g) and beta (each slice wrote its dims of v).
    for (u32 i = lidx; i < MTP_ROWS * (GDN_PEND_ROW - 32u); i += MIX_CTA_THREADS) {
        const u32 a = i / (GDN_PEND_ROW - 32u), e = i % (GDN_PEND_ROW - 32u);
        pend[a * GDN_PEND_ROW + (e < 32u ? e : 64u)] =
            e < 32u ? reinterpret_cast<const float4*>(gk + a * GDN_HDIM)[e] : make_float4(gdn_eb[a].x, gdn_eb[a].y, 0.0f, 0.0f);
    }
    if (!rec) return;
    // Gated RMSNorm, the group's rows.
    const u32 d = lidx % GDN_HDIM, grp = lidx / GDN_HDIM, wq = sg_id % QW;  // wq: the warp's quarter of a row's dims
    float od[RPG];
    #pragma unroll
    for (u32 k = 0u; k < RPG; k += 1u) {
        const u32 a = grp + k * MIX_GROUPS;
        od[k] = __ldcg(gvh + a * GDN_HDIM + d);
        float so = warp_sum(od[k] * od[k]);
        if (sg_lane == 0u) sg_o[a * QW + wq] = so;
    }
    asm volatile("bar.sync 1, %0;" ::"r"(MIX_THREADS) : "memory");
    #pragma unroll
    for (u32 k = 0u; k < RPG; k += 1u) {
        const u32 a = grp + k * MIX_GROUPS;
        float osum = 0.0f;
        if (sg_lane == 0u) {
            for (u32 j = 0u; j < QW; j += 1u) osum += sg_o[a * QW + j];
        }
        osum = bcast0(osum);
        float orms = rsqrtf(osum / (float)GDN_HDIM + EPS);
        od[k] = od[k] * orms * ssm_norm[d] * silu(mtp_rz[a * GDN_VDIM + h * GDN_HDIM + d]);
    }
    // A Q8_K superblock of the output projection's rows is two heads' 128 outputs, so the pair quantizes together.
    for (u32 k = 0u; k < RPG; k += 1u) gvh[(grp + k * MIX_GROUPS) * GDN_HDIM + d] = od[k];
    __threadfence();
    asm volatile("bar.sync 1, %0;" ::"r"(MIX_THREADS) : "memory");  // the recurrence warps alone are still here
    if (lidx == 0u) {
        last = atomicAdd(&mtp_fticket[GDN_VHEADS + h / 2u], 1u) + 1u == 2u ? 1u : 0u;
        if (last) mtp_fticket[GDN_VHEADS + h / 2u] = 0u;
    }
    asm volatile("bar.sync 1, %0;" ::"r"(MIX_THREADS) : "memory");
    if (!last) return;
    __threadfence();
    const float* pair = mtp_rq + GDN_PREP_V + (h & ~1u) * MTP_ROWS * GDN_HDIM;  // head 2 (h / 2)'s rows, then head + 1's
    for (u32 a = sg_id; a < MTP_ROWS; a += MIX_THREADS / 32u) {
        const u32 w0 = 2u * sg_lane, hh = w0 / (GDN_HDIM / 4u), e = (w0 % (GDN_HDIM / 4u)) * 4u;  // lane's head of the pair, its first dim
        const float4 v0 = __ldcg(reinterpret_cast<const float4*>(pair + (hh * MTP_ROWS + a) * GDN_HDIM + e));
        const float4 v1 = __ldcg(reinterpret_cast<const float4*>(pair + (hh * MTP_ROWS + a) * GDN_HDIM + e) + 1u);
        q8k_quant_sb(v0, v1, a, h / 2u, BPR_QW, mtp_raq);
    }
}

// A block row's RMS scale over the hidden width (one CTA a row).
__device__ __forceinline__ float ds_row_scale(const float4* x, float* sg) {
    float s = 0.0f;
    for (u32 w = threadIdx.x; w < H4; w += WG_SIZE) s += dot4(x[w], x[w]);
    s = warp_sum(s);
    if ((threadIdx.x & 31u) == 0u) sg[threadIdx.x >> 5u] = s;
    __syncthreads();
    float t = 0.0f;
    for (u32 i = 0u; i < NUM_SG; i++) t += sg[i];
    return rsqrtf(t / (float)HIDDEN + EPS);
}

// RMS-norm of one block row into its fragment row (for the projections).
template<u32 R = MTP_ROWS>
__device__ __forceinline__ void ds_norm_row(const float4* x, const float4* norm, u32* rhq) {
    __shared__ float sg[NUM_SG];
    const u32 row = blockIdx.x;
    const float scale = ds_row_scale(x + row * H4, sg);
    q8k_quant_row<R>(BPR_H, row, rhq, WG_SIZE / 32u, [&](u32 w) {
        const float4 xv = x[row * H4 + w], n = norm[w];
        return make_float4(xv.x * scale * n.x, xv.y * scale * n.y, xv.z * scale * n.z, xv.w * scale * n.w);
    });
}

__device__ __forceinline__ void norm_row(const float4* x, const float4* norm, u32* rhq, u32* taps = nullptr, u32 tap = 5u,
                                         u32* xbf = nullptr, float* factor = nullptr) {
    constexpr u32 W = H4 / WG_SIZE;
    __shared__ float sg[NUM_SG];
    const u32 a = blockIdx.x, lidx = threadIdx.x;
    float4 xv[W];
    #pragma unroll
    for (u32 i = 0u; i < W; i += 1u) xv[i] = x[a * H4 + lidx + i * WG_SIZE];
    // The quantization's operands in its own order.
    constexpr u32 SBW = (BPR_H / 8u + WG_SIZE / 32u - 1u) / (WG_SIZE / 32u);
    const u32 lane = lidx & 31u;
    float4 xq[SBW][2], nq[SBW][2];
    #pragma unroll
    for (u32 i = 0u; i < SBW; i++) {
        const u32 sb = (lidx >> 5u) + i * (WG_SIZE / 32u), w0 = 64u * sb + 2u * lane;
        if (sb < BPR_H / 8u) {
            #pragma unroll
            for (u32 k = 0u; k < 2u; k++) { xq[i][k] = x[a * H4 + w0 + k]; nq[i][k] = norm[w0 + k]; }
        }
    }
    float s = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < W; i += 1u) s += dot4(xv[i], xv[i]);
    s = warp_sum(s);
    if ((lidx & 31u) == 0u) sg[lidx >> 5u] = s;
    __syncthreads();
    float t = 0.0f;
    for (u32 i = 0u; i < NUM_SG; i++) t += sg[i];
    const float scale = rsqrtf(t / (float)HIDDEN + EPS);
    if (factor != nullptr && lidx == 0u) factor[a] = scale;
    #pragma unroll
    for (u32 i = 0u; i < SBW; i++) {
        const u32 sb = (lidx >> 5u) + i * (WG_SIZE / 32u), w0 = 64u * sb + 2u * lane;
        if (sb >= BPR_H / 8u) break;
        float4 v[2];
        #pragma unroll
        for (u32 k = 0u; k < 2u; k++) {
            const float4 xw = xq[i][k], nw = nq[i][k];
            v[k] = make_float4(xw.x * scale * nw.x, xw.y * scale * nw.y, xw.z * scale * nw.z, xw.w * scale * nw.w);
            if (xbf != nullptr) {
                const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(v[k].x, v[k].y)), hi = __float22bfloat162_rn(make_float2(v[k].z, v[k].w));
                xbf[a * 2u * H4 + 2u * (w0 + k)] = *reinterpret_cast<const u32*>(&lo);
                xbf[a * 2u * H4 + 2u * (w0 + k) + 1u] = *reinterpret_cast<const u32*>(&hi);
            }
        }
        q8k_quant_sb(v[0], v[1], a, sb, BPR_H, rhq);
        // The DSpine tap
        if (tap < 5u) q8k_quant_sb(xq[i][0], xq[i][1], a, tap * (H4 / 64u) + sb, 5u * BPR_H, taps);
    }
}

//! entry mtp_v_attn_norm
//! Verification rows, attention layer: input RMS-norm of every row as fragment rows, a CTA a row; past the rows, the adapter's A x of q, k and v.
//! rows-max: 16
extern "C" __global__ void mtp_v_attn_norm(
    const float4* __restrict__ mtp_rx4, const float4* __restrict__ attn_norm, u32* __restrict__ mtp_rhq,
    u32* __restrict__ dflash_features, u32 layer_index, const __half* __restrict__ lora_qkv_a, const float* __restrict__ lora_rows_on,
    u32* __restrict__ lora_rows, float* __restrict__ lora_parts, u32* __restrict__ lora_ticket, float* __restrict__ lora_r
) {
    const u32 rows = gridDim.x - 6u * LORA_QKV_SLICES;
    if (blockIdx.x >= rows) {
        lora_norm_in(lora_qkv_a, LORA_QKV_SLICES, blockIdx.x - rows, mtp_rx4, attn_norm, lora_rows_on, lora_rows, lora_parts, lora_ticket);
        return;
    }
    norm_row(mtp_rx4, attn_norm, mtp_rhq, dflash_features, dspine_tap(layer_index), nullptr, lora_r);
}

//! entry mtp_v_gdn_norm
//! Verification rows, recurrent layer: input RMS-norm as fragment rows and as the beta/alpha dots' BF16 rows, and on a DSpine-tapped layer the rows' input as taps, a CTA a row.
//! rows-max: 16
extern "C" __global__ void mtp_v_gdn_norm(
    const float4* __restrict__ mtp_rx4, const float4* __restrict__ attn_norm, u32* __restrict__ mtp_rhq,
    u32* __restrict__ dflash_features, float* __restrict__ mtp_racc, u32 layer_index
) {
    norm_row(mtp_rx4, attn_norm, mtp_rhq, dflash_features, dspine_tap(layer_index), reinterpret_cast<u32*>(mtp_racc + BA_XBF));
}

//! entry mtp_v_ffn_norm
//! Verification rows: post-attention RMS-norm of every row, quantized to the Q8_K fragment rows, a CTA a row; past the rows, the adapter's A x of gate and up.
//! rows-max: 16
extern "C" __global__ void mtp_v_ffn_norm(
    const float4* __restrict__ mtp_rx4, const float4* __restrict__ ffn_norm, u32* __restrict__ mtp_rhq,
    const __half* __restrict__ lora_ffn_a, const float* __restrict__ lora_rows_on, u32* __restrict__ lora_rows,
    float* __restrict__ lora_parts, u32* __restrict__ lora_ticket,
    float* __restrict__ lora_r
) {
    const u32 rows = gridDim.x - 4u * LORA_FFN_SLICES;
    if (blockIdx.x >= rows) {
        lora_norm_in(lora_ffn_a, LORA_FFN_SLICES, blockIdx.x - rows, mtp_rx4, ffn_norm, lora_rows_on, lora_rows, lora_parts, lora_ticket);
        return;
    }
    norm_row(mtp_rx4, ffn_norm, mtp_rhq, nullptr, 5u, nullptr, lora_r);
}

// Tensor-core verification projections The verification projections run on tensor cores.
__device__ __forceinline__ void mma_s8(i32* c, const u32* a, u32 b0, u32 b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
// One sixteen-value half: A rows g and g + 8, k 4t..4t + 3; B k 4t..4t + 3 of column g.
__device__ __forceinline__ void mma_s8_k16(i32* c, u32 a0, u32 a1, u32 b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0), "r"(0), "r"(0), "r"(0));
}
// The tensor-core entries' shape: two groups of four K-part warps a CTA, two CTAs an SM (128 registers).
#define TC_THREADS 256u
#define TC_PARTS 4u
#define TC_LONG_K_PARTS 8u
// The CTA's slots: each part warp's accumulator fragments, TC_NT n8 tiles of four elements a lane.
#define TC_SLOT_FLOATS_R(R) (TC_THREADS / 32u * tc_nt<R>() * 128u)
#define TC_SLOT_FLOATS TC_SLOT_FLOATS_R(MTP_ROWS)
// Activation rows of n8 tile n: eight, or what is left of R.
template<u32 R = MTP_ROWS>
__host__ __device__ constexpr u32 tc_tile_rows(u32 n) { return R - 8u * n < 8u ? R - 8u * n : 8u; }

__device__ __forceinline__ uint2 swap_halves(u32 lo, u32 hi, u32 t) {
    const bool h = t & 1u;
    const u32 recv = __shfl_xor_sync(0xffffffffu, h ? lo : hi, 1u);
    const u32 keep = h ? hi : lo;
    return h ? make_uint2(recv, keep) : make_uint2(keep, recv);
}

// One weight row's superblock for lane (g, t), at `sb_index` (tile-interleaved).
#define TCF_SCALE 0u  // ls(j) a block, d() a superblock
#define TCF_GPTQ 1u  // the sum a 128-value group, d(group) its scale
#define TCF_AFFINE 3u  // ls(j) and mn(j) a block, d() and dmin() a superblock
#define TCF_Q2K 4u
#define TCF_Q6K 5u
#define TCF_IQ1M 6u
#define TCF_IQ2 7u
template<u32 F> struct TcSb;
// IQ3_S, lane-major (qwen38_ud_common.cuh `iq3s_lm_index`).
template<> struct TcSb<FMT_IQ3S_AL> {
    static constexpr bool per16 = false;
    static constexpr u32 fold = TCF_SCALE;
    uint4 hd, ix;
    uint2 sg;
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        (void)rows;
        const u32 t = threadIdx.x & 3u;
        const uint4* v = w + (size_t)sb_index(row, sb, K / 256u) * 7u;
        hd = __ldcs(v);
        ix = __ldcs(v + 1u + t);
        sg = __ldcs(reinterpret_cast<const uint2*>(v + 5u) + t);
    }
    __device__ __forceinline__ uint2 words(u32 t, u32 j, const Codebooks& cb) const {
        const u32 iw = c4(ix, j >> 1u), sh = 16u * (j & 1u);
        const u32 qb = (c4(hd, t >> 1u) >> (16u * (t & 1u) + 2u * j)) & 3u;
        const u32 i0 = ((iw >> sh) & 255u) | ((qb & 1u) << 8u), i1 = ((iw >> (sh + 8u)) & 255u) | ((qb & 2u) << 7u);
        const u32 sb = ((j < 4u ? sg.x : sg.y) >> (8u * (j & 3u))) & 255u;
        return make_uint2(iq3s_signed_lo(cb.iq3s[i0], sb), iq3s_signed_lo(cb.iq3s[i1], sb >> 4u));
    }
    __device__ __forceinline__ i32 ls(u32 j) const { return 1 + 2 * (i32)((hd.z >> (4u * j)) & 15u); }
    __device__ __forceinline__ float d() const { return hlow(hd.w); }
};
// IQ4_XS and Q4_K, lane-major (qwen38_ud_common.cuh `nib_lm_word`).
struct NibLM {
    static constexpr bool per16 = false;
    uint4 h, n0, n1;
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        (void)rows;
        const u32 t = threadIdx.x & 3u;
        const uint4* v = w + (size_t)sb_index(row, sb, K / 256u) * 9u;
        h = __ldcs(v);
        n0 = __ldcs(v + 1u + 2u * t);
        n1 = __ldcs(v + 2u + 2u * t);
    }
    __device__ __forceinline__ u32 u(u32 j) const { return c4(j < 4u ? n0 : n1, j & 3u); }
};
template<> struct TcSb<FMT_IQ4XS_AL> : NibLM {
    static constexpr u32 fold = TCF_SCALE;
    __device__ __forceinline__ uint2 words(u32, u32 j, const Codebooks&) const { const int2 q = iq4_quads(u(j)); return make_uint2((u32)q.x, (u32)q.y); }
    __device__ __forceinline__ i32 ls(u32 j) const { return (i32)(((j < 4u ? h.x : h.y) >> (8u * (j & 3u))) & 255u) - 32; }
    __device__ __forceinline__ float d() const { return hlow(h.z); }
};
// GPTQ: lane t loads its two nibble uint4s and the row's scale word.
template<> struct TcSb<FMT_GPTQ_AL> {
    static constexpr bool per16 = false;
    static constexpr u32 fold = TCF_GPTQ;
    uint4 n0, n1;
    u32 sc;
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        (void)rows;
        const u32 t = threadIdx.x & 3u, sbi = sb_index(row, sb, K / 256u);
        const uint4* rec = gptq_record(w, sbi);
        n0 = __ldcs(rec + 8u * (sbi & 15u) + 2u * t);
        n1 = __ldcs(rec + 8u * (sbi & 15u) + 2u * t + 1u);
        sc = __ldcs(reinterpret_cast<const u32*>(rec + 128u) + (sbi & 15u));
    }
    __device__ __forceinline__ uint2 words(u32, u32 j, const Codebooks&) const {
        const u32 x = c4(j < 4u ? n0 : n1, j & 3u);
        return make_uint2(__vsub4(x & 0x0f0f0f0fu, 0x08080808u), __vsub4((x >> 4u) & 0x0f0f0f0fu, 0x08080808u));
    }
    __device__ __forceinline__ float d(u32 group) const { return hhalf(sc, group); }
};
template<> struct TcSb<FMT_Q4K_AL> : NibLM {
    static constexpr u32 fold = TCF_AFFINE;
    __device__ __forceinline__ uint2 words(u32, u32 j, const Codebooks&) const { const u32 x = u(j); return make_uint2(x & 0x0f0f0f0fu, (x >> 4u) & 0x0f0f0f0fu); }
    __device__ __forceinline__ i32 ls(u32 j) const {
        const u32 k8 = 8u * (j & 3u), y = (h.y >> k8) & 255u, v = (h.w >> k8) & 255u;
        return (i32)(j < 4u ? (y & 63u) : ((v & 15u) | ((y >> 6u) << 4u)));
    }
    // Block j's 6-bit min, the min term's integer factor.
    __device__ __forceinline__ i32 mn(u32 j) const {
        const u32 k8 = 8u * (j & 3u), z = (h.z >> k8) & 255u, v = (h.w >> k8) & 255u;
        return (i32)(j < 4u ? (z & 63u) : ((v >> 4u) | ((z >> 6u) << 4u)));
    }
    __device__ __forceinline__ float d() const { return hlow(h.x); }
    __device__ __forceinline__ float dmin() const { return hhalf(h.x, 1); }
};
// IQ3_XXS, lane-major index bytes.
template<> struct TcSb<FMT_IQ3XXS_AL> {
    static constexpr bool per16 = false;
    static constexpr u32 fold = TCF_SCALE;
    uint2 ix[2], a[4];
    u32 dw;
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        (void)rows;
        const u32 t = threadIdx.x & 3u;
        const u32* p = reinterpret_cast<const u32*>(w) + (size_t)sb_index(row, sb, K / 256u) * 26u;  // 104 bytes
        const uint2* v = reinterpret_cast<const uint2*>(p);
        ix[0] = __ldg(v + 2u * t);
        ix[1] = __ldg(v + 2u * t + 1u);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) a[i] = __ldg(v + 8u + i);
        dw = __ldg(p + 24u);
    }
    __device__ __forceinline__ u32 aux(u32 j) const { return (j & 1u) ? a[j >> 1u].y : a[j >> 1u].x; }
    // Lane t's sign nibble of 8-value group g.
    __device__ __forceinline__ static u32 sign_nibble(u32 x, u32 g, u32 t) {
        const u32 v = (x >> (7u * g)) & 127u;
        return ((v | (__popc(v) << 7u)) >> (4u * (t & 1u))) & 15u;
    }
    __device__ __forceinline__ uint2 words(u32 t, u32 j, const Codebooks& cb) const {
        const u32 k = j >> 1u, iw = (k & 1u) ? ix[k >> 1u].y : ix[k >> 1u].x, sh = 16u * (j & 1u), x = aux(j);
        const u32 i0 = (iw >> sh) & 255u, i1 = (iw >> (sh + 8u)) & 255u, n0 = sign_nibble(x, t >> 1u, t), n1 = sign_nibble(x, 2u + (t >> 1u), t);
        return make_uint2(apply_signs(cb.iq3xxs[i0], n0), apply_signs(cb.iq3xxs[i1], n1));
    }
    // (2 ls + 1) a block, ls its four-bit scale; the superblock's d / 4.
    __device__ __forceinline__ i32 ls(u32 j) const { return (i32)(2u * (aux(j) >> 28u) + 1u); }
    __device__ __forceinline__ float d() const { return hlow(dw) * 0.25f; }
};
template<> struct TcSb<FMT_Q2K> {
    static constexpr bool per16 = true;
    static constexpr u32 fold = TCF_Q2K;
    uint4 p[4];
    u32 tail[5];
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        const u32 i = sb_index(row, sb, K / 256u);
        const uint4* v = w + (size_t)i * 4u;
        #pragma unroll
        for (u32 k = 0u; k < 4u; k++) p[k] = __ldcs(v + k);
        const u32* z = reinterpret_cast<const u32*>(w) + (size_t)rows * (K / 16u) + 5u * i;
        #pragma unroll
        for (u32 i = 0u; i < 5u; i++) tail[i] = __ldcs(z + i);
    }
    __device__ __forceinline__ uint2 words(u32 t, u32 j, const Codebooks&) const {
        return make_uint2(q2_quad(c4(p[j >> 1u], 2u * (j & 1u)), t), q2_quad(c4(p[j >> 1u], 2u * (j & 1u) + 1u), t));
    }
    __device__ __forceinline__ u32 sc(u32 sub) const { return (tail[1u + (sub >> 2u)] >> (8u * (sub & 3u))) & 255u; }
    __device__ __forceinline__ float d() const { return hlow(tail[0]); }
    __device__ __forceinline__ float dmin() const { return hhalf(tail[0], 1); }
};
template<> struct TcSb<FMT_Q6K> {
    static constexpr bool per16 = true;
    static constexpr u32 fold = TCF_Q6K;
    // Lane t keeps only what its words read.
    u32 lo[8], hi[8], hb[4], tail[5];
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        const u32 t = threadIdx.x & 3u, i = sb_index(row, sb, K / 256u);
        const size_t e = (size_t)rows * K;
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) {
            const uint4 q = __ldcs(w + (size_t)i * 8u + j);
            lo[j] = c4(q, t >> 1u);
            hi[j] = c4(q, 2u + (t >> 1u));
        }
        const uint4* h = reinterpret_cast<const uint4*>(reinterpret_cast<const u32*>(w) + e / 8u) + (size_t)i * 4u;
        #pragma unroll
        for (u32 k = 0u; k < 4u; k++) {
            const uint4 v = __ldcs(h + k);
            hb[k] = ((v.x >> (2u * t)) & 0x03030303u) | (((v.y >> (2u * t)) & 0x03030303u) << 2u) |
                    (((v.z >> (2u * t)) & 0x03030303u) << 4u) | (((v.w >> (2u * t)) & 0x03030303u) << 6u);
        }
        const u32* z = reinterpret_cast<const u32*>(w) + e / 8u + e / 16u + 5u * (size_t)i;
        #pragma unroll
        for (u32 k = 0u; k < 5u; k++) tail[k] = __ldcs(z + k);
    }
    __device__ __forceinline__ u32 half_word(u32 t, u32 j, u32 h) const {
        const u32 x = h ? hi[j] : lo[j], m = 2u * j + h;
        u32 q = (t & 1u) ? ((x >> 4u) & 0x0f0f0f0fu) : (x & 0x0f0f0f0fu);
        q |= ((hb[m >> 2u] >> (2u * (m & 3u))) & 0x03030303u) << 4u;
        return __vsub4(q, 0x20202020u);
    }
    __device__ __forceinline__ uint2 words(u32 t, u32 j, const Codebooks&) const { return make_uint2(half_word(t, j, 0u), half_word(t, j, 1u)); }
    __device__ __forceinline__ i32 s8(u32 sub) const { return (i32)(signed char)((tail[sub >> 2u] >> (8u * (sub & 3u))) & 255u); }
    __device__ __forceinline__ float d() const { return hlow(tail[4]); }
};
// IQ1_M's source-native block
template<u32 BYTES>
struct RawSb {
    static constexpr u32 W = (BYTES + 3u) / 4u;
    u32 w[W];
    __device__ __forceinline__ void load(const uint4* base, u32 index) {
        const size_t at = (size_t)BYTES * index;
        const u32* a = reinterpret_cast<const u32*>(reinterpret_cast<const unsigned char*>(base) + (at & ~(size_t)3));
        const u32 sh = 8u * (u32)(at & 3u);
        u32 v[W];
        #pragma unroll
        for (u32 i = 0u; i < W; i++) v[i] = __ldcs(a + i);
        #pragma unroll
        for (u32 i = 0u; i + 1u < W; i++) w[i] = __funnelshift_r(v[i], v[i + 1u], sh);
        w[W - 1u] = v[W - 1u] >> sh;
    }
    __device__ __forceinline__ u32 b8(u32 k) const { return (w[k >> 2u] >> (8u * (k & 3u))) & 255u; }
    __device__ __forceinline__ u32 u16(u32 k) const { return (w[k >> 2u] >> (8u * (k & 2u))) & 0xffffu; }
    __device__ __forceinline__ u32 u32at(u32 k) const { return (k & 3u) ? __funnelshift_r(w[k >> 2u], w[(k >> 2u) + 1u], 8u * (k & 3u)) : w[k >> 2u]; }
};
// The lane-major IQ2 superblocks (qwen38_ud_common.cuh): d from its plane behind the matrix's lane planes.
__device__ __forceinline__ float iq2_d(const uint4* w, size_t plane, u32 i) {
    return hlow((u32)__ldcs(reinterpret_cast<const unsigned short*>(reinterpret_cast<const unsigned char*>(w) + plane) + i));
}
// IQ2_XXS: lane t's eight index bytes (uint2) and the eight shared aux words.
template<> struct TcSb<FMT_IQ2XXS> {
    static constexpr bool per16 = false;
    static constexpr u32 fold = TCF_SCALE;
    uint2 x;
    uint4 a0, a1;
    float dw;
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        const u32 t = threadIdx.x & 3u, i = sb_index(row, sb, K / 256u);
        x = __ldcs(reinterpret_cast<const uint2*>(w + (size_t)i * 4u) + t);
        a0 = __ldcs(w + (size_t)i * 4u + 2u);
        a1 = __ldcs(w + (size_t)i * 4u + 3u);
        dw = iq2_d(w, 64u * (size_t)rows * (K / 256u), i);
    }
    __device__ __forceinline__ u32 aux(u32 j) const { return c4(j < 4u ? a0 : a1, j & 3u); }
    __device__ __forceinline__ uint2 words(u32 t, u32 j, const Codebooks& cb) const {
        const uint2 gr = cb.iq2xxs[((j < 4u ? x.x : x.y) >> (8u * (j & 3u))) & 255u];
        const u32 sg = ksigns7((aux(j) >> (7u * iq2_lane_group(t))) & 127u);
        return swap_halves(apply_signs(gr.x, sg & 15u), apply_signs(gr.y, sg >> 4u), t);
    }
    // (2 ls + 1) a block, ls its four-bit scale; the superblock's d / 8.
    __device__ __forceinline__ i32 ls(u32 j) const { return (i32)((aux(j) >> 27u) | 1u); }
    __device__ __forceinline__ float d() const { return dw * 0.125f; }
};
// IQ2_XS: lane t's uint4 of eight index|sign u16, the scales (uint2).
template<> struct TcSb<FMT_IQ2XS> {
    static constexpr bool per16 = true;
    static constexpr u32 fold = TCF_IQ2;
    uint4 q;
    uint2 s;
    float dw;
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        const u32 t = threadIdx.x & 3u, i = sb_index(row, sb, K / 256u);
        const size_t n = (size_t)rows * (K / 256u);
        q = __ldcs(w + (size_t)i * 4u + t);
        s = __ldcs(reinterpret_cast<const uint2*>(w + n * 4u) + i);
        dw = iq2_d(w, 72u * n, i);
    }
    __device__ __forceinline__ uint2 words(u32 t, u32 j, const Codebooks& cb) const {
        const u32 x = c4(q, j >> 1u), u = (j & 1u) ? x >> 16u : x & 0xffffu;
        const uint2 gr = cb.iq2xs[u & 511u];
        const u32 sg = ksigns7(u >> 9u);
        return swap_halves(apply_signs(gr.x, sg & 15u), apply_signs(gr.y, sg >> 4u), t);
    }
    __device__ __forceinline__ u32 sc(u32 j) const { return ((j < 4u ? s.x : s.y) >> (8u * (j & 3u))) & 255u; }
    __device__ __forceinline__ float d() const { return dw * 0.125f; }
};
// IQ2_S: lane t's uint4 of eight index-low|sign u16, and the shared uint4 of the lanes' index-high bits and the scales.
template<> struct TcSb<FMT_IQ2S> {
    static constexpr bool per16 = true;
    static constexpr u32 fold = TCF_IQ2;
    uint4 q, z;
    float dw;
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        const u32 t = threadIdx.x & 3u, i = sb_index(row, sb, K / 256u);
        q = __ldcs(w + (size_t)i * 5u + t);
        z = __ldcs(w + (size_t)i * 5u + 4u);
        dw = iq2_d(w, 80u * (size_t)rows * (K / 256u), i);
    }
    __device__ __forceinline__ uint2 words(u32 t, u32 j, const Codebooks& cb) const {
        const u32 x = c4(q, j >> 1u), hb = ((t < 2u ? z.x : z.y) >> (16u * (t & 1u))) << 8u;
        const u32 idx = (j & 1u) ? __byte_perm(x, 0u, 0x4442u) : x & 255u, sg = (j & 1u) ? x >> 24u : __byte_perm(x, 0u, 0x4441u);
        const uint2 gr = cb.iq2s[idx | ((hb >> (2u * j)) & 0x300u)];
        return swap_halves(apply_signs(gr.x, sg & 15u), apply_signs(gr.y, sg >> 4u), t);
    }
    __device__ __forceinline__ u32 sc(u32 j) const { return ((j < 4u ? z.z : z.w) >> (8u * (j & 3u))) & 255u; }
    __device__ __forceinline__ float d() const { return dw * 0.125f; }
};
template<> struct TcSb<FMT_IQ1M> {
    static constexpr bool per16 = true;
    static constexpr u32 fold = TCF_IQ1M;
    RawSb<56u> r;
    float dw;
    __device__ __forceinline__ void load(const uint4* w, u32 rows, u32 K, u32 row, u32 sb) {
        (void)rows;
        r.load(w, sb_index(row, sb, K / 256u));
        const u32 bits = (r.u16(48u) >> 12) | ((r.u16(50u) >> 8) & 0x00f0u) | ((r.u16(52u) >> 4) & 0x0f00u) | (r.u16(54u) & 0xf000u);
        dw = hlow(bits);
    }
    __device__ __forceinline__ float d() const { return dw; }
    // Group G's qh nibble: byte 32 + 2j + (G >> 1), nibble G & 1 -- from the block's qh half-word.
    __device__ __forceinline__ u32 qhl(u32 j, u32 g) const { return (r.u16(32u + 2u * j) >> (4u * g)) & 15u; }
    __device__ __forceinline__ u32 group_word(u32 j, u32 g, u32 t, const Codebooks& cb) const {
        const u32 grid = cb.iq1s[__byte_perm(r.u32at(4u * j), 0u, 0x4440u + g) | ((qhl(j, g) & 7u) << 8)];
        return __vsub4((grid >> (4u * (t & 1u))) & 0x0f0f0f0fu, 0x01010101u);
    }
    __device__ __forceinline__ uint2 words(u32 t, u32 j, const Codebooks& cb) const {
        return make_uint2(group_word(j, t >> 1u, t, cb), group_word(j, 2u + (t >> 1u), t, cb));
    }
    // +1 per value where the group's delta is -1 + delta, -1 where it is -1 - delta.
    __device__ __forceinline__ uint2 sign_words(u32 t, u32 j) const {
        return make_uint2((qhl(j, t >> 1u) & 8u) ? 0xffffffffu : 0x01010101u, (qhl(j, 2u + (t >> 1u)) & 8u) ? 0xffffffffu : 0x01010101u);
    }
    // The halves' scales, 2 s + 1 for the block's two three-bit s.
    __device__ __forceinline__ uint2 scales(u32 j) const {
        const u32 tmp = r.u16(48u + 2u * (j >> 1u)) >> (6u * (j & 1u));
        return make_uint2(2u * (tmp & 7u) + 1u, 2u * ((tmp >> 3u) & 7u) + 1u);
    }
};

// A part warp's walk over its superblocks of `TILES` consecutive 16-row tiles from `tile`, tile `tile + i` into acc[i].
template<u32 F, u32 TILES = 1u, u32 R = MTP_ROWS>
__device__ __forceinline__ void tc_tile_part(const uint4* w, u32 rows, u32 K, u32 tile, u32 sb0, u32 sbs, const u32* act,
                                             const Codebooks& cb, float (&acc)[TILES][tc_nt<R>()][4]) {
    constexpr u32 FOLD = TcSb<F>::fold;
    constexpr bool MINS = FOLD == TCF_AFFINE || FOLD == TCF_Q2K;  // a second integer sum, the min term's
    constexpr bool TWO = MINS || FOLD == TCF_IQ1M;  // two integer sums a superblock
    const u32 lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u, bpr = K / 32u, row0 = 16u * tile + g;
    const uint4* bfr = reinterpret_cast<const uint4*>(act);
    const float* dxp = reinterpret_cast<const float*>(act + 8u * R * bpr);
    #pragma unroll 1
    for (u32 sb = sb0; sb < sb0 + sbs; sb++) {
        TcSb<F> rw[TILES][2];
        #pragma unroll
        for (u32 i = 0u; i < TILES; i++) {
            rw[i][0].load(w, rows, K, row0 + 16u * i, sb);
            rw[i][1].load(w, rows, K, row0 + 16u * i + 8u, sb);
        }
        // The activation rows' superblock scales: rows 8 n + 2 t and + 1 as one 8-byte load.
        float2 dx[tc_nt<R>()];
        #pragma unroll
        for (u32 n = 0u; n < tc_nt<R>(); n++) {
            const u32 ra = 8u * n + 2u * t;
            dx[n] = ra < R ? __ldg(reinterpret_cast<const float2*>(dxp + frag_scale_index<R>(ra, sb))) : make_float2(0.0f, 0.0f);
        }
        i32 is[TILES][tc_nt<R>()][4], im[TWO ? TILES : 1u][tc_nt<R>()][4];
        #pragma unroll
        for (u32 i = 0u; i < TILES; i++)
            #pragma unroll
            for (u32 n = 0u; n < tc_nt<R>(); n++) {
                is[i][n][0] = is[i][n][1] = is[i][n][2] = is[i][n][3] = 0;
                if constexpr (TWO) im[i][n][0] = im[i][n][1] = im[i][n][2] = im[i][n][3] = 0;
            }
        // The superblock's fold into acc: element e's weight row is rw[i][0] (e < 2) or rw[i][1], its activation row dx.x or .y.
        auto fold = [&](u32 group) {
            #pragma unroll
            for (u32 i = 0u; i < TILES; i++)
                #pragma unroll
                for (u32 n = 0u; n < tc_nt<R>(); n++)
                    #pragma unroll
                    for (u32 e = 0u; e < 4u; e++) {
                        const TcSb<F>& r = rw[i][e >> 1u];
                        const float da = (e & 1u) ? dx[n].y : dx[n].x;
                        if constexpr (FOLD == TCF_GPTQ) {
                            acc[i][n][e] += (r.d(group) * da) * (float)is[i][n][e];
                        } else if constexpr (MINS) {
                            acc[i][n][e] += (r.d() * da) * (float)is[i][n][e] - (r.dmin() * da) * (float)im[i][n][e];
                        } else if constexpr (FOLD == TCF_IQ1M) {
                            acc[i][n][e] += (r.d() * da) * ((float)is[i][n][e] + IQ1M_DELTA * (float)im[i][n][e]);
                        } else {
                            acc[i][n][e] += (r.d() * da) * (float)is[i][n][e];
                        }
                        is[i][n][e] = 0;
                        if constexpr (TWO) im[i][n][e] = 0;
                    }
        };
        #pragma unroll
        for (u32 q = 0u; q < 4u; q++) {
            uint4 bq[tc_nt<R>()];
            #pragma unroll
            for (u32 n = 0u; n < tc_nt<R>(); n++)
                bq[n] = lane < 4u * tc_tile_rows<R>(n) ? __ldg(bfr + (4u * sb + q) * 4u * R + 32u * n + lane)
                                                    : make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (u32 h = 0u; h < 2u; h++) {
                const u32 j = 2u * q + h;
                #pragma unroll
                for (u32 i = 0u; i < TILES; i++) {
                    const TcSb<F>& r0 = rw[i][0];
                    const TcSb<F>& r1 = rw[i][1];
                    const uint2 e0 = r0.words(t, j, cb), e1 = r1.words(t, j, cb);
                    const u32 a[4] = {e0.x, e1.x, e0.y, e1.y};
                    #pragma unroll
                    for (u32 n = 0u; n < tc_nt<R>(); n++) {
                        const u32 b0 = h ? bq[n].z : bq[n].x, b1 = h ? bq[n].w : bq[n].y;
                        if constexpr (!TcSb<F>::per16) {
                            i32 c[4];
                            mma_s8(c, a, b0, b1);
                            if constexpr (FOLD == TCF_GPTQ) {
                                #pragma unroll
                                for (u32 e = 0u; e < 4u; e++) is[i][n][e] += c[e];
                            } else if constexpr (FOLD == TCF_AFFINE) {
                                i32 y[4];
                                const u32 ones[4] = {0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u};
                                mma_s8(y, ones, b0, b1);
                                #pragma unroll
                                for (u32 e = 0u; e < 4u; e++) {
                                    const TcSb<F>& r = (e >> 1u) ? r1 : r0;
                                    is[i][n][e] += r.ls(j) * c[e];
                                    im[i][n][e] += r.mn(j) * y[e];
                                }
                            } else {
                                #pragma unroll
                                for (u32 e = 0u; e < 4u; e++) is[i][n][e] += ((e >> 1u) ? r1 : r0).ls(j) * c[e];
                            }
                        } else {
                            i32 lo[4], hi[4];
                            mma_s8_k16(lo, a[0], a[1], b0);
                            mma_s8_k16(hi, a[2], a[3], b1);
                            if constexpr (FOLD == TCF_Q2K) {
                                i32 ylo[4], yhi[4];
                                mma_s8_k16(ylo, 0x01010101u, 0x01010101u, b0);
                                mma_s8_k16(yhi, 0x01010101u, 0x01010101u, b1);
                                #pragma unroll
                                for (u32 e = 0u; e < 4u; e++) {
                                    const TcSb<F>& r = (e >> 1u) ? r1 : r0;
                                    const i32 s0 = (i32)r.sc(2u * j), s1 = (i32)r.sc(2u * j + 1u);
                                    is[i][n][e] += (s0 & 15) * lo[e] + (s1 & 15) * hi[e];
                                    im[i][n][e] += (s0 >> 4) * ylo[e] + (s1 >> 4) * yhi[e];
                                }
                            } else if constexpr (FOLD == TCF_Q6K) {
                                #pragma unroll
                                for (u32 e = 0u; e < 4u; e++) {
                                    const TcSb<F>& r = (e >> 1u) ? r1 : r0;
                                    is[i][n][e] += r.s8(2u * j) * lo[e] + r.s8(2u * j + 1u) * hi[e];
                                }
                            } else if constexpr (FOLD == TCF_IQ1M) {
                                const uint2 s0w = r0.sign_words(t, j), s1w = r1.sign_words(t, j);
                                i32 slo[4], shi[4];
                                mma_s8_k16(slo, s0w.x, s1w.x, b0);
                                mma_s8_k16(shi, s0w.y, s1w.y, b1);
                                #pragma unroll
                                for (u32 e = 0u; e < 4u; e++) {
                                    const TcSb<F>& r = (e >> 1u) ? r1 : r0;
                                    const uint2 s = r.scales(j);
                                    is[i][n][e] += (i32)s.x * lo[e] + (i32)s.y * hi[e];
                                    im[i][n][e] += (i32)s.x * slo[e] + (i32)s.y * shi[e];
                                }
                            } else {
                                #pragma unroll
                                for (u32 e = 0u; e < 4u; e++) {
                                    const u32 sc = ((e >> 1u) ? r1 : r0).sc(j);
                                    is[i][n][e] += lo[e] * (i32)(2u * (sc & 15u) + 1u) + hi[e] * (i32)(2u * (sc >> 4) + 1u);
                                }
                            }
                        }
                    }
                }
                if constexpr (FOLD == TCF_GPTQ) { if (j == 3u) fold(0u); }
            }
        }
        if constexpr (FOLD == TCF_GPTQ) fold(1u); else fold(0u);
    }
}

// A projection entry is compiled for its weights' formats.

// One tensor-core phase
template<u32 P = TC_PARTS, u32 TILES = 1u, u32 NT = TC_NT, class Walk, class Emit>
__device__ __forceinline__ void tc_phase_walk(u32 items, u32 S, Walk&& walk, float* slots, Emit&& emit) {
    constexpr u32 GROUPS = TC_THREADS / (32u * P);
    static_assert(P >= 4u && TC_THREADS % (32u * P) == 0u, "parts 0-3 finish the four fragment elements");
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, grp = wid / P, c = wid % P;
    const u32 sets = gridDim.x * GROUPS, set = blockIdx.x * GROUPS + grp, s0 = c * S / P, s1 = (c + 1u) * S / P;
    float* part = slots + grp * P * TILES * NT * 128u;
    for (u32 k = 0u, i = set; i < items; k++, i += sets) {
        float acc[TILES][NT][4];
        const u32 tile = walk(i, s0, s1 - s0, acc);
        asm volatile("bar.sync %0, %1;" ::"r"(grp + 1u), "r"(P * 32u) : "memory");
        #pragma unroll
        for (u32 m = 0u; m < TILES; m++)
            #pragma unroll
            for (u32 n = 0u; n < NT; n++)
                #pragma unroll
                for (u32 e = 0u; e < 4u; e++) part[(((c * TILES + m) * NT + n) * 4u + e) * 32u + lane] = acc[m][n][e];
        asm volatile("bar.sync %0, %1;" ::"r"(grp + 1u), "r"(P * 32u) : "memory");
        if (c < 4u) {
            #pragma unroll
            for (u32 m = 0u; m < TILES; m++) {
                float v[NT];
                #pragma unroll
                for (u32 n = 0u; n < NT; n++) {
                    v[n] = part[((m * NT + n) * 4u + c) * 32u + lane];
                    #pragma unroll
                    for (u32 cc = 1u; cc < P; cc++) v[n] += part[(((cc * TILES + m) * NT + n) * 4u + c) * 32u + lane];
                }
                emit(tile + m, k, c, v);
            }
        }
    }
    asm volatile("bar.sync %0, %1;" ::"r"(grp + 1u), "r"(P * 32u) : "memory");
}
// Where a 16-row tile's sums start, beside its weights.
struct TcPlain {
    template<u32 NT> __device__ __forceinline__ void operator()(u32, float (&)[NT][4]) const {}
};
template<u32 TILES, u32 NT, class Delta>
__device__ __forceinline__ void tc_start(u32 tile, u32 sb0, float (&acc)[TILES][NT][4], const Delta& delta) {
    #pragma unroll
    for (u32 i = 0u; i < TILES; i++)
        #pragma unroll
        for (u32 n = 0u; n < NT; n++) acc[i][n][0] = acc[i][n][1] = acc[i][n][2] = acc[i][n][3] = 0.0f;
    if (sb0 == 0u)
        #pragma unroll
        for (u32 i = 0u; i < TILES; i++) delta(tile + i, acc[i]);
}
struct TcLora {
    LoraOut lora;
    template<u32 NT> __device__ __forceinline__ void operator()(u32 tile, float (&acc)[NT][4]) const {
        const LoraOut::Rows w = lora.load(16u * tile);
        #pragma unroll
        for (u32 n = 0u; n < NT; n++) lora.add(acc[n], w, 8u * n);
    }
};
template<u32 F, u32 P = TC_PARTS, u32 TILES = 1u, u32 R = MTP_ROWS, class TileAt, class Emit, class Delta = TcPlain>
__device__ __forceinline__ void tc_phase_map(u32 rows, u32 items, TileAt&& tile_at, const uint4* w, u32 K, const u32* act,
                                             const Codebooks& cb, float* slots, Emit&& emit, const Delta& delta = Delta{}) {
    tc_phase_walk<P, TILES, tc_nt<R>()>(items, K / 256u, [&](u32 i, u32 sb0, u32 sbs, float (&acc)[TILES][tc_nt<R>()][4]) {
        const u32 tile = tile_at(i);
        tc_start(tile, sb0, acc, delta);
        tc_tile_part<F, TILES, R>(w, rows, K, tile, sb0, sbs, act, cb, acc);
        return tile;
    }, slots, emit);
}
template<u32 F, u32 P = TC_PARTS, u32 TILES = 1u, u32 R = MTP_ROWS, class Emit, class Delta = TcPlain>
__device__ __forceinline__ void tc_phase(u32 rows, const uint4* w, u32 K, const u32* act, const Codebooks& cb, float* slots,
                                         Emit&& emit, const Delta& delta = Delta{}) {
    tc_phase_map<F, P, TILES, R>(rows, rows / (16u * TILES), [](u32 i) { return TILES * i; }, w, K, act, cb, slots, emit, delta);
}
// Tiles an item walks on the long-K entries.
template<u32 F, u32 R = MTP_ROWS> __host__ __device__ constexpr u32 tc_long_k_tiles() {
    return tc_nt<R>() > 1u && F != FMT_Q2K && F != FMT_IQ1M && F != FMT_IQ2XXS ? 2u : 1u;
}
template<u32 F> __host__ __device__ constexpr u32 tc_o_tiles() {
    return tc_long_k_tiles<F>() == 2u && F != FMT_IQ4XS_AL && F != FMT_Q4K_AL ? 2u : 1u;
}
template<u32 R> __host__ __device__ constexpr u32 tc_long_k_tiles_max() { return tc_nt<R>() > 1u ? 2u : 1u; }
#define TC_LONG_K_TILES_MAX tc_long_k_tiles_max<MTP_ROWS>()  // the slots an entry declares (TC_PROLOGUE_TILES)
// Element e of a tile's sums: put(weight row, activation row, value) for the rows that exist.
template<u32 R = MTP_ROWS, class Put>
__device__ __forceinline__ void tc_emit(u32 tile, u32 e, const float (&v)[tc_nt<R>()], Put&& put) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u;
    #pragma unroll
    for (u32 n = 0u; n < tc_nt<R>(); n++) {
        const u32 a = 8u * n + 2u * t + (e & 1u);
        if (a < R) put(16u * tile + g + 8u * (e >> 1u), a, v[n]);
    }
}
// One projection phase at a tensor-core build.
template<u32 F, u32 P = TC_PARTS, bool LONG_K = false, class Put, class Delta = TcPlain>
__device__ __forceinline__ void tc_rows_fmt(u32 rows, const uint4* w, u32 K, const u32* act, const Codebooks& cb, float* slots, Put&& put,
                                            const Delta& delta = Delta{}) {
    tc_phase<F, P, LONG_K ? tc_long_k_tiles<F>() : 1u>(rows, w, K, act, cb, slots,
                                                      [&](u32 tile, u32, u32 e, const float (&v)[TC_NT]) { tc_emit(tile, e, v, put); }, delta);
}

// Every projection entry opens the same way.
#define TC_PROLOGUE_TILES_R(need, tiles, R) \
    SHARED_CODEBOOKS(cb, need, TC_THREADS); \
    __shared__ float slots[(tiles) * TC_SLOT_FLOATS_R(R)]; \
    __syncthreads()
#define TC_PROLOGUE_TILES(need, tiles) TC_PROLOGUE_TILES_R(need, tiles, MTP_ROWS)
#define TC_PROLOGUE(need) TC_PROLOGUE_TILES(need, 1u)

// The warp-owned tile
template<u32 F, class Delta = TcPlain>
__device__ __forceinline__ void tc_tile_warp(const uint4* w, u32 rows, u32 K, u32 tile, const u32* act, const Codebooks& cb,
                                             float (&sum)[TC_NT * 4u][TC_THREADS], const Delta& delta = Delta{}) {
    const u32 S = K / 256u;
    #pragma unroll 1
    for (u32 c = 0u; c < TC_PARTS; c++) {
        float acc[1][TC_NT][4];
        tc_start(tile, c, acc, delta);
        tc_tile_part<F>(w, rows, K, tile, c * S / TC_PARTS, (c + 1u) * S / TC_PARTS - c * S / TC_PARTS, act, cb, acc);
        #pragma unroll
        for (u32 n = 0u; n < TC_NT; n++)
            #pragma unroll
            for (u32 e = 0u; e < 4u; e++) {
                float& s = sum[n * 4u + e][threadIdx.x];
                s = c ? s + acc[0][n][e] : acc[0][n][e];
            }
    }
}
// A warp-owned tile of a projection: walked, then each element through put(weight row, activation row, value).
template<u32 F, class Put, class Delta = TcPlain>
__device__ __forceinline__ void tc_tile_warp_emit(const uint4* w, u32 rows, u32 tile, const u32* act, const Codebooks& cb,
                                                  float (&sum)[TC_NT * 4u][TC_THREADS], Put&& put, const Delta& delta = Delta{}) {
    tc_tile_warp<F>(w, rows, HIDDEN, tile, act, cb, sum, delta);
    #pragma unroll
    for (u32 e = 0u; e < 4u; e++) {
        float v[TC_NT];
        #pragma unroll
        for (u32 n = 0u; n < TC_NT; n++) v[n] = sum[n * 4u + e][threadIdx.x];
        tc_emit(tile, e, v, put);
    }
}
// The arms that take the warp-owned tile at sixteen rows.
template<u32 F> __host__ __device__ constexpr bool tc_warp_arm() {
    return F == FMT_IQ3S_AL || F == FMT_IQ4XS_AL || F == FMT_Q4K_AL || F == FMT_GPTQ_AL;
}

// The verification projections' bodies, each compiled for its weights' formats.
template<bool Q8, u32 QF, u32 KF, u32 VF>
__device__ __forceinline__ void qkv_rows(
    u32 position, const u32* rhq, const uint4* q_weight, const uint4* k_weight,
    const uint4* v_weight, float* rq, float* rk, __half* kvq, float* rv, u32 max_seq, const LoraOut& lora
) {
    // B holds q's rows, then k's, then v's; A x their rank tiles in the same order.
    const TcLora dq{lora}, dk{lora.at(2u * Q_WIDTH, 1u)}, dv{lora.at(2u * Q_WIDTH + KV_WIDTH, 2u)};
    auto put_q = [&](u32 o, u32 a, float s) { rq[a * 2u * Q_WIDTH + o] = s; };
    auto put_k = [&](u32 o, u32 a, float s) { rk[a * KV_WIDTH + o] = s; };
    auto put_v = [&](u32 o, u32 a, float s) {
        if (position + a < max_seq) {
            if constexpr (Q8) rv[a * KV_WIDTH + o] = s;
            else kvq[max_seq * KV_WIDTH + (position + a) * KV_WIDTH + o] = __float2half_rn(s);
        }
    };
    if constexpr (TC_NT > 1u && tc_warp_arm<QF>() && tc_warp_arm<KF>() && tc_warp_arm<VF>()) {
        SHARED_CODEBOOKS(cb, codebook_need(QF) | codebook_need(KF) | codebook_need(VF), TC_THREADS);
        __shared__ float sum[TC_NT * 4u][TC_THREADS];
        __syncthreads();
        constexpr u32 QT = 2u * Q_WIDTH / 16u, KT = KV_WIDTH / 16u;
        for (u32 t = (threadIdx.x >> 5u) * gridDim.x + blockIdx.x; t < QT + 2u * KT; t += gridDim.x * (TC_THREADS / 32u)) {
            if (t < QT) tc_tile_warp_emit<QF>(q_weight, 2u * Q_WIDTH, t, rhq, cb, sum, put_q, dq);
            else if (t < QT + KT) tc_tile_warp_emit<KF>(k_weight, KV_WIDTH, t - QT, rhq, cb, sum, put_k, dk);
            else tc_tile_warp_emit<VF>(v_weight, KV_WIDTH, t - QT - KT, rhq, cb, sum, put_v, dv);
        }
    } else {
        TC_PROLOGUE(codebook_need(QF) | codebook_need(KF) | codebook_need(VF));
        constexpr u32 QT = 2u * Q_WIDTH / 16u, KT = KV_WIDTH / 16u;
        tc_phase_walk(QT + 2u * KT, HIDDEN / 256u, [&](u32 t, u32 sb0, u32 sbs, float (&acc)[1][TC_NT][4]) {
            if (t < QT) tc_start(t, sb0, acc, dq);
            else if (t < QT + KT) tc_start(t - QT, sb0, acc, dk);
            else tc_start(t - QT - KT, sb0, acc, dv);
            if (t < QT) tc_tile_part<QF>(q_weight, 2u * Q_WIDTH, HIDDEN, t, sb0, sbs, rhq, cb, acc);
            else if (t < QT + KT) tc_tile_part<KF>(k_weight, KV_WIDTH, HIDDEN, t - QT, sb0, sbs, rhq, cb, acc);
            else tc_tile_part<VF>(v_weight, KV_WIDTH, HIDDEN, t - QT - KT, sb0, sbs, rhq, cb, acc);
            return t;
        }, slots, [&](u32 t, u32, u32 e, const float (&v)[TC_NT]) {
            if (t < QT) tc_emit(t, e, v, put_q);
            else if (t < QT + KT) tc_emit(t - QT, e, v, put_k);
            else tc_emit(t - QT - KT, e, v, put_v);
        });
    }
}

// The O and GDN-out projections.
template<u32 F, class Delta = TcPlain>
__device__ __forceinline__ void residual_rows(const u32* act, u32 K, const uint4* w, float4* rx4, const Delta& delta = Delta{}) {
    float* xr = reinterpret_cast<float*>(rx4);
    TC_PROLOGUE_TILES(codebook_need(F), tc_o_tiles<F>());
    tc_phase<F, TC_LONG_K_PARTS, tc_o_tiles<F>()>(HIDDEN, w, K, act, cb, slots,
        [&](u32 tile, u32, u32 e, const float (&v)[TC_NT]) { tc_emit(tile, e, v, [&](u32 o, u32 a, float s) { xr[a * HIDDEN + o] += s; }); }, delta);
}

// The GDN in/z projections of every row from the fragment rows.
template<u32 WF, u32 ZF>
__device__ __forceinline__ void gdn_proj_rows(const u32* mtp_rhq, const uint4* q_weight, const uint4* k_weight, float* mtp_rconv, float* mtp_rz) {
    auto put_w = [&](u32 o, u32 a, float s) { mtp_rconv[a * CONV_DIM + o] = s; };
    auto put_z = [&](u32 o, u32 a, float s) { mtp_rz[a * GDN_VDIM + o] = s; };
    if constexpr (TC_NT > 1u && tc_warp_arm<WF>() && tc_warp_arm<ZF>()) {
        SHARED_CODEBOOKS(cb, codebook_need(WF) | codebook_need(ZF), TC_THREADS);
        __shared__ float sum[TC_NT * 4u][TC_THREADS];
        __syncthreads();
        constexpr u32 WT = CONV_DIM / 16u, ZT = GDN_VDIM / 16u;
        for (u32 t = (threadIdx.x >> 5u) * gridDim.x + blockIdx.x; t < WT + ZT; t += gridDim.x * (TC_THREADS / 32u)) {
            if (t < WT) tc_tile_warp_emit<WF>(q_weight, CONV_DIM, t, mtp_rhq, cb, sum, put_w);
            else tc_tile_warp_emit<ZF>(k_weight, GDN_VDIM, t - WT, mtp_rhq, cb, sum, put_z);
        }
    } else {
        TC_PROLOGUE(codebook_need(WF) | codebook_need(ZF));
        tc_rows_fmt<WF>(CONV_DIM, q_weight, HIDDEN, mtp_rhq, cb, slots, put_w);
        tc_rows_fmt<ZF>(GDN_VDIM, k_weight, HIDDEN, mtp_rhq, cb, slots, put_z);
    }
}

// The conv base advanced past the accepted rows and this step's conv inputs pending; GDN out projection + residual.
template<u32 F>
__device__ __forceinline__ void gdn_out_rows(const float* mtp_rconv, float* conv_state, const u32* mtp_slot, const u32* mtp_raq,
                                             const uint4* oproj_weight, float4* mtp_rx4) {
    const Pend slot = pend_load(mtp_slot);
    float* cp = conv_pending(conv_state);
    const u32 total_lanes = gridDim.x * TC_THREADS;
    for (u32 c = blockIdx.x * TC_THREADS + threadIdx.x; c < CONV_DIM; c += total_lanes) {
        if (pend_count(slot) != 0u) {
            const float t0 = conv_base_tap(c, slot, 0u, conv_state, cp), t1 = conv_base_tap(c, slot, 1u, conv_state, cp),
                        t2 = conv_base_tap(c, slot, 2u, conv_state, cp);
            conv_state[c * 3u] = t0;
            conv_state[c * 3u + 1u] = t1;
            conv_state[c * 3u + 2u] = t2;
        }
        #pragma unroll
        for (u32 a = 0u; a < MTP_ROWS; a += 1u) cp[a * CONV_DIM + c] = mtp_rconv[a * CONV_DIM + c];
    }
    residual_rows<F>(mtp_raq, GDN_VDIM, oproj_weight, mtp_rx4);
}

// Gate/up's groups (ffn_rows_tc)
template<u32 R> __host__ __device__ constexpr u32 tc_ffn_group_tiles() { return tc_nt<R>() == 1u ? 10u : 5u; }
#define TC_FFN_GROUP_TILES tc_ffn_group_tiles<MTP_ROWS>()

// Gate/up of every row from its fragment rows: SwiGLU into the f16 mid; `mtp_v_ffn_quant` makes its fragment rows.
template<u32 GF, u32 UF, u32 R = MTP_ROWS, class Delta = TcPlain>
__device__ __forceinline__ void ffn_rows_tc(const u32* mtp_rhq, const uint4* gate_w, const uint4* up_w, __half2* mtp_rmid,
                                            const Delta& dgate = Delta{}, const Delta& dup = Delta{}) {
    if constexpr (R == MTP_ROWS && TC_NT > 1u && tc_warp_arm<GF>() && tc_warp_arm<UF>()) {
        const u32 lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u;
        SHARED_CODEBOOKS(cb, codebook_need(GF) | codebook_need(UF), TC_THREADS);
        __shared__ float gsum[TC_NT * 4u][TC_THREADS], usum[TC_NT * 4u][TC_THREADS];
        __syncthreads();
        // Tiles go warp-major across the grid (tile w * grid + CTA): a 164-CTA grid's 1,088 leave every CTA six or seven warps.
        const u32 warps = gridDim.x * (TC_THREADS / 32u);
        for (u32 tile = (threadIdx.x >> 5u) * gridDim.x + blockIdx.x; tile < INTERMEDIATE / 16u; tile += warps) {
            tc_tile_warp<GF>(gate_w, INTERMEDIATE, HIDDEN, tile, mtp_rhq, cb, gsum, dgate);
            tc_tile_warp<UF>(up_w, INTERMEDIATE, HIDDEN, tile, mtp_rhq, cb, usum, dup);
            #pragma unroll
            for (u32 e = 0u; e < 4u; e++)
                #pragma unroll
                for (u32 n = 0u; n < TC_NT; n++) {
                    const float h = silu(gsum[n * 4u + e][threadIdx.x]) * usum[n * 4u + e][threadIdx.x];
                    const float h1 = __shfl_down_sync(FULL_MASK, h, 4);
                    const u32 a = 8u * n + 2u * t + (e & 1u), o = 16u * tile + g + 8u * (e >> 1u);
                    if ((g & 1u) == 0u && a < MTP_ROWS) mtp_rmid[a * (INTERMEDIATE / 2u) + o / 2u] = __floats2half2_rn(h, h1);
                }
        }
    } else {
        TC_PROLOGUE_TILES_R(codebook_need(GF) | codebook_need(UF), 1u, R);
        __shared__ float gsum[TC_THREADS / (32u * TC_PARTS)][tc_ffn_group_tiles<R>() * tc_nt<R>() * 128u];
        float* gs = gsum[(threadIdx.x >> 5u) / TC_PARTS];
        const u32 lane = threadIdx.x & 31u, sets = gridDim.x * (TC_THREADS / (32u * TC_PARTS));
        if ((INTERMEDIATE / 16u + sets - 1u) / sets > tc_ffn_group_tiles<R>()) __trap();
        tc_phase<GF, TC_PARTS, 1u, R>(INTERMEDIATE, gate_w, HIDDEN, mtp_rhq, cb, slots,
            [&](u32, u32 k, u32 e, const float (&v)[tc_nt<R>()]) {
                #pragma unroll
                for (u32 n = 0u; n < tc_nt<R>(); n++) gs[((k * tc_nt<R>() + n) * 4u + e) * 32u + lane] = v[n];
            }, dgate);
        tc_phase<UF, TC_PARTS, 1u, R>(INTERMEDIATE, up_w, HIDDEN, mtp_rhq, cb, slots,
            [&](u32 tile, u32 k, u32 e, const float (&v)[tc_nt<R>()]) {
                const u32 g = lane >> 2u, t = lane & 3u;
                #pragma unroll
                for (u32 n = 0u; n < tc_nt<R>(); n++) {
                    const float h = silu(gs[((k * tc_nt<R>() + n) * 4u + e) * 32u + lane]) * v[n];
                    const float h1 = __shfl_down_sync(FULL_MASK, h, 4);
                    const u32 a = 8u * n + 2u * t + (e & 1u), o = 16u * tile + g + 8u * (e >> 1u);
                    if ((g & 1u) == 0u && a < R) mtp_rmid[a * (INTERMEDIATE / 2u) + o / 2u] = __floats2half2_rn(h, h1);
                }
            }, dup);
    }
}

// The down projection's tiles over the mid's fragment rows (`mtp_v_ffn_quant`), added into the rows' residuals.
template<u32 F>
__device__ __forceinline__ void ffn_down_rows(const uint4* ffn_down_weight, const u32* mtp_rmq, float4* mtp_rx4, const LoraOut& lora) {
    TC_PROLOGUE_TILES(codebook_need(F), TC_LONG_K_TILES_MAX);
    float* xr = reinterpret_cast<float*>(mtp_rx4);
    tc_rows_fmt<F, TC_LONG_K_PARTS, true>(HIDDEN, ffn_down_weight, INTERMEDIATE, mtp_rmq, cb, slots, [&](u32 o, u32 a, float s) { xr[a * HIDDEN + o] += s; }, TcLora{lora});
}

// The adapter's A x of the verification rows (qwen38_lora.cuh `lora_in`), a launch ahead of each adapted projection.
#define LORA_PARTS 16u
__device__ __forceinline__ void lora_rows_in(const __half* a, u32 K, const u32* act, const float* on, u32* lora_rows, float* parts, u32* ticket) {
    __shared__ float slots[LORA_PARTS][TC_NT * 4u][32];
    const u32 lane = threadIdx.x & 31u;
    const uint4* bfr = reinterpret_cast<const uint4*>(act);
    const float* scale = reinterpret_cast<const float*>(act + 8u * MTP_ROWS * (K / 32u));
    // Two blocks of the fragment rows are 64 inputs: the lane's uint4 is its four words of them, in order.
    lora_in<LORA_PARTS, TC_NT, false>(a, K, blockIdx.x, 0u, MTP_ROWS, on, lora_rows, parts, ticket, slots, [&](u32 u, u32 n, u32 (&w)[4], float (&d)[2]) {
        const uint4 v = bfr[(u * 16u * MTP_ROWS + n * 128u) / 4u + lane];
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        d[0] = d[1] = scale[frag_scale_index(8u * n + (lane >> 2u), u >> 2u)];
    });
}
//! entry mtp_v_lora_out
//! Verification rows: the adapter's A x of the attention output from the merged rows. Grid [2 rank tiles, 1, slices of K], 512 threads.
//! rows-max: 16
extern "C" __global__ void mtp_v_lora_out(const __half* __restrict__ lora_out_a, const u32* __restrict__ mtp_raq, const float* __restrict__ lora_rows_on,
    u32* __restrict__ lora_rows, float* __restrict__ lora_parts, u32* __restrict__ lora_ticket) {
    lora_rows_in(lora_out_a, Q_WIDTH, mtp_raq, lora_rows_on, lora_rows, lora_parts, lora_ticket);
}

#include "qwen38_ud_formats.cuh"

// Head rows
//! entry mtp_v_hidden_quant
//! Verification rows: every row's output norm as fragment rows for the head. Grid [rows].
//! rows-max: 16
extern "C" __global__ void mtp_v_hidden_quant(
    const float4* __restrict__ mtp_rx4, const float4* __restrict__ hq_norm, u32* __restrict__ mtp_rhq
) {
    ds_norm_row(mtp_rx4, hq_norm, mtp_rhq);
}

//! entry mtp_v_vocab
//! Verification rows: the output head over every row on tensor cores, each CTA's argmax candidate per row.
//! rows-max: 16
// A CTA's two groups walk 16-row vocabulary tiles.
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_vocab(
    const uint4* __restrict__ output_weight, const u32* __restrict__ mtp_rhq, uint2* __restrict__ mtp_rcand,
    const u32* __restrict__ pos, const u32* __restrict__ mtp_rtree, const u32* __restrict__ sample_region,
    u32 sample_temp_think, u32 sample_temp_answer, u32 sample_temp_tool, u32 sample_seed, u32 sample_cap
) {
    TC_PROLOGUE(codebook_need(FMT_Q4K_AL));
    __shared__ float bv_s[TC_THREADS / 32u][MTP_ROWS];
    __shared__ u32 bi_s[TC_THREADS / 32u][MTP_ROWS];
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, g = lane >> 2u, t = lane & 3u;
    float best[TC_NT];
    u32 best_id[TC_NT];
    #pragma unroll
    for (u32 n = 0u; n < TC_NT; n++) { best[n] = NEG_INF; best_id[n] = 0xffffffffu; }
    // Uniform over the launch.
    const bool sampled = (sample_temp_think | sample_temp_answer | sample_temp_tool) != 0u;
    const float cap = sample_cap_of(sample_cap);
    float temp[TC_NT];
    u32 key[TC_NT];
    #pragma unroll
    for (u32 n = 0u; n < TC_NT; n++) {
        const u32 a = 8u * n + 2u * t + ((wid % TC_PARTS) & 1u);
        temp[n] = 0.0f;
        key[n] = 0u;
        if (sampled && a < MTP_ROWS) {
            temp[n] = sample_region_temp(tree_region(mtp_rtree, a, sample_region[1]), sample_temp_think, sample_temp_answer, sample_temp_tool);
            key[n] = sample_key(sample_seed, pos[0] + 1u + tree_depth(mtp_rtree, a));
        }
    }
    tc_phase<FMT_Q4K_AL>(VOCAB, output_weight, HIDDEN, mtp_rhq, cb, slots, [&](u32 tile, u32, u32 e, const float (&v)[TC_NT]) {
        const u32 o = 16u * tile + g + 8u * (e >> 1u);
        #pragma unroll
        for (u32 n = 0u; n < TC_NT; n++) {
            float s = v[n];
            if (sampled) s += temp[n] * sample_gumbel(key[n], o, cap);
            if (better_value(s, o, best[n], best_id[n])) { best[n] = s; best_id[n] = o; }
        }
    });
    // Warp `wid` is part e = wid % TC_PARTS of its group: lane (g, t) holds row 8n + 2t + (e & 1).
    #pragma unroll
    for (u32 n = 0u; n < TC_NT; n++) {
        for (u32 off = 4u; off < 32u; off <<= 1u) {
            const float ov = __shfl_xor_sync(FULL_MASK, best[n], off);
            const u32 oi = __shfl_xor_sync(FULL_MASK, best_id[n], off);
            if (better_value(ov, oi, best[n], best_id[n])) { best[n] = ov; best_id[n] = oi; }
        }
    }
    for (u32 i = threadIdx.x; i < (TC_THREADS / 32u) * MTP_ROWS; i += TC_THREADS) {
        bv_s[i / MTP_ROWS][i % MTP_ROWS] = NEG_INF;
        bi_s[i / MTP_ROWS][i % MTP_ROWS] = 0xffffffffu;
    }
    __syncthreads();
    const u32 e = wid % TC_PARTS;
    if (g == 0u) {
        #pragma unroll
        for (u32 n = 0u; n < TC_NT; n++) {
            const u32 a = 8u * n + 2u * t + (e & 1u);
            if (a < MTP_ROWS) { bv_s[wid][a] = best[n]; bi_s[wid][a] = best_id[n]; }
        }
    }
    __syncthreads();
    if (threadIdx.x < MTP_ROWS) {
        const u32 a = threadIdx.x;
        float v = NEG_INF;
        u32 id = 0xffffffffu;
        for (u32 w = 0u; w < TC_THREADS / 32u; w++)
            if (better_value(bv_s[w][a], bi_s[w][a], v, id)) { v = bv_s[w][a]; id = bi_s[w][a]; }
        mtp_rcand[a * NUM_VOCAB_WGS + blockIdx.x] = make_uint2(__float_as_uint(v), id);
    }
}

// Every row's greedy id, then the walk down the draft tree.
//! entry mtp_v_select
//! Verification rows: greedy ids and the accepted path down the draft tree.
//! rows-max: 16
extern "C" __global__ void mtp_v_select(
    const uint2* __restrict__ mtp_rcand, const u32* __restrict__ mtp_rtree, const u32* __restrict__ pos,
    u32* __restrict__ mtp_rtok, u32* __restrict__ mtp_accept, u32* __restrict__ mtp_dwide, u32 max_seq
) {
    // A warp owns a row.
    __shared__ u32 ids[MTP_ROWS];
    u32 lidx = threadIdx.x;
    const u32 wide = mtp_dwide[0];  // loaded under the reductions
    const u32 lane = lidx & 31u;
    for (u32 a = lidx >> 5u; a < MTP_ROWS; a += WG_SIZE / 32u) {
        const uint2* candidates = mtp_rcand + a * NUM_VOCAB_WGS;
        float bv = NEG_INF;
        u32 bi = 0xffffffffu;
        for (u32 c = lane; c < NUM_VOCAB_WGS; c += 32u) {
            const uint2 cand = candidates[c];
            const float value = __uint_as_float(cand.x);
            if (better_value(value, cand.y, bv, bi)) { bv = value; bi = cand.y; }
        }
        for (u32 off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_down_sync(FULL_MASK, bv, off);
            const u32 oi = __shfl_down_sync(FULL_MASK, bi, off);
            if (better_value(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) ids[a] = bi;
    }
    __syncthreads();
    if (lidx == 0u) {
        const u32 p = pos[0], live = p < max_seq ? min(MTP_ROWS, max_seq - p) : 0u;
        u32 row = 0u, accepted = 0u;
        bool above = false;
        for (;;) {
            const u32 id = ids[row];
            mtp_rtok[accepted] = id;
            above = above || (id >= DSPINE_DRAFT_ROWS && id < ADDED_TOKENS_BASE);
            u32 next = 0u;
            for (u32 c = row + 1u; c < live; c++) {
                if (tree_depth(mtp_rtree, c) == accepted + 1u && tree_parent(mtp_rtree, c) == row && tree_token(mtp_rtree, c) == id) {
                    next = c;
                    break;
                }
            }
            if (next == 0u) break;
            accepted += 1u;
            row = next;
        }
        // The accepted path is the last accepted row's root path (its nibble 0, row 0, is zero).
        pend_store(mtp_accept, accepted, row == 0u ? make_uint2(0u, 0u) : tree_path(mtp_rtree, row));
        // The drafter's head
        mtp_dwide[0] = above ? DSPINE_WIDE_STEPS : (wide != 0u ? wide - 1u : 0u);
    }
}

// The accepted path's K/V into consecutive slots: path row pend_row(accept, i) moves from slot pos + row to pos + i.
//! entry mtp_v_kv_path
//! Verification rows: the accepted path's K/V into consecutive cache slots.
//! rows-max: 16
extern "C" __global__ void mtp_v_kv_path(const u32* __restrict__ pos, const u32* __restrict__ mtp_accept, __half* __restrict__ kvq,
                                         u32 max_seq) {
    const Pend accept = pend_load(mtp_accept);
    const u32 p = pos[0], cnt = pend_count(accept);
    uint2* k = reinterpret_cast<uint2*>(kvq);  // a group of four K dims at one slot
    uint2* v = reinterpret_cast<uint2*>(kvq + (size_t)max_seq * KV_WIDTH);  // four V dims
    for (u32 g = threadIdx.x; g < KV_WIDTH / 4u; g += blockDim.x) {
        uint2 kw[MTP_ROWS + 1u], vw[MTP_ROWS + 1u];
        #pragma unroll
        for (u32 i = 1u; i <= MTP_ROWS; i++) {
            const u32 from = p + pend_row(accept, i);
            if (i <= cnt && from != p + i) {
                kw[i] = k[(size_t)g * max_seq + from];
                vw[i] = v[(size_t)from * (KV_WIDTH / 4u) + g];
            }
        }
        #pragma unroll
        for (u32 i = 1u; i <= MTP_ROWS; i++) {
            const u32 from = p + pend_row(accept, i), to = p + i;
            if (i <= cnt && from != to) {
                k[(size_t)g * max_seq + to] = kw[i];
                v[(size_t)to * (KV_WIDTH / 4u) + g] = vw[i];
            }
        }
    }
}

//! entry mtp_v_kv_path_q8
//! Verification rows, q8_0 cache: the accepted path's K/V and their scales into consecutive cache slots.
//! rows-max: 16
extern "C" __global__ void mtp_v_kv_path_q8(const u32* __restrict__ pos, const u32* __restrict__ mtp_accept,
                                            unsigned char* __restrict__ kvq8, u32 max_seq) {
    const Pend accept = pend_load(mtp_accept);
    const u32 p = pos[0];
    u32* kq = reinterpret_cast<u32*>(kvq8);
    __half* ks = reinterpret_cast<__half*>(kvq8 + kv8_k_scales(max_seq));
    u32* vq = reinterpret_cast<u32*>(kvq8 + kv8_v_values(max_seq));
    __half* vs = reinterpret_cast<__half*>(kvq8 + kv8_v_scales(max_seq));
    const u32 cnt = pend_count(accept);
    // Every source read before any write, as the f16 cache's mover.
    for (u32 g = threadIdx.x; g < KV_WIDTH / 4u; g += blockDim.x) {
        u32 kw[MTP_ROWS + 1u], vw[MTP_ROWS + 1u];
        __half ksw[MTP_ROWS + 1u], vsw[MTP_ROWS + 1u];
        #pragma unroll
        for (u32 i = 1u; i <= MTP_ROWS; i++) {
            const u32 from = p + pend_row(accept, i);
            if (i <= cnt && from != p + i) {
                kw[i] = kq[(size_t)g * max_seq + from];
                vw[i] = vq[(size_t)from * (KV_WIDTH / 4u) + g];
                if (g < KV8_BLOCKS) {
                    ksw[i] = ks[(size_t)from * KV8_BLOCKS + g];
                    vsw[i] = vs[(size_t)from * KV8_BLOCKS + g];
                }
            }
        }
        #pragma unroll
        for (u32 i = 1u; i <= MTP_ROWS; i++) {
            const u32 from = p + pend_row(accept, i), to = p + i;
            if (i <= cnt && from != to) {
                kq[(size_t)g * max_seq + to] = kw[i];
                vq[(size_t)to * (KV_WIDTH / 4u) + g] = vw[i];
                if (g < KV8_BLOCKS) {
                    ks[(size_t)to * KV8_BLOCKS + g] = ksw[i];
                    vs[(size_t)to * KV8_BLOCKS + g] = vsw[i];
                }
            }
        }
    }
}

// The DSpine block drafter A sixteen-row causal block through five draft layers, each followed by its code bridge.
static_assert(MTP_ROWS <= DSPINE_ROWS, "the verification step holds at most the draft block's rows");

// One tensor-core phase over a draft projection, Q4_K or Q6_K, every row emitted.
template<u32 P = TC_PARTS, bool LONG_K = false, u32 R = DSPINE_ROWS, class Put>
__device__ __forceinline__ void ds_rows_phase(bool q6k, u32 rows, const uint4* w, u32 K, const u32* act, const Codebooks& cb,
                                              float* slots, Put&& put) {
    auto emit = [&](u32 tile, u32, u32 e, const float (&v)[tc_nt<R>()]) { tc_emit<R>(tile, e, v, put); };
    // Q6_K walks one tile at a time: two tiles' Q6_K superblocks spilled the long-K phase's registers.
    if (q6k) tc_phase<FMT_Q6K, P, 1u, R>(rows, w, K, act, cb, slots, emit);
    else tc_phase<FMT_Q4K_AL, P, LONG_K ? tc_long_k_tiles<FMT_Q4K_AL, R>() : 1u, R>(rows, w, K, act, cb, slots, emit);
}
#define DS_PROLOGUE TC_PROLOGUE_TILES_R(DS_CODEBOOKS, 1u, DSPINE_ROWS)
#define DS_CODEBOOKS (codebook_need(FMT_Q4K_AL) | codebook_need(FMT_Q6K))

__device__ __forceinline__ float ds_q4k_sb_value(const u32* w, u32 sbi, u32 index) {
    const u32* blk = w + 36u * (size_t)sbi;
    const u32 group = index / 32u, fw = (index & 31u) >> 2u, b = index & 3u;
    const u32 nib = (blk[4u + 8u * (fw & 3u) + group] >> (8u * b + 4u * (fw >> 2u))) & 15u;
    const u32 sh = 8u * (group & 3u), y = (blk[1] >> sh) & 255u, z = (blk[2] >> sh) & 255u, x = (blk[3] >> sh) & 255u;
    const u32 sc = group < 4u ? (y & 63u) : ((x & 15u) | ((y >> 6u) << 4u));
    const u32 mn = group < 4u ? (z & 63u) : ((x >> 4u) | ((z >> 6u) << 4u));
    return hhalf(blk[0], 0u) * (float)(sc * nib) - hhalf(blk[0], 1u) * (float)mn;
}
__device__ __forceinline__ float ds_q4k_value(const u32* w, u32 row, u32 S, u32 col) {
    return ds_q4k_sb_value(w, sb_index(row, col / 256u, S), col & 255u);
}

//! entry mtp_d_embed
//! DSpine block: the committed anchor and fifteen mask tokens, embedded with the target's token_embd. Grid [16].
//! rows-max: 16
extern "C" __global__ void mtp_d_embed(
    const u32* __restrict__ all_ids, const u32* __restrict__ pos, const uint4* __restrict__ embd_q,
    u32* __restrict__ dspine_block_ids, float4* __restrict__ dspine_hidden
) {
    const u32 row = blockIdx.x, token = row == 0u ? all_ids[pos[0]] : DSPINE_MASK_TOKEN;
    if (threadIdx.x == 0u) dspine_block_ids[row] = token;
    decode_embedding_row(token, threadIdx.x, embd_q, dspine_hidden + row * H4);
}

//! entry mtp_d_attn_norm
//! DSpine layer: attention RMS-norm of every block row as fragment rows. Grid [16].
//! rows-max: 16
extern "C" __global__ void mtp_d_attn_norm(
    const float4* __restrict__ dspine_hidden, const float4* __restrict__ dspine_attn_norm, u32* __restrict__ mtp_rhq
) {
    ds_norm_row<DSPINE_ROWS>(dspine_hidden, dspine_attn_norm, mtp_rhq);
}

//! entry mtp_d_qkv
//! DSpine layer: Q (32 heads), K and V (8 heads) of every block row; V at Q6_K in a DSPINE_Q6K_LAYERS layer.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_d_qkv(
    const uint4* __restrict__ dspine_attn_q, const uint4* __restrict__ dspine_attn_k, const uint4* __restrict__ dspine_attn_v,
    const u32* __restrict__ mtp_rhq, float* __restrict__ dspine_q, float* __restrict__ dspine_k, float* __restrict__ dspine_v,
    u32 layer_index
) {
    DS_PROLOGUE;
    ds_rows_phase(false, DSPINE_Q_WIDTH, dspine_attn_q, HIDDEN, mtp_rhq, cb, slots,
                  [&](u32 o, u32 a, float s) { dspine_q[a * DSPINE_Q_WIDTH + o] = s; });
    ds_rows_phase(false, DSPINE_KV_WIDTH, dspine_attn_k, HIDDEN, mtp_rhq, cb, slots,
                  [&](u32 o, u32 a, float s) { dspine_k[a * DSPINE_KV_WIDTH + o] = s; });
    ds_rows_phase(dspine_q6k_layer(layer_index), DSPINE_KV_WIDTH, dspine_attn_v, HIDDEN, mtp_rhq, cb, slots,
                  [&](u32 o, u32 a, float s) { dspine_v[a * DSPINE_KV_WIDTH + o] = s; });
}

//! entry mtp_d_qk_norm_rope
//! DSpine layer: per-head Q/K RMS-norm and RoPE of every block row at its position. Grid [40, 16], 128 threads.
//! rows-max: 16
extern "C" __global__ void mtp_d_qk_norm_rope(
    float* __restrict__ dspine_q, float* __restrict__ dspine_k, const float* __restrict__ dspine_attn_q_norm,
    const float* __restrict__ dspine_attn_k_norm, const u32* __restrict__ pos
) {
    __shared__ float sg[4u + DSPINE_HEAD_DIM];
    const u32 head = blockIdx.x, row = blockIdx.y;
    const bool query = head < DSPINE_Q_HEADS;
    float* v = query ? dspine_q + row * DSPINE_Q_WIDTH + head * DSPINE_HEAD_DIM
                     : dspine_k + row * DSPINE_KV_WIDTH + (head - DSPINE_Q_HEADS) * DSPINE_HEAD_DIM;
    ds_norm_rope_head(v, query ? dspine_attn_q_norm : dspine_attn_k_norm, pos[0] + row, sg);
}

#define DSA_GROUP (DSPINE_Q_HEADS / DSPINE_KV_HEADS)  // query heads a KV head
#define DSA_PAIRS (DSPINE_ROWS * DSA_GROUP)  // a KV head's (row, head) pairs: 64
#define DSA_TILES (DSA_PAIRS / 16u)
#define DSA_VKEYS 32u  // V keys staged at a time
#define DSA_BLOCKS ((DSPINE_WINDOW + DSPINE_ROWS + WG_SIZE - 1u) / WG_SIZE)  // key blocks of the widest window: 33
#define DSA_STATS (DSPINE_ROWS * DSPINE_Q_HEADS * DSA_BLOCKS * 2u)  // the partials' maxima and masses, then the blends
static_assert(DSA_PAIRS % 16u == 0u && WG_SIZE == 256u && DSPINE_HEAD_DIM == 16u * (WG_SIZE / 32u),
              "whole m16 tiles; eight warps of 32 keys score a block and own 16 dims each of the blend");
__device__ __forceinline__ u32 dsa_part(u32 row, u32 qh, u32 block) { return (row * DSPINE_Q_HEADS + qh) * DSA_BLOCKS + block; }
struct dsa_smem {
    union {
        __half q[DSA_PAIRS][DSPINE_HEAD_DIM + 8u];
        __half p[DSA_PAIRS][WG_SIZE + 8u];  // then the f16 probabilities, a block key a column
    };
    __half v[DSA_VKEYS][DSPINE_HEAD_DIM + 8u];  // one staged V chunk, a key a row
    float mx[WG_SIZE / 32u][DSA_PAIRS];  // per-warp maxima, then masses
};
static_assert(sizeof(dsa_smem) <= 48u * 1024u && 2u * (sizeof(dsa_smem) + 1024u) <= 102400u, "static, two units an SM");
//! entry mtp_d_attention
//! DSpine layer: every block row attends to the context window before the anchor and to the block's rows up to its own (causal), split over 256-key blocks on tensor cores; the blocks' partials. Grid [8 KV heads x 33 key blocks].
//! rows-max: 16
extern "C" __global__ __launch_bounds__(WG_SIZE, 2) void mtp_d_attention(
    const float* __restrict__ dspine_q, const float* __restrict__ dspine_k, const float* __restrict__ dspine_v,
    const __half* __restrict__ dspine_ring, const u32* __restrict__ pos, float* __restrict__ dspine_attention_partials,
    u32 layer_index
) {
    __shared__ __align__(16) dsa_smem sm;
    const u32 lane = threadIdx.x & 31u, w = threadIdx.x >> 5u, g = lane >> 2u, t = lane & 3u;
    const u32 kv_head = blockIdx.x % DSPINE_KV_HEADS, block = blockIdx.x / DSPINE_KV_HEADS;
    const u32 anchor = pos[0], first = anchor > DSPINE_WINDOW ? anchor - DSPINE_WINDOW : 0u, end = anchor + DSPINE_ROWS;
    const u32 blocks = (end - first + WG_SIZE - 1u) / WG_SIZE, bs = first + block * WG_SIZE;
    if (block >= blocks) return;
    const __half* ring = dspine_ring + (size_t)layer_index * 2u * DSPINE_RING_PLANE;
    const float qs = rsqrtf((float)DSPINE_HEAD_DIM);
    for (u32 idx = threadIdx.x; idx < DSA_PAIRS * DSPINE_HEAD_DIM / 2u; idx += WG_SIZE) {
        const u32 pl = idx / (DSPINE_HEAD_DIM / 2u), d = 2u * (idx % (DSPINE_HEAD_DIM / 2u));
        const float2 q = *reinterpret_cast<const float2*>(dspine_q + (pl / DSA_GROUP) * DSPINE_Q_WIDTH +
                                                          (kv_head * DSA_GROUP + pl % DSA_GROUP) * DSPINE_HEAD_DIM + d);
        *reinterpret_cast<__half2*>(&sm.q[pl][d]) = __floats2half2_rn(q.x * qs, q.y * qs);
    }
    __syncthreads();

    // Dims d, d + 1 (d even) of key `key`'s K as one f16 pair: the ring before the anchor, the block's rows from it.
    auto k_word = [&](u32 key, u32 d) -> u32 {
        if (key < anchor) return *reinterpret_cast<const u32*>(ring + ds_k_index(kv_head, d, key));
        if (key >= end) return 0u;
        const float2 k = *reinterpret_cast<const float2*>(dspine_k + (key - anchor) * DSPINE_KV_WIDTH + kv_head * DSPINE_HEAD_DIM + d);
        const __half2 h = __floats2half2_rn(k.x, k.y);
        return *reinterpret_cast<const u32*>(&h);
    };
    // Scores: s[u][n][e] is pair 16 u + g + 8 (e >> 1) against key wb + 8 n + 2 t + (e & 1); a K fragment serves every tile.
    const u32 wb = bs + 32u * w;
    float s[DSA_TILES][4][4];
    #pragma unroll
    for (u32 u = 0u; u < DSA_TILES; u++)
        #pragma unroll
        for (u32 n = 0u; n < 4u; n++) s[u][n][0] = s[u][n][1] = s[u][n][2] = s[u][n][3] = 0.0f;
    if (wb < end) {
        #pragma unroll 2
        for (u32 ks = 0u; ks < DSPINE_HEAD_DIM / 16u; ks++) {
            u32 a[DSA_TILES][4];
            #pragma unroll
            for (u32 u = 0u; u < DSA_TILES; u++) ldsm_x4(a[u], &sm.q[16u * u + (lane & 15u)][16u * ks + 8u * (lane >> 4u)]);
            const u32 d = 16u * ks + 2u * t;
            #pragma unroll
            for (u32 n = 0u; n < 4u; n++) {
                const u32 key = wb + 8u * n + g, b0 = k_word(key, d), b1 = k_word(key, d + 8u);
                #pragma unroll
                for (u32 u = 0u; u < DSA_TILES; u++) mma_f16(s[u][n], a[u][0], a[u][1], a[u][2], a[u][3], b0, b1);
            }
        }
    }
    // A pair's row r sees keys before end and at most anchor + r.
    auto live = [&](u32 pl, u32 key) { return key < end && key <= anchor + pl / DSA_GROUP; };
    #pragma unroll
    for (u32 u = 0u; u < DSA_TILES; u++) {
        float ml[2] = {NEG_INF, NEG_INF};
        #pragma unroll
        for (u32 n = 0u; n < 4u; n++)
            #pragma unroll
            for (u32 e = 0u; e < 4u; e++) {
                const u32 i = e >> 1u, pl = 16u * u + g + 8u * i, key = wb + 8u * n + 2u * t + (e & 1u);
                if (live(pl, key)) ml[i] = fmaxf(ml[i], s[u][n][e]);
            }
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            ml[i] = fmaxf(ml[i], __shfl_xor_sync(FULL_MASK, ml[i], 1));
            ml[i] = fmaxf(ml[i], __shfl_xor_sync(FULL_MASK, ml[i], 2));
            if (t == 0u) sm.mx[w][16u * u + g + 8u * i] = ml[i];
        }
    }
    __syncthreads();  // every warp has read the queries
    float m[DSA_TILES][2];
    #pragma unroll
    for (u32 u = 0u; u < DSA_TILES; u++)
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            m[u][i] = NEG_INF;
            #pragma unroll
            for (u32 j = 0u; j < WG_SIZE / 32u; j++) m[u][i] = fmaxf(m[u][i], sm.mx[j][16u * u + g + 8u * i]);
        }
    // Probabilities: f32 for the mass, rounded to f16 for the blend, every key at its own column.
    float sl[DSA_TILES][2];
    #pragma unroll
    for (u32 u = 0u; u < DSA_TILES; u++) {
        sl[u][0] = sl[u][1] = 0.0f;
        #pragma unroll
        for (u32 n = 0u; n < 4u; n++)
            #pragma unroll
            for (u32 e = 0u; e < 4u; e++) {
                const u32 i = e >> 1u, pl = 16u * u + g + 8u * i, col = 32u * w + 8u * n + 2u * t + (e & 1u);
                const float p = live(pl, bs + col) ? __expf(s[u][n][e] - m[u][i]) : 0.0f;
                sl[u][i] += p;
                sm.p[pl][col] = __float2half_rn(p);
            }
    }
    __syncthreads();  // every warp has read the maxima: the masses take their place
    #pragma unroll
    for (u32 u = 0u; u < DSA_TILES; u++)
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            sl[u][i] += __shfl_xor_sync(FULL_MASK, sl[u][i], 1);
            sl[u][i] += __shfl_xor_sync(FULL_MASK, sl[u][i], 2);
            if (t == 0u) sm.mx[w][16u * u + g + 8u * i] = sl[u][i];
        }
    __syncthreads();
    if (w == 0u && t == 0u) {
        #pragma unroll
        for (u32 u = 0u; u < DSA_TILES; u++)
            #pragma unroll
            for (u32 i = 0u; i < 2u; i++) {
                const u32 pl = 16u * u + g + 8u * i;
                float mass = 0.0f;
                #pragma unroll
                for (u32 j = 0u; j < WG_SIZE / 32u; j++) mass += sm.mx[j][pl];
                const u32 at = dsa_part(pl / DSA_GROUP, kv_head * DSA_GROUP + pl % DSA_GROUP, block) * 2u;
                dspine_attention_partials[at] = m[u][i];
                dspine_attention_partials[at + 1u] = mass;
            }
    }

    // Blend: o[u][n][e] is pair 16 u + g + 8 (e >> 1) at dim 16 w + 8 n + 2 t + (e & 1).
    float o[DSA_TILES][2][4];
    #pragma unroll
    for (u32 u = 0u; u < DSA_TILES; u++)
        #pragma unroll
        for (u32 n = 0u; n < 2u; n++) o[u][n][0] = o[u][n][1] = o[u][n][2] = o[u][n][3] = 0.0f;
    const u32 count = min(WG_SIZE, end - bs);
    for (u32 c = 0u; DSA_VKEYS * c < count; c++) {
        #pragma unroll
        for (u32 k = 0u; k < DSA_VKEYS * DSPINE_HEAD_DIM / 8u / WG_SIZE; k++) {
            const u32 idx = threadIdx.x + WG_SIZE * k, kr = idx / (DSPINE_HEAD_DIM / 8u), col = idx % (DSPINE_HEAD_DIM / 8u);
            const u32 key = bs + DSA_VKEYS * c + kr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (key < anchor) {
                v = *reinterpret_cast<const uint4*>(ring + ds_v_index(kv_head, key) + 8u * col);
            } else if (key < end) {
                const float4* x = reinterpret_cast<const float4*>(dspine_v + (key - anchor) * DSPINE_KV_WIDTH + kv_head * DSPINE_HEAD_DIM + 8u * col);
                const float4 x0 = x[0], x1 = x[1];
                const __half2 h0 = __floats2half2_rn(x0.x, x0.y), h1 = __floats2half2_rn(x0.z, x0.w);
                const __half2 h2 = __floats2half2_rn(x1.x, x1.y), h3 = __floats2half2_rn(x1.z, x1.w);
                v = make_uint4(*reinterpret_cast<const u32*>(&h0), *reinterpret_cast<const u32*>(&h1),
                               *reinterpret_cast<const u32*>(&h2), *reinterpret_cast<const u32*>(&h3));
            }
            *reinterpret_cast<uint4*>(&sm.v[kr][8u * col]) = v;
        }
        __syncthreads();
        #pragma unroll
        for (u32 kk = 0u; kk < DSA_VKEYS / 16u; kk++) {
            u32 a[DSA_TILES][4];
            #pragma unroll
            for (u32 u = 0u; u < DSA_TILES; u++)
                ldsm_x4(a[u], &sm.p[16u * u + (lane & 15u)][DSA_VKEYS * c + 16u * kk + 8u * (lane >> 4u)]);
            #pragma unroll
            for (u32 n = 0u; n < 2u; n++) {
                u32 b[2];
                ldsm_x2_t(b, &sm.v[16u * kk + (lane & 15u)][16u * w + 8u * n]);
                #pragma unroll
                for (u32 u = 0u; u < DSA_TILES; u++) mma_f16(o[u][n], a[u][0], a[u][1], a[u][2], a[u][3], b[0], b[1]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (u32 u = 0u; u < DSA_TILES; u++)
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            const u32 pl = 16u * u + g + 8u * i;
            float* blend = dspine_attention_partials + DSA_STATS +
                           (size_t)dsa_part(pl / DSA_GROUP, kv_head * DSA_GROUP + pl % DSA_GROUP, block) * DSPINE_HEAD_DIM;
            #pragma unroll
            for (u32 n = 0u; n < 2u; n++)
                *reinterpret_cast<float2*>(blend + 16u * w + 8u * n + 2u * t) = make_float2(o[u][n][2u * i], o[u][n][2u * i + 1u]);
        }
}

// The blocks' merge.
#define DSA_MERGE_WARPS (DSPINE_ROWS * DSPINE_Q_HEADS / 2u)
static_assert(2u * DSPINE_HEAD_DIM == 256u && DSA_MERGE_WARPS % (WG_SIZE / 32u) == 0u, "a warp a (row, head pair)");
//! entry mtp_d_attention_merge
//! DSpine layer: the attention's key blocks merged a (row, head pair) a warp, then quantized as fragment rows. Grid [32].
//! rows-max: 16
extern "C" __global__ void mtp_d_attention_merge(
    const u32* __restrict__ pos, const float* __restrict__ dspine_attention_partials, u32* __restrict__ mtp_raq
) {
    const u32 lane = threadIdx.x & 31u, task = blockIdx.x * (WG_SIZE / 32u) + (threadIdx.x >> 5u);
    const u32 row = task / (DSPINE_Q_HEADS / 2u), qh = 2u * (task % (DSPINE_Q_HEADS / 2u)) + lane / 16u, w = 2u * (lane % 16u);
    const u32 anchor = pos[0], first = anchor > DSPINE_WINDOW ? anchor - DSPINE_WINDOW : 0u;
    const u32 blocks = (anchor + DSPINE_ROWS - first + WG_SIZE - 1u) / WG_SIZE;
    float m = -INFINITY;
    #pragma unroll 4
    for (u32 b = 0u; b < blocks; b++) m = fmaxf(m, dspine_attention_partials[dsa_part(row, qh, b) * 2u]);
    float mass = 0.0f;
    float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), o1 = o0;
    #pragma unroll 4
    for (u32 b = 0u; b < blocks; b++) {
        const u32 at = dsa_part(row, qh, b);
        const float bm = dspine_attention_partials[at * 2u];
        if (bm == -INFINITY) continue;
        const float wb = __expf(bm - m);
        mass += wb * dspine_attention_partials[at * 2u + 1u];
        const float4* xs = reinterpret_cast<const float4*>(dspine_attention_partials + DSA_STATS + (size_t)at * DSPINE_HEAD_DIM) + w;
        const float4 x0 = xs[0], x1 = xs[1];
        o0.x += wb * x0.x; o0.y += wb * x0.y; o0.z += wb * x0.z; o0.w += wb * x0.w;
        o1.x += wb * x1.x; o1.y += wb * x1.y; o1.z += wb * x1.z; o1.w += wb * x1.w;
    }
    const float inv = 1.0f / mass;
    q8k_quant_sb<DSPINE_ROWS>(make_float4(o0.x * inv, o0.y * inv, o0.z * inv, o0.w * inv), make_float4(o1.x * inv, o1.y * inv, o1.z * inv, o1.w * inv),
                              row, qh / 2u, DSPINE_Q_WIDTH / 32u, mtp_raq);
}

//! entry mtp_d_attn_out
//! DSpine layer: attention output projection (4096 -> 5120) of every block row.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_d_attn_out(
    const uint4* __restrict__ dspine_attn_output, const u32* __restrict__ mtp_raq, float* __restrict__ dspine_projected
) {
    DS_PROLOGUE;
    ds_rows_phase(false, HIDDEN, dspine_attn_output, DSPINE_Q_WIDTH, mtp_raq, cb, slots,
                  [&](u32 o, u32 a, float s) { dspine_projected[a * HIDDEN + o] = s; });
}

//! entry mtp_d_attn_finish
//! DSpine layer: the attention's output plus the residual, then the FFN RMS-norm of the result as fragment rows. Grid [16].
//! rows-max: 16
extern "C" __global__ void mtp_d_attn_finish(
    const float4* __restrict__ dspine_hidden, const float4* __restrict__ dspine_projected, float4* __restrict__ dspine_residual,
    const float4* __restrict__ dspine_ffn_norm, u32* __restrict__ mtp_rhq
) {
    const u32 row = blockIdx.x;
    for (u32 w = threadIdx.x; w < H4; w += WG_SIZE) {
        const float4 x = dspine_hidden[row * H4 + w], p = dspine_projected[row * H4 + w];
        dspine_residual[row * H4 + w] = make_float4(x.x + p.x, x.y + p.y, x.z + p.z, x.w + p.w);
    }
    __syncthreads();
    ds_norm_row<DSPINE_ROWS>(dspine_residual, dspine_ffn_norm, mtp_rhq);
}

//! entry mtp_d_ffn
//! DSpine layer: SwiGLU gate/up of every block row into the f16 mid (`mtp_v_ffn_quant` quantizes it).
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_d_ffn(
    const u32* __restrict__ mtp_rhq, const uint4* __restrict__ dspine_ffn_gate, const uint4* __restrict__ dspine_ffn_up,
    __half2* __restrict__ mtp_rmid
) {
    ffn_rows_tc<FMT_Q4K_AL, FMT_Q4K_AL, DSPINE_ROWS>(mtp_rhq, dspine_ffn_gate, dspine_ffn_up, mtp_rmid);
}

//! entry mtp_d_ffn_quant
//! DSpine layer: the f16 mid's Q8_K fragment rows of the block's sixteen rows, a warp a (row, superblock).
//! rows-max: 16
extern "C" __global__ __launch_bounds__(256) void mtp_d_ffn_quant(const __half2* __restrict__ mtp_rmid, u32* __restrict__ mtp_rmq) {
    ffn_quant_rows<DSPINE_ROWS>(mtp_rmid, mtp_rmq);
}

//! entry mtp_d_ffn_down
//! DSpine layer: FFN down projection (17408 -> 5120) of every block row; Q6_K in a DSPINE_Q6K_LAYERS layer.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_d_ffn_down(
    const uint4* __restrict__ dspine_ffn_down, const u32* __restrict__ mtp_rmq, float* __restrict__ dspine_projected, u32 layer_index
) {
    TC_PROLOGUE_TILES_R(DS_CODEBOOKS, tc_long_k_tiles_max<DSPINE_ROWS>(), DSPINE_ROWS);
    ds_rows_phase<TC_LONG_K_PARTS, true>(dspine_q6k_layer(layer_index), HIDDEN, dspine_ffn_down, INTERMEDIATE, mtp_rmq, cb, slots,
                                         [&](u32 o, u32 a, float s) { dspine_projected[a * HIDDEN + o] = s; });
}

//! entry mtp_d_ffn_finish
//! DSpine layer: the layer's output (FFN plus residual), its RMS and its normalized rows, the bridge's inputs. Grid [16].
//! rows-max: 16
// A CTA a block row.
extern "C" __global__ void mtp_d_ffn_finish(
    const float4* __restrict__ dspine_projected, const float4* __restrict__ dspine_residual, float4* __restrict__ dspine_hidden,
    float* __restrict__ dspine_bridge_rms, unsigned short* __restrict__ dspine_xn
) {
    constexpr u32 W = H4 / WG_SIZE;
    __shared__ float sg[NUM_SG];
    const u32 row = blockIdx.x;
    float4 f[W];
    float ss = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < W; i++) {
        const u32 w = threadIdx.x + i * WG_SIZE;
        const float4 x = dspine_residual[row * H4 + w], p = dspine_projected[row * H4 + w];
        f[i] = make_float4(x.x + p.x, x.y + p.y, x.z + p.z, x.w + p.w);
        dspine_hidden[row * H4 + w] = f[i];
        ss += dot4(f[i], f[i]);
    }
    ss = warp_sum(ss);
    if ((threadIdx.x & 31u) == 0u) sg[threadIdx.x >> 5u] = ss;
    __syncthreads();
    float tot = 0.0f;
    for (u32 i = 0u; i < NUM_SG; i++) tot += sg[i];
    const float rms = sqrtf(fmaxf(tot / (float)HIDDEN, 1.1754943508222875e-38f)), inv = 1.0f / (rms + DSPINE_BRIDGE_EPS);
    if (threadIdx.x == 0u) dspine_bridge_rms[row] = rms;
    #pragma unroll
    for (u32 i = 0u; i < W; i++) {
        const u32 w = threadIdx.x + i * WG_SIZE;
        const __nv_bfloat162 lo = __float22bfloat162_rn(make_float2(f[i].x * inv, f[i].y * inv));
        const __nv_bfloat162 hi = __float22bfloat162_rn(make_float2(f[i].z * inv, f[i].w * inv));
        *reinterpret_cast<uint2*>(dspine_xn + 4u * (row * H4 + w)) = make_uint2(*reinterpret_cast<const u32*>(&lo), *reinterpret_cast<const u32*>(&hi));
    }
}

// The code bridge

// The products are BF16 tensor-core tiles.
__device__ __forceinline__ void ds_bf16_tile(const unsigned short* x, const unsigned short* w, u32 K, u32 tile, u32 s0, u32 s1,
                                             float (&acc)[4]) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2u, t = lane & 3u;
    const unsigned short* x0 = x + (size_t)g * K + 2u * t;
    const unsigned short* x1 = x0 + 8u * (size_t)K;
    const unsigned short* wr = w + (size_t)(8u * tile + g) * K + 2u * t;
    for (u32 s = s0; s < s1; s++) {
        const u32 k = 16u * s;
        const u32 a0 = *reinterpret_cast<const u32*>(x0 + k), a1 = *reinterpret_cast<const u32*>(x1 + k);
        const u32 a2 = *reinterpret_cast<const u32*>(x0 + k + 8u), a3 = *reinterpret_cast<const u32*>(x1 + k + 8u);
        const u32 b0 = __ldcs(reinterpret_cast<const unsigned int*>(wr + k)), b1 = __ldcs(reinterpret_cast<const unsigned int*>(wr + k + 8u));
        ba_mma(acc, a0, a1, a2, a3, b0, b1);
    }
}
__device__ __forceinline__ unsigned short ds_to_bf16(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

//! entry mtp_d_bridge_read
//! DSpine bridge: each proposal row's normalized output through the layer's read matrix (p, before the code's norm); the anchor row's code from its token's codebook row. Grid [128]: a CTA an n8 tile, its K over the eight warps.
//! rows-max: 16
extern "C" __global__ void mtp_d_bridge_read(
    const unsigned short* __restrict__ dspine_xn, const unsigned short* __restrict__ dspine_read, const u32* __restrict__ dspine_codebook,
    const u32* __restrict__ dspine_block_ids, float* __restrict__ dspine_code, unsigned short* __restrict__ dspine_code_bf
) {
    constexpr u32 PARTS = WG_SIZE / 32u, STEPS = HIDDEN / 16u / PARTS;
    __shared__ float part[PARTS][32][4];
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, tile = blockIdx.x;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ds_bf16_tile(dspine_xn, dspine_read, HIDDEN, tile, wid * STEPS, (wid + 1u) * STEPS, acc);
    #pragma unroll
    for (u32 e = 0u; e < 4u; e++) part[wid][lane][e] = acc[e];
    __syncthreads();
    if (wid != 0u) return;
    const u32 g = lane >> 2u, t = lane & 3u;
    #pragma unroll
    for (u32 e = 0u; e < 4u; e++) {
        float v = part[0][lane][e];
        for (u32 p = 1u; p < PARTS; p++) v += part[p][lane][e];
        const u32 row = g + 8u * (e >> 1u), c = 8u * tile + 2u * t + (e & 1u);
        if (row == 0u) v = sqrtf((float)DSPINE_CODE) * ds_q4k_value(dspine_codebook, dspine_block_ids[0], DSPINE_CODE / 256u, c);
        dspine_code[row * DSPINE_CODE + c] = v;
        dspine_code_bf[row * DSPINE_CODE + c] = ds_to_bf16(v);
    }
}

//! entry mtp_d_bridge_gates
//! DSpine bridge: the gate, predecessor-gate and value products of each row's code, and from them each row's message. Grid [64]: a CTA an n8 tile of the ranks, the three matrices on two warps each.
//! rows-max: 16
extern "C" __global__ void mtp_d_bridge_gates(
    const float* __restrict__ dspine_code, const unsigned short* __restrict__ dspine_code_bf, const unsigned short* __restrict__ dspine_gate,
    const unsigned short* __restrict__ dspine_pred_gate, const unsigned short* __restrict__ dspine_prev,
    const float* __restrict__ dspine_gate_bias, float* __restrict__ dspine_bridge_q, unsigned short* __restrict__ dspine_message
) {
    constexpr u32 STEPS = DSPINE_CODE / 16u / 2u;
    __shared__ float part[6][32][4];
    __shared__ float qsv[3][DSPINE_ROWS][8];
    __shared__ float row_scale[DSPINE_ROWS];
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, tile = blockIdx.x;
    // Each proposal row's |p|, from the fp32 p: rows over the warps; the anchor's code is normed already (scale 1).
    for (u32 r = wid; r < DSPINE_ROWS; r += WG_SIZE / 32u) {
        float s = 0.0f;
        for (u32 k = lane; k < DSPINE_CODE; k += 32u) { const float v = dspine_code[r * DSPINE_CODE + k]; s = fmaf(v, v, s); }
        s = warp_sum(s);
        if (lane == 0u) row_scale[r] = r == 0u ? 1.0f : sqrtf((float)DSPINE_CODE) / (sqrtf(s) + DSPINE_BRIDGE_EPS);
    }
    if (wid < 6u) {
        const u32 matrix = wid >> 1u, p = wid & 1u;
        const unsigned short* w = matrix == 0u ? dspine_gate : matrix == 1u ? dspine_pred_gate : dspine_prev;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ds_bf16_tile(dspine_code_bf, w, DSPINE_CODE, tile, p * STEPS, (p + 1u) * STEPS, acc);
        #pragma unroll
        for (u32 e = 0u; e < 4u; e++) part[wid][lane][e] = acc[e];
    }
    __syncthreads();
    if (threadIdx.x < 3u * 32u) {
        const u32 matrix = threadIdx.x >> 5u, l = threadIdx.x & 31u, g = l >> 2u, t = l & 3u;
        #pragma unroll
        for (u32 e = 0u; e < 4u; e++) qsv[matrix][g + 8u * (e >> 1u)][2u * t + (e & 1u)] = part[2u * matrix][l][e] + part[2u * matrix + 1u][l][e];
    }
    __syncthreads();
    if (threadIdx.x < DSPINE_ROWS * 8u) {
        const u32 r = threadIdx.x >> 3u, c = threadIdx.x & 7u, rank = 8u * tile + c;
        const float q = row_scale[r] * qsv[0][r][c];
        float message = 0.0f;
        if (r != 0u) {
            const float before = row_scale[r - 1u];
            message = before * qsv[2][r - 1u][c] / (1.0f + expf(-(q + before * qsv[1][r - 1u][c] + dspine_gate_bias[rank])));
        }
        dspine_bridge_q[r * DSPINE_RANK + rank] = q;
        dspine_message[r * DSPINE_RANK + rank] = ds_to_bf16(message);
    }
}

//! entry mtp_d_bridge_write
//! DSpine bridge: each proposal row's message from the row before written into its layer output (keeping the output before the write). Grid [80]: a warp an n8 tile of the channels.
//! rows-max: 16
extern "C" __global__ void mtp_d_bridge_write(
    float* __restrict__ dspine_hidden, const float* __restrict__ dspine_bridge_rms, const unsigned short* __restrict__ dspine_message,
    const unsigned short* __restrict__ dspine_write, float* __restrict__ dspine_raw
) {
    const u32 lane = threadIdx.x & 31u, tile = blockIdx.x * (WG_SIZE / 32u) + (threadIdx.x >> 5u), g = lane >> 2u, t = lane & 3u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ds_bf16_tile(dspine_message, dspine_write, DSPINE_RANK, tile, 0u, DSPINE_RANK / 16u, acc);
    #pragma unroll
    for (u32 e = 0u; e < 4u; e++) {
        const u32 row = g + 8u * (e >> 1u), o = 8u * tile + 2u * t + (e & 1u);
        const float f = dspine_hidden[row * HIDDEN + o];
        dspine_raw[row * HIDDEN + o] = f;
        if (row != 0u) dspine_hidden[row * HIDDEN + o] = f + dspine_bridge_rms[row] * acc[e];
    }
}

// The head: the target's, over the proposal rows' draft output norm.
//! entry mtp_d_output_norm
//! DSpine: the block's output RMS-norm as fragment rows for the target's head. Grid [16].
//! rows-max: 16
extern "C" __global__ void mtp_d_output_norm(
    const float4* __restrict__ dspine_hidden, const float4* __restrict__ dspine_output_norm, u32* __restrict__ mtp_rhq
) {
    ds_norm_row<DSPINE_ROWS>(dspine_hidden, dspine_output_norm, mtp_rhq);
}

//! entry mtp_d_vocab
//! DSpine: the target's head over the proposal rows (1..15), logits for the top-16: the vocabulary prefix and the added tokens, or all of it while widened.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_d_vocab(
    const uint4* __restrict__ output_weight, const u32* __restrict__ mtp_rhq, float* __restrict__ dspine_logits,
    const u32* __restrict__ mtp_dwide
) {
    TC_PROLOGUE_TILES_R(codebook_need(FMT_Q4K_AL), 1u, DSPINE_ROWS);
    constexpr u32 prefix = DSPINE_DRAFT_ROWS / 16u;
    const bool wide = mtp_dwide[0] != 0u;
    tc_phase_map<FMT_Q4K_AL, TC_PARTS, 1u, DSPINE_ROWS>(VOCAB, wide ? VOCAB / 16u : prefix + VOCAB / 16u - DSPINE_TAIL_TILE,
                             [&](u32 i) { return wide || i < prefix ? i : DSPINE_TAIL_TILE + (i - prefix); }, output_weight, HIDDEN,
                             mtp_rhq, cb, slots, [&](u32 tile, u32, u32 e, const float (&v)[tc_nt<DSPINE_ROWS>()]) {
                                 tc_emit<DSPINE_ROWS>(tile, e, v, [&](u32 o, u32 a, float s) { if (a != 0u) dspine_logits[(size_t)a * VOCAB + o] = s; });
                             });
}

// The top-16 order: value descending, then id ascending.
__device__ __forceinline__ bool ds_better(float v, u32 id, float ov, u32 oid) { return v > ov || (v == ov && id < oid); }
template<u32 N>
__device__ __forceinline__ void ds_insert(float* values, u32* ids, float v, u32 id) {
    if (!ds_better(v, id, values[N - 1u], ids[N - 1u])) return;
    u32 i = N - 1u;
    for (; i > 0u && ds_better(v, id, values[i - 1u], ids[i - 1u]); i--) { values[i] = values[i - 1u]; ids[i] = ids[i - 1u]; }
    values[i] = v;
    ids[i] = id;
}
// Sixteen rounds pop the warp's best list head into `out`, rank order (lane 0 writes).
template<u32 N>
__device__ __forceinline__ void ds_warp_top16(float* values, u32* ids, float* out_values, u32* out_ids) {
    const u32 lane = threadIdx.x & 31u;
    for (u32 rank = 0u; rank < DSPINE_TOP; rank++) {
        float best = values[0];
        u32 best_id = ids[0];
        for (u32 off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor_sync(FULL_MASK, best, off);
            const u32 oi = __shfl_xor_sync(FULL_MASK, best_id, off);
            if (ds_better(ov, oi, best, best_id)) { best = ov; best_id = oi; }
        }
        if (lane == 0u) { out_values[rank] = best; out_ids[rank] = best_id; }
        if (ids[0] == best_id && values[0] == best) {
            for (u32 i = 0u; i + 1u < N; i++) { values[i] = values[i + 1u]; ids[i] = ids[i + 1u]; }
            values[N - 1u] = -INFINITY;
            ids[N - 1u] = 0xffffffffu;
        }
    }
}
// The CTA's exact sorted top-16 whatever the partition.
static_assert(NUM_SG * DSPINE_TOP == 4u * 32u, "the warps' lists are four candidates a lane of one warp");
template<u32 N>
__device__ __forceinline__ void ds_group_top16(float* values, u32* ids, u32* out_ids, float* out_values) {
    __shared__ float warp_values[NUM_SG * DSPINE_TOP];
    __shared__ u32 warp_ids[NUM_SG * DSPINE_TOP];
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u;
    ds_warp_top16<N>(values, ids, warp_values + wid * DSPINE_TOP, warp_ids + wid * DSPINE_TOP);
    __syncthreads();
    if (wid == 0u) {
        float v[4];
        u32 id[4];
        #pragma unroll
        for (u32 k = 0u; k < 4u; k++) { v[k] = warp_values[4u * lane + k]; id[k] = warp_ids[4u * lane + k]; }
        ds_warp_top16<4>(v, id, out_values, out_ids);
    }
}

//! entry mtp_d_top16_shard
//! DSpine: the exact top-16 of each 1024-token vocabulary shard of every proposal row. Grid [243, 16].
//! rows-max: 16
extern "C" __global__ void mtp_d_top16_shard(
    const float* __restrict__ dspine_logits, u32* __restrict__ dspine_partial_ids, float* __restrict__ dspine_partial_values,
    const u32* __restrict__ mtp_dwide
) {
    const u32 shard = blockIdx.x, row = blockIdx.y, begin = shard * DSPINE_SHARD;
    if (row == 0u) return;
    // Narrow, the head left the rows between the prefix and the added tokens' first tile unwritten.
    const bool wide = mtp_dwide[0] != 0u;
    // A shard wholly inside the narrow head's unwritten gap holds no candidate.
    if (!wide && begin >= DSPINE_DRAFT_ROWS && begin + DSPINE_SHARD <= 16u * DSPINE_TAIL_TILE) {
        if (threadIdx.x < DSPINE_TOP) {
            const u32 out = (row * DSPINE_SHARDS + shard) * DSPINE_TOP + threadIdx.x;
            dspine_partial_ids[out] = 0xffffffffu;
            dspine_partial_values[out] = -INFINITY;
        }
        return;
    }
    float values[4];
    u32 ids[4];
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) { values[i] = -INFINITY; ids[i] = 0xffffffffu; }
    #pragma unroll
    for (u32 i = 0u; i < DSPINE_SHARD / WG_SIZE; i++) {
        const u32 token = begin + threadIdx.x + i * WG_SIZE;
        if (token < VOCAB && (wide || token < DSPINE_DRAFT_ROWS || token >= 16u * DSPINE_TAIL_TILE))
            ds_insert<4>(values, ids, dspine_logits[(size_t)row * VOCAB + token], token);
    }
    const u32 out = (row * DSPINE_SHARDS + shard) * DSPINE_TOP;
    ds_group_top16<4>(values, ids, dspine_partial_ids + out, dspine_partial_values + out);
}

//! entry mtp_d_top16_merge
//! DSpine: the shards' winners merged into the exact sorted top-16 of every proposal row. Grid [16].
//! rows-max: 16
extern "C" __global__ void mtp_d_top16_merge(
    const u32* __restrict__ dspine_partial_ids, const float* __restrict__ dspine_partial_values, u32* __restrict__ dspine_top_ids,
    float* __restrict__ dspine_top_values
) {
    const u32 row = blockIdx.x;
    if (row == 0u) return;
    float values[DSPINE_TOP];
    u32 ids[DSPINE_TOP];
    #pragma unroll
    for (u32 i = 0u; i < DSPINE_TOP; i++) { values[i] = -INFINITY; ids[i] = 0xffffffffu; }
    const u32 base = row * DSPINE_SHARDS * DSPINE_TOP;
    for (u32 i = threadIdx.x; i < DSPINE_SHARDS * DSPINE_TOP; i += WG_SIZE)
        ds_insert<DSPINE_TOP>(values, ids, dspine_partial_values[base + i], dspine_partial_ids[base + i]);
    ds_group_top16<DSPINE_TOP>(values, ids, dspine_top_ids + row * DSPINE_TOP, dspine_top_values + row * DSPINE_TOP);
}

// The last-write refinement

//! entry mtp_d_vocab_rows
//! DSpine refinement: place a draft row's candidates in id order, with each one's vocabulary head row, base score and the code it hands the next row. Grid [16 candidates, 15 rows].
//! rows-max: 16
// The entry's name carries `vocab`.
extern "C" __global__ void mtp_d_vocab_rows(
    const u32* __restrict__ dspine_top_ids, const u32* __restrict__ output_weight, const float* __restrict__ dspine_output_norm,
    const float* __restrict__ dspine_raw, const u32* __restrict__ dspine_codebook,
    u32* __restrict__ dspine_cand_ids, float* __restrict__ dspine_cand_base, unsigned short* __restrict__ dspine_cand_code,
    float* __restrict__ dspine_head_rows, const unsigned short* __restrict__ dspine_code_bf
) {
    __shared__ float sg[NUM_SG];
    const u32 t = blockIdx.y + 1u;
    const u32* ids = dspine_top_ids + t * DSPINE_TOP;
    const u32 id = ids[blockIdx.x];
    u32 slot = 0u;
    for (u32 k = 0u; k < DSPINE_TOP; k++) slot += ids[k] < id ? 1u : 0u;
    const u32 at = t * DSPINE_TOP + slot;
    const float* raw = dspine_raw + t * HIDDEN;
    float* head = dspine_head_rows + (size_t)at * HIDDEN;
    float sum = 0.0f;
    for (u32 h = threadIdx.x; h < HIDDEN; h += WG_SIZE) {
        const float value = ds_q4k_value(output_weight, id, HIDDEN / 256u, h) * dspine_output_norm[h];
        head[h] = value;
        sum = fmaf(raw[h], value, sum);
    }
    sum = warp_sum(sum);
    if ((threadIdx.x & 31u) == 0u) sg[threadIdx.x >> 5u] = sum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float base = 0.0f;
        for (u32 g = 0u; g < NUM_SG; g++) base += sg[g];
        dspine_cand_ids[at] = id;
        dspine_cand_base[at] = base;
    }
    // dspine_cand_code row t 16 + j is the code row t receives from candidate j of row t - 1.
    const float root = sqrtf((float)DSPINE_CODE);
    for (u32 c = threadIdx.x; c < DSPINE_CODE; c += WG_SIZE) {
        if (t + 1u < DSPINE_ROWS) dspine_cand_code[(size_t)(at + DSPINE_TOP) * DSPINE_CODE + c] = ds_to_bf16(root * ds_q4k_value(dspine_codebook, id, DSPINE_CODE / 256u, c));
        if (t == 1u) dspine_cand_code[(size_t)at * DSPINE_CODE + c] = dspine_code_bf[c];
    }
}

//! entry mtp_d_refine_gates
//! DSpine refinement: the message a draft row would receive from each candidate of the row before it. Grid [16, 15]: a CTA four n8 tiles of the ranks for one draft row, the predecessor-gate and value matrices on four warps each.
//! rows-max: 16
extern "C" __global__ void mtp_d_refine_gates(
    const unsigned short* __restrict__ dspine_cand_code, const float* __restrict__ dspine_bridge_q, const float* __restrict__ dspine_gate_bias,
    const unsigned short* __restrict__ dspine_pred_gate, const unsigned short* __restrict__ dspine_prev, unsigned short* __restrict__ dspine_refine_m
) {
    __shared__ float res[2][4][32][4];
    const u32 row = blockIdx.y + 1u, lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, matrix = wid >> 2u, local = wid & 3u;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ds_bf16_tile(dspine_cand_code + (size_t)row * DSPINE_TOP * DSPINE_CODE, matrix == 0u ? dspine_pred_gate : dspine_prev, DSPINE_CODE,
                 4u * blockIdx.x + local, 0u, DSPINE_CODE / 16u, acc);
    #pragma unroll
    for (u32 e = 0u; e < 4u; e++) res[matrix][local][lane][e] = acc[e];
    __syncthreads();
    if (wid >= 4u) return;
    const u32 g = lane >> 2u, t = lane & 3u, tile = 4u * blockIdx.x + wid;
    #pragma unroll
    for (u32 e = 0u; e < 4u; e++) {
        const u32 j = g + 8u * (e >> 1u), rank = 8u * tile + 2u * t + (e & 1u);
        const float q = dspine_bridge_q[row * DSPINE_RANK + rank];
        const float m = res[1][wid][lane][e] / (1.0f + expf(-(q + res[0][wid][lane][e] + dspine_gate_bias[rank])));
        dspine_refine_m[(size_t)(row * DSPINE_TOP + j) * DSPINE_RANK + rank] = ds_to_bf16(m);
    }
}

//! entry mtp_d_refine_write
//! DSpine refinement: the last layer's write of each candidate message, for every predecessor candidate of a draft row. Grid [80]: a warp an n8 tile of the channels for every draft row.
//! rows-max: 16
// The warp holds its tile of the write matrix in registers (32 k-steps, two words each) across the fifteen rows.
#define DS_RW_STRIDE (DSPINE_RANK + 8u)  // a staged message row's bf16 stride
extern "C" __global__ __launch_bounds__(WG_SIZE) void mtp_d_refine_write(
    const unsigned short* __restrict__ dspine_refine_m, const unsigned short* __restrict__ dspine_write, float* __restrict__ dspine_refine_u,
    u32 layer_index
) {
    // The program launches it for every draft layer to bind the last one's write matrix; the others return.
    if (layer_index + 1u != DSPINE_LAYERS) return;
    constexpr u32 KS = DSPINE_RANK / 16u;
    __shared__ __align__(16) unsigned short am[DSPINE_TOP * DS_RW_STRIDE];
    const u32 lane = threadIdx.x & 31u, tile = blockIdx.x * (WG_SIZE / 32u) + (threadIdx.x >> 5u);
    const u32 g = lane >> 2u, t = lane & 3u;
    u32 b[KS][2];
    const unsigned short* wr = dspine_write + (size_t)(8u * tile + g) * DSPINE_RANK + 2u * t;
    #pragma unroll
    for (u32 s = 0u; s < KS; s++) {
        b[s][0] = __ldcs(reinterpret_cast<const unsigned int*>(wr + 16u * s));
        b[s][1] = __ldcs(reinterpret_cast<const unsigned int*>(wr + 16u * s + 8u));
    }
    const unsigned short* x0 = am + g * DS_RW_STRIDE + 2u * t;
    const unsigned short* x1 = x0 + 8u * DS_RW_STRIDE;
    #pragma unroll 1
    for (u32 row = 1u; row < DSPINE_ROWS; row++) {
        __syncthreads();  // the previous row's messages are read
        const uint4* src = reinterpret_cast<const uint4*>(dspine_refine_m + (size_t)row * DSPINE_TOP * DSPINE_RANK);
        for (u32 i = threadIdx.x; i < DSPINE_TOP * DSPINE_RANK / 8u; i += WG_SIZE)
            *reinterpret_cast<uint4*>(am + (i / (DSPINE_RANK / 8u)) * DS_RW_STRIDE + 8u * (i % (DSPINE_RANK / 8u))) = src[i];
        __syncthreads();
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 s = 0u; s < KS; s++) {
            const u32 k = 16u * s;
            const u32 a0 = *reinterpret_cast<const u32*>(x0 + k), a1 = *reinterpret_cast<const u32*>(x1 + k);
            const u32 a2 = *reinterpret_cast<const u32*>(x0 + k + 8u), a3 = *reinterpret_cast<const u32*>(x1 + k + 8u);
            ba_mma(acc, a0, a1, a2, a3, b[s][0], b[s][1]);
        }
        #pragma unroll
        for (u32 e = 0u; e < 4u; e++) {
            const u32 j = g + 8u * (e >> 1u), o = 8u * tile + 2u * t + (e & 1u);
            dspine_refine_u[(size_t)(row * DSPINE_TOP + j) * HIDDEN + o] = acc[e];
        }
    }
}

//! entry mtp_d_refine_table
//! DSpine refinement: the logits of a draft row's sixteen candidates after one predecessor candidate. Grid [16, 15].
//! rows-max: 16
extern "C" __global__ void mtp_d_refine_table(
    const float* __restrict__ dspine_head_rows, const float* __restrict__ dspine_refine_u, const float* __restrict__ dspine_cand_base,
    const float* __restrict__ dspine_bridge_rms, const float* __restrict__ dspine_raw, float* __restrict__ dspine_refine_logits
) {
    __shared__ float partials[NUM_SG][DSPINE_TOP + 1u];
    const u32 j = blockIdx.x, t = blockIdx.y + 1u, lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u;
    const float* u = dspine_refine_u + (size_t)(t * DSPINE_TOP + j) * HIDDEN;
    const float* raw = dspine_raw + t * HIDDEN;
    const float rms = dspine_bridge_rms[t];
    constexpr u32 W = HIDDEN / WG_SIZE;
    float uh[W], square = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < W; i++) {
        uh[i] = u[threadIdx.x + WG_SIZE * i];
        const float refined = fmaf(rms, uh[i], raw[threadIdx.x + WG_SIZE * i]);
        square = fmaf(refined, refined, square);
    }
    square = warp_sum(square);
    if (lane == 0u) partials[wid][DSPINE_TOP] = square;
    for (u32 k = 0u; k < DSPINE_TOP; k++) {
        const float* head = dspine_head_rows + (size_t)(t * DSPINE_TOP + k) * HIDDEN + threadIdx.x;
        float acc = 0.0f;
        #pragma unroll
        for (u32 i = 0u; i < W; i++) acc = fmaf(head[WG_SIZE * i], uh[i], acc);
        acc = warp_sum(acc);
        if (lane == 0u) partials[wid][k] = acc;
    }
    __syncthreads();
    if (threadIdx.x >= DSPINE_TOP) return;
    float sum = 0.0f, total = 0.0f;
    for (u32 g = 0u; g < NUM_SG; g++) { sum += partials[g][threadIdx.x]; total += partials[g][DSPINE_TOP]; }
    dspine_refine_logits[(t * DSPINE_TOP + j) * DSPINE_TOP + threadIdx.x] =
        (dspine_cand_base[t * DSPINE_TOP + threadIdx.x] + rms * sum) * rsqrtf(total / (float)HIDDEN + EPS);
}

// The draft tree
#define COPY_MIN 4u  // tokens an earlier match ends with, the anchor included
#define COPY_SCAN 64u  // the longest match read
#define COPY_FLAG 0x100u  // a node's candidate
#define COPY_DECAY 0.9f  // the running acceptance's weight on what came before
#define COPY_TOKENS 15u
//! entry mtp_d_tree
//! DSpine: the draft tree over the refinement's tables, best first, with the copy chain beside it, as the verification rows. One CTA: the history search, then a one-thread walk.
//! rows-max: 16
extern "C" __global__ void mtp_d_tree(
    const float* __restrict__ dspine_refine_logits, const u32* __restrict__ dspine_cand_ids, const u32* __restrict__ dspine_block_ids,
    u32* __restrict__ mtp_rtree, u32 verify_rows, u32 dspine_temp, u32 dspine_tree_nodes,
    const u32* __restrict__ pos, const u32* __restrict__ sample_region,
    u32 sample_temp_think, u32 sample_temp_answer, u32 sample_temp_tool, u32 sample_seed, u32 sample_couple, u32 sample_cap,
    const u32* __restrict__ history_ids, u32* __restrict__ mtp_copy
) {
    constexpr u32 NODES = MTP_ROWS, FRONTIER = (NODES - 1u) * DSPINE_TOP + COPY_TOKENS;
    __shared__ float front_logp[FRONTIER];
    __shared__ u32 front_cand[FRONTIER], front_parent[FRONTIER], front_main[FRONTIER], front_taken[FRONTIER];
    // A candidate's noise depends on its draft row and its id alone.
    __shared__ float noise[DSPINE_ROWS * DSPINE_TOP];
    const bool coupled = sample_couple != 0u && (sample_temp_think | sample_temp_answer | sample_temp_tool) != 0u;
    if (coupled) {
        const float cap = sample_cap_of(sample_cap);
        const u32 base_pos = pos[0];
        for (u32 i = threadIdx.x; i < DSPINE_ROWS * DSPINE_TOP; i += blockDim.x)
            noise[i] = sample_gumbel(sample_key(sample_seed, base_pos + i / DSPINE_TOP), dspine_cand_ids[i], cap);
        __syncthreads();
    }
    // The longest earlier match of the history's last tokens.
    __shared__ u32 copy_best;
    const u32 here = pos[0];
    if (threadIdx.x == 0u) copy_best = 0u;
    __syncthreads();
    for (u32 end = 1u + threadIdx.x; end < here && here < (1u << 20u); end += blockDim.x) {
        if (history_ids[end] != history_ids[here]) continue;
        u32 length = 1u;
        while (length < COPY_SCAN && end > length && history_ids[end - length] == history_ids[here - length]) length++;
        if (length >= COPY_MIN) atomicMax(&copy_best, length << 20u | end);
    }
    __syncthreads();
    // Warp 0 walks
    if (threadIdx.x >= 32u) return;
    const u32 lane = threadIdx.x;
    // The last offered chain, read against what the verifier committed since.
    float copy_hit = __uint_as_float(mtp_copy[18]), copy_tried = __uint_as_float(mtp_copy[19]);
    if (!(copy_hit >= 0.0f && copy_tried >= copy_hit && copy_tried < 1.0e6f)) copy_hit = copy_tried = 0.0f;
    {
        const u32 start = mtp_copy[0], parting = mtp_copy[1], taken = mtp_copy[2];
        if (parting >= 1u && parting < DSPINE_ROWS && taken >= 1u && taken <= COPY_TOKENS && start >= 1u && start + parting - 1u <= here) {
            bool tried = true;
            for (u32 d = 1u; d < parting; d++) tried = tried && history_ids[start + d - 1u] == mtp_copy[3u + d - 1u];
            if (tried) {
                u32 hit = 0u;
                while (hit < taken && parting - 1u + hit < COPY_TOKENS && start + parting - 1u + hit <= here && history_ids[start + parting - 1u + hit] == mtp_copy[3u + parting - 1u + hit]) hit++;
                const u32 seen = start + parting - 1u + hit <= here ? min(hit + 1u, taken) : hit;
                copy_hit = COPY_DECAY * copy_hit + (float)hit;
                copy_tried = COPY_DECAY * copy_tried + (float)seen;
            }
        }
    }
    __syncwarp();
    if (lane == 0u) {
        mtp_copy[1] = 0u;
        mtp_copy[18] = __float_as_uint(copy_hit);
        mtp_copy[19] = __float_as_uint(copy_tried);
    }
    const float copy_logr = logf((copy_hit + 1.0f) / (copy_tried + 2.0f));
    u32 copy_ids[COPY_TOKENS], copy_count = 0u;
    if (copy_best != 0u) {
        const u32 end = copy_best & 0xfffffu;
        while (copy_count < COPY_TOKENS && end + 1u + copy_count <= here) { copy_ids[copy_count] = history_ids[end + 1u + copy_count]; copy_count++; }
    }
    u32 node_cand[NODES], node_depth[NODES], node_parent[NODES], node_main[NODES], node_id[NODES];
    // Whether a main node's path is the copy chain's so far (the anchor's is).
    bool node_copy[NODES];
    u32 copy_parting = 0u;
    float node_logp[NODES];
    // The region the node's path, itself included, leaves its children in (read only when coupled).
    u32 node_region[NODES];
    u32 nodes = min(max(verify_rows, 1u), NODES), frontier = 0u;
    const float temperature = (float)dspine_temp * 0.001f;
    node_cand[0] = 0u; node_depth[0] = 0u; node_parent[0] = 0u; node_main[0] = 1u; node_logp[0] = 0.0f;
    node_id[0] = dspine_block_ids[0]; node_copy[0] = true;
    node_region[0] = coupled ? sample_region_after(sample_region[1], dspine_block_ids[0]) : SAMPLE_REGION_ANSWER;
    for (u32 n = 0u; n + 1u < nodes; n++) {
        // Expand node n: its children are draft row depth + 1's candidates after it (the anchor's table is row 1's 0).
        const u32 depth = node_depth[n];
        if (depth + 1u < DSPINE_ROWS && (node_cand[n] & COPY_FLAG) != 0u) {
            // A copy-chain node: its one child is the chain's next token.
            const u32 k = (node_cand[n] & 0xffu) + 1u;
            if (k < copy_count) {
                const u32 at = frontier++;
                if (lane == 0u) {
                    front_logp[at] = node_logp[n] + copy_logr;
                    front_cand[at] = COPY_FLAG | k;
                    front_parent[at] = n;
                    front_main[at] = 0u;
                    front_taken[at] = 0u;
                }
            }
        } else if (depth + 1u < DSPINE_ROWS) {
            const float* row = dspine_refine_logits + ((depth + 1u) * DSPINE_TOP + (depth == 0u ? 0u : node_cand[n])) * DSPINE_TOP;
            float s[DSPINE_TOP];
            for (u32 c = 0u; c < DSPINE_TOP; c++) s[c] = row[c] / temperature;
            const float noise_temp = sample_region_temp(node_region[n], sample_temp_think, sample_temp_answer, sample_temp_tool);
            if (coupled && noise_temp != 0.0f) {
                // The children are draft row depth + 1's candidates: the token at history_ids index pos[0] + depth + 1.
                const float* g = noise + (depth + 1u) * DSPINE_TOP;
                for (u32 c = 0u; c < DSPINE_TOP; c++) s[c] = (row[c] + noise_temp * g[c]) / temperature;
            }
            // The greedy child
            u32 best = 0u;
            float top = s[0];
            for (u32 c = 1u; c < DSPINE_TOP; c++) if (s[c] > top) { top = s[c]; best = c; }
            float total = 0.0f;
            for (u32 c = 0u; c < DSPINE_TOP; c++) total += expf(s[c] - top);
            const float base = node_logp[n] - top - logf(total);
            // Where the copy chain parts from the main chain here, its token may be one of this node's own candidates.
            const bool parts = dspine_tree_nodes != 0u && node_main[n] != 0u && node_copy[n] && depth < copy_count &&
                               copy_parting == 0u && dspine_cand_ids[(depth + 1u) * DSPINE_TOP + best] != copy_ids[depth];
            u32 dup = DSPINE_TOP;
            if (parts)
                for (u32 c = 0u; c < DSPINE_TOP; c++) if (dspine_cand_ids[(depth + 1u) * DSPINE_TOP + c] == copy_ids[depth]) dup = c;
            for (u32 c = 0u; c < DSPINE_TOP; c++) {
                if (c != best && (node_main[n] == 0u || dspine_tree_nodes == 0u)) continue;
                if (c == dup) continue;
                const u32 at = frontier++;
                if (lane == 0u) {
                    front_logp[at] = base + s[c];
                    front_cand[at] = c;
                    front_parent[at] = n;
                    front_main[at] = node_main[n] != 0u && c == best ? 1u : 0u;
                    front_taken[at] = 0u;
                }
            }
            // The copy chain parts from the main chain here: offered as a side chain of this main node.
            if (parts) {
                copy_parting = depth + 1u;
                const u32 at = frontier++;
                if (lane == 0u) {
                    front_logp[at] = dup < DSPINE_TOP ? fmaxf(node_logp[n] + copy_logr, base + s[dup]) : node_logp[n] + copy_logr;
                    front_cand[at] = COPY_FLAG | depth;
                    front_parent[at] = n;
                    front_main[at] = 0u;
                    front_taken[at] = 0u;
                }
            }
        }
        // The most probable untaken frontier node (the earliest offered on a tie) becomes node n + 1.
        __syncwarp();
        u32 pick = 0xffffffffu;
        float top = -INFINITY;
        for (u32 i = lane; i < frontier; i += 32u)
            if (front_taken[i] == 0u && front_logp[i] > top) { top = front_logp[i]; pick = i; }
        for (u32 o = 16u; o != 0u; o >>= 1u) {
            const float ot = __shfl_xor_sync(FULL_MASK, top, o);
            const u32 op = __shfl_xor_sync(FULL_MASK, pick, o);
            if (ot > top || (ot == top && op < pick)) { top = ot; pick = op; }
        }
        if (pick == 0xffffffffu) { nodes = n + 1u; break; }
        __syncwarp();
        if (lane == 0u) front_taken[pick] = 1u;
        const u32 m = n + 1u;
        node_cand[m] = front_cand[pick];
        node_parent[m] = front_parent[pick];
        node_depth[m] = node_depth[front_parent[pick]] + 1u;
        node_id[m] = (front_cand[pick] & COPY_FLAG) != 0u ? copy_ids[front_cand[pick] & 0xffu]
                                                         : dspine_cand_ids[node_depth[m] * DSPINE_TOP + front_cand[pick]];
        node_copy[m] = front_main[pick] != 0u && node_copy[front_parent[pick]] && node_depth[m] <= copy_count &&
                       node_id[m] == copy_ids[node_depth[m] - 1u];
        node_region[m] = coupled ? sample_region_after(node_region[front_parent[pick]], node_id[m]) : SAMPLE_REGION_ANSWER;
        node_main[m] = front_main[pick];
        node_logp[m] = front_logp[pick];
    }
    // Rows in the mixer's order: a main node, then each side chain leaving it, then its main child.
    u32 order[NODES], row_of[NODES], flags[NODES], count = 0u, main_node = 0u;
    for (u32 v = 0u; v < NODES; v++) flags[v] = 0u;
    for (;;) {
        order[count++] = main_node;
        u32 next_main = 0xffffffffu;
        bool branch = false;
        for (u32 v = 1u; v < nodes; v++) {
            if (node_parent[v] != main_node) continue;
            if (node_main[v] != 0u) { next_main = v; continue; }
            // A side chain: v, then its only child while it has one.
            branch = true;
            flags[v] |= TREE_RESTORE;
            for (u32 u = v; u != 0xffffffffu;) {
                order[count++] = u;
                u32 child = 0xffffffffu;
                for (u32 w = 1u; w < nodes; w++) if (node_parent[w] == u) child = w;
                u = child;
            }
        }
        if (branch) flags[main_node] |= TREE_SAVE;
        if (next_main == 0xffffffffu) break;
        if (branch) flags[next_main] |= TREE_RESTORE;
        main_node = next_main;
    }
    for (u32 r = 0u; r < count; r++) row_of[order[r]] = r;
    const u32 anchor = dspine_block_ids[0];
    if (lane != 0u) return;
    for (u32 r = 0u; r < count; r++) {
        const u32 v = order[r], depth = node_depth[v];
        uint2 path = make_uint2(0u, 0u);
        for (u32 u = v, d = depth;; u = node_parent[u], d--) {
            path = path_with(path, d, row_of[u]);
            if (d == 0u) break;
        }
        mtp_rtree[r * TREE_WORDS] = depth == 0u ? anchor : node_id[v];
        mtp_rtree[r * TREE_WORDS + 1u] = depth | flags[v] << 8u;
        mtp_rtree[r * TREE_WORDS + 2u] = path.x;
        mtp_rtree[r * TREE_WORDS + 3u] = path.y;
    }
    // The chain offered this step.
    u32 copy_taken = 0u;
    for (u32 v = 1u; v < nodes; v++) copy_taken += (node_cand[v] & COPY_FLAG) != 0u ? 1u : 0u;
    if (copy_taken != 0u) {
        mtp_copy[0] = here + 1u;
        mtp_copy[2] = copy_taken;
        for (u32 k = 0u; k < COPY_TOKENS; k++) mtp_copy[3u + k] = k < copy_count ? copy_ids[k] : 0xffffffffu;
        mtp_copy[1] = copy_parting;
    }
    for (u32 r = count; r < NODES; r++) {
        mtp_rtree[r * TREE_WORDS] = anchor;
        mtp_rtree[r * TREE_WORDS + 1u] = 0u;
        mtp_rtree[r * TREE_WORDS + 2u] = 0u;
        mtp_rtree[r * TREE_WORDS + 3u] = 0u;
    }
}

// The context feed of the verified rows.
//! entry mtp_f_fc
//! DSpine context: fc (25600 -> 5120) of the verification rows' five taps.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_f_fc(
    const uint4* __restrict__ dspine_fc, const u32* __restrict__ dflash_features, float* __restrict__ dflash_context_hidden
) {
    TC_PROLOGUE_TILES(DS_CODEBOOKS, TC_LONG_K_TILES_MAX);
    ds_rows_phase<TC_LONG_K_PARTS, true, MTP_ROWS>(false, HIDDEN, dspine_fc, DSPINE_FEATURES, dflash_features, cb, slots,
                                         [&](u32 o, u32 a, float s) { dflash_context_hidden[a * HIDDEN + o] = s; });
}

//! entry mtp_f_norm
//! DSpine context: the encoder output norm of the verification rows, as fragment rows. Grid [rows].
//! rows-max: 16
extern "C" __global__ void mtp_f_norm(
    const float4* __restrict__ dflash_context_hidden, const float4* __restrict__ dspine_enc_output_norm, u32* __restrict__ mtp_rhq
) {
    ds_norm_row<MTP_ROWS>(dflash_context_hidden, dspine_enc_output_norm, mtp_rhq);
}

//! entry mtp_f_kv
//! DSpine context: one draft layer's K and V of the verification rows; V at Q6_K in a DSPINE_Q6K_LAYERS layer.
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_f_kv(
    const uint4* __restrict__ dspine_attn_k, const uint4* __restrict__ dspine_attn_v, const u32* __restrict__ mtp_rhq,
    float* __restrict__ dflash_context_k, float* __restrict__ dflash_context_v, u32 layer_index
) {
    TC_PROLOGUE(DS_CODEBOOKS);
    ds_rows_phase<TC_PARTS, false, MTP_ROWS>(false, DSPINE_KV_WIDTH, dspine_attn_k, HIDDEN, mtp_rhq, cb, slots,
                  [&](u32 o, u32 a, float s) { dflash_context_k[a * DSPINE_KV_WIDTH + o] = s; });
    ds_rows_phase<TC_PARTS, false, MTP_ROWS>(dspine_q6k_layer(layer_index), DSPINE_KV_WIDTH, dspine_attn_v, HIDDEN, mtp_rhq, cb, slots,
                  [&](u32 o, u32 a, float s) { dflash_context_v[a * DSPINE_KV_WIDTH + o] = s; });
}

//! entry mtp_f_commit
//! DSpine context: the accepted path's K norm + RoPE and K/V into dspine_ring at its positions' slots. Grid [8 heads, 16 path rows], 128 threads.
//! rows-max: 16
// Rejected rows are not published.
extern "C" __global__ void mtp_f_commit(
    const float* __restrict__ dflash_context_k, const float* __restrict__ dflash_context_v, const float* __restrict__ dspine_attn_k_norm,
    __half* __restrict__ dspine_ring, const u32* __restrict__ pos, const u32* __restrict__ mtp_accept, u32 max_seq, u32 layer_index
) {
    __shared__ float sg[4u + DSPINE_HEAD_DIM];
    const Pend accept = pend_load(mtp_accept);
    const u32 head = blockIdx.x, depth = blockIdx.y, row = pend_row(accept, depth), position = pos[0] + depth;
    if (depth > pend_count(accept) || position >= max_seq) return;
    __half* cache = dspine_ring + (size_t)layer_index * 2u * DSPINE_RING_PLANE;
    ds_context_commit_head(dflash_context_k + row * DSPINE_KV_WIDTH + head * DSPINE_HEAD_DIM,
                           dflash_context_v + row * DSPINE_KV_WIDTH + head * DSPINE_HEAD_DIM, dspine_attn_k_norm, cache, head, position, sg);
}

// Commit one verification step on one thread (see `mtp_commit`).
__device__ __forceinline__ u32 mtp_commit_rows(
    u32* __restrict__ all_ids, u32* __restrict__ pos, u32* __restrict__ mtp_slot, const u32* __restrict__ mtp_rtok,
    const u32* __restrict__ mtp_accept, u32* __restrict__ generation_end, const u32* __restrict__ stop_ids, u32 stop_count,
    u32 max_seq, u32* __restrict__ sample_region, u32* __restrict__ history_ids
) {
    u32 base = pos[0];
    u32 end = generation_end[0] < max_seq - 1u ? generation_end[0] : max_seq - 1u;
    // A step at the end commits nothing.
    if (base >= end) {
        mtp_slot[0] = 0u;
        return MTP_ROWS;
    }
    u32 room = end - base;
    const Pend accept = pend_load(mtp_accept);
    u32 accepted = pend_count(accept) < room - 1u ? pend_count(accept) : room - 1u;
    // The answer ends at the first stop id, inclusive -- the row the emitter keeps and stops on.
    bool stopped = false;
    for (u32 a = 0u; a <= accepted; a += 1u) {
        for (u32 s = 0u; s < stop_count; s += 1u) stopped = stopped || mtp_rtok[a] == stop_ids[s];
        if (stopped) {
            accepted = a;
            break;
        }
    }
    // The accepted path's ids are positions base + 1 .. base + 1 + accepted, in path order.
    u32 region = sample_region[1];
    for (u32 a = 0u; a <= accepted; a += 1u) {
        all_ids[base + 1u + a] = mtp_rtok[a];
        history_ids[base + 1u + a] = mtp_rtok[a];
        region = sample_region_after(region, mtp_rtok[a]);
    }
    sample_region[1] = region;
    u32 cursor = base + 1u + accepted;
    if (stopped) generation_end[0] = cursor;
    pos[0] = cursor;
    all_ids[0] = cursor;
    // The accepted path's rows, the correction row's included, are what the next step replays.
    pend_store(mtp_slot, accepted + 1u, accept.path);
    return accepted;
}

// The step epilogue
//! entry mtp_commit
//! Commit a verification step: ids, cursor, recurrent state slot.
//! stream: at-next-position
//! cursor-index: 0
//! rows-max: 16
//! step-guard: cursor=pos end=generation_end bound=max_seq-1
extern "C" __global__ void mtp_commit(
    u32* __restrict__ all_ids, u32* __restrict__ pos, u32* __restrict__ mtp_slot, const u32* __restrict__ mtp_rtok,
    const u32* __restrict__ mtp_accept, u32* __restrict__ generation_end,
    const u32* __restrict__ stop_ids, u32 stop_count, u32 max_seq, u32* __restrict__ sample_region, u32* __restrict__ history_ids
) {
    if (threadIdx.x == 0u)
        mtp_commit_rows(all_ids, pos, mtp_slot, mtp_rtok, mtp_accept, generation_end, stop_ids, stop_count, max_seq,
                        sample_region, history_ids);
}
