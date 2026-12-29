#include "qwen38_ud_common.cuh"
#include "qwen38_sample.cuh"
#include "qwen38_lora.cuh"

//! plane lora_prompt: 96 * 2 bytes per prompt row
//! plane lora_prompt_parts: 8 * 96 * 4 bytes per prompt row
//! plane lora_prompt_ticket: 6 * 4 bytes per prompt row
//! plane lora_prompt_on: 4 bytes per prompt row

// A prompt resumes at the resident base position `request_last_prompt_position + 1 - tokens` (zero for a first prompt).
__device__ __forceinline__ u32 prompt_base(u32 request_last_prompt_position, u32 tokens) {
    return request_last_prompt_position + 1u - tokens;
}
// Rows a prompt pass leaves pending at its end, and the row its base state stops before.
#define PROMPT_TAIL 8u
__device__ __forceinline__ u32 prompt_settle(u32 tokens) { return tokens > PROMPT_TAIL ? tokens - PROMPT_TAIL : 0u; }

// Tap (token - k) of a channel.
__device__ __forceinline__ float conv_prompt_channel(u32 c, u32 token,
    const float* conv_w, const float* qkv_cur, const float* cs) {
    float a = token >= 3 ? qkv_cur[(token - 3) * CONV_DIM + c] : cs[c * 3u + token];
    float b = token >= 2 ? qkv_cur[(token - 2) * CONV_DIM + c] : cs[c * 3u + token + 1u];
    float d = token >= 1 ? qkv_cur[(token - 1) * CONV_DIM + c] : cs[c * 3u + 2u];
    return a * conv_w[c * 4u] + b * conv_w[c * 4u + 1u]
         + d * conv_w[c * 4u + 2u] + qkv_cur[token * CONV_DIM + c] * conv_w[c * 4u + 3u];
}

__device__ __forceinline__ void norm_quant_b4(
    const float4* __restrict__ x_rows, const float4* __restrict__ norm,
    u32 token0, u32 nt, u32* __restrict__ xq, i32* __restrict__ s32b,
    float* __restrict__ act_d, float* __restrict__ sg_val, float* __restrict__ row_scale
) {
    for (u32 i = 0u; i < 4u; ++i) {
        u32* xi = xq + i * H4;
        i32* si = s32b + i * BPR_H;
        float* di = act_d + i * BPR_H;
        if (i < nt) {
            const float4* x4 = x_rows + (token0 + i) * H4;
            float scale = rms_scale(x4, threadIdx.x, sg_val);
            if (threadIdx.x == 0u) row_scale[i] = scale;
            for (u32 base = 0u; base < H4; base += WG_SIZE) {
                u32 w = base + threadIdx.x;
                float4 nw = norm[w];
                float4 v = x4[w];
                q8_quant_word(w, make_float4(v.x * scale * nw.x, v.y * scale * nw.y,
                    v.z * scale * nw.z, v.w * scale * nw.w), BPR_H, xi, si, di);
            }
        } else {
            if (threadIdx.x == 0u) row_scale[i] = 0.0f;
            for (u32 w = threadIdx.x; w < H4; w += WG_SIZE) xi[w] = 0u;
            for (u32 k = threadIdx.x; k < BPR_H; k += WG_SIZE) {
                si[k] = 0;
                di[k] = 0.0f;
            }
        }
        __syncthreads();
    }
}
//! entry embedding_prefill
//! Fill the prompt residual plane from the IQ2_S embeddings (token_embd, lane-major).
//! produces: x_rows
// Row `row` embeds the prompt id at `request_prompt_offset + row`.
extern "C" __global__ void embedding_prefill(const u32* all_ids, const uint4* embd_q, float4* x_rows,
                                             u32 request_prompt_offset, u32 tokens,
                                             u32 request_last_prompt_position, u32* history_ids) {
    const u32 row = blockIdx.x, token = all_ids[request_prompt_offset + row];
    if (threadIdx.x == 0u) history_ids[prompt_base(request_last_prompt_position, tokens) + row] = token;
    decode_embedding_row(token, threadIdx.x, embd_q, x_rows + row * H4);
}

// V lands f16 in the cache at each row's position, or f32 in its v_cur row for the q8_0 cache.
template<bool Q8>
__device__ __forceinline__ void qkv_prefill_core(
    const float4* x_rows, const float4* attn_norm, const uint4* q_w, const uint4* k_w, const uint4* v_w,
    u32 q_fmt, u32 k_fmt, u32 v_fmt, float* q_cur, float* k_cur, __half* kvq, float* v_cur, u32 max_seq, u32 tokens,
    u32 base
) {
    const u32 token0 = 4u * blockIdx.y;
    const u32 nt = min(4u, tokens - token0);
    __shared__ u32 xq[4u * H4];
    __shared__ i32 s32b[4u * BPR_H];
    __shared__ float act_d[4u * BPR_H];
    __shared__ float sg_val[NUM_SG];
    __shared__ float row_scale[4];
    u32 lidx = threadIdx.x;
    u32 sg_lane = lidx & 31u;
    u32 sg_id = lidx >> 5u;
    norm_quant_b4(x_rows, attn_norm, token0, nt, xq, s32b, act_d, sg_val, row_scale);

    u32 total_sg = gridDim.x * NUM_SG;
    const u32 qg_tiles = 2u * Q_WIDTH / 4u;
    const u32 k_tiles = KV_WIDTH / 4u;
    const u32 total_tiles = qg_tiles + 2u * k_tiles;
    for (u32 task = blockIdx.x * NUM_SG + sg_id; task < total_tiles; task += total_sg) {
        if (task < qg_tiles) {
            float4 acc[4];
            mixed_dot4_smem_b4(q_w, q_fmt, 2u * Q_WIDTH, HIDDEN, task, sg_lane, xq, s32b, act_d, acc);
            if (sg_lane == 0u) {
                u32 row0 = 4u * task;
                #pragma unroll
                for (u32 i = 0u; i < 4u; ++i) if (i < nt) {
                    float* out = q_cur + (token0 + i) * 2u * Q_WIDTH + row0;
                    out[0] = acc[i].x; out[1] = acc[i].y;
                    out[2] = acc[i].z; out[3] = acc[i].w;
                }
            }
        } else if (task < qg_tiles + k_tiles) {
            u32 t = task - qg_tiles;
            float4 acc[4];
            mixed_dot4_smem_b4(k_w, k_fmt, KV_WIDTH, HIDDEN, t, sg_lane, xq, s32b, act_d, acc);
            if (sg_lane == 0u) {
                u32 row0 = 4u * t;
                #pragma unroll
                for (u32 i = 0u; i < 4u; ++i) if (i < nt) {
                    float* out = k_cur + (token0 + i) * KV_WIDTH + row0;
                    out[0] = acc[i].x; out[1] = acc[i].y;
                    out[2] = acc[i].z; out[3] = acc[i].w;
                }
            }
        } else {
            u32 t = task - qg_tiles - k_tiles;
            float4 acc[4];
            mixed_dot4_smem_b4(v_w, v_fmt, KV_WIDTH, HIDDEN, t, sg_lane, xq, s32b, act_d, acc);
            if (sg_lane == 0u) {
                u32 row0 = 4u * t;
                #pragma unroll
                for (u32 i = 0u; i < 4u; ++i) if (i < nt) {
                    if constexpr (Q8) {
                        float* out = v_cur + (token0 + i) * KV_WIDTH + row0;
                        out[0] = acc[i].x; out[1] = acc[i].y;
                        out[2] = acc[i].z; out[3] = acc[i].w;
                    } else {
                        u32 off = max_seq * KV_WIDTH + (base + token0 + i) * KV_WIDTH + row0;
                        kvq[off] = __float2half_rn(acc[i].x);
                        kvq[off + 1u] = __float2half_rn(acc[i].y);
                        kvq[off + 2u] = __float2half_rn(acc[i].z);
                        kvq[off + 3u] = __float2half_rn(acc[i].w);
                    }
                }
            }
        }
    }
}

// K lands in the cache f16, or quantized into the q8_0 cache together with the row's V (from v_cur).
template<bool Q8>
__device__ __forceinline__ void qk_norm_rope_prefill_core(
    float* q_cur, const float* k_cur, const float* v_cur, const float* q_norm, const float* k_norm,
    const float* rope_cos, const float* rope_sin, void* kvq, u32 max_seq, u32 base, u32 head_base
) {
    q_cur += blockIdx.y * 2u * Q_WIDTH;
    k_cur += blockIdx.y * KV_WIDTH;

    __shared__ float sg_val[4];
    __shared__ float red[HEAD_DIM];
    u32 lidx = threadIdx.x;
    u32 sg_lane = lidx & 31u;
    const u32 half_d = HEAD_DIM / 2u;
    const u32 num_sg = half_d / 32u;
    u32 wg_flat = head_base + blockIdx.x;
    bool is_q = wg_flat < Q_HEADS;
    u32 head = is_q ? wg_flat : wg_flat - Q_HEADS;
    u32 position = base + blockIdx.y;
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
        kv8_k(kv8, head, d, position, max_seq, o0, true);
        kv8_k(kv8, head, d + half_d, position, max_seq, o1, true);
        kv8_v_head(v_cur + blockIdx.y * KV_WIDTH, head, position, kv8, max_seq);
    } else {
        __half* kvh = static_cast<__half*>(kvq);
        kvh[k_t_index(head * HEAD_DIM + d, position, max_seq)] = __float2half_rn(o0);
        kvh[k_t_index(head * HEAD_DIM + d + half_d, position, max_seq)] = __float2half_rn(o1);
    }
}

//! entry qk_norm_rope_prefill
//! Batched prompt operation with the accepted decode arithmetic.
extern "C" __global__ void qk_norm_rope_prefill(
    float* __restrict__ q_cur, const float* __restrict__ k_cur,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin, __half* __restrict__ kvq, u32 max_seq,
    u32 tokens, u32 request_last_prompt_position
) {
    qk_norm_rope_prefill_core<false>(q_cur, k_cur, nullptr, q_norm, k_norm, rope_cos, rope_sin, kvq, max_seq,
                                     prompt_base(request_last_prompt_position, tokens), 0u);
}

//! entry qk_norm_rope_prefill_q8
//! Batched prompt QK-RMSNorm + RoPE for the q8_0 cache: K and V quantized at each row's position.
extern "C" __global__ void qk_norm_rope_prefill_q8(
    float* __restrict__ q_cur, const float* __restrict__ k_cur, const float* __restrict__ v_cur,
    const float* __restrict__ q_norm, const float* __restrict__ k_norm,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin, unsigned char* __restrict__ kvq8, u32 max_seq,
    u32 tokens, u32 request_last_prompt_position
) {
    qk_norm_rope_prefill_core<true>(q_cur, k_cur, v_cur, q_norm, k_norm, rope_cos, rope_sin, kvq8, max_seq,
                                    prompt_base(request_last_prompt_position, tokens), 0u);
}

#include "qwen38_fa.cuh"

__device__ __forceinline__ void attn_out_prefill_core(
    const float* q_cur, const float4* attn4_f32, const uint4* o_w, u32 o_fmt, float4* x_rows, u32 tokens
) {
    const u32 token0 = 4u * blockIdx.y;
    const u32 nt = min(4u, tokens - token0);
    __shared__ u32 xq[4u * Q4];
    __shared__ i32 s32b[4u * BPR_QW];
    __shared__ float act_d[4u * BPR_QW];
    u32 lidx = threadIdx.x;
    for (u32 i = 0u; i < 4u; ++i) {
        for (u32 base = 0u; base < Q4; base += WG_SIZE) {
            u32 w = base + lidx;
            float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (i < nt) {
                u32 head = (w * 4u) / HEAD_DIM;
                u32 dim = (w * 4u) % HEAD_DIM;
                u32 gb = head * 2u * HEAD_DIM + HEAD_DIM + dim;
                const float* qi = q_cur + (token0 + i) * 2u * Q_WIDTH;
                a = attn4_f32[(token0 + i) * Q4 + w];
                a = make_float4(a.x * sigmoidf_(qi[gb]), a.y * sigmoidf_(qi[gb + 1u]),
                    a.z * sigmoidf_(qi[gb + 2u]), a.w * sigmoidf_(qi[gb + 3u]));
            }
            q8_quant_word(w, a, BPR_QW, xq + i * Q4,
                s32b + i * BPR_QW, act_d + i * BPR_QW);
        }
    }
    __syncthreads();
    u32 sg_lane = lidx & 31u, sg_id = lidx >> 5u;
    u32 total_sg = gridDim.x * NUM_SG;
    for (u32 task = blockIdx.x * NUM_SG + sg_id; task < HIDDEN / 4u; task += total_sg) {
        float4 acc[4];
        mixed_dot4_smem_b4(o_w, o_fmt, HIDDEN, Q_WIDTH, task, sg_lane, xq, s32b, act_d, acc);
        if (sg_lane == 0u) {
            #pragma unroll
            for (u32 i = 0u; i < 4u; ++i) if (i < nt) {
                float4* out = x_rows + (token0 + i) * H4 + task;
                float4 v = *out;
                *out = make_float4(v.x + acc[i].x, v.y + acc[i].y, v.z + acc[i].z, v.w + acc[i].w);
            }
        }
    }
}

// The tail of a prompt pass: what its scan leaves behind the base.
__device__ __forceinline__ void gdn_settle_conv(u32 h, u32 i, u32 settle, const float* qkv_cur, float* conv_state) {
    for (u32 j = 0; j < 3; ++j) {
        const int token = int(settle) - 3 + int(j);
        const u32 vc = 2u * GDN_KDIM + h * GDN_HDIM + i, qc = h * GDN_HDIM + i, kc = GDN_KDIM + qc;
        conv_state[vc * 3u + j] = token >= 0 ? qkv_cur[token * CONV_DIM + vc] : conv_state[vc * 3u + settle + j];
        if (h < GDN_KHEADS) {
            conv_state[qc * 3u + j] = token >= 0 ? qkv_cur[token * CONV_DIM + qc] : conv_state[qc * 3u + settle + j];
            conv_state[kc * 3u + j] = token >= 0 ? qkv_cur[token * CONV_DIM + kc] : conv_state[kc * 3u + settle + j];
        }
    }
}
__device__ __forceinline__ void gdn_tail_rows(u32 h, u32 part, u32 parts, u32 lidx, u32 settle, u32 tokens, const float* qkv_cur,
                                              const float* q_cur, const float* k_cur, float4* gdn_state, float* conv_state) {
    if (lidx >= GDN_HDIM) return;
    for (u32 row = part; settle + row < tokens; row += parts) {
        const u32 token = settle + row;
        float4* pend = gdn_pending(gdn_state, h) + row * GDN_PEND_ROW;
        const float* conv_row = q_cur + (size_t)token * 2u * Q_WIDTH;
        reinterpret_cast<float*>(pend)[lidx] = conv_row[GDN_KDIM + (h % GDN_KHEADS) * GDN_HDIM + lidx];
        reinterpret_cast<float*>(pend + 32)[lidx] = conv_row[2u * GDN_KDIM + h * GDN_HDIM + lidx];
        const float* dec = k_cur + (size_t)token * KV_WIDTH;
        if (lidx == 0u) pend[64] = make_float4(dec[h], dec[GDN_VHEADS + h], 0.0f, 0.0f);
        float* cp = conv_pending(conv_state) + row * CONV_DIM;
        const float* in = qkv_cur + (size_t)token * CONV_DIM;
        const u32 vc = 2u * GDN_KDIM + h * GDN_HDIM + lidx, qc = h * GDN_HDIM + lidx;
        cp[vc] = in[vc];
        if (h < GDN_KHEADS) { cp[qc] = in[qc]; cp[GDN_KDIM + qc] = in[GDN_KDIM + qc]; }
    }
}

//! entry gdn_mix_prefill
//! Row-parallel delta-rule scan: CTA (head, part) owns state rows 16*part..16*part+15 through T.
//! produces: attn4_f32
// Grid [GDN_VHEADS, GDN_MIX_PARTS].
#define GDN_MIX_PARTS 8u
// Tokens of scan inputs in flight ahead of the recurrence.
#define GDN_SCAN_AHEAD 1u
static_assert(GDN_SCAN_AHEAD == 1u, "the ring runs on across the tail's start, which any row may be");
extern "C" __global__ void gdn_mix_prefill(
    const float* __restrict__ qkv_cur, const float* __restrict__ q_cur, const float* __restrict__ k_cur,
    float4* __restrict__ gdn_state, float4* __restrict__ attn4_f32, float* __restrict__ conv_state, u32 tokens
) {
    u32 lidx = threadIdx.x;
    u32 sg_lane = lidx & 31u;
    u32 sg_id = lidx >> 5u;
    u32 h = blockIdx.x;  // v-head 0..47
    u32 part = blockIdx.y;  // row part 0..GDN_MIX_PARTS-1
    u32 kh = h % GDN_KHEADS;  // ggml_repeat tiling
    const u32 row_base = part * (GDN_HDIM / GDN_MIX_PARTS);

    // Each warp owns these complete recurrence rows across the entire prompt.
    constexpr u32 state_rows = GDN_HDIM / NUM_SG / GDN_MIX_PARTS;
    constexpr u32 state_cols4 = GDN_HDIM / 4u;
    float4 state_regs[state_rows];
    #pragma unroll
    for (u32 r = 0; r < state_rows; ++r)
        state_regs[r] = gdn_state[(h * GDN_HDIM + row_base + sg_id + r * NUM_SG) * state_cols4 + sg_lane];

    // A token's inputs do not depend on the recurrence.
    const u32 i0 = 4u * sg_lane;
    struct scan_in { float eg, beta; float4 k4, q4; float gv[state_rows]; };
    auto load_in = [&](u32 token) {
        scan_in in;
        const float* conv_row = q_cur + (size_t)token * 2u * Q_WIDTH;
        const float* dec = k_cur + (size_t)token * KV_WIDTH;
        in.eg = dec[h];
        in.beta = dec[GDN_VHEADS + h];
        const float* kq = conv_row + GDN_KDIM + kh * GDN_HDIM + i0;
        const float* qq = conv_row + kh * GDN_HDIM + i0;
        in.k4 = make_float4(kq[0], kq[1], kq[2], kq[3]);
        in.q4 = make_float4(qq[0], qq[1], qq[2], qq[3]);
        const float* gv = conv_row + 2u * GDN_KDIM + h * GDN_HDIM;
        #pragma unroll
        for (u32 r = 0; r < state_rows; ++r) in.gv[r] = gv[row_base + sg_id + r * NUM_SG];
        return in;
    };
    scan_in ring[GDN_SCAN_AHEAD];
    #pragma unroll
    for (u32 d = 0; d < GDN_SCAN_AHEAD; ++d) if (d < tokens) ring[d] = load_in(d);
    const u32 settle = prompt_settle(tokens);
    auto store_state = [&]() {
        #pragma unroll
        for (u32 r = 0; r < state_rows; ++r)
            gdn_state[(h * GDN_HDIM + row_base + sg_id + r * NUM_SG) * state_cols4 + sg_lane] = state_regs[r];
    };
    // The rows before the tail, the base's store, then the tail, which advances the registers alone.
    auto scan = [&](u32 first, u32 end) {
    for (u32 token0 = first; token0 < end; token0 += GDN_SCAN_AHEAD) {
        #pragma unroll
        for (u32 d = 0; d < GDN_SCAN_AHEAD; ++d) {
            const u32 token = token0 + d;
            if (token >= end) break;
            const scan_in in = ring[d];
            if (token + GDN_SCAN_AHEAD < tokens) ring[d] = load_in(token + GDN_SCAN_AHEAD);
            float* raw_row = (float*)attn4_f32 + (size_t)token * Q_WIDTH + h * GDN_HDIM;
            const float eg = in.eg, beta_h = in.beta;
            const float4 k4 = in.k4, q4v = in.q4;
            // Recurrence: warp-local, no barriers; TWO independent rows in flight per warp.
            #pragma unroll
            for (u32 r = 0; r < state_rows; r += 2u) {
                u32 ra = row_base + sg_id + r * NUM_SG;
                u32 rb = ra + NUM_SG;
                float4 sa = f4_mul(state_regs[r], eg);
                float4 sb = f4_mul(state_regs[r + 1u], eg);
                float sk_a = warp_sum(dot4(sa, k4));
                float sk_b = warp_sum(dot4(sb, k4));
                float d_a = beta_h * (in.gv[r] - sk_a);
                float d_b = beta_h * (in.gv[r + 1u] - sk_b);
                float4 na = make_float4(sa.x + k4.x * d_a, sa.y + k4.y * d_a, sa.z + k4.z * d_a, sa.w + k4.w * d_a);
                float4 nb = make_float4(sb.x + k4.x * d_b, sb.y + k4.y * d_b, sb.z + k4.z * d_b, sb.w + k4.w * d_b);
                state_regs[r] = na;
                state_regs[r + 1u] = nb;
                float o_a = warp_sum(dot4(na, q4v));
                float o_b = warp_sum(dot4(nb, q4v));
                if (sg_lane == 0u) {
                    raw_row[ra] = o_a;
                    raw_row[rb] = o_b;
                }
            }
        }
    }
    };
    scan(0u, settle);
    store_state();
    scan(settle, tokens);
    if (lidx < GDN_HDIM && part == 0u) gdn_settle_conv(h, lidx, settle, qkv_cur, conv_state);
    gdn_tail_rows(h, part, GDN_MIX_PARTS, lidx, settle, tokens, qkv_cur, q_cur, k_cur, gdn_state, conv_state);
}

//! entry gdn_scan_prefill
//! Chunked delta-rule scan: CTA a value head walks the prompt GDN_CHUNK tokens a pass, the head's state in registers.
//! produces: attn4_f32
// The delta rule -- per token t and state row r.
#define GDN_CHUNK 32u
struct gdn_scan_smem {
    float k[GDN_CHUNK][GDN_HDIM + 4u];  // the chunk's normalized keys (padded rows)
    float q[GDN_CHUNK][GDN_HDIM + 4u];  // and queries
    float xy[2][GDN_CHUNK][GDN_HDIM];  // half 1's partial S0 k and S0 q, [i][row]
    float uw[GDN_CHUNK][GDN_HDIM];  // e^(G_{C-1} - G_j) u_j, [j][row]
    float a[GDN_CHUNK][GDN_CHUNK + 1u];  // A, strictly lower
    float p[GDN_CHUNK][GDN_CHUNK + 1u];
    double eg[GDN_CHUNK];  // e^G_i and e^-G_i in double
    double ieg[GDN_CHUNK];  // rounded once to f32
    float gam[GDN_CHUNK];
    float beta[GDN_CHUNK];
};
// The entry's dynamic shared bytes.
#define GDN_SCAN_SHARED_BYTES 92160u
static_assert(sizeof(gdn_scan_smem) == GDN_SCAN_SHARED_BYTES, "the chunk scan's declared shared bytes");
static_assert(GDN_CHUNK == 32u && GDN_HDIM == 128u && WG_SIZE == 256u, "a thread a (row, half of the key columns)");

extern "C" __global__ __launch_bounds__(WG_SIZE, 1) void gdn_scan_prefill(
    const float* __restrict__ qkv_cur, const float* __restrict__ q_cur, const float* __restrict__ k_cur,
    float4* __restrict__ gdn_state, float4* __restrict__ attn4_f32, float* __restrict__ conv_state, u32 tokens
) {
    extern __shared__ __align__(16) unsigned char gdn_scan_shared[];
    gdn_scan_smem& sm = *reinterpret_cast<gdn_scan_smem*>(gdn_scan_shared);
    const u32 lidx = threadIdx.x, lane = lidx & 31u, w = lidx >> 5u;
    const u32 h = blockIdx.x, kh = h % GDN_KHEADS;
    const u32 r = lidx & (GDN_HDIM - 1u), half = lidx >> 7u, c0 = 64u * half;
    float4 s[16];  // row r, columns c0 .. c0 + 63
    #pragma unroll
    for (u32 c4 = 0u; c4 < 16u; c4++) s[c4] = gdn_state[(h * GDN_HDIM + r) * (GDN_HDIM / 4u) + c0 / 4u + c4];

    auto store_state = [&]() {
        #pragma unroll
        for (u32 c4 = 0u; c4 < 16u; c4++) gdn_state[(h * GDN_HDIM + r) * (GDN_HDIM / 4u) + c0 / 4u + c4] = s[c4];
    };
    const u32 settle = prompt_settle(tokens);
    for (u32 t0 = 0u, n; t0 < tokens; t0 += n) {
        if (t0 == settle) store_state();
        n = min(GDN_CHUNK, (t0 < settle ? settle : tokens) - t0);
        __syncthreads();  // the previous chunk's readers are done
        #pragma unroll
        for (u32 m = 0u; m < GDN_CHUNK * GDN_HDIM / 4u / WG_SIZE; m++) {
            const u32 idx = lidx + WG_SIZE * m, i = idx / (GDN_HDIM / 4u), c4 = idx % (GDN_HDIM / 4u);
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), qv = kv;
            if (i < n) {
                const float* conv_row = q_cur + (size_t)(t0 + i) * 2u * Q_WIDTH;
                kv = *reinterpret_cast<const float4*>(conv_row + GDN_KDIM + kh * GDN_HDIM + 4u * c4);
                qv = *reinterpret_cast<const float4*>(conv_row + kh * GDN_HDIM + 4u * c4);
            }
            *reinterpret_cast<float4*>(&sm.k[i][4u * c4]) = kv;
            *reinterpret_cast<float4*>(&sm.q[i][4u * c4]) = qv;
        }
        if (w == 0u) {
            // The log decays and their prefix in double, then e^G and e^-G.
            double lg = 0.0;
            float b = 0.0f;
            if (lane < n) {
                const float* dec = k_cur + (size_t)(t0 + lane) * KV_WIDTH;
                lg = log((double)fmaxf(dec[h], 1e-9f));
                b = dec[GDN_VHEADS + h];
            }
            #pragma unroll
            for (u32 o = 1u; o < 32u; o <<= 1u) {  // inclusive prefix sum of the log decays
                const double x = __shfl_up_sync(FULL_MASK, lg, o);
                if (lane >= o) lg += x;
            }
            sm.eg[lane] = exp(lg);
            sm.ieg[lane] = exp(-lg);
            sm.gam[lane] = (float)sm.eg[lane];
            sm.beta[lane] = b;
        }
        __syncthreads();
        // A and the masked q.k: four (i, j) of each a thread, j the lane.
        #pragma unroll
        for (u32 m = 0u; m < GDN_CHUNK * GDN_CHUNK / WG_SIZE; m++) {
            const u32 e = lidx + WG_SIZE * m, i = e / GDN_CHUNK, j = e % GDN_CHUNK;
            float kk = 0.0f, qk = 0.0f;
            #pragma unroll 8
            for (u32 c4 = 0u; c4 < GDN_HDIM / 4u; c4++) {
                const float4 kj = *reinterpret_cast<const float4*>(&sm.k[j][4u * c4]);
                kk += dot4(*reinterpret_cast<const float4*>(&sm.k[i][4u * c4]), kj);
                qk += dot4(*reinterpret_cast<const float4*>(&sm.q[i][4u * c4]), kj);
            }
            const float decay = (float)(sm.eg[i] * sm.ieg[j]);
            sm.a[i][j] = j < i && i < n ? sm.beta[i] * decay * kk : 0.0f;
            sm.p[i][j] = j <= i && i < n ? decay * qk : 0.0f;
        }
        // S0 k_i and S0 q_i over this thread's 64 columns.
        float x[GDN_CHUNK], y[GDN_CHUNK];
        #pragma unroll
        for (u32 i = 0u; i < GDN_CHUNK; i++) x[i] = y[i] = 0.0f;
        #pragma unroll
        for (u32 c4 = 0u; c4 < 16u; c4++) {
            #pragma unroll
            for (u32 i = 0u; i < GDN_CHUNK; i++) {
                x[i] += dot4(s[c4], *reinterpret_cast<const float4*>(&sm.k[i][c0 + 4u * c4]));
                y[i] += dot4(s[c4], *reinterpret_cast<const float4*>(&sm.q[i][c0 + 4u * c4]));
            }
        }
        if (half == 1u) {
            #pragma unroll
            for (u32 i = 0u; i < GDN_CHUNK; i++) { sm.xy[0][i][r] = x[i]; sm.xy[1][i][r] = y[i]; }
        }
        __syncthreads();  // A, the masked q.k and half 1's partials are published
        if (half == 0u) {
            // The row's delta terms by forward substitution, its outputs, and e^(G_{C-1} - G_j) u_j for the fold.
            const double eg_last = sm.eg[n - 1u];
            float u[GDN_CHUNK];
            #pragma unroll
            for (u32 i = 0u; i < GDN_CHUNK; i++) {
                const float xi = x[i] + sm.xy[0][i][r];
                const float v = i < n ? q_cur[(size_t)(t0 + i) * 2u * Q_WIDTH + 2u * GDN_KDIM + h * GDN_HDIM + r] : 0.0f;
                float ui = i < n ? sm.beta[i] * (v - sm.gam[i] * xi) : 0.0f;
                #pragma unroll
                for (u32 j = 0u; j < i; j++) ui -= sm.a[i][j] * u[j];
                u[i] = ui;
            }
            #pragma unroll
            for (u32 i = 0u; i < GDN_CHUNK; i++) {
                float o = sm.gam[i] * (y[i] + sm.xy[1][i][r]);
                #pragma unroll
                for (u32 j = 0u; j <= i; j++) o += sm.p[i][j] * u[j];
                if (i < n) ((float*)attn4_f32)[(size_t)(t0 + i) * Q_WIDTH + h * GDN_HDIM + r] = o;
                sm.uw[i][r] = i < n ? u[i] * (float)(eg_last * sm.ieg[i]) : 0.0f;
            }
        }
        __syncthreads();  // the fold's terms are published
        const float gam_last = sm.gam[n - 1u];
        float uw[GDN_CHUNK];
        #pragma unroll
        for (u32 j = 0u; j < GDN_CHUNK; j++) uw[j] = sm.uw[j][r];
        #pragma unroll
        for (u32 c4 = 0u; c4 < 16u; c4++) {
            float4 v = make_float4(gam_last * s[c4].x, gam_last * s[c4].y, gam_last * s[c4].z, gam_last * s[c4].w);
            #pragma unroll
            for (u32 j = 0u; j < GDN_CHUNK; j++) {
                const float4 kj = *reinterpret_cast<const float4*>(&sm.k[j][c0 + 4u * c4]);
                v.x += uw[j] * kj.x; v.y += uw[j] * kj.y; v.z += uw[j] * kj.z; v.w += uw[j] * kj.w;
            }
            s[c4] = v;
        }
    }
    if (lidx < GDN_HDIM) gdn_settle_conv(h, lidx, settle, qkv_cur, conv_state);
    gdn_tail_rows(h, 0u, 1u, lidx, settle, tokens, qkv_cur, q_cur, k_cur, gdn_state, conv_state);
}

//! entry gdn_scan_tc_prefill
//! Chunked delta-rule scan on f16 tensor cores (opt-in): CTA a value head, the state in f32 mma accumulators.
//! produces: attn4_f32
// `gdn_scan_prefill`'s WY chunk with its three products on m16n8k16 f16 MMA, f32 accumulation.
#define GDN_TC_KS (GDN_HDIM + 8u)
struct gdn_scan_tc_smem {
    __half k[GDN_CHUNK][GDN_TC_KS];
    __half q[GDN_CHUNK][GDN_TC_KS];
    union {
        __half s[GDN_HDIM][GDN_TC_KS];  // the state's f16 copy, [row][key column]
        float xy[2][GDN_CHUNK][GDN_HDIM + 4u];  // then S0 k and S0 q, [i][row]
    };
    __half uw[GDN_HDIM][GDN_CHUNK + 8u];  // the fold's terms, [row][j]
    float a[GDN_CHUNK][GDN_CHUNK + 1u];
    float p[GDN_CHUNK][GDN_CHUNK + 1u];  // q.k, then e^(G_i - G_j) q.k masked
    double eg[GDN_CHUNK];
    double ieg[GDN_CHUNK];
    float gam[GDN_CHUNK];
    float beta[GDN_CHUNK];
};
// The entry's dynamic shared bytes.
#define GDN_SCAN_TC_SHARED_BYTES 71680u
static_assert(sizeof(gdn_scan_tc_smem) == GDN_SCAN_TC_SHARED_BYTES, "the tensor-core scan's declared shared bytes");
static_assert(GDN_HDIM == 16u * NUM_SG, "a warp an m16 tile of state rows");

__device__ __forceinline__ void gdn_ldsm_x4(u32 (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((u32)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void gdn_ldsm_x2(u32& r0, u32& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"((u32)__cvta_generic_to_shared(p)));
}
__device__ __forceinline__ void gdn_ldsm_x2_t(u32& r0, u32& r1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"((u32)__cvta_generic_to_shared(p)));
}

extern "C" __global__ __launch_bounds__(WG_SIZE, 1) void gdn_scan_tc_prefill(
    const float* __restrict__ qkv_cur, const float* __restrict__ q_cur, const float* __restrict__ k_cur,
    float4* __restrict__ gdn_state, float4* __restrict__ attn4_f32, float* __restrict__ conv_state, u32 tokens
) {
    extern __shared__ __align__(16) unsigned char gdn_scan_tc_shared[];
    gdn_scan_tc_smem& sm = *reinterpret_cast<gdn_scan_tc_smem*>(gdn_scan_tc_shared);
    const u32 lidx = threadIdx.x, lane = lidx & 31u, w = lidx >> 5u, g = lane >> 2u, t = lane & 3u;
    const u32 h = blockIdx.x, kh = h % GDN_KHEADS;
    float* state = reinterpret_cast<float*>(gdn_state) + (size_t)h * GDN_HDIM * GDN_HDIM;
    // The state: accumulator n of warp w holds rows 16 w + g (+ 8), columns 8 n + 2 t (+ 1).
    float sacc[16][4];
    #pragma unroll
    for (u32 n = 0u; n < 16u; n++) {
        const u32 r0 = 16u * w + g, c = 8u * n + 2u * t;
        sacc[n][0] = state[r0 * GDN_HDIM + c];
        sacc[n][1] = state[r0 * GDN_HDIM + c + 1u];
        sacc[n][2] = state[(r0 + 8u) * GDN_HDIM + c];
        sacc[n][3] = state[(r0 + 8u) * GDN_HDIM + c + 1u];
    }

    auto store_state = [&]() {
        #pragma unroll
        for (u32 n = 0u; n < 16u; n++) {
            const u32 r0 = 16u * w + g, c = 8u * n + 2u * t;
            state[r0 * GDN_HDIM + c] = sacc[n][0];
            state[r0 * GDN_HDIM + c + 1u] = sacc[n][1];
            state[(r0 + 8u) * GDN_HDIM + c] = sacc[n][2];
            state[(r0 + 8u) * GDN_HDIM + c + 1u] = sacc[n][3];
        }
    };
    const u32 settle = prompt_settle(tokens);
    for (u32 t0 = 0u, n; t0 < tokens; t0 += n) {
        if (t0 == settle) store_state();
        n = min(GDN_CHUNK, (t0 < settle ? settle : tokens) - t0);
        __syncthreads();  // the previous chunk's readers are done
        // The chunk's keys and queries in f16 (zero past the prompt), the state's f16 copy, the decays.
        #pragma unroll
        for (u32 m = 0u; m < GDN_CHUNK * GDN_HDIM / 4u / WG_SIZE; m++) {
            const u32 idx = lidx + WG_SIZE * m, i = idx / (GDN_HDIM / 4u), c4 = idx % (GDN_HDIM / 4u);
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f), qv = kv;
            if (i < n) {
                const float* conv_row = q_cur + (size_t)(t0 + i) * 2u * Q_WIDTH;
                kv = *reinterpret_cast<const float4*>(conv_row + GDN_KDIM + kh * GDN_HDIM + 4u * c4);
                qv = *reinterpret_cast<const float4*>(conv_row + kh * GDN_HDIM + 4u * c4);
            }
            *reinterpret_cast<__half2*>(&sm.k[i][4u * c4]) = __floats2half2_rn(kv.x, kv.y);
            *reinterpret_cast<__half2*>(&sm.k[i][4u * c4 + 2u]) = __floats2half2_rn(kv.z, kv.w);
            *reinterpret_cast<__half2*>(&sm.q[i][4u * c4]) = __floats2half2_rn(qv.x, qv.y);
            *reinterpret_cast<__half2*>(&sm.q[i][4u * c4 + 2u]) = __floats2half2_rn(qv.z, qv.w);
        }
        #pragma unroll
        for (u32 c = 0u; c < 16u; c++) {
            const u32 r0 = 16u * w + g, col = 8u * c + 2u * t;
            *reinterpret_cast<__half2*>(&sm.s[r0][col]) = __floats2half2_rn(sacc[c][0], sacc[c][1]);
            *reinterpret_cast<__half2*>(&sm.s[r0 + 8u][col]) = __floats2half2_rn(sacc[c][2], sacc[c][3]);
        }
        if (w == 0u) {
            double lg = 0.0;
            float b = 0.0f;
            if (lane < n) {
                const float* dec = k_cur + (size_t)(t0 + lane) * KV_WIDTH;
                lg = log((double)fmaxf(dec[h], 1e-9f));
                b = dec[GDN_VHEADS + h];
            }
            #pragma unroll
            for (u32 o = 1u; o < 32u; o <<= 1u) {
                const double x = __shfl_up_sync(FULL_MASK, lg, o);
                if (lane >= o) lg += x;
            }
            sm.eg[lane] = exp(lg);
            sm.ieg[lane] = exp(-lg);
            sm.gam[lane] = (float)sm.eg[lane];
            sm.beta[lane] = b;
        }
        __syncthreads();
        // k.k and q.k
        {
            const u32 mt = w >> 2u, nt = w & 3u;
            float ck[4] = {0.0f, 0.0f, 0.0f, 0.0f}, cq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (u32 ks = 0u; ks < GDN_HDIM / 16u; ks++) {
                u32 ak[4], aq[4], b0, b1;
                gdn_ldsm_x4(ak, &sm.k[16u * mt + (lane & 15u)][16u * ks + 8u * (lane >> 4u)]);
                gdn_ldsm_x4(aq, &sm.q[16u * mt + (lane & 15u)][16u * ks + 8u * (lane >> 4u)]);
                gdn_ldsm_x2(b0, b1, &sm.k[8u * nt + (lane & 7u)][16u * ks + 8u * ((lane >> 3u) & 1u)]);
                fa_mma(ck, ak, b0, b1);
                fa_mma(cq, aq, b0, b1);
            }
            const u32 i = 16u * mt + g, j = 8u * nt + 2u * t;
            sm.a[i][j] = ck[0]; sm.a[i][j + 1u] = ck[1]; sm.a[i + 8u][j] = ck[2]; sm.a[i + 8u][j + 1u] = ck[3];
            sm.p[i][j] = cq[0]; sm.p[i][j + 1u] = cq[1]; sm.p[i + 8u][j] = cq[2]; sm.p[i + 8u][j + 1u] = cq[3];
        }
        // S0 k and S0 q.
        float cx[2][2][4], cy[2][2][4];
        #pragma unroll
        for (u32 mt = 0u; mt < 2u; mt++)
            #pragma unroll
            for (u32 nn = 0u; nn < 2u; nn++)
                #pragma unroll
                for (u32 e = 0u; e < 4u; e++) cx[mt][nn][e] = cy[mt][nn][e] = 0.0f;
        #pragma unroll
        for (u32 ks = 0u; ks < GDN_HDIM / 16u; ks++) {
            u32 b[2][2];
            #pragma unroll
            for (u32 nn = 0u; nn < 2u; nn++)
                gdn_ldsm_x2(b[nn][0], b[nn][1], &sm.s[16u * w + 8u * nn + (lane & 7u)][16u * ks + 8u * ((lane >> 3u) & 1u)]);
            #pragma unroll
            for (u32 mt = 0u; mt < 2u; mt++) {
                u32 ak[4], aq[4];
                gdn_ldsm_x4(ak, &sm.k[16u * mt + (lane & 15u)][16u * ks + 8u * (lane >> 4u)]);
                gdn_ldsm_x4(aq, &sm.q[16u * mt + (lane & 15u)][16u * ks + 8u * (lane >> 4u)]);
                #pragma unroll
                for (u32 nn = 0u; nn < 2u; nn++) {
                    fa_mma(cx[mt][nn], ak, b[nn][0], b[nn][1]);
                    fa_mma(cy[mt][nn], aq, b[nn][0], b[nn][1]);
                }
            }
        }
        __syncthreads();  // every warp has read the state copy
        #pragma unroll
        for (u32 mt = 0u; mt < 2u; mt++)
            #pragma unroll
            for (u32 nn = 0u; nn < 2u; nn++) {
                const u32 i = 16u * mt + g, r = 16u * w + 8u * nn + 2u * t;
                sm.xy[0][i][r] = cx[mt][nn][0]; sm.xy[0][i][r + 1u] = cx[mt][nn][1];
                sm.xy[0][i + 8u][r] = cx[mt][nn][2]; sm.xy[0][i + 8u][r + 1u] = cx[mt][nn][3];
                sm.xy[1][i][r] = cy[mt][nn][0]; sm.xy[1][i][r + 1u] = cy[mt][nn][1];
                sm.xy[1][i + 8u][r] = cy[mt][nn][2]; sm.xy[1][i + 8u][r + 1u] = cy[mt][nn][3];
            }
        // A and the masked q.k from the dot products (each thread its own four entries).
        #pragma unroll
        for (u32 m = 0u; m < GDN_CHUNK * GDN_CHUNK / WG_SIZE; m++) {
            const u32 e = lidx + WG_SIZE * m, i = e / GDN_CHUNK, j = e % GDN_CHUNK;
            const float decay = (float)(sm.eg[i] * sm.ieg[j]);
            sm.a[i][j] = j < i && i < n ? sm.beta[i] * decay * sm.a[i][j] : 0.0f;
            sm.p[i][j] = j <= i && i < n ? decay * sm.p[i][j] : 0.0f;
        }
        __syncthreads();
        // A row's delta terms by forward substitution (f32), its outputs, and its fold terms in f16.
        if (lidx < GDN_HDIM) {
            const u32 r = lidx;
            const double eg_last = sm.eg[n - 1u];
            float u[GDN_CHUNK];
            #pragma unroll
            for (u32 i = 0u; i < GDN_CHUNK; i++) {
                const float v = i < n ? q_cur[(size_t)(t0 + i) * 2u * Q_WIDTH + 2u * GDN_KDIM + h * GDN_HDIM + r] : 0.0f;
                float ui = i < n ? sm.beta[i] * (v - sm.gam[i] * sm.xy[0][i][r]) : 0.0f;
                #pragma unroll
                for (u32 j = 0u; j < i; j++) ui -= sm.a[i][j] * u[j];
                u[i] = ui;
            }
            #pragma unroll
            for (u32 i = 0u; i < GDN_CHUNK; i++) {
                float o = sm.gam[i] * sm.xy[1][i][r];
                #pragma unroll
                for (u32 j = 0u; j <= i; j++) o += sm.p[i][j] * u[j];
                if (i < n) ((float*)attn4_f32)[(size_t)(t0 + i) * Q_WIDTH + h * GDN_HDIM + r] = o;
            }
            #pragma unroll
            for (u32 i = 0u; i < GDN_CHUNK; i += 2u) {
                const float w0 = i < n ? u[i] * (float)(eg_last * sm.ieg[i]) : 0.0f;
                const float w1 = i + 1u < n ? u[i + 1u] * (float)(eg_last * sm.ieg[i + 1u]) : 0.0f;
                *reinterpret_cast<__half2*>(&sm.uw[r][i]) = __floats2half2_rn(w0, w1);
            }
        }
        __syncthreads();
        // The fold: S = e^G_last S + uw^T k, into the f32 accumulators.
        const float gam_last = sm.gam[n - 1u];
        #pragma unroll
        for (u32 c = 0u; c < 16u; c++)
            #pragma unroll
            for (u32 e = 0u; e < 4u; e++) sacc[c][e] *= gam_last;
        #pragma unroll
        for (u32 ks = 0u; ks < GDN_CHUNK / 16u; ks++) {
            u32 au[4];
            gdn_ldsm_x4(au, &sm.uw[16u * w + (lane & 15u)][16u * ks + 8u * (lane >> 4u)]);
            #pragma unroll
            for (u32 c = 0u; c < 16u; c++) {
                u32 b0, b1;
                gdn_ldsm_x2_t(b0, b1, &sm.k[16u * ks + (lane & 15u)][8u * c]);
                fa_mma(sacc[c], au, b0, b1);
            }
        }
    }
    if (lidx < GDN_HDIM) gdn_settle_conv(h, lidx, settle, qkv_cur, conv_state);
    gdn_tail_rows(h, 0u, 1u, lidx, settle, tokens, qkv_cur, q_cur, k_cur, gdn_state, conv_state);
}

__device__ __forceinline__ void ffn_gateup_prefill_core(
    const float4* x_rows, const float4* ffn_norm, const uint4* ffn_gate_weight, const uint4* ffn_up_weight,
    u32 gate_fmt, u32 up_fmt, __half2* ffn_mid, u32 tokens
) {
    const u32 token0 = 4u * blockIdx.y;
    const u32 nt = min(4u, tokens - token0);
    __shared__ u32 xq[4u * H4];
    __shared__ i32 s32b[4u * BPR_H];
    __shared__ float act_d[4u * BPR_H];
    __shared__ float sg_val[NUM_SG];
    __shared__ float row_scale[4];
    u32 lidx = threadIdx.x;
    u32 sg_lane = lidx & 31u;
    u32 sg_id = lidx >> 5u;
    norm_quant_b4(x_rows, ffn_norm, token0, nt, xq, s32b, act_d, sg_val, row_scale);

    u32 total_sg = gridDim.x * NUM_SG;
    for (u32 task = blockIdx.x * NUM_SG + sg_id; task < I4; task += total_sg) {
        float4 gate[4], up[4];
        mixed_dot4_smem_b4(ffn_gate_weight, gate_fmt, INTERMEDIATE, HIDDEN, task, sg_lane, xq, s32b, act_d, gate);
        mixed_dot4_smem_b4(ffn_up_weight, up_fmt, INTERMEDIATE, HIDDEN, task, sg_lane, xq, s32b, act_d, up);
        if (sg_lane == 0u) {
            #pragma unroll
            for (u32 i = 0u; i < 4u; ++i) if (i < nt) {
                __half2* out = ffn_mid + (token0 + i) * (INTERMEDIATE / 2u) + 2u * task;
                out[0] = __floats2half2_rn(silu(gate[i].x) * up[i].x, silu(gate[i].y) * up[i].y);
                out[1] = __floats2half2_rn(silu(gate[i].z) * up[i].z, silu(gate[i].w) * up[i].w);
            }
        }
    }
}

__device__ __forceinline__ void mid_quant_core(const __half2* ffn_mid, u32* quant_cache) {
    ffn_mid += blockIdx.y * (INTERMEDIATE / 2u);
    quant_cache += blockIdx.y * (10u * BPR_I);

    u32 lidx = threadIdx.x;
    u32 sg_lane = lidx & 31u;
    u32 sg_id = lidx >> 5u;
    const u32 nblk = BPR_I;
    const u32 clusters = 4u;
    u32 cluster_id = sg_lane >> 3u;
    u32 cluster_lane = sg_lane & 7u;
    const u32 rounds = nblk / clusters;
    for (u32 rr = blockIdx.x * NUM_SG + sg_id; rr < rounds; rr += gridDim.x * NUM_SG) {
        u32 block = clusters * rr + cluster_id;
        float4 v = load_h4(ffn_mid, 8u * block + cluster_lane);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 4));
        float dd = __fdiv_rn(amax, 127.0f);
        float id = (dd != 0.0f) ? __fdiv_rn(1.0f, dd) : 0.0f;
        u32 q = (u32)(__float2int_rn(v.x * id) & 0xff)
            | ((u32)(__float2int_rn(v.y * id) & 0xff) << 8)
            | ((u32)(__float2int_rn(v.z * id) & 0xff) << 16)
            | ((u32)(__float2int_rn(v.w * id) & 0xff) << 24);
        quant_cache[cluster_lane * nblk + block] = q;
        i32 word_sum = __dp4a((i32)q, (i32)0x01010101, 0);
        word_sum += __shfl_xor_sync(FULL_MASK, word_sum, 1);
        word_sum += __shfl_xor_sync(FULL_MASK, word_sum, 2);
        word_sum += __shfl_xor_sync(FULL_MASK, word_sum, 4);
        if (cluster_lane == 0u) {
            quant_cache[8u * nblk + block] = (u32)word_sum;
            quant_cache[9u * nblk + block] = __float_as_uint(__half2float(__float2half_rn(dd)));
        }
    }
}

__device__ __forceinline__ void ffn_down_prefill_core(
    const uint4* down_w, u32 down_fmt, const u32* quant_cache, float4* x_rows, u32 tokens
) {
    const u32 token0 = 4u * blockIdx.y;
    const u32 nt = min(4u, tokens - token0);
    quant_cache += token0 * (10u * BPR_I);
    u32 lidx = threadIdx.x;
    u32 sg_lane = lidx & 31u;
    u32 sg_id = lidx >> 5u;
    u32 total_sg = gridDim.x * NUM_SG;
    for (u32 task = blockIdx.x * NUM_SG + sg_id; task < HIDDEN / 4u; task += total_sg) {
        float4 acc[4];
        mixed_dot4_cache_b4(down_w, down_fmt, HIDDEN, INTERMEDIATE, task, sg_lane, quant_cache, acc);
        if (sg_lane == 0u) {
            #pragma unroll
            for (u32 i = 0u; i < 4u; ++i) if (i < nt) {
                float4* out = x_rows + (token0 + i) * H4 + task;
                float4 v = *out;
                *out = make_float4(v.x + acc[i].x, v.y + acc[i].y, v.z + acc[i].z, v.w + acc[i].w);
            }
        }
    }
}

//! entry seed_last_row
//! Handoff the terminal prompt row and cursor to the decode vocabulary head.
extern "C" __global__ void seed_last_row(const float4* x_rows, float4* x4, u32* pos, u32 request_last_prompt_position, u32 tokens) {
    for (u32 w = threadIdx.x; w < H4; w += blockDim.x) x4[w] = x_rows[(tokens - 1) * H4 + w];
    if (threadIdx.x == 0) pos[0] = request_last_prompt_position;
}

#include "qwen38_mmq.cuh"

// The prompt rows' decode regions.
//! entry prompt_regions
//! The prompt's decode regions (qwen38_sample.cuh): whether the adapter runs on each row, by the latest tag at or before it, and the conversation's latest tags. Grid [1].
// The rows' ids are read back from the history `embedding_prefill` wrote.
extern "C" __global__ void prompt_regions(const u32* history_ids, u32* sample_region, float* lora_prompt_on, u32 lora_think,
    u32 lora_answer, u32 lora_tool, u32 tokens, u32 request_last_prompt_position) {
    __shared__ u32 last[NUM_SG];
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, base = prompt_base(request_last_prompt_position, tokens);
    u32 before = (sample_region[2] >> 2u) <= base ? max(sample_region[0], sample_region[2]) : sample_region[0];
    __syncthreads();
    if (threadIdx.x == 0u) {
        sample_region[0] = before;
        sample_region[2] = 0u;
    }
    __syncthreads();
    for (u32 row = threadIdx.x; row - threadIdx.x < tokens; row += WG_SIZE) {
        const u32 region = row < tokens ? sample_tag_region(history_ids[base + row]) : SAMPLE_REGION_NONE;
        u32 key = 0u;
        if (region != SAMPLE_REGION_NONE) {
            key = sample_prompt_key(base + row, region);
            atomicMax(sample_region + (row < prompt_settle(tokens) ? 0u : 2u), key);
        }
        for (u32 off = 1u; off < 32u; off <<= 1u) key = max(key, __shfl_up_sync(FULL_MASK, key, off));
        if (lane == 31u) last[wid] = key;
        __syncthreads();
        key = max(key, before);
        for (u32 w = 0u; w < NUM_SG; w++) {
            if (w < wid) key = max(key, last[w]);
            before = max(before, last[w]);
        }
        if (row < tokens) lora_prompt_on[row] = (float)sample_region_value(sample_key_region(key), lora_think, lora_answer, lora_tool);
        __syncthreads();
    }
}

// The Pi adapter's A x of the prompt rows.
#define LORA_PARTS 8u
#define LORA_PROMPT_NT 8u
__device__ __forceinline__ void lora_prompt_in(const __half* a, u32 K, const u32* quant_cache, const float* on, u32* lora_prompt, float* parts, u32* ticket, u32 tokens) {
    __shared__ float slots[LORA_PARTS][LORA_PROMPT_NT * 4u][32];
    const u32 x0 = blockIdx.y * 8u * LORA_PROMPT_NT, g = (threadIdx.x & 31u) >> 2u, t = threadIdx.x & 3u;
    if (x0 >= tokens) return;
    // A 128-input entry of the cache is two units: four scales, then its words.
    lora_in<LORA_PARTS, LORA_PROMPT_NT, true>(a, K, blockIdx.x, x0, tokens, on, lora_prompt, parts, ticket, slots, [&](u32 u, u32 n, u32 (&w)[4], float (&d)[2]) {
        const u32 token = x0 + 8u * n + g;
        const u32* e = quant_cache + ((size_t)(u >> 1u) * tokens + token) * Q38Q_Y_K;
        const bool live = token < tokens;
        const uint4 v = live ? reinterpret_cast<const uint4*>(e)[1u + 4u * (u & 1u) + t] : make_uint4(0u, 0u, 0u, 0u);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
        d[0] = d[1] = live ? reinterpret_cast<const float*>(e)[2u * (u & 1u) + (t >> 1u)] : 0.0f;
    });
}
//! entry lora_qkv_prefill
//! The adapter's A x of q, k and v for every prompt row. Grid [6 rank tiles, tokens / 64, slices of K].
extern "C" __global__ void lora_qkv_prefill(const __half* lora_qkv_a, const u32* quant_cache, const float* lora_prompt_on, u32* lora_prompt,
    float* lora_prompt_parts, u32* lora_prompt_ticket, u32 tokens) {
    lora_prompt_in(lora_qkv_a, HIDDEN, quant_cache, lora_prompt_on, lora_prompt, lora_prompt_parts, lora_prompt_ticket, tokens);
}
//! entry lora_out_prefill
//! The adapter's A x of the attention output for every prompt row. Grid [2 rank tiles, tokens / 64, slices of K].
extern "C" __global__ void lora_out_prefill(const __half* lora_out_a, const u32* quant_cache, const float* lora_prompt_on, u32* lora_prompt,
    float* lora_prompt_parts, u32* lora_prompt_ticket, u32 tokens) {
    lora_prompt_in(lora_out_a, Q_WIDTH, quant_cache, lora_prompt_on, lora_prompt, lora_prompt_parts, lora_prompt_ticket, tokens);
}
//! entry lora_ffn_prefill
//! The adapter's A x of gate and up for every prompt row. Grid [4 rank tiles, tokens / 64, slices of K].
extern "C" __global__ void lora_ffn_prefill(const __half* lora_ffn_a, const u32* quant_cache, const float* lora_prompt_on, u32* lora_prompt,
    float* lora_prompt_parts, u32* lora_prompt_ticket, u32 tokens) {
    lora_prompt_in(lora_ffn_a, HIDDEN, quant_cache, lora_prompt_on, lora_prompt, lora_prompt_parts, lora_prompt_ticket, tokens);
}
//! entry lora_down_prefill
//! The adapter's A x of the down projection for every prompt row. Grid [2 rank tiles, tokens / 64, slices of K].
extern "C" __global__ void lora_down_prefill(const __half* lora_down_a, const u32* ffn_mid, const float* lora_prompt_on, u32* lora_prompt,
    float* lora_prompt_parts, u32* lora_prompt_ticket, u32 tokens) {
    lora_prompt_in(lora_down_a, INTERMEDIATE, ffn_mid, lora_prompt_on, lora_prompt, lora_prompt_parts, lora_prompt_ticket, tokens);
}

// MMQ routes' attention
struct attn_rows_gated_q8 {
    const float* q_cur;
    u32* quant_cache;
    u32 tokens;
    __device__ __forceinline__ void operator()(u32 token, u32 word, float4 v) const {
        const u32 head = word / HD4, dim = 4u * (word % HD4);
        const float* g = q_cur + (size_t)token * 2u * Q_WIDTH + head * 2u * HEAD_DIM + HEAD_DIM + dim;
        q38q_quant_word(make_float4(v.x * sigmoidf_(g[0]), v.y * sigmoidf_(g[1]), v.z * sigmoidf_(g[2]), v.w * sigmoidf_(g[3])),
                        word, tokens, token, (int*)quant_cache);
    }
};

//! entry attention_prefill_mmq
//! Causal prompt attention (MMQ routes) on tensor cores: the gated output as the O projection's Q8 activation blocks.
//! produces: quant_cache
extern "C" __global__ __launch_bounds__(FA_THREADS, 1) void attention_prefill_mmq(const float* __restrict__ q_cur,
    const __half2* __restrict__ kvq, u32* __restrict__ quant_cache, u32 max_seq, u32 tokens, u32 request_last_prompt_position,
    float* quant_result) {
    attention_prefill_fa<false>(q_cur, kvq, attn_rows_gated_q8{q_cur, quant_cache, tokens}, max_seq,
                                prompt_base(request_last_prompt_position, tokens), tokens);
    (void)quant_result;
}

//! entry attention_prefill_mmq_q8
//! Causal prompt attention (MMQ routes) on tensor cores over the q8_0 cache: the gated output as the O projection's Q8 blocks.
//! produces: quant_cache
extern "C" __global__ __launch_bounds__(FA_THREADS, 1) void attention_prefill_mmq_q8(const float* __restrict__ q_cur,
    const unsigned char* __restrict__ kvq8, u32* __restrict__ quant_cache, u32 max_seq, u32 tokens,
    u32 request_last_prompt_position, float* quant_result) {
    attention_prefill_fa<true>(q_cur, kvq8, attn_rows_gated_q8{q_cur, quant_cache, tokens}, max_seq,
                               prompt_base(request_last_prompt_position, tokens), tokens);
    (void)quant_result;
}

// DSpine context feed of the prompt.
#include "qwen38_dspine.cuh"
#define DFP_J 192

// Tiled, never streamed
template<u32 F, u32 KIND>
__device__ __forceinline__ void ds_prompt_project(const uint4* w, u32 rows, u32 K, const u32* cache, void* dst, u32 tokens, u32 first) {
    const u32 ntx = (tokens + DFP_J - 1u) / DFP_J, tile = blockIdx.x;
    const u32 global = (tile / ntx) * 64u, token0 = (tile % ntx) * DFP_J;
    if (token0 + DFP_J <= first) return;
    q38q_tile<F, DFP_J, KIND, 64>(w, rows, K, (const int*)cache, dst, rows, global, global, tokens, token0);
}

//! entry mtp_p_capture
//! DSpine taps: on the five tapped layers, every prompt row's layer input into its feature row. Grid [tokens].
extern "C" __global__ void mtp_p_capture(const float4* x_rows, float4* dflash_features, u32 layer_index) {
    const u32 tap = dspine_tap(layer_index);
    if (tap == 5u) return;
    const u32 row = blockIdx.x;
    for (u32 w = threadIdx.x; w < H4; w += WG_SIZE) dflash_features[(size_t)row * 5u * H4 + tap * H4 + w] = x_rows[(size_t)row * H4 + w];
}

//! entry mtp_p_features_quant
//! DSpine context: every prompt row's 25600 feature values into the MMQ activation cache. Grid [tokens].
//! produces: quant_cache
extern "C" __global__ void mtp_p_features_quant(const float4* dflash_features, u32* quant_cache, u32 tokens) {
    const u32 token = blockIdx.x;
    for (u32 w = threadIdx.x; w < DSPINE_FEATURES / 4u; w += WG_SIZE)
        q38q_quant_word(dflash_features[(size_t)token * (DSPINE_FEATURES / 4u) + w], w, tokens, token, (int*)quant_cache);
}

//! entry mtp_p_fc_mmq64_j192
//! DSpine context: fc (25600 -> 5120) of the prompt rows on MMQ tiles.
extern "C" __global__ void mtp_p_fc_mmq64_j192(const u32* quant_cache, const uint4* dspine_fc, float* dflash_context_hidden, u32 tokens,
                                              u32 request_last_prompt_position, u32 request_run_last_prompt_position) {
    ds_prompt_project<FMT_Q4K_AL, Q38Q_LINEAR>(dspine_fc, HIDDEN, DSPINE_FEATURES, quant_cache, dflash_context_hidden, tokens,
                                              ds_prompt_first(tokens, request_last_prompt_position, request_run_last_prompt_position));
}

//! entry mtp_p_context_norm
//! DSpine context: the encoder output norm of every prompt row into the MMQ activation cache. Grid [tokens].
//! produces: quant_cache
extern "C" __global__ void mtp_p_context_norm(const float4* dflash_context_hidden, const float4* dspine_enc_output_norm,
                                              u32* quant_cache, u32 tokens) {
    __shared__ float scratch[NUM_SG];
    const u32 token = blockIdx.x;
    q38_write_norm_quant<HIDDEN>(dflash_context_hidden + (size_t)token * H4, dspine_enc_output_norm, quant_cache, tokens, token, scratch);
}

//! entry mtp_p_k_mmq64_j192
//! DSpine context: one draft layer's K of the prompt rows on MMQ tiles.
extern "C" __global__ void mtp_p_k_mmq64_j192(const u32* quant_cache, const uint4* dspine_attn_k, float* dflash_context_k, u32 tokens,
                                              u32 request_last_prompt_position, u32 request_run_last_prompt_position) {
    ds_prompt_project<FMT_Q4K_AL, Q38Q_LINEAR>(dspine_attn_k, DSPINE_KV_WIDTH, HIDDEN, quant_cache, dflash_context_k, tokens,
                                              ds_prompt_first(tokens, request_last_prompt_position, request_run_last_prompt_position));
}

//! entry mtp_p_v_mmq64_j192
//! DSpine context: one draft layer's V of the prompt rows on MMQ tiles, Q4_K or (a DSPINE_Q6K_LAYERS layer) Q6_K.
extern "C" __global__ void mtp_p_v_mmq64_j192(const u32* quant_cache, const uint4* dspine_attn_v, float* dflash_context_v, u32 tokens,
                                              u32 request_last_prompt_position, u32 request_run_last_prompt_position,
                                              u32 layer_index) {
    const u32 first = ds_prompt_first(tokens, request_last_prompt_position, request_run_last_prompt_position);
    if (dspine_q6k_layer(layer_index))
        ds_prompt_project<FMT_Q6K, Q38Q_LINEAR>(dspine_attn_v, DSPINE_KV_WIDTH, HIDDEN, quant_cache, dflash_context_v, tokens, first);
    else
        ds_prompt_project<FMT_Q4K_AL, Q38Q_LINEAR>(dspine_attn_v, DSPINE_KV_WIDTH, HIDDEN, quant_cache, dflash_context_v, tokens, first);
}

//! entry mtp_p_commit
//! DSpine context: the K norm + RoPE and K/V of the prompt rows the ring keeps -- the run's last 8,192 -- into dspine_ring at their slots. Grid [8 heads, tokens], 128 threads.
extern "C" __global__ void mtp_p_commit(const float* dflash_context_k, const float* dflash_context_v,
                                        const float* dspine_attn_k_norm, __half* dspine_ring, u32 max_seq, u32 tokens,
                                        u32 request_last_prompt_position, u32 request_run_last_prompt_position,
                                        u32 layer_index) {
    __shared__ float sg[4u + DSPINE_HEAD_DIM];
    const u32 head = blockIdx.x, row = blockIdx.y, position = prompt_base(request_last_prompt_position, tokens) + row;
    if (row >= tokens || position >= max_seq) return;
    if (row < ds_prompt_first(tokens, request_last_prompt_position, request_run_last_prompt_position)) return;
    __half* cache = dspine_ring + (size_t)layer_index * 2u * DSPINE_RING_PLANE;
    ds_context_commit_head(dflash_context_k + (size_t)row * DSPINE_KV_WIDTH + head * DSPINE_HEAD_DIM,
                           dflash_context_v + (size_t)row * DSPINE_KV_WIDTH + head * DSPINE_HEAD_DIM, dspine_attn_k_norm, cache, head,
                           position, sg);
}

// Recurrent state: replaying a verification step.
//! entry mtp_p_gdn_replay
//! Prompt: the pending rows that lead up to this prompt replayed onto the committed base state and conv window. Grid [48 value heads].
extern "C" __global__ void mtp_p_gdn_replay(float4* __restrict__ gdn_state, float* __restrict__ conv_state, const u32* __restrict__ mtp_slot,
                                            u32 tokens, u32 request_last_prompt_position) {
    const Pend slot = pend_load(mtp_slot);
    if (pend_count(slot) == 0u || mtp_slot[3] + pend_count(slot) != prompt_base(request_last_prompt_position, tokens)) return;
    const u32 h = blockIdx.x, lane = threadIdx.x & 31u, wid = threadIdx.x >> 5u, cols4 = GDN_HDIM / 4u, head_words = h * GDN_HDIM * cols4;
    const float4* pend = gdn_pending(gdn_state, h);
    for (u32 r0 = wid; r0 < GDN_HDIM; r0 += 4u * NUM_SG) {
        float4 n[4];
        #pragma unroll
        for (u32 i = 0u; i < 4u; i += 1u) n[i] = gdn_state[head_words + (r0 + i * NUM_SG) * cols4 + lane];
        gdn_replay_rows(n, pend, slot, r0, lane);
        #pragma unroll
        for (u32 i = 0u; i < 4u; i += 1u) gdn_state[head_words + (r0 + i * NUM_SG) * cols4 + lane] = n[i];
    }
    const float* cp = conv_pending(conv_state);
    for (u32 c = h * WG_SIZE + threadIdx.x; c < CONV_DIM; c += gridDim.x * WG_SIZE) {
        const float t0 = conv_base_tap(c, slot, 0u, conv_state, cp), t1 = conv_base_tap(c, slot, 1u, conv_state, cp),
                    t2 = conv_base_tap(c, slot, 2u, conv_state, cp);
        conv_state[c * 3u] = t0;
        conv_state[c * 3u + 1u] = t1;
        conv_state[c * 3u + 2u] = t2;
    }
}

//! entry mtp_p_gdn_settle
//! Prompt: every layer has its base and its tail; name the tail's rows and the base's position.
extern "C" __global__ void mtp_p_gdn_settle(u32* __restrict__ mtp_slot, u32 tokens, u32 request_last_prompt_position) {
    if (threadIdx.x != 0u) return;
    const u32 base = prompt_base(request_last_prompt_position, tokens), settle = prompt_settle(tokens);
    pend_store(mtp_slot, tokens - settle, pend_in_order(0u).path);
    mtp_slot[3] = base + settle;
}
