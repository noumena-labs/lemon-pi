// The launches that read the streams into a block's input (mixer.cuh `hc_up`), the embedding and the n-gram memory.
#include "mixer.cuh"
#include "embed.cuh"
#include "kv.cuh"
#include "tree.cuh"
#define PLE_RING 32u

extern "C" __global__ void hc_up_attn(const u32* __restrict__ verify_rows, const i64* __restrict__ attn_lo, const i64* __restrict__ attn_ss, const float* __restrict__ res,
                                      const float* __restrict__ hc_attn_norm, const u8* __restrict__ hc_attn_up, float* __restrict__ mix,
                                      float* __restrict__ hc_gains, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                      i64* __restrict__ router_sum, u32* __restrict__ mid_amax, u32* __restrict__ ffn_amax, u8* __restrict__ attn_q8,
                                      u32* __restrict__ attn_amax, u32* __restrict__ ffn_ticket, const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, const u32* __restrict__ tree_path,
                                      u8* __restrict__ kv_k, u8* __restrict__ kv_v, float* __restrict__ kv_d, float* __restrict__ idx_raw) {
    // A position's keys (two heads of eight 32-byte runs), values (512 bytes apart), steps and raw indexer keys (kv.cuh).
    tree_moves(cursor, gdn_prev, tree_path, 128u + 512u + 4u + IDX_DIM, [&](u32 e, u32 from, u32 to) {
        const u32 fb = from >> 2, fn = from & 3u, tb = to >> 2, tn = to & 3u;
        if (e < 128u) {
            const u32 kv = e >> 6, o = ((e >> 3) & 7u) * 128u + (e & 7u) * 4u;
            *reinterpret_cast<u32*>(kv_k + kv_at(tb, kv) + o + tn * 32u) = *reinterpret_cast<const u32*>(kv_k + kv_at(fb, kv) + o + fn * 32u);
        } else if (e < 640u) {
            const u32 kv = (e - 128u) >> 8, d = (e - 128u) & 255u;
            kv_v[kv_at(tb, kv) + kv_v_byte(d, tn)] = kv_v[kv_at(fb, kv) + kv_v_byte(d, fn)];
        } else if (e < 644u) {
            const u32 kv = (e - 640u) >> 1, w = e & 1u;
            kv_d[kv_step(tb, kv) + 2u * tn + w] = kv_d[kv_step(fb, kv) + 2u * fn + w];
        } else idx_raw[(to % RING) * IDX_DIM + e - 644u] = idx_raw[(from % RING) * IDX_DIM + e - 644u];
    });
    clear_for_attn(ffn_lo, ffn_ss, router_sum, mid_amax, ffn_amax);
    __shared__ UpShared<Tile8> sh;
    hc_up<UP_PLAIN, Tile8>(sh, verify_rows[0], attn_lo, attn_ss, res, hc_attn_norm, hc_attn_up, nullptr, mix, attn_amax, hc_gains, nullptr);
    mix_tail(verify_rows[0], mix, attn_amax, reinterpret_cast<MixQ8*>(attn_q8), ffn_ticket);
}
static_assert(sizeof(MixQ8) <= ROWS * 2304u, "planes.cuh attn_q8");
// An entry a format of attn_qkv_gate, whose tiles the tail prefetches.
template<class W> __device__ __forceinline__ void hc_up_gdn_body(const u32* __restrict__ verify_rows, const i64* __restrict__ attn_lo, const i64* __restrict__ attn_ss, const float* __restrict__ res,
                                     const float* __restrict__ hc_attn_norm, const u8* __restrict__ hc_attn_up, const u8* __restrict__ ssm_beta_alpha,
                                     float* __restrict__ mix, u32* __restrict__ attn_amax, float* __restrict__ hc_gains, i64* __restrict__ ba_sum,
                                     i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss, i64* __restrict__ router_sum, u32* __restrict__ mid_amax,
                                     u32* __restrict__ ffn_amax, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                     const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, const u32* __restrict__ tree_path,
                                     float* __restrict__ gdn_conv, float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                     const u8* __restrict__ attn_qkv_gate) {
    // gdn.cu's ring by position.
    tree_moves(cursor, gdn_prev, tree_path, 8192u + 2048u + 4096u + 32u, [&](u32 e, u32 from, u32 to) {
        from %= RING; to %= RING;
        if (e < 8192u) gdn_conv[to * 8192u + e] = gdn_conv[from * 8192u + e];
        else if (e < 10240u) gdn_k[to * 2048u + e - 8192u] = gdn_k[from * 2048u + e - 8192u];
        else if (e < 14336u) gdn_d[to * 4096u + e - 10240u] = gdn_d[from * 4096u + e - 10240u];
        else gdn_l[to * 32u + e - 14336u] = gdn_l[from * 32u + e - 14336u];
    });
    clear_for_attn(ffn_lo, ffn_ss, router_sum, mid_amax, ffn_amax);
    __shared__ UpShared<Tile8> sh;
    hc_up<UP_GDN, Tile8>(sh, verify_rows[0], attn_lo, attn_ss, res, hc_attn_norm, hc_attn_up, ssm_beta_alpha, mix, attn_amax, hc_gains, ba_sum);
    constexpr u32 LINES = (W::BYTES + 127u) / 128u;
    for (u32 i = blockIdx.x * blockDim.x + threadIdx.x; i < LINES * 768u; i += gridDim.x * blockDim.x)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(attn_qkv_gate + (size_t)(i / LINES) * 8u * W::BYTES + (i % LINES) * 128u));
    mix_tail(verify_rows[0], mix, attn_amax, reinterpret_cast<MixQ8*>(mix_q8), ffn_ticket);
}
extern "C" __global__ void hc_up_gdn_q4k(const u32* __restrict__ verify_rows, const i64* __restrict__ attn_lo, const i64* __restrict__ attn_ss, const float* __restrict__ res,
                                     const float* __restrict__ hc_attn_norm, const u8* __restrict__ hc_attn_up, const u8* __restrict__ ssm_beta_alpha,
                                     float* __restrict__ mix, u32* __restrict__ attn_amax, float* __restrict__ hc_gains, i64* __restrict__ ba_sum,
                                     i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss, i64* __restrict__ router_sum, u32* __restrict__ mid_amax,
                                     u32* __restrict__ ffn_amax, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                     const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, const u32* __restrict__ tree_path,
                                     float* __restrict__ gdn_conv, float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                     const u8* __restrict__ attn_qkv_gate) {
    hc_up_gdn_body<TileK<0u>>(verify_rows, attn_lo, attn_ss, res, hc_attn_norm, hc_attn_up, ssm_beta_alpha, mix, attn_amax, hc_gains, ba_sum, ffn_lo, ffn_ss, router_sum, mid_amax, ffn_amax, mix_q8, ffn_ticket, cursor, gdn_prev, tree_path, gdn_conv, gdn_k, gdn_d, gdn_l, attn_qkv_gate);
}
extern "C" __global__ void hc_up_gdn_q5k(const u32* __restrict__ verify_rows, const i64* __restrict__ attn_lo, const i64* __restrict__ attn_ss, const float* __restrict__ res,
                                     const float* __restrict__ hc_attn_norm, const u8* __restrict__ hc_attn_up, const u8* __restrict__ ssm_beta_alpha,
                                     float* __restrict__ mix, u32* __restrict__ attn_amax, float* __restrict__ hc_gains, i64* __restrict__ ba_sum,
                                     i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss, i64* __restrict__ router_sum, u32* __restrict__ mid_amax,
                                     u32* __restrict__ ffn_amax, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                     const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, const u32* __restrict__ tree_path,
                                     float* __restrict__ gdn_conv, float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                     const u8* __restrict__ attn_qkv_gate) {
    hc_up_gdn_body<TileK<1u>>(verify_rows, attn_lo, attn_ss, res, hc_attn_norm, hc_attn_up, ssm_beta_alpha, mix, attn_amax, hc_gains, ba_sum, ffn_lo, ffn_ss, router_sum, mid_amax, ffn_amax, mix_q8, ffn_ticket, cursor, gdn_prev, tree_path, gdn_conv, gdn_k, gdn_d, gdn_l, attn_qkv_gate);
}
extern "C" __global__ void hc_up_gdn_iq4xs(const u32* __restrict__ verify_rows, const i64* __restrict__ attn_lo, const i64* __restrict__ attn_ss, const float* __restrict__ res,
                                     const float* __restrict__ hc_attn_norm, const u8* __restrict__ hc_attn_up, const u8* __restrict__ ssm_beta_alpha,
                                     float* __restrict__ mix, u32* __restrict__ attn_amax, float* __restrict__ hc_gains, i64* __restrict__ ba_sum,
                                     i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss, i64* __restrict__ router_sum, u32* __restrict__ mid_amax,
                                     u32* __restrict__ ffn_amax, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                     const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, const u32* __restrict__ tree_path,
                                     float* __restrict__ gdn_conv, float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                     const u8* __restrict__ attn_qkv_gate) {
    hc_up_gdn_body<TileI4>(verify_rows, attn_lo, attn_ss, res, hc_attn_norm, hc_attn_up, ssm_beta_alpha, mix, attn_amax, hc_gains, ba_sum, ffn_lo, ffn_ss, router_sum, mid_amax, ffn_amax, mix_q8, ffn_ticket, cursor, gdn_prev, tree_path, gdn_conv, gdn_k, gdn_d, gdn_l, attn_qkv_gate);
}
extern "C" __global__ void hc_up_head(const u32* __restrict__ verify_rows, const i64* __restrict__ attn_lo, const i64* __restrict__ attn_ss, const float* __restrict__ res,
                                      const float* __restrict__ output_hc_norm, const u8* __restrict__ output_hc_up, float* __restrict__ mix,
                                      u32* __restrict__ attn_amax) {
    __shared__ UpShared<TileBF> sh;  // the checkpoint's output_hc_up is BF16
    hc_up<UP_PLAIN, TileBF>(sh, verify_rows[0], attn_lo, attn_ss, res, output_hc_norm, output_hc_up, nullptr, mix, attn_amax, nullptr, nullptr);
}

// The embedding of every row (BF16, the checkpoint's token_embd) into the four streams, and the first mixer's columns.
extern "C" __global__ void embed(const u32* __restrict__ verify_rows, const u32* __restrict__ row_tok, const u32* __restrict__ seq_tok, const u32* __restrict__ cursor, const u8* __restrict__ token_embd,
                                 u32* __restrict__ ple_idx, float* __restrict__ res, const float* __restrict__ first_hc_norm,
                                 const u8* __restrict__ first_hc_down, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss,
                                 u32* __restrict__ attn_amax, i64* __restrict__ ple_sums,
                                 i64* __restrict__ ple_ss, const u32* __restrict__ gdn_prev, const u32* __restrict__ tree_path,
                                 const u32* __restrict__ tree, float* __restrict__ ple_hist) {
    tree_moves(cursor, gdn_prev, tree_path, STREAMS * HIDDEN, [&](u32 e, u32 from, u32 to) {
        ple_hist[(size_t)(to % PLE_RING) * (STREAMS * HIDDEN) + e] = ple_hist[(size_t)(from % PLE_RING) * (STREAMS * HIDDEN) + e];
    });
    grid_zero(attn_amax, ROWS * 8u);
    grid_zero(ple_sums, ROWS * 16u);
    grid_zero(ple_ss, ROWS * STREAMS);
    __shared__ float out[ROWS * HIDDEN_BLOCK];
    __shared__ HcStage<ROWS> st;
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, hb = blockIdx.x;
    if (hb >= HIDDEN_BLOCKS) {  // 16 table rows
        if (lane) return;
        const u32 r = hb - HIDDEN_BLOCKS, head = wid;
        u64 ctx[3];
        // embed.cuh ple_ids along the row's path: its own id and the two before it, from an EOS or the start back all EOS.
        ctx[0] = row_tok[r];
        bool cut = false;
        const u32 at = cursor[0] + tree_depth(tree, r);
        #pragma unroll
        for (u32 back = 1u; back < 3u; back++) {
            cut = cut || at < back;
            const u32 u = tree_back(tree, r, back), id = cut ? PLE_TOKEN_EOS : u < ROWS ? row_tok[u] : seq_tok[at - back];
            cut = cut || id == PLE_TOKEN_EOS;
            ctx[back] = id;
        }
        const u64 two = ctx[0] * PLE_MULT[0] ^ ctx[1] * PLE_MULT[1], three = two ^ ctx[2] * PLE_MULT[2];
        ple_idx[r * 16u + head] = (u32)(two % PLE_SIZE[head]) + PLE_OFFSET[head];  // < 2^28 rows
        ple_idx[r * 16u + head + 8u] = (u32)(three % PLE_SIZE[head + 8u]) + PLE_OFFSET[head + 8u];
        return;
    }
    HcAhead<ROWS, 8u> ahead;
    ahead.load(0u, hb, nullptr, nullptr, first_hc_norm, first_hc_down, verify_rows[0]);
    for (u32 r = wid; r < verify_rows[0]; r += 8u) out[r * HIDDEN_BLOCK + lane] = bf16f(reinterpret_cast<const unsigned short*>(token_embd)[(size_t)row_tok[r] * HIDDEN + hb * HIDDEN_BLOCK + lane]);
    __syncthreads();
    hc_write<ROWS, 8u, true>(OutRows{out}, 0u, hb, res, attn_lo, attn_ss, st, ahead, verify_rows[0]);
}

// The n-gram memory, layer 1, before its mixer.

// The n-gram rows `embed` named, into `ple_rows`: a word a thread, grid 17 (ROWS * 16 rows of 34 words).
extern "C" __global__ void ple_copy(const u32* __restrict__ ple_idx, const u8* __restrict__ ngram_embd, u8* __restrict__ ple_rows) {
    const u32 w = blockIdx.x * blockDim.x + threadIdx.x, i = w / (NGRAM_ROW / 4u);
    if (i >= ROWS * 16u || ple_idx[i] == ~0u) return;
    reinterpret_cast<u32*>(ple_rows)[w] = reinterpret_cast<const u32*>(ngram_embd + (size_t)ple_idx[i] * NGRAM_ROW)[w % (NGRAM_ROW / 4u)];
}

// Grid 80, 256 threads: a warp a 16-row tile of `ple_key` (4 streams x 2048) then `ple_value` (2048), BF16 by BF16.
#define PLE_AHEAD 4u
extern "C" __global__ void ple_in(const u8* __restrict__ ple_rows, const u8* __restrict__ ple_kv, const float* __restrict__ ple_norm_key,
                                  const float* __restrict__ ple_norm_query, const float* __restrict__ res, float* __restrict__ ple_value,
                                  i64* __restrict__ ple_sums) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, tile = blockIdx.x * 8u + (threadIdx.x >> 5);
    const uint4* w = reinterpret_cast<const uint4*>(ple_kv + (size_t)tile * 65536u) + lane;
    const u8* m = ple_rows + (size_t)(g < ROWS ? g : 0u) * (16u * NGRAM_ROW);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (u32 i = 0u; i < 128u; i += PLE_AHEAD) {
        uint4 a[PLE_AHEAD];
        uint2 b[PLE_AHEAD];
        #pragma unroll
        for (u32 j = 0u; j < PLE_AHEAD; j++) { a[j] = __ldcs(w + (i + j) * 32u); b[j] = make_uint2(ngram_pair(m, 16u * (i + j) + 2u * t), ngram_pair(m, 16u * (i + j) + 2u * t + 8u)); }
        #pragma unroll
        for (u32 j = 0u; j < PLE_AHEAD; j++) mma_16<true>(acc, a[j], g < ROWS ? b[j] : make_uint2(0u, 0u));
    }
    const bool key = tile < 512u;
    const u32 s = (tile >> 7) & 3u, h = (tile & 127u) * 16u + g;
    #pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        const u32 r = 2u * t + i;
        float sq = 0.0f, kr = 0.0f;
        if (r < ROWS) {
            sq = acc[i] * acc[i] + acc[2u + i] * acc[2u + i];
            if (key) {
                const float* q = res + (size_t)(r * STREAMS + s) * HIDDEN;
                kr = acc[i] * ple_norm_key[s * HIDDEN + h] * ple_norm_query[s * HIDDEN + h] * q[h]
                     + acc[2u + i] * ple_norm_key[s * HIDDEN + h + 8u] * ple_norm_query[s * HIDDEN + h + 8u] * q[h + 8u];
            } else {
                ple_value[(size_t)r * HIDDEN + h] = acc[i];
                ple_value[(size_t)r * HIDDEN + h + 8u] = acc[2u + i];
            }
        }
        #pragma unroll
        for (u32 x = 4u; x < 32u; x <<= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, x); kr += __shfl_xor_sync(0xffffffffu, kr, x); }
        if (g == 0u && r < ROWS) {  // a row: [4 streams] key^2, [4] key . residual, value^2
            fix_add(ple_sums + r * 16u + (key ? s : 8u), sq, FIX_PLE);
            if (key) fix_add(ple_sums + r * 16u + 4u + s, kr, FIX_PLE);
        }
    }
}
// Grid HIDDEN_BLOCKS, 256 threads.
extern "C" __global__ void ple_out(const u32* __restrict__ verify_rows, const float* __restrict__ ple_value, const i64* __restrict__ ple_sums, const i64* __restrict__ ple_ss,
                                   const float* __restrict__ ple_norm_conv, const unsigned short* __restrict__ ple_conv1d, const u32* __restrict__ cursor,
                                   float* __restrict__ ple_hist, float* __restrict__ res, const float* __restrict__ hc_next_norm,
                                   const u8* __restrict__ hc_next_down, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, const u32* __restrict__ tree) {
    __shared__ HcStage<ROWS> st;
    __shared__ float gate[ROWS][STREAMS], conv_in[ROWS][STREAMS];
    const u32 th = threadIdx.x, hb = blockIdx.x, p0 = cursor[0];
    HcAhead<ROWS, 8u> ahead;
    ahead.load(0u, hb, nullptr, res, hc_next_norm, hc_next_down, verify_rows[0]);
    if (th < ROWS * STREAMS) {
        const u32 r = th / STREAMS, s = th % STREAMS;
        const i64* q = ple_sums + r * 16u;
        const float rk = rsqrtf(fix_get(q[s], FIX_PLE) * (1.0f / HIDDEN) + RMS_EPS), rq = rsqrtf(fix_get(ple_ss[th], FIX_SQ) * (1.0f / HIDDEN) + RMS_EPS);
        const float v = fix_get(q[4u + s], FIX_PLE) * rk * rq * 0.022097086912079608f;  // / sqrt(2048)
        const float z = sigmoidf(copysignf(sqrtf(fmaxf(fabsf(v), 1e-6f)), v) * (v != 0.0f ? 1.0f : 0.0f));
        gate[r][s] = z;
        conv_in[r][s] = z * rsqrtf(z * z * fix_get(q[8u], FIX_PLE) * (1.0f / HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    const auto out = [&](u32 r, u32 s, u32 i) {
        const u32 h = hb * HIDDEN_BLOCK + i, ch = s * HIDDEN + h;
        const float v = ple_value[(size_t)r * HIDDEN + h], n = ple_norm_conv[ch];
        float x = v * n * conv_in[r][s], y = x * bf16f(ple_conv1d[ch * 4u + 3u]);
        ple_hist[(size_t)((p0 + r) % PLE_RING) * (STREAMS * HIDDEN) + ch] = x;
        #pragma unroll
        for (u32 k = 1u; k < 4u; k++) {  // 3 k positions back on the row's path
            const u32 back = 3u * k, at = p0 + tree_depth(tree, r), a = tree_back(tree, r, back);
            if (at < back) continue;
            const float u = a < ROWS ? ple_value[(size_t)a * HIDDEN + h] * n * conv_in[a][s]
                                     : ple_hist[(size_t)((at - back) % PLE_RING) * (STREAMS * HIDDEN) + ch];
            y += u * bf16f(ple_conv1d[ch * 4u + 3u - k]);
        }
        return v * gate[r][s] + silu(y);
    };
    hc_write<ROWS, 8u, true>(out, 0u, hb, res, attn_lo, attn_ss, st, ahead, verify_rows[0]);
}
