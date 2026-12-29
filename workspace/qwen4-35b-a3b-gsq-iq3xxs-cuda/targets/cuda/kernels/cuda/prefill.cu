// Prefill, what every block shares.
#include "prefill.cuh"
#include "rope.cuh"
#include "embed.cuh"

// What a launch overwrites, whatever its buffers held: the planes no other launch still needs then share storage.
//! entry pf_first_down
//! The first mixer's reading half.
//! produces: plo, psq
//! entry pf_next_down
//! The mixer's reading half after the n-gram memory.
//! produces: plo, psq
//! entry pf_lo
//! The mixers' low rank, whole.
//! produces: pirms, lq, ld, pgain
//! entry pf_up_attn
//! The mixer's writing half before a layer's mixer.
//! produces: pmix
//! entry pf_up_ffn
//! The mixer's writing half before a layer's FFN.
//! produces: pmix
//! entry pf_mix_gdn
//! The mix quantized; a gated-delta-net layer's beta and alpha.
//! produces: xq, xs, xd, pba
//! entry pf_mix_ffn
//! The mix quantized for the experts and the shared one; the router.
//! produces: xq, xs, xd, xr, fq, fd, prt
//! entry pf_attn_qkv_gate_q4k
//! A gated-delta-net layer's projections.
//! produces: y
//! entry pf_attn_qkv_gate_q5k
//! A gated-delta-net layer's projections.
//! produces: y
//! entry pf_attn_qkv_gate_iq4xs
//! A gated-delta-net layer's projections.
//! produces: y
//! entry pf_ssm_out_q4k
//! A gated-delta-net layer's output projection.
//! produces: y
//! entry pf_ssm_out_q5k
//! A gated-delta-net layer's output projection.
//! produces: y
//! entry pf_ssm_out_q6k
//! A gated-delta-net layer's output projection.
//! produces: y
//! entry pf_ssm_out_iq4xs
//! A gated-delta-net layer's output projection.
//! produces: y
//! entry pf_attn_qkv_q4k
//! An attention layer's queries and gates (pf_attn_kv adds the keys and values).
//! produces: y
//! entry pf_attn_qkv_q5k
//! An attention layer's queries and gates (pf_attn_kv adds the keys and values).
//! produces: y
//! entry pf_attn_qkv_iq4xs
//! An attention layer's queries and gates (pf_attn_kv adds the keys and values).
//! produces: y
//! entry pf_attn_output_q4k
//! An attention layer's output projection.
//! produces: y
//! entry pf_attn_output_q5k
//! An attention layer's output projection.
//! produces: y
//! entry pf_attn_output_q6k
//! An attention layer's output projection.
//! produces: y
//! entry pf_res
//! A layer's output into the residual, and the next mixer's reading half.
//! produces: plo, psq

// A row a CTA, 512 threads, four values a thread: the four streams start as the embedding.
//! entry pf_embed
//! A chunk of the prompt: its ids, positions and rotations, and the embeddings into the four streams.
//! produces: pres, pirms, prope, pdc
//! extent: 1..4096
extern "C" __global__ void pf_embed(const u32* __restrict__ prompt_ids, u32 tokens, u32 request_prompt_offset, u32 request_last_prompt_position,
                                    const u8* __restrict__ token_embd, const uint4* __restrict__ prompt_images, const half* __restrict__ image_rows, u32* __restrict__ seq_tok, u32* __restrict__ rows,
                                    u32* __restrict__ cursor, u32* __restrict__ rope_shift, half* __restrict__ pres, float* __restrict__ pirms,
                                    float2* __restrict__ prope, float* __restrict__ pdc) {
    __shared__ float part[16];
    const u32 th = threadIdx.x, lane = th & 31u, r = blockIdx.x, base = request_last_prompt_position + 1u - tokens;
    if (th < 32u && r < tokens + 3u && base + r >= 3u) {
        float2 a;
        rope_cs(Place(prompt_images, base + r - 3u).coordinate(th), th, a.x, a.y);
        prope[r * 32u + th] = a;
    }
    if (th == 0u && r == 0u) { rows[0] = tokens; cursor[0] = base; rope_shift[0] = Place(prompt_images, base + tokens).shift; }
    if (th == 0u && r < tokens) seq_tok[base + r] = prompt_ids[request_prompt_offset + r];
    if (r >= tokens) return;
    reinterpret_cast<float4*>(pdc)[r * 512u + th] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint2 e = reinterpret_cast<const uint2*>(token_embd)[(size_t)prompt_ids[request_prompt_offset + r] * (HIDDEN / 4u) + th];  // BF16
    float4 v = make_float4(__uint_as_float(e.x << 16), __uint_as_float(e.x & 0xffff0000u), __uint_as_float(e.y << 16), __uint_as_float(e.y & 0xffff0000u));
    const u32 image = Place(prompt_images, base + r).row;
    if (image != 0xffffffffu) {
        const half* y = image_rows + (size_t)image * HIDDEN + 4u * th;
        v = make_float4(half_at(y, 0u), half_at(y, 1u), half_at(y, 2u), half_at(y, 3u));
    }
    #pragma unroll
    for (u32 s = 0u; s < STREAMS; s++) put_half4(pres + (((size_t)(th >> 3) * STREAMS + s) * PT + r) * 32u + 4u * (th & 7u), v);
    const float sq = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if (lane == 0u) part[th >> 5] = sq;
    __syncthreads();
    if (th >= STREAMS) return;
    float a = 0.0f;
    #pragma unroll
    for (u32 i = 0u; i < 16u; i++) a += part[i];
    pirms[r * STREAMS + th] = inv_rms(a);
}

// The mixer's reading half alone, where no block's output precedes it.
extern "C" __global__ void pf_first_down(const u32* __restrict__ rows, const float* __restrict__ first_hc_norm, const u8* __restrict__ first_hc_down, half* __restrict__ pres, float* __restrict__ plo, float* __restrict__ psq) {
    extern __shared__ __align__(16) u8 res_shared[];
    if (blockIdx.x / res_parts(rows[0]) * RROWS < rows[0]) res_down<false>(*reinterpret_cast<ResStage*>(res_shared), NoOut{}, res_row(rows[0]), rows, nullptr, first_hc_norm, first_hc_down, pres, plo, psq);
}
extern "C" __global__ void pf_next_down(const u32* __restrict__ rows, const float* __restrict__ hc_next_norm, const u8* __restrict__ hc_next_down, half* __restrict__ pres, float* __restrict__ plo, float* __restrict__ psq) {
    extern __shared__ __align__(16) u8 res_shared[];
    if (blockIdx.x / res_parts(rows[0]) * RROWS < rows[0]) res_down<false>(*reinterpret_cast<ResStage*>(res_shared), NoOut{}, res_row(rows[0]), rows, nullptr, hc_next_norm, hc_next_down, pres, plo, psq);
}
// Grid ceil(rows / 8), 256 threads.
extern "C" __global__ void pf_lo(const float* __restrict__ plo, const float* __restrict__ psq, const u32* __restrict__ rows, float* __restrict__ pirms, u8* __restrict__ lq,
                                 float* __restrict__ ld, float* __restrict__ pgain) { res_lo(plo, psq, rows, pirms, lq, ld, pgain); }
// Grid 128 bands, 128 threads.
extern "C" __global__ void pf_up_attn(const u8* __restrict__ lq, const float* __restrict__ ld, const half* __restrict__ pres, const float* __restrict__ pirms,
                                       const u32* __restrict__ rows, const float* __restrict__ hc_attn_norm, const u8* __restrict__ hc_attn_up, half* __restrict__ pmix) {
    up_kernel<Tile8>(lq, ld, pres, pirms, rows, hc_attn_norm, hc_attn_up, pmix);
}
extern "C" __global__ void pf_up_ffn(const u8* __restrict__ lq, const float* __restrict__ ld, const half* __restrict__ pres, const float* __restrict__ pirms,
                                       const u32* __restrict__ rows, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_up, half* __restrict__ pmix) {
    up_kernel<Tile8>(lq, ld, pres, pirms, rows, hc_ffn_norm, hc_ffn_up, pmix);
}

// GDN: beta and alpha, 64 BF16 rows by the mix as BF16: pba [PT][64].
extern "C" __global__ void pf_mix_gdn(const half* __restrict__ pmix, const u32* __restrict__ rows, const u8* __restrict__ ssm_beta_alpha, u8* __restrict__ xq, half* __restrict__ xs,
                                      float* __restrict__ xd, float* __restrict__ pba) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, n_rows = rows[0];
    u32 unit;
    if (mix_q8(pmix, n_rows, xq, xs, xd, unit)) return;
    const u32 tile = unit & 3u, row0 = (unit >> 2) * 32u, hb0 = (threadIdx.x >> 5) * (HIDDEN_BLOCKS / 4u), hb1 = hb0 + HIDDEN_BLOCKS / 4u;
    if (row0 >= n_rows) return;
    constexpr u32 N = 4u;
    float c[N][4];
    #pragma unroll
    for (u32 n = 0u; n < N; n++) { c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f; }
    // A half pair of the mix as a BF16 pair.
    const auto bf = [](u32 x) { return bf16(lo16(x)) | (bf16(hi16(x)) << 16); };
    #pragma unroll 1
    for (u32 hb = hb0; hb < hb1; hb++) {
        const uint4* p = reinterpret_cast<const uint4*>(ssm_beta_alpha + (hb * 4u + tile) * 1024u) + lane;
        const uint4 a0 = __ldcs(p), a1 = __ldcs(p + 32u);
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            const u32* m = reinterpret_cast<const u32*>(pmix + (size_t)(row0 + 8u * n + g) * HIDDEN + hb * 32u) + t;  // pairs t, t + 4, t + 8, t + 12
            mma_16<true>(c[n], a0, make_uint2(bf(m[0]), bf(m[4])));
            mma_16<true>(c[n], a1, make_uint2(bf(m[8]), bf(m[12])));
        }
    }
    if (add_parts<N>(c)) put_band(c, pba + (size_t)row0 * 64u + tile * 16u, 64u);
}
// FFN: the router : prt [PT][272], output 256 the gate's.
extern "C" __global__ void pf_mix_ffn(const half* __restrict__ pmix, const u32* __restrict__ rows, const unsigned short* __restrict__ ffn_router, u8* __restrict__ xq, half* __restrict__ xs,
                                      float* __restrict__ xd, u8* __restrict__ xr, u8* __restrict__ fq, float* __restrict__ fd, float* __restrict__ prt) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, n_rows = rows[0];
    u32 unit;
    if (mix_q8(pmix, n_rows, xq, xs, xd, unit, xr, fq, fd)) return;
    const u32 tile = unit % 17u, row0 = unit / 17u * 64u, hb0 = (threadIdx.x >> 5) * (HIDDEN_BLOCKS / 4u), hb1 = hb0 + HIDDEN_BLOCKS / 4u;
    if (row0 >= n_rows) return;
    constexpr u32 N = 8u;
    float c[N][4];
    #pragma unroll
    for (u32 n = 0u; n < N; n++) { c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f; }
    // Values 8 t .. 8 t + 7 of hidden block hb for outputs g, g + 8 of the tile.
    const auto load = [&](u32 hb, float4 (&w)[4]) {
        const unsigned short* p = ffn_router + (size_t)hb * (EXPERTS + 1u) * HIDDEN_BLOCK;
        if (tile < 16u) {
            const uint2* q = reinterpret_cast<const uint2*>(p) + 2u * t * EXPERTS + tile * 16u + g;
            w[0] = bf16x4(__ldcs(q)); w[1] = bf16x4(__ldcs(q + EXPERTS)); w[2] = bf16x4(__ldcs(q + 8u)); w[3] = bf16x4(__ldcs(q + EXPERTS + 8u));
        } else {
            const uint2* q = reinterpret_cast<const uint2*>(p + EXPERTS * HIDDEN_BLOCK) + 2u * t;
            w[0] = g ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : bf16x4(__ldcs(q)); w[1] = g ? make_float4(0.0f, 0.0f, 0.0f, 0.0f) : bf16x4(__ldcs(q + 1));
            w[2] = w[3] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    float4 w[4];
    load(hb0, w);
    #pragma unroll 1
    for (u32 hb = hb0; hb < hb1; hb++) {
        float4 next[4] = {w[0], w[1], w[2], w[3]};
        if (hb + 1u < hb1) load(hb + 1u, next);
        const uint4 f0 = make_uint4(h2(w[0].x, w[0].y), h2(w[2].x, w[2].y), h2(w[0].z, w[0].w), h2(w[2].z, w[2].w));
        const uint4 f1 = make_uint4(h2(w[1].x, w[1].y), h2(w[3].x, w[3].y), h2(w[1].z, w[1].w), h2(w[3].z, w[3].w));
        uint2 q[N];
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            const uint4 v = *reinterpret_cast<const uint4*>(pmix + (size_t)(row0 + 8u * n + g) * HIDDEN + hb * 32u + 8u * t);
            mma_16<false>(c[n], f0, make_uint2(v.x, v.y));
            q[n] = make_uint2(v.z, v.w);
        }
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            mma_16<false>(c[n], f1, q[n]);
        }
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) w[i] = next[i];
    }
    if (add_parts<N>(c)) put_band(c, prt + (size_t)row0 * 272u + tile * 16u, 272u);
}

// The dense projections, 128 threads, an entry a format the checkpoint gives the matrix.
extern "C" __global__ void pf_attn_qkv_gate_q4k(const u8* __restrict__ attn_qkv_gate, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileK<0u>, 8u>(attn_qkv_gate, 768u, xq, xs, xd, y, rows[0]); }
extern "C" __global__ void pf_attn_qkv_gate_q5k(const u8* __restrict__ attn_qkv_gate, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileK<1u>, 8u>(attn_qkv_gate, 768u, xq, xs, xd, y, rows[0]); }
extern "C" __global__ void pf_attn_qkv_gate_iq4xs(const u8* __restrict__ attn_qkv_gate, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileI4, 8u>(attn_qkv_gate, 768u, xq, xs, xd, y, rows[0]); }
extern "C" __global__ void pf_ssm_out_q4k(const u8* __restrict__ ssm_out, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileK<0u>, 16u>(ssm_out, 128u, xq, xs, xd, y, rows[0]); }
extern "C" __global__ void pf_ssm_out_q5k(const u8* __restrict__ ssm_out, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileK<1u>, 16u>(ssm_out, 128u, xq, xs, xd, y, rows[0]); }
extern "C" __global__ void pf_ssm_out_q6k(const u8* __restrict__ ssm_out, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<Tile6, 16u>(ssm_out, 128u, xq, xs, xd, y, rows[0]); }
extern "C" __global__ void pf_ssm_out_iq4xs(const u8* __restrict__ ssm_out, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileI4, 16u>(ssm_out, 128u, xq, xs, xd, y, rows[0]); }
// Queries and gates (units 0..31) into columns 0..8191 of y's 9216; pf_attn_kv the keys and values into the rest.
extern "C" __global__ void pf_attn_qkv_q4k(const u8* __restrict__ attn_qkv, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileK<0u>, 8u>(attn_qkv, 512u, xq, xs, xd, y, rows[0], 9216u); }
extern "C" __global__ void pf_attn_qkv_q5k(const u8* __restrict__ attn_qkv, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileK<1u>, 8u>(attn_qkv, 512u, xq, xs, xd, y, rows[0], 9216u); }
extern "C" __global__ void pf_attn_qkv_iq4xs(const u8* __restrict__ attn_qkv, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileI4, 8u>(attn_qkv, 512u, xq, xs, xd, y, rows[0], 9216u); }
// The keys and values by the mix as BF16, a warp a tile by a band, KV_LOADS steps of K loaded ahead.
#define KV_LOADS 4u
extern "C" __global__ void pf_attn_kv(const u8* __restrict__ attn_kv, const half* __restrict__ pmix, const u32* __restrict__ rows, half* __restrict__ y) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, n_rows = rows[0], bands = (n_rows + BAND - 1u) / BAND;
    const Place2 at = raster(bands, 64u / (blockDim.x >> 5), max(1u, XGROUP / (2u * HIDDEN * BAND)));
    const u32 tile = at.step * (blockDim.x >> 5) + (threadIdx.x >> 5), row0 = at.band * BAND;
    if (tile >= 64u || row0 >= n_rows) return;
    const auto bf = [](u32 x) { return bf16(lo16(x)) | (bf16(hi16(x)) << 16); };
    by_count<NT>((n_rows - row0 + 7u) / 8u, [&](auto count) {
        constexpr u32 N = decltype(count)::value;
        float c[N][4];
        #pragma unroll
        for (u32 n = 0u; n < N; n++) { c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f; }
        const uint4* w = reinterpret_cast<const uint4*>(attn_kv + (size_t)tile * 65536u) + lane;
        #pragma unroll 1
        for (u32 k = 0u; k < 128u; k += KV_LOADS) {
            uint4 a[KV_LOADS];
            uint2 b[KV_LOADS][N];
            #pragma unroll
            for (u32 j = 0u; j < KV_LOADS; j++) {
                a[j] = __ldcs(w + (k + j) * 32u);
                #pragma unroll
                for (u32 n = 0u; n < N; n++) {
                    const u32* m = reinterpret_cast<const u32*>(pmix + (size_t)(row0 + 8u * n + g) * HIDDEN + 16u * (k + j)) + t;
                    b[j][n] = make_uint2(m[0], m[4]);
                }
            }
            #pragma unroll
            for (u32 j = 0u; j < KV_LOADS; j++) {
                #pragma unroll
                for (u32 n = 0u; n < N; n++) mma_16<true>(c[n], a[j], make_uint2(bf(b[j][n].x), bf(b[j][n].y)));
            }
        }
        #pragma unroll
        for (u32 n = 0u; n < N; n++) {
            half* q = y + (size_t)(row0 + n * 8u + 2u * t) * 9216u + 8192u + tile * 16u + g;
            q[0] = __float2half_rn(c[n][0]); q[9216] = __float2half_rn(c[n][1]); q[8] = __float2half_rn(c[n][2]); q[9216 + 8] = __float2half_rn(c[n][3]);
        }
    });
}
extern "C" __global__ void pf_attn_output_q4k(const u8* __restrict__ attn_output, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileK<0u>, 16u>(attn_output, 128u, xq, xs, xd, y, rows[0]); }
extern "C" __global__ void pf_attn_output_q5k(const u8* __restrict__ attn_output, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<TileK<1u>, 16u>(attn_output, 128u, xq, xs, xd, y, rows[0]); }
extern "C" __global__ void pf_attn_output_q6k(const u8* __restrict__ attn_output, const u8* __restrict__ xq, const half* __restrict__ xs, const float* __restrict__ xd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<Tile6, 16u>(attn_output, 128u, xq, xs, xd, y, rows[0]); }
// The shared expert, Q8_0: gate and up against the mix's Q8_0 copy (pf_mix_ffn), down against its mid's (pf_mid).
//! entry pf_gu_shexp
//! The shared expert's gate and up.
//! produces: y
//! overlaps: later launches
extern "C" __global__ void pf_gu_shexp(const u8* __restrict__ ffn_gu_shexp, const u8* __restrict__ fq, const float* __restrict__ fd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<Tile8, 8u>(ffn_gu_shexp, 64u, fq, nullptr, fd, y, rows[0]); }
//! entry pf_down_shexp
//! The shared expert's output projection.
//! produces: y
//! overlaps: later launches
extern "C" __global__ void pf_down_shexp(const u8* __restrict__ ffn_down_shexp, const u8* __restrict__ sq, const float* __restrict__ sd, const u32* __restrict__ rows,
                                       half* __restrict__ y) { dense<Tile8, 2u>(ffn_down_shexp, 128u, sq, nullptr, sd, y, rows[0]); }

// A mixer's output into the residual, and the FFN's mixer's `down` of it.
extern "C" __global__ void pf_res(const half* __restrict__ y, const float* __restrict__ pgain, const u32* __restrict__ rows, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down,
                                  half* __restrict__ pres, float* __restrict__ plo, float* __restrict__ psq) {
    extern __shared__ __align__(16) u8 res_shared[];
    const u32 row0 = blockIdx.x / res_parts(rows[0]) * RROWS;
    if (row0 >= rows[0]) return;
    const i32 r = res_row(rows[0]);
    res_down<true>(*reinterpret_cast<ResStage*>(res_shared), DenseOut(y, r < 0 ? row0 : (u32)r), r, rows, pgain, hc_ffn_norm, hc_ffn_down, pres, plo, psq);
}
