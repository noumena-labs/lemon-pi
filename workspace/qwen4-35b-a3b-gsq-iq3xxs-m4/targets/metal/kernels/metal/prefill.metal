// The prompt pass, what every block shares.
#include "prefill.metalh"

// A row's embedding `v` (four values a thread) into the four streams, and the row's inverse RMS.
inline void pf_put_row(float4 v, uint r, uint th, device half* pres, device float* pirms, threadgroup float* part) {
    for (uint s = 0u; s < STREAMS; ++s) put_half4(pres + ((ulong(th >> 3) * STREAMS + s) * PT + r) * 32u + 4u * (th & 7u), v);
    const float sq = xor_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if ((th & 31u) == 0u) part[th >> 5] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (th >= STREAMS) return;
    float a = 0.0f;
    for (uint i = 0u; i < 16u; ++i) a += part[i];
    pirms[r * STREAMS + th] = inv_rms(a);
}

// A BF16 row of the token embedding, four values a thread.
inline float4 pf_bf16_row(device const uchar* row, uint th) {
    const uint2 e = reinterpret_cast<device const uint2*>(row)[th];
    return float4(as_type<float>(e.x << 16), as_type<float>(e.x & 0xffff0000u), as_type<float>(e.y << 16), as_type<float>(e.y & 0xffff0000u));
}

// The token embedding on the device: CUDA's pf_embed.
//! entry pf_embed_direct
//! A chunk of the prompt: its ids, positions and rotations, and the embeddings into the four streams.
//! extent: 1..4096
[[max_total_threads_per_threadgroup(512)]]
kernel void pf_embed_direct(device const uint* prompt_ids [[buffer(0)]], constant uint& tokens [[buffer(1)]], constant uint& request_prompt_offset [[buffer(2)]],
                            constant uint& request_last_prompt_position [[buffer(3)]], device const uchar* token_embd [[buffer(4)]],
                            device const uint* prompt_images [[buffer(5)]], device const half* image_rows [[buffer(6)]], device uint* seq_tok [[buffer(7)]],
                            device uint* rows [[buffer(8)]], device uint* cursor [[buffer(9)]], device uint* rope_shift [[buffer(10)]], device half* pres [[buffer(11)]],
                            device float* pirms [[buffer(12)]], device float* prope [[buffer(13)]], device float* pdc [[buffer(14)]],
                            uint th [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    threadgroup float part[16];
    const uint base = request_last_prompt_position + 1u - tokens;
    if (th < 32u && r < tokens + 3u && base + r >= 3u) {
        float c, s;
        rope_cs(place(prompt_images, base + r - 3u).coordinate(th), th, c, s);
        reinterpret_cast<device float2*>(prope)[r * 32u + th] = float2(c, s);
    }
    if (th == 0u && r == 0u) { rows[0] = tokens; cursor[0] = base; rope_shift[0] = place(prompt_images, base + tokens).shift; }
    if (th == 0u && r < tokens) seq_tok[base + r] = prompt_ids[request_prompt_offset + r];
    if (r >= tokens) return;
    reinterpret_cast<device float4*>(pdc)[r * 512u + th] = float4(0.0f);
    float4 v = pf_bf16_row(token_embd + ulong(prompt_ids[request_prompt_offset + r]) * (HIDDEN * 2u), th);
    const uint image = place(prompt_images, base + r).row;
    if (image != 0xffffffffu) v = half4_at(image_rows + ulong(image) * HIDDEN + 4u * th);
    pf_put_row(v, r, th, pres, pirms, part);
}

// The token embedding on the host.
//! entry pf_embed
//! A chunk of the prompt: its ids, positions and rotations, and the rows of the token embedding it names.
//! extent: 1..4096
[[max_total_threads_per_threadgroup(512)]]
kernel void pf_embed(device const uint* prompt_ids [[buffer(0)]], constant uint& tokens [[buffer(1)]], constant uint& request_prompt_offset [[buffer(2)]],
                     constant uint& request_last_prompt_position [[buffer(3)]], device const uint* prompt_images [[buffer(4)]], device uint* seq_tok [[buffer(5)]],
                     device uint* rows [[buffer(6)]], device uint* cursor [[buffer(7)]], device uint* rope_shift [[buffer(8)]], device float* prope [[buffer(9)]],
                     device float* pdc [[buffer(10)]], device uint* ptok_idx [[buffer(11)]],
                     uint th [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    const uint base = request_last_prompt_position + 1u - tokens;
    if (th < 32u && r < tokens + 3u && base + r >= 3u) {
        float c, s;
        rope_cs(place(prompt_images, base + r - 3u).coordinate(th), th, c, s);
        reinterpret_cast<device float2*>(prope)[r * 32u + th] = float2(c, s);
    }
    if (th == 0u && r == 0u) { rows[0] = tokens; cursor[0] = base; rope_shift[0] = place(prompt_images, base + tokens).shift; }
    if (r == 0u) for (uint i = tokens + th; i < PT; i += 512u) ptok_idx[i] = ~0u;
    if (r >= tokens) return;
    if (th == 0u) {
        const uint id = prompt_ids[request_prompt_offset + r];
        seq_tok[base + r] = id;
        ptok_idx[r] = place(prompt_images, base + r).row != 0xffffffffu ? ~0u : id;
    }
    reinterpret_cast<device float4*>(pdc)[r * 512u + th] = float4(0.0f);
}

// The rows `pf_embed` named, into `ptok_rows`: a word a thread, grid 4 x tokens (1,024 words a row), 256 threads.
//! entry pf_tok_copy
//! The chunk's token embedding rows named by `ptok_idx` into `ptok_rows`, a word a thread; ~0u names no row.
//! row-gather: index=ptok_idx table=token_embd out=ptok_rows count=4096 row_bytes=4096
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_tok_copy(device const uint* ptok_idx [[buffer(0)]], device const uchar* token_embd [[buffer(1)]], device uchar* ptok_rows [[buffer(2)]],
                        uint w [[thread_position_in_grid]]) {
    const uint i = w / (HIDDEN / 2u);
    if (i >= PT || ptok_idx[i] == ~0u) return;
    reinterpret_cast<device uint*>(ptok_rows)[w] = reinterpret_cast<device const uint*>(token_embd + ulong(ptok_idx[i]) * (HIDDEN * 2u))[w % (HIDDEN / 2u)];
}

// A row a threadgroup, 512 threads, four values a thread.
[[max_total_threads_per_threadgroup(512)]]
kernel void pf_embed_rows(device const uint* rows [[buffer(0)]], device const uint* cursor [[buffer(1)]], device const uint* prompt_images [[buffer(2)]],
                          device const uchar* ptok_rows [[buffer(3)]], device const half* image_rows [[buffer(4)]], device half* pres [[buffer(5)]],
                          device float* pirms [[buffer(6)]], uint th [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    threadgroup float part[16];
    if (r >= rows[0]) return;
    const uint image = place(prompt_images, cursor[0] + r).row;
    const float4 v = image != 0xffffffffu ? float4(half4_at(image_rows + ulong(image) * HIDDEN + 4u * th)) : pf_bf16_row(ptok_rows + ulong(r) * (HIDDEN * 2u), th);
    pf_put_row(v, r, th, pres, pirms, part);
}

// The mixer's reading half alone, where no block's output precedes it.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_first_down(device const uint* rows [[buffer(0)]], device const float* first_hc_norm [[buffer(1)]], device const uchar* first_hc_down [[buffer(2)]],
                          device half* pres [[buffer(3)]], device float* pirms [[buffer(4)]], device half* lq [[buffer(5)]], device float* pgain [[buffer(6)]],
                          uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup ResStage st;
    res_down<false>(st, NoOut{}, rows[0], pgain, first_hc_norm, first_hc_down, pres, pirms, lq, tg, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_next_down(device const uint* rows [[buffer(0)]], device const float* hc_next_norm [[buffer(1)]], device const uchar* hc_next_down [[buffer(2)]],
                          device half* pres [[buffer(3)]], device float* pirms [[buffer(4)]], device half* lq [[buffer(5)]], device float* pgain [[buffer(6)]],
                          uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup ResStage st;
    res_down<false>(st, NoOut{}, rows[0], pgain, hc_next_norm, hc_next_down, pres, pirms, lq, tg, lid);
}
// Grid 64 x ceil(rows / 32), 128 threads (4 SGs = 4 streams).
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_up_attn(device const half* lq [[buffer(0)]], device const half* pres [[buffer(1)]], device const float* pirms [[buffer(2)]],
                       device const uint* rows [[buffer(3)]], device const float* hc_attn_norm [[buffer(4)]], device const uchar* hc_attn_up [[buffer(5)]],
                       device half* pmix [[buffer(6)]], device float* pxsum [[buffer(7)]], uint lid [[thread_index_in_threadgroup]],
                       uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float gate[STREAMS][32][32];
    up_kernel(lq, pres, pirms, rows, hc_attn_norm, hc_attn_up, pmix, pxsum, gate, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_up_ffn(device const half* lq [[buffer(0)]], device const half* pres [[buffer(1)]], device const float* pirms [[buffer(2)]],
                      device const uint* rows [[buffer(3)]], device const float* hc_ffn_norm [[buffer(4)]], device const uchar* hc_ffn_up [[buffer(5)]],
                      device half* pmix [[buffer(6)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float gate[STREAMS][32][32];
    up_kernel(lq, pres, pirms, rows, hc_ffn_norm, hc_ffn_up, pmix, nullptr, gate, tg, lid);
}

// GDN: BF16 beta/alpha (64 x 2048) via split-K=4 native BF16 matmul2d into pba[PT][64].
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_mix_gdn(device const half* pmix [[buffer(0)]], device const uint* rows [[buffer(1)]], device const ushort* ssm_beta_alpha [[buffer(2)]],
                       device float* pba [[buffer(3)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup PfBfSplitShared sh;
    const uint lane = lid & 31u, n_rows = rows[0], bands = (n_rows + 31u) / 32u;
    const uint tile = tg / bands, row0 = (tg % bands) * 32u;
    if (tile >= 2u || row0 >= n_rows) return;
    const uint m = min(32u, n_rows - row0);
    const uint r0 = l32_r0(lane), c0 = l32_c0(lane), c1 = c0 + 16u;
    if (m <= 8u) {
        float4 tot[2];
        const bool lead = pf_bf16_split4<8u>(ssm_beta_alpha, BA_OUT, HIDDEN, tile, pmix, row0, n_rows, sh, tot, lid);
        if (lead && r0 < m) {
            device float* dst = pba + ulong(row0 + r0) * BA_OUT + tile * 32u;
            for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] = tot[0][i]; dst[c1 + i] = tot[1][i]; }
        }
    } else {
        float4 tot[8];
        const bool lead = pf_bf16_split4<32u>(ssm_beta_alpha, BA_OUT, HIDDEN, tile, pmix, row0, n_rows, sh, tot, lid);
        if (lead) {
            for (uint rg = 0u; rg < 4u; ++rg) {
                const uint rr = rg * 8u + r0;
                if (rr >= m) continue;
                device float* dst = pba + ulong(row0 + rr) * BA_OUT + tile * 32u;
                for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] = tot[2u * rg][i]; dst[c1 + i] = tot[2u * rg + 1u][i]; }
            }
        }
    }
}
inline void stage_router(threadgroup float* bs, device const bfloat* w, uint kk, uint tile, uint lane) {
    for (uint i = lane; i < 256u; i += 32u) {
        const uint n = i >> 3u, k = (i & 7u) * 4u;
        *reinterpret_cast<threadgroup float4*>(bs + n * 32u + k) =
            float4(*reinterpret_cast<device const bfloat4*>(w + ulong(tile * 32u + n) * HIDDEN + kk * 32u + k));
    }
}
template <uint MT>
inline void mix_ffn_tiles(threadgroup float* bs, device const half* pmix, device const bfloat* router, uint row0, uint tile, uint sid, uint lane) {
    const uint er = a9_row(lane), ec = a9_col(lane);
    simdgroup_float8x8 c[MT][4];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < MT; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) c[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kk = sid * 16u; kk < (sid + 1u) * 16u; ++kk) {
        stage_router(bs, router, kk, tile, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint k8 = 0u; k8 < 32u; k8 += 8u) {
            simdgroup_float8x8 a[MT], b[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < MT; ++i) {
                const half2 x = *reinterpret_cast<device const half2*>(pmix + ulong(row0 + 8u * i + er) * HIDDEN + kk * 32u + k8 + ec);
                a[i].thread_elements()[0] = float(x.x);
                a[i].thread_elements()[1] = float(x.y);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(b[j], bs + 8u * j * 32u + k8, 32u, ulong2(0, 0), true);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < MT; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(c[i][j], a[i], b[j], c[i][j]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < MT; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) simdgroup_store(c[i][j], bs + 8u * i * 32u + 8u * j, 32u);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_mix_ffn(device const half* pmix [[buffer(0)]], device const uint* rows [[buffer(1)]], device const bfloat* ffn_router [[buffer(2)]],
                       device float* prt [[buffer(3)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float part[4][32][32];
    const uint lane = lid & 31u, sid = lid >> 5u, n_rows = rows[0], bands = (n_rows + 31u) / 32u;
    const uint tile = tg / bands, row0 = (tg % bands) * 32u;
    if (tile >= 8u || row0 >= n_rows) return;
    const uint m = min(32u, n_rows - row0);
    if (m <= 8u) mix_ffn_tiles<1u>(&part[sid][0][0], pmix, ffn_router, row0, tile, sid, lane);
    else mix_ffn_tiles<4u>(&part[sid][0][0], pmix, ffn_router, row0, tile, sid, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lid; i < m * 32u; i += 128u) {
        const uint r = i >> 5u, c = i & 31u;
        prt[ulong(row0 + r) * 272u + tile * 32u + c] = (part[0][r][c] + part[1][r][c]) + (part[2][r][c] + part[3][r][c]);
    }
    if (tile == 0u) {
        device const bfloat4* w256 = reinterpret_cast<device const bfloat4*>(ffn_router + ulong(EXPERTS) * HIDDEN);
        for (uint r = sid; r < m; r += 4u) {
            device const half* xp = pmix + ulong(row0 + r) * HIDDEN;
            float s = 0.0f;
            for (uint q = lane; q < HIDDEN / 4u; q += 32u) s += dot(float4(w256[q]), half4_at(xp + 4u * q));
            s = simd_sum(s);
            if (lane == 0u) prt[ulong(row0 + r) * 272u + EXPERTS] = s;
            if (lane >= 1u && lane < 16u) prt[ulong(row0 + r) * 272u + EXPERTS + lane] = 0.0f;
        }
    }
}

// The rows' 32-input sums before a Q4_K or Q5_K ssm_out / attn_output, whose minimum term reads them.
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_xsum_xq(device const half* xq [[buffer(0)]], device const uint* rows [[buffer(1)]], device float* pxsum [[buffer(2)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    xsum_rows<4096u>(xq, pxsum, rows[0], tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_qkv_gate_q4k(device const uchar* attn_qkv_gate [[buffer(0)]], device const half* pmix [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* y [[buffer(4)]], device half* pyg [[buffer(5)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q4K>(attn_qkv_gate, 12288u, HIDDEN, pmix, pxsum, DenseTo{y, 4096u, pyg, 128u}, rows[0], 384u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_qkv_gate_q5k(device const uchar* attn_qkv_gate [[buffer(0)]], device const half* pmix [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* y [[buffer(4)]], device half* pyg [[buffer(5)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q5K>(attn_qkv_gate, 12288u, HIDDEN, pmix, pxsum, DenseTo{y, 4096u, pyg, 128u}, rows[0], 384u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_qkv_gate_iq4xs(device const uchar* attn_qkv_gate [[buffer(0)]], device const half* pmix [[buffer(1)]],
    device const uint* rows [[buffer(2)]], device half* y [[buffer(3)]], device half* pyg [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ4XS>::TAB> tab;
    pf_a10_dense<FMT_IQ4XS>(attn_qkv_gate, 12288u, HIDDEN, pmix, nullptr, DenseTo{y, 4096u, pyg, 128u}, rows[0], 384u, tab.ptr(), tg, lid);
}
// GDN's queries and keys alone, beside the Neural Engine's v and gate (prefill.split).
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_qk_q4k(device const uchar* attn_qkv_gate [[buffer(0)]], device const half* pmix [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* y [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q4K>(attn_qkv_gate, 12288u, HIDDEN, pmix, pxsum, DenseTo{y, 4096u, nullptr, ~0u}, rows[0], 128u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_qk_q5k(device const uchar* attn_qkv_gate [[buffer(0)]], device const half* pmix [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* y [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q5K>(attn_qkv_gate, 12288u, HIDDEN, pmix, pxsum, DenseTo{y, 4096u, nullptr, ~0u}, rows[0], 128u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_qk_iq4xs(device const uchar* attn_qkv_gate [[buffer(0)]], device const half* pmix [[buffer(1)]],
    device const uint* rows [[buffer(2)]], device half* y [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ4XS>::TAB> tab;
    pf_a10_dense<FMT_IQ4XS>(attn_qkv_gate, 12288u, HIDDEN, pmix, nullptr, DenseTo{y, 4096u, nullptr, ~0u}, rows[0], 128u, tab.ptr(), tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_ssm_out_q4k(device const uchar* ssm_out [[buffer(0)]], device const half* xq [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* pyo [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q4K>(ssm_out, HIDDEN, 4096u, xq, pxsum, DenseTo{pyo, HIDDEN, nullptr, ~0u}, rows[0], HIDDEN / 32u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_ssm_out_q5k(device const uchar* ssm_out [[buffer(0)]], device const half* xq [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* pyo [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q5K>(ssm_out, HIDDEN, 4096u, xq, pxsum, DenseTo{pyo, HIDDEN, nullptr, ~0u}, rows[0], HIDDEN / 32u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_ssm_out_q6k(device const uchar* ssm_out [[buffer(0)]], device const half* xq [[buffer(1)]],
    device const uint* rows [[buffer(2)]], device half* pyo [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q6K>(ssm_out, HIDDEN, 4096u, xq, nullptr, DenseTo{pyo, HIDDEN, nullptr, ~0u}, rows[0], HIDDEN / 32u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_ssm_out_iq4xs(device const uchar* ssm_out [[buffer(0)]], device const half* xq [[buffer(1)]],
    device const uint* rows [[buffer(2)]], device half* pyo [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ4XS>::TAB> tab;
    pf_a10_dense<FMT_IQ4XS>(ssm_out, HIDDEN, 4096u, xq, nullptr, DenseTo{pyo, HIDDEN, nullptr, ~0u}, rows[0], HIDDEN / 32u, tab.ptr(), tg, lid);
}
// Queries and gates (attn_q's 8,192 rows) into pyg; pf_attn_kv the keys and values into y's 1,024 columns.
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_qkv_q4k(device const uchar* attn_qkv [[buffer(0)]], device const half* pmix [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* pyg [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q4K>(attn_qkv, 8192u, HIDDEN, pmix, pxsum, DenseTo{pyg, 8192u, nullptr, ~0u}, rows[0], 256u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_qkv_q5k(device const uchar* attn_qkv [[buffer(0)]], device const half* pmix [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* pyg [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q5K>(attn_qkv, 8192u, HIDDEN, pmix, pxsum, DenseTo{pyg, 8192u, nullptr, ~0u}, rows[0], 256u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_qkv_iq4xs(device const uchar* attn_qkv [[buffer(0)]], device const half* pmix [[buffer(1)]],
    device const uint* rows [[buffer(2)]], device half* pyg [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup A10Tab<A10<FMT_IQ4XS>::TAB> tab;
    pf_a10_dense<FMT_IQ4XS>(attn_qkv, 8192u, HIDDEN, pmix, nullptr, DenseTo{pyg, 8192u, nullptr, ~0u}, rows[0], 256u, tab.ptr(), tg, lid);
}
// Keys and values (BF16, 1024 x 2048) via native BF16 matmul2d into y [1024].
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_kv(device const ushort* attn_kv [[buffer(0)]], device const half* pmix [[buffer(1)]], device const uint* rows [[buffer(2)]],
                       device half* y [[buffer(3)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup bfloat x_bf[32 * 256];
    const uint lane = lid & 31u, sid = lid >> 5u, n_rows = rows[0], bands = (n_rows + 31u) / 32u;
    const uint tile = (tg / bands) * 4u + sid, row0 = (tg % bands) * 32u;
    if (row0 >= n_rows || (tg / bands) >= 8u) return;
    const uint m = min(32u, n_rows - row0);
    const uint r0 = l32_r0(lane), c0 = l32_c0(lane), c1 = c0 + 16u;
    if (m <= 8u) {
        float4 tot[2];
        pf_bf16_tile<8u>(attn_kv, 1024u, HIDDEN, tile, pmix, row0, n_rows, x_bf, tot, lid, 128u);
        if (r0 < m) {
            device half* dst = y + ulong(row0 + r0) * 1024u + tile * 32u;
            for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] = half(tot[0][i]); dst[c1 + i] = half(tot[1][i]); }
        }
    } else {
        float4 tot[8];
        pf_bf16_tile<32u>(attn_kv, 1024u, HIDDEN, tile, pmix, row0, n_rows, x_bf, tot, lid, 128u);
        for (uint rg = 0u; rg < 4u; ++rg) {
            const uint rr = rg * 8u + r0;
            if (rr >= m) continue;
            device half* dst = y + ulong(row0 + rr) * 1024u + tile * 32u;
            for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] = half(tot[2u * rg][i]); dst[c1 + i] = half(tot[2u * rg + 1u][i]); }
        }
    }
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_output_q4k(device const uchar* attn_output [[buffer(0)]], device const half* xq [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* pyo [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q4K>(attn_output, HIDDEN, 4096u, xq, pxsum, DenseTo{pyo, HIDDEN, nullptr, ~0u}, rows[0], HIDDEN / 32u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_output_q5k(device const uchar* attn_output [[buffer(0)]], device const half* xq [[buffer(1)]], device const float* pxsum [[buffer(2)]],
    device const uint* rows [[buffer(3)]], device half* pyo [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q5K>(attn_output, HIDDEN, 4096u, xq, pxsum, DenseTo{pyo, HIDDEN, nullptr, ~0u}, rows[0], HIDDEN / 32u, nullptr, tg, lid);
}
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_attn_output_q6k(device const uchar* attn_output [[buffer(0)]], device const half* xq [[buffer(1)]],
    device const uint* rows [[buffer(2)]], device half* pyo [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_a10_dense<FMT_Q6K>(attn_output, HIDDEN, 4096u, xq, nullptr, DenseTo{pyo, HIDDEN, nullptr, ~0u}, rows[0], HIDDEN / 32u, nullptr, tg, lid);
}
// The shared expert (`q80.m4`) on matmul2d.
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_gu_shexp(device const uchar* ffn_gu_shexp [[buffer(0)]], device const half* pmix [[buffer(1)]],
                        device const uint* rows [[buffer(2)]], device half* y [[buffer(3)]],
                        uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    pf_q80_dense(ffn_gu_shexp, 2u * EXPERT_WIDTH, HIDDEN, pmix, y, rows[0], tg, lid);
}

// A mixer's output into the residual, and the FFN's mixer's `down` of it to its low rank.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_res(device const half* pyo [[buffer(0)]], device const uint* rows [[buffer(1)]], device const float* hc_ffn_norm [[buffer(2)]],
                   device const uchar* hc_ffn_down [[buffer(3)]], device half* pres [[buffer(4)]], device float* pirms [[buffer(5)]],
                   device half* lq [[buffer(6)]], device float* pgain [[buffer(7)]],
                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup ResStage st;
    res_down<true>(st, DenseOut{pyo}, rows[0], pgain, hc_ffn_norm, hc_ffn_down, pres, pirms, lq, tg, lid);
}
