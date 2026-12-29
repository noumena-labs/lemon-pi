// The launches that read the streams into a block's input (hc.metalh `hc_up`), the embedding, the n-gram memory.
#include "hc.metalh"
#include "moe.metalh"
#include "embed.metalh"
#include "tree.metalh"

#define PLE_RING 32u

// The FFN half's input.
static_assert(sizeof(RouteShared) <= sizeof(UpShared), "the routing reuses the mixer's threadgroup memory");
template <bool ROUTES>
inline void ffn_up_body(threadgroup UpShared& sh, threadgroup uint& last, device const uint* verify_rows,
                        device const float* ffn_lo, device const float* res, device const float* hc_ffn_norm,
                        device const uchar* hc_ffn_up, device const uchar* ffn_router,
                        device float* hc_gains, device long* router_sum, device long* ba_sum, device half* mix_h,
                        device half* mix_hx,
                        device uint* moe_ids, device float* moe_p, device uint* route_ticket, uint lid, uint hb) {
    const uint rows = verify_rows[0];
    clear_for_ffn(ba_sum, rows, hb * HC_THREADS + lid, HIDDEN_BLOCKS * HC_THREADS);
    auto emit = [&](uint r, uint c, float4 x, thread const auto& ) {
        *reinterpret_cast<device half4*>(mix_hx + r * HIDDEN + hb * HIDDEN_BLOCK + l32_x(c)) = half4(x);  // the routed experts' operands are in X order
    };
    BY_ROWS(rows, (hc_up<UP_ROUTER, false, R>(sh, rows, hb, ffn_lo, res, hc_ffn_norm, hc_ffn_up, ffn_router, mix_h, hc_gains, router_sum, lid, emit)));
    if constexpr (ROUTES)
        if (rows > 8u && last_arriver(route_ticket, HIDDEN_BLOCKS, last, lid))
            moe_route_rows<ROWS>(*reinterpret_cast<threadgroup RouteShared*>(&sh), verify_rows, router_sum, moe_ids, moe_p, lid);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_up(device const uint* verify_rows [[buffer(0)]], device const float* ffn_lo [[buffer(1)]],
                   device const float* res [[buffer(2)]], device const float* hc_ffn_norm [[buffer(3)]], device const uchar* hc_ffn_up [[buffer(4)]],
                   device const uchar* ffn_router [[buffer(5)]],
                   device float* hc_gains [[buffer(6)]], device long* router_sum [[buffer(7)]], device long* ba_sum [[buffer(8)]],
                   device half* mix_h [[buffer(9)]], device half* mix_hx [[buffer(10)]],
                   uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup UpShared sh;
    threadgroup uint last;
    ffn_up_body<false>(sh, last, verify_rows, ffn_lo, res, hc_ffn_norm, hc_ffn_up, ffn_router, hc_gains,
                       router_sum, ba_sum, mix_h, mix_hx, nullptr, nullptr, nullptr, lid, hb);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_up_route(device const uint* verify_rows [[buffer(0)]], device const float* ffn_lo [[buffer(1)]],
                         device const float* res [[buffer(2)]], device const float* hc_ffn_norm [[buffer(3)]], device const uchar* hc_ffn_up [[buffer(4)]],
                         device const uchar* ffn_router [[buffer(5)]],
                         device float* hc_gains [[buffer(6)]], device long* router_sum [[buffer(7)]], device long* ba_sum [[buffer(8)]],
                         device half* mix_h [[buffer(9)]], device half* mix_hx [[buffer(10)]],
                         device uint* moe_ids [[buffer(11)]], device float* moe_p [[buffer(12)]], device uint* route_ticket [[buffer(13)]],
                         uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup UpShared sh;
    threadgroup uint last;
    ffn_up_body<true>(sh, last, verify_rows, ffn_lo, res, hc_ffn_norm, hc_ffn_up, ffn_router, hc_gains,
                      router_sum, ba_sum, mix_h, mix_hx, moe_ids, moe_p, route_ticket, lid, hb);
}

// hc_lo: the next mixer's `down` columns from `hc_y`, after every launch that writes the streams with a mixer's input.
[[max_total_threads_per_threadgroup(256)]]
kernel void hc_lo_first(device const half* hc_y [[buffer(0)]], device const uchar* first_hc_down [[buffer(1)]], device float* attn_lo [[buffer(2)]],
                 device const uint* verify_rows [[buffer(3)]], device const float* attn_ss [[buffer(4)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup LoShared st;
    BY_ROWS(verify_rows[0], (hc_lo<false, R>(st, verify_rows[0], hc_y, first_hc_down, attn_ss, attn_lo, lid, tg)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void hc_lo_attn(device const half* hc_y [[buffer(0)]], device const uchar* hc_next_down [[buffer(1)]], device float* attn_lo [[buffer(2)]],
                 device const uint* verify_rows [[buffer(3)]], device const float* attn_ss [[buffer(4)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup LoShared st;
    BY_ROWS(verify_rows[0], (hc_lo<false, R>(st, verify_rows[0], hc_y, hc_next_down, attn_ss, attn_lo, lid, tg)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void hc_lo_ffn(device const half* hc_y [[buffer(0)]], device const uchar* hc_ffn_down [[buffer(1)]], device float* ffn_lo [[buffer(2)]],
                 device const uint* verify_rows [[buffer(3)]], device const float* ffn_ss [[buffer(4)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup LoShared st;
    BY_ROWS(verify_rows[0], (hc_lo<false, R>(st, verify_rows[0], hc_y, hc_ffn_down, ffn_ss, ffn_lo, lid, tg)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void hc_lo_next_bf(device const half* hc_y [[buffer(0)]], device const uchar* hc_next_down [[buffer(1)]], device float* attn_lo [[buffer(2)]],
                 device const uint* verify_rows [[buffer(3)]], device const float* attn_ss [[buffer(4)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup LoShared st;
    BY_ROWS(verify_rows[0], (hc_lo<true, R>(st, verify_rows[0], hc_y, hc_next_down, attn_ss, attn_lo, lid, tg)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void hc_lo_out_bf(device const half* hc_y [[buffer(0)]], device const uchar* output_hc_down [[buffer(1)]], device float* attn_lo [[buffer(2)]],
                 device const uint* verify_rows [[buffer(3)]], device const float* attn_ss [[buffer(4)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup LoShared st;
    BY_ROWS(verify_rows[0], (hc_lo<true, R>(st, verify_rows[0], hc_y, output_hc_down, attn_ss, attn_lo, lid, tg)));
}

// The output's mixer: BF16 `up`, no gains; `mix_h`, zeros past the live rows, is the head's operand (head.metal vocab).
[[max_total_threads_per_threadgroup(256)]]
kernel void hc_up_head(device const uint* verify_rows [[buffer(0)]], device const float* attn_lo [[buffer(1)]],
                       device const float* res [[buffer(2)]], device const float* output_hc_norm [[buffer(3)]], device const uchar* output_hc_up [[buffer(4)]],
                       device half* mix_h [[buffer(5)]],
                       uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup UpShared sh;
    const uint rows = verify_rows[0];
    auto emit = [](uint, uint, float4, thread const auto&) {};
    BY_ROWS(rows, (hc_up<UP_PLAIN, true, R>(sh, rows, hb, attn_lo, res, output_hc_norm, output_hc_up, nullptr, mix_h, nullptr, nullptr, lid, emit)));
}

// The step's rows of the token embedding (BF16, the checkpoint's token_embd), named by `row_tok`, into `tok_rows`.
//! entry tok_copy
//! The step rows' token embedding rows named by `row_tok` into `tok_rows`, a word a thread.
//! row-gather: index=row_tok table=token_embd out=tok_rows count=16 row_bytes=4096
[[max_total_threads_per_threadgroup(256)]]
kernel void tok_copy(device const uint* row_tok [[buffer(0)]], device const uchar* token_embd [[buffer(1)]], device uchar* tok_rows [[buffer(2)]],
                     uint w [[thread_position_in_grid]]) {
    const uint i = w / (HIDDEN / 2u);
    if (i >= ROWS || row_tok[i] == ~0u) return;
    reinterpret_cast<device uint*>(tok_rows)[w] = reinterpret_cast<device const uint*>(token_embd + ulong(row_tok[i]) * (HIDDEN * 2u))[w % (HIDDEN / 2u)];
}

// The embedding of every row into the four streams, and the first mixer's columns.
struct EmbedRows {
    threadgroup const float (*p)[HIDDEN_BLOCK];
    float operator()(uint r, uint, uint i) const { return p[r][i]; }
};
// A step row's embedding: `src` row `r`.
template <bool DIRECT>
inline void embed_rows(device const uint* verify_rows, device const uint* row_tok, device const uint* seq_tok, device const uint* cursor,
                       device const ushort* src, device uint* ple_idx, device float* res, device const float* first_hc_norm, device half* hc_y,
                       device float* attn_ss, device const uint* gdn_prev, device const uint* tree_path,
                       device const uint* tree, device float* ple_hist, threadgroup float (*out)[HIDDEN_BLOCK], uint lid, uint hb) {
    const uint at = hb * 256u + lid, threads = (HIDDEN_BLOCKS + ROWS) * 256u;
    auto move = [&](uint e, uint from, uint to) {
        ple_hist[ulong(to % PLE_RING) * (STREAMS * HIDDEN) + e] = ple_hist[ulong(from % PLE_RING) * (STREAMS * HIDDEN) + e];
    };
    tree_moves(cursor, gdn_prev, tree_path, STREAMS * HIDDEN, at, threads, move);
    const uint lane = lid & 31u, wid = lid >> 5, rows = verify_rows[0];
    if (hb >= HIDDEN_BLOCKS) {  // 16 table rows
        if (lane) return;
        const uint r = hb - HIDDEN_BLOCKS, head = wid;
        ulong ctx[3];
        ctx[0] = row_tok[r];
        bool cut = false;
        const uint pos = cursor[0] + tree_depth(tree, r);
        for (uint back = 1u; back < 3u; ++back) {
            cut = cut || pos < back;
            const uint u = tree_back(tree, r, back), id = cut ? PLE_TOKEN_EOS : u < ROWS ? row_tok[u] : seq_tok[pos - back];
            cut = cut || id == PLE_TOKEN_EOS;
            ctx[back] = id;
        }
        const ulong two = (ctx[0] * PLE_MULT[0]) ^ (ctx[1] * PLE_MULT[1]), three = two ^ (ctx[2] * PLE_MULT[2]);
        ple_idx[r * 16u + head] = uint(two % PLE_SIZE[head]) + PLE_OFFSET[head];
        ple_idx[r * 16u + head + 8u] = uint(three % PLE_SIZE[head + 8u]) + PLE_OFFSET[head + 8u];
        return;
    }
    for (uint r = wid; r < rows; r += 8u) out[r][lane] = bf16f(src[(DIRECT ? ulong(row_tok[r]) : ulong(r)) * HIDDEN + hb * HIDDEN_BLOCK + lane]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const EmbedRows o{out};
    hc_write<true, false>(o, rows, hb, nullptr, res, nullptr, first_hc_norm, hc_y, attn_ss, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void embed(device const uint* verify_rows [[buffer(0)]], device const uint* row_tok [[buffer(1)]], device const uint* seq_tok [[buffer(2)]],
                  device const uint* cursor [[buffer(3)]], device const ushort* tok_rows [[buffer(4)]], device uint* ple_idx [[buffer(5)]],
                  device float* res [[buffer(6)]], device const float* first_hc_norm [[buffer(7)]], device half* hc_y [[buffer(8)]],
                  device float* attn_ss [[buffer(9)]], device const uint* gdn_prev [[buffer(10)]],
                  device const uint* tree_path [[buffer(11)]], device const uint* tree [[buffer(12)]], device float* ple_hist [[buffer(13)]],
                  uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup float out[ROWS][HIDDEN_BLOCK];
    embed_rows<false>(verify_rows, row_tok, seq_tok, cursor, tok_rows, ple_idx, res, first_hc_norm, hc_y, attn_ss, gdn_prev, tree_path, tree, ple_hist, out, lid, hb);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void embed_direct(device const uint* verify_rows [[buffer(0)]], device const uint* row_tok [[buffer(1)]], device const uint* seq_tok [[buffer(2)]],
                  device const uint* cursor [[buffer(3)]], device const ushort* token_embd [[buffer(4)]], device uint* ple_idx [[buffer(5)]],
                  device float* res [[buffer(6)]], device const float* first_hc_norm [[buffer(7)]], device half* hc_y [[buffer(8)]],
                  device float* attn_ss [[buffer(9)]], device const uint* gdn_prev [[buffer(10)]],
                  device const uint* tree_path [[buffer(11)]], device const uint* tree [[buffer(12)]], device float* ple_hist [[buffer(13)]],
                  uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup float out[ROWS][HIDDEN_BLOCK];
    embed_rows<true>(verify_rows, row_tok, seq_tok, cursor, token_embd, ple_idx, res, first_hc_norm, hc_y, attn_ss, gdn_prev, tree_path, tree, ple_hist, out, lid, hb);
}

// The n-gram memory, layer 1, before its mixer.

// The n-gram rows `embed` named, into `ple_rows`: a word a thread, grid 34 (ROWS * 16 rows of 34 words).
//! entry ple_copy
//! The step's n-gram table rows named by `ple_idx` into `ple_rows`, a word a thread; ~0u names no row.
//! row-gather: index=ple_idx table=ngram_embd out=ple_rows count=256 row_bytes=136
[[max_total_threads_per_threadgroup(256)]]
kernel void ple_copy(device const uint* ple_idx [[buffer(0)]], device const uchar* ngram_embd [[buffer(1)]], device uchar* ple_rows [[buffer(2)]],
                     uint w [[thread_position_in_grid]]) {
    const uint i = w / (NGRAM_ROW / 4u);
    if (i >= ROWS * 16u || ple_idx[i] == ~0u) return;
    reinterpret_cast<device uint*>(ple_rows)[w] = reinterpret_cast<device const uint*>(ngram_embd + ulong(ple_idx[i]) * NGRAM_ROW)[w % (NGRAM_ROW / 4u)];
}

// Grid 80 (4 x 20 M5 GPU cores), 128 threads on native BF16 matmul2d.
template <ushort R>
inline void ple_in_rows(threadgroup bfloat* x_bf, device const uchar* ple_rows, device const ushort* ple_kv, device const float* ple_norm_key,
                        device const float* ple_norm_query, device const float* res, device float* ple_value, device float* ple_sums,
                        uint rows, uint lid, uint tg) {
    constexpr uint KC = 8192u / R, CHUNKS = HIDDEN / KC, NO = A10_O(R);
    const uint lane = lid & 31u, sid = lid >> 5u, tile = tg * 4u + sid;
    float4 tot[NO];
    for (uint i = 0u; i < NO; ++i) tot[i] = float4(0.0f);
    for (uint chunk = 0u; chunk < CHUNKS; ++chunk) {
        // Eight values a thread, the live rows only, zeros past them.
        for (uint i = lid * 8u; i < R * KC; i += 128u * 8u) {
            const uint r = i / KC, k = chunk * KC + i % KC;
            float v[8];
            if (r < rows) {
                device const uchar* blk = ple_rows + r * (16u * NGRAM_ROW) + (k >> 7u) * NGRAM_ROW + ((k & 127u) >> 5u) * 34u;
                const float d = float(as_type<half>(*reinterpret_cast<device const ushort*>(blk)));
                device const ushort* q = reinterpret_cast<device const ushort*>(blk + 2u + (k & 31u));
                for (uint j = 0u; j < 4u; ++j) {
                    const ushort w = q[j];
                    v[2u * j] = d * float(char(w & 0xffu));
                    v[2u * j + 1u] = d * float(char(w >> 8u));
                }
            } else {
                for (uint j = 0u; j < 8u; ++j) v[j] = 0.0f;
            }
            threadgroup bfloat4* dst = reinterpret_cast<threadgroup bfloat4*>(x_bf + i);
            dst[0] = bfloat4(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3]));
            dst[1] = bfloat4(bfloat(v[4]), bfloat(v[5]), bfloat(v[6]), bfloat(v[7]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const A9BfTg a{x_bf, KC};
        float4 o[NO];
        a10_bf16_t<R>(ple_kv, HIDDEN, tile, a, chunk * (KC / 32u), (chunk + 1u) * (KC / 32u), o, chunk * (KC / 32u));
        for (uint i = 0u; i < NO; ++i) tot[i] += o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint c0 = l32_c0(lane), c1 = c0 + 16u;
    const bool key = tile < 256u;
    const uint s = (tile >> 6u) & 3u, slot = (tile & 63u) * 2u, h0 = (tile & 63u) * 32u;
    device const float4* nk = reinterpret_cast<device const float4*>(ple_norm_key + s * HIDDEN + h0);
    device const float4* nq = reinterpret_cast<device const float4*>(ple_norm_query + s * HIDDEN + h0);
    for (uint g = 0u; g < R / 8u; ++g) {
        const uint r0 = l32_r0(lane) + 8u * g;
        const float4 t0 = tot[2u * g], t1 = tot[2u * g + 1u];
        float sq0 = dot(t0, t0), sq1 = dot(t1, t1);
        float kr0 = 0.0f, kr1 = 0.0f;
        if (key) {
            device const float4* q = reinterpret_cast<device const float4*>(res + ulong(r0 * STREAMS + s) * HIDDEN + h0);
            kr0 = dot(t0 * nk[c0 >> 2u] * nq[c0 >> 2u], q[c0 >> 2u]);
            kr1 = dot(t1 * nk[c1 >> 2u] * nq[c1 >> 2u], q[c1 >> 2u]);
        } else {
            *reinterpret_cast<device float4*>(ple_value + ulong(r0) * HIDDEN + h0 + c0) = t0;
            *reinterpret_cast<device float4*>(ple_value + ulong(r0) * HIDDEN + h0 + c1) = t1;
        }
        sq0 += simd_shuffle_xor(sq0, 1u); sq0 += simd_shuffle_xor(sq0, 8u);
        sq1 += simd_shuffle_xor(sq1, 1u); sq1 += simd_shuffle_xor(sq1, 8u);
        kr0 += simd_shuffle_xor(kr0, 1u); kr0 += simd_shuffle_xor(kr0, 8u);
        kr1 += simd_shuffle_xor(kr1, 1u); kr1 += simd_shuffle_xor(kr1, 8u);
        if ((lane & 9u) == 0u) {
            device float* dst = ple_sums + r0 * (9u * 128u) + slot;
            dst[(key ? s : 8u) * 128u] = sq0;
            dst[(key ? s : 8u) * 128u + 1u] = sq1;
            if (key) {
                dst[(4u + s) * 128u] = kr0;
                dst[(4u + s) * 128u + 1u] = kr1;
            }
        }
    }
}
[[max_total_threads_per_threadgroup(128)]]
kernel void ple_in(device const uchar* ple_rows [[buffer(0)]], device const ushort* ple_kv [[buffer(1)]], device const float* ple_norm_key [[buffer(2)]],
                   device const float* ple_norm_query [[buffer(3)]], device const float* res [[buffer(4)]], device float* ple_value [[buffer(5)]],
                   device float* ple_sums [[buffer(6)]], device const uint* verify_rows [[buffer(7)]],
                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup bfloat x_bf[8192u];
    ple_in_rows<ROWS>(x_bf, ple_rows, ple_kv, ple_norm_key, ple_norm_query, res, ple_value, ple_sums, verify_rows[0], lid, tg);
}

// Grid HIDDEN_BLOCKS, 256 threads.
struct PleOut {
    device const float* ple_value;
    device const float* ple_norm_conv;
    device const ushort* ple_conv1d;
    device float* ple_hist;
    device const uint* tree;
    threadgroup const float (*gate)[STREAMS];
    threadgroup const float (*conv_in)[STREAMS];
    uint hb, p0;
    float operator()(uint r, uint s, uint i) const {
        const uint h = hb * HIDDEN_BLOCK + i, ch = s * HIDDEN + h;
        const float v = ple_value[ulong(r) * HIDDEN + h], n = ple_norm_conv[ch];
        const float x = v * n * conv_in[r][s];
        float y = x * bf16f(ple_conv1d[ch * 4u + 3u]);
        ple_hist[ulong((p0 + r) % PLE_RING) * (STREAMS * HIDDEN) + ch] = x;
        for (uint k = 1u; k < 4u; ++k) {  // 3 k positions back on the row's path
            const uint back = 3u * k, at = p0 + tree_depth(tree, r), a = tree_back(tree, r, back);
            if (at < back) continue;
            const float u = a < ROWS ? ple_value[ulong(a) * HIDDEN + h] * n * conv_in[a][s]
                                     : ple_hist[ulong((at - back) % PLE_RING) * (STREAMS * HIDDEN) + ch];
            y += u * bf16f(ple_conv1d[ch * 4u + 3u - k]);
        }
        return v * gate[r][s] + silu(y);
    }
};
[[max_total_threads_per_threadgroup(256)]]
kernel void ple_out(device const uint* verify_rows [[buffer(0)]], device const float* ple_value [[buffer(1)]], device const float* ple_sums [[buffer(2)]],
                    device const float* ple_ss [[buffer(3)]], device const float* ple_norm_conv [[buffer(4)]], device const ushort* ple_conv1d [[buffer(5)]],
                    device const uint* cursor [[buffer(6)]], device float* ple_hist [[buffer(7)]], device float* res [[buffer(8)]],
                    device const float* hc_next_norm [[buffer(9)]], device half* hc_y [[buffer(10)]],
                    device float* attn_ss [[buffer(11)]], device const uint* tree [[buffer(12)]],
                    uint lid [[thread_index_in_threadgroup]], uint hb [[threadgroup_position_in_grid]]) {
    threadgroup float gate[ROWS][STREAMS], conv_in[ROWS][STREAMS];
    const uint rows = verify_rows[0];
    if (lid < rows * STREAMS) {
        const uint r = lid / STREAMS, s = lid % STREAMS;
        device const float* q = ple_sums + r * (9u * 128u);
        const float rk = part_irms<128u>(q + s * 128u), rq = part_irms<HIDDEN_BLOCKS>(ple_ss + lid * HIDDEN_BLOCKS);
        const float v = part_sum<128u>(q + (4u + s) * 128u) * rk * rq * 0.022097086912079608f;  // / sqrt(2048)
        const float z = sigmoidf(copysign(sqrt(fmax(fabs(v), 1e-6f)), v) * (v != 0.0f ? 1.0f : 0.0f));
        gate[r][s] = z;
        conv_in[r][s] = z * rsqrt(z * z * part_sum<128u>(q + 8u * 128u) * (1.0f / HIDDEN) + RMS_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const PleOut out{ple_value, ple_norm_conv, ple_conv1d, ple_hist, tree, gate, conv_in, hb, cursor[0]};
    hc_write<true, false>(out, rows, hb, res, res, nullptr, hc_next_norm, hc_y, attn_ss, lid);
}
