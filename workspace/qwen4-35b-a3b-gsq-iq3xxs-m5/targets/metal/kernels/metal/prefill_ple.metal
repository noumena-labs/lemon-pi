// Prefill, the n-gram memory, between layer 0 and layer 1's mixer.
#include "prefill_ple.metalh"

// Grid 8192 (the chunk's capacity, PT), 32 threads.
[[max_total_threads_per_threadgroup(32)]]
kernel void pf_ple_ids(device const uint* seq_tok [[buffer(0)]], device const uint* cursor [[buffer(1)]], device const uint* rows [[buffer(2)]],
                       device uint* pple_idx [[buffer(3)]], uint h [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    if (h >= 16u) return;
    if (r >= rows[0]) { pple_idx[r * 16u + h] = ~0u; return; }
    pple_idx[r * 16u + h] = ple_row_number(seq_tok, cursor[0] + r, h);
}

// The rows `pf_ple_ids` named, into `pple_rows`.
//! entry pf_ple_copy
//! The chunk's n-gram table rows named by `pple_idx` into `pple_rows`, a word a thread; ~0u names no row.
//! row-gather: index=pple_idx table=ngram_embd out=pple_rows count=131072 row_bytes=136
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_ple_copy(device const uint* pple_idx [[buffer(0)]], device const uchar* ngram_embd [[buffer(1)]], device uchar* pple_rows [[buffer(2)]],
                        uint w [[thread_position_in_grid]]) {
    const uint i = w / (NGRAM_ROW / 4u);
    if (i >= PT * 16u || pple_idx[i] == ~0u) return;
    reinterpret_cast<device uint*>(pple_rows)[w] = reinterpret_cast<device const uint*>(ngram_embd + ulong(pple_idx[i]) * NGRAM_ROW)[w % (NGRAM_ROW / 4u)];
}

// Grid rows, 256 threads: the copied rows as BF16 pairs, 1,024 a row (16 rows of 128 values), four a thread.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_ple_fetch(device const uint* rows [[buffer(0)]], device const uchar* pple_rows [[buffer(1)]], device uint* pemb [[buffer(2)]],
                         uint th [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    if (r >= rows[0]) return;
    device const uchar* m = pple_rows + ulong(r) * (16u * NGRAM_ROW);
    for (uint i = 0u; i < 4u; ++i) {
        const uint k = 2u * (th + 256u * i);
        pemb[ulong(r) * 1024u + (k >> 1)] = ngram_pair(m, k);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void pf_ple_dense(device const uint* pemb [[buffer(0)]], device const uint* rows [[buffer(1)]], device const ushort* ple_kv [[buffer(2)]],
                         device half* y [[buffer(3)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, sid = lid >> 5u, n_rows = rows[0], bands = (n_rows + 31u) / 32u;
    const uint tile = (tg / bands) * 4u + sid, row0 = (tg % bands) * 32u;
    if (tile >= PLE_WIDTH / 32u || row0 >= n_rows) return;
    const uint m = min(32u, n_rows - row0);
    const uint r0 = l32_r0(lane), c0 = l32_c0(lane), c1 = c0 + 16u;
    device bfloat* xp = const_cast<device bfloat*>(reinterpret_cast<device const bfloat*>(pemb) + ulong(row0) * HIDDEN);
    if (m <= 8u) {
        auto a = tensor(xp, dextents<int, 2>{int(HIDDEN), 8}, array<int, 2>{1, int(HIDDEN)});
        float4 o[2];
        a10_bf16_t<8u>(ple_kv, PLE_WIDTH, HIDDEN, tile, a, 0u, 64u, o, 0u);
        if (r0 < m) {
            device half* dst = y + ulong(row0 + r0) * PLE_WIDTH + tile * 32u;
            for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] = half(o[0][i]); dst[c1 + i] = half(o[1][i]); }
        }
    } else {
        auto a = tensor(xp, dextents<int, 2>{int(HIDDEN), 32}, array<int, 2>{1, int(HIDDEN)});
        float4 o[8];
        a10_bf16_t<32u>(ple_kv, PLE_WIDTH, HIDDEN, tile, a, 0u, 64u, o, 0u);
        for (uint rg = 0u; rg < 4u; ++rg) {
            const uint rr = rg * 8u + r0;
            if (rr >= m) continue;
            device half* dst = y + ulong(row0 + rr) * PLE_WIDTH + tile * 32u;
            for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] = half(o[2u * rg][i]); dst[c1 + i] = half(o[2u * rg + 1u][i]); }
        }
    }
}

// Grid rows + 9 (the last nine stage the history), 512 threads, four hidden values a thread.
[[max_total_threads_per_threadgroup(512)]]
kernel void pf_ple_gate(device const half* y [[buffer(0)]], device const half* pres [[buffer(1)]], device const float* pirms [[buffer(2)]],
                        device const uint* rows [[buffer(3)]], device const float* ple_norm_key [[buffer(4)]], device const float* ple_norm_query [[buffer(5)]],
                        device const uint* cursor [[buffer(6)]], device const float* ple_hist [[buffer(7)]], device float* pgate [[buffer(8)]],
                        device float* phist [[buffer(9)]], uint th [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    threadgroup float part[16][9];
    const uint lane = th & 31u, wid = th >> 5, n_rows = rows[0];
    if (r >= n_rows) {
        const uint back = 1u + r - n_rows;
        if (back > 9u || back > cursor[0]) return;
        for (uint s = 0u; s < STREAMS; ++s) {
            const uint ch = s * HIDDEN + 4u * th;
            *reinterpret_cast<device float4*>(phist + (back - 1u) * PLE_ROW_STRIDE + ch) =
                *reinterpret_cast<device const float4*>(ple_hist + ulong((cursor[0] - back) % PLE_RING) * PLE_ROW_STRIDE + ch);
        }
        return;
    }
    for (uint s = 0u; s < STREAMS; ++s) {
        const float4 k = half4_at(y + ulong(r) * PLE_WIDTH + s * HIDDEN + 4u * th);
        const float4 q = half4_at(pres + ((ulong(th >> 3) * STREAMS + s) * PT + r) * 32u + 4u * (th & 7u));
        const float4 a = *reinterpret_cast<device const float4*>(ple_norm_key + s * HIDDEN + 4u * th);
        const float4 b = *reinterpret_cast<device const float4*>(ple_norm_query + s * HIDDEN + 4u * th);
        const float sq = xor_sum(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w);
        const float kr = xor_sum(k.x * q.x * a.x * b.x + k.y * q.y * a.y * b.y + k.z * q.z * a.z * b.z + k.w * q.w * a.w * b.w);
        if (lane == 0u) { part[wid][s] = sq; part[wid][4u + s] = kr; }
    }
    const float4 v = half4_at(y + ulong(r) * PLE_WIDTH + STREAMS * HIDDEN + 4u * th);
    const float vv = xor_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if (lane == 0u) part[wid][8] = vv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (th >= STREAMS) return;
    auto sum = [&](uint c) { float a = 0.0f; for (uint i = 0u; i < 16u; ++i) a += part[i][c]; return a; };
    const float x = sum(4u + th) * rsqrt(sum(th) * (1.0f / HIDDEN) + RMS_EPS) * pirms[r * STREAMS + th] * 0.022097086912079608f;  // / sqrt(2048)
    const float z = sigmoidf(copysign(sqrt(fmax(fabs(x), 1e-6f)), x) * (x != 0.0f ? 1.0f : 0.0f));
    reinterpret_cast<device float2*>(pgate)[r * STREAMS + th] = float2(z, z * rsqrt(z * z * sum(8u) * (1.0f / HIDDEN) + RMS_EPS));
}

// Res += gated + silu(conv), four taps three positions apart.
[[max_total_threads_per_threadgroup(512)]]
kernel void pf_ple_out(device const half* y [[buffer(0)]], device const float* pgate [[buffer(1)]], device const uint* cursor [[buffer(2)]],
                       device const uint* rows [[buffer(3)]], device const float* ple_norm_conv [[buffer(4)]], device const ushort* ple_conv1d [[buffer(5)]],
                       device const float* phist [[buffer(6)]], device float* ple_hist [[buffer(7)]], device half* pres [[buffer(8)]],
                       device float* pirms [[buffer(9)]], uint th [[thread_index_in_threadgroup]], uint r [[threadgroup_position_in_grid]]) {
    threadgroup float part[16][STREAMS];
    const uint lane = th & 31u, n_rows = rows[0], at = cursor[0] + r;
    if (r >= n_rows) return;
    device const float2* gates = reinterpret_cast<device const float2*>(pgate);
    float4 v[4];
    for (uint k = 0u; k < 4u; ++k) v[k] = r >= 3u * k ? half4_at(y + ulong(r - 3u * k) * PLE_WIDTH + STREAMS * HIDDEN + 4u * th) : float4(0.0f);
    for (uint s = 0u; s < STREAMS; ++s) {
        const uint ch = s * HIDDEN + 4u * th;
        const float4 n = *reinterpret_cast<device const float4*>(ple_norm_conv + ch);
        device const ushort* c = ple_conv1d + ch * 4u;  // BF16 [channel][tap], the last tap the row's own
        const float4 w[4] = {bf4_at(c), bf4_at(c + 4), bf4_at(c + 8), bf4_at(c + 12)};
        float4 y4 = float4(0.0f);
        for (uint k = 0u; k < 4u; ++k) {
            if (at < 3u * k) continue;  // before the first position: zero
            float4 x;
            if (r >= 3u * k) {
                const float g = gates[(r - 3u * k) * STREAMS + s].y;
                x = float4(v[k].x * n.x * g, v[k].y * n.y * g, v[k].z * n.z * g, v[k].w * n.w * g);
            } else {
                x = *reinterpret_cast<device const float4*>(phist + (3u * k - r - 1u) * PLE_ROW_STRIDE + ch);
            }
            const uint tp = 3u - k;
            y4.x += x.x * w[0][tp]; y4.y += x.y * w[1][tp]; y4.z += x.z * w[2][tp]; y4.w += x.w * w[3][tp];
            if (k == 0u && r + PROMPT_TAIL + 9u >= n_rows) *reinterpret_cast<device float4*>(ple_hist + ulong(at % PLE_RING) * PLE_ROW_STRIDE + ch) = x;
        }
        const float g = gates[r * STREAMS + s].x;
        device half* p = pres + ((ulong(th >> 3) * STREAMS + s) * PT + r) * 32u + 4u * (th & 7u);
        float4 o = half4_at(p);
        o.x += v[0].x * g + silu(y4.x); o.y += v[0].y * g + silu(y4.y); o.z += v[0].z * g + silu(y4.z); o.w += v[0].w * g + silu(y4.w);
        put_half4(p, o);
        const float sq = xor_sum(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w);
        if (lane == 0u) part[th >> 5][s] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (th >= STREAMS) return;
    float a = 0.0f;
    for (uint i = 0u; i < 16u; ++i) a += part[i][th];
    pirms[r * STREAMS + th] = inv_rms(a);
}
