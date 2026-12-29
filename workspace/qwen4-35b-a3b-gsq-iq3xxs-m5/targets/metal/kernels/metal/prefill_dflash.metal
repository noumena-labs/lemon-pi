// The prompt pass, the drafter's context on Apple10 matmul2d.
#include "prefill.metalh"
#include "dflash.metalh"

[[max_total_threads_per_threadgroup(128)]]
kernel void pf_df_fc(device const uchar* df_fc [[buffer(0)]], device const half* pmix [[buffer(1)]],
                     device const uint* cursor [[buffer(2)]], device const uint* rows [[buffer(3)]], device float* pdc [[buffer(4)]],
                     constant uint& request_run_last_prompt_position [[buffer(5)]],
                     uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint n_rows = rows[0], bands = (n_rows + 31u) / 32u;
    const uint lane = lid & 31u, sid = lid >> 5u;
    const uint tile = (tg / bands) * 4u + sid, row0 = (tg % bands) * 32u;
    if (tile >= 64u || row0 >= n_rows || cursor[0] + row0 + 32u + DF_RING <= request_run_last_prompt_position) return;
    const uint m = min(32u, n_rows - row0);
    const uint r0 = l32_r0(lane), c0 = l32_c0(lane), c1 = c0 + 16u;
    const A10Mat<FMT_Q40> M(df_fc, HIDDEN, HIDDEN);
    device half* xp = const_cast<device half*>(pmix + ulong(row0) * HIDDEN);
    if (m <= 8u) {
        float4 o[2];
        a10_matrix_dev<FMT_Q40, 8>(M, tile, xp, HIDDEN, (device const float*)nullptr, 0u, 64u, lane, nullptr, o);
        if (r0 < m) {
            device float* dst = pdc + ulong(row0 + r0) * HIDDEN + tile * 32u;
            for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] += o[0][i]; dst[c1 + i] += o[1][i]; }
        }
    } else {
        float4 o[8];
        a10_matrix_dev<FMT_Q40, 32>(M, tile, xp, HIDDEN, (device const float*)nullptr, 0u, 64u, lane, nullptr, o);
        for (uint rg = 0u; rg < 4u; ++rg) {
            const uint rr = rg * 8u + r0;
            if (rr >= m) continue;
            device float* dst = pdc + ulong(row0 + rr) * HIDDEN + tile * 32u;
            for (uint i = 0u; i < 4u; ++i) { dst[c0 + i] += o[2u * rg][i]; dst[c1 + i] += o[2u * rg + 1u][i]; }
        }
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void pf_df_kv(device const float* pdc [[buffer(0)]], device const uint* cursor [[buffer(1)]], device const uint* rows [[buffer(2)]],
                     device const uchar* df_qkv_proj [[buffer(3)]], device const ushort* df_k_norm [[buffer(4)]],
                     device const ushort* df_context_norm [[buffer(5)]], device half* df_k [[buffer(6)]], device half* df_v [[buffer(7)]],
                     constant uint& request_run_last_prompt_position [[buffer(8)]],
                     uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint g = tg / 4u * 8u, u = 20u + tg % 4u, last = request_run_last_prompt_position;
    if (g >= rows[0] || cursor[0] + g + 8u + DF_RING <= last) return;
    // The group's rows from its first inside the ring's window (position + DF_RING > last).
    const uint skip = cursor[0] + g + DF_RING > last ? 0u : last + 1u - DF_RING - (cursor[0] + g);
    if (skip >= min(8u, rows[0] - g)) return;
    const uint r = g + skip, p0 = cursor[0] + r, n = min(8u, rows[0] - g) - skip;
    threadgroup DfQkvTg sm;
    uint row[DF_ROWS];
    for (uint k = 0u; k < DF_ROWS; ++k) row[k] = min(r + k, rows[0] - 1u);  // a tile reads 8 rows; those past the chunk are not written
    df_context_kv(pdc, row, n, p0, u, df_qkv_proj, df_k_norm, df_context_norm, df_k, df_v, sm, lid);
}
