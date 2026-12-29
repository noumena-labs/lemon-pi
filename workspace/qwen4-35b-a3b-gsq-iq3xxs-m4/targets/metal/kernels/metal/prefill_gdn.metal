// The prompt pass, Gated DeltaNet: pf_attn_qkv_gate -> pf_conv -> pf_tri -> pf_scan -> pf_gated -> pf_ssm_out -> pf_res.
#include "prefill_gdn.metalh"

// pf_conv: the convolution (four taps a channel), the SiLU, and the unit q and k.
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_conv(device const half* y [[buffer(0)]], device const float* ssm_conv1d [[buffer(1)]], device const uint* cursor [[buffer(2)]],
                    device const uint* rows [[buffer(3)]], device const float* gdn_conv [[buffer(4)]], device half* pkq [[buffer(5)]],
                    device half* pv [[buffer(6)]], device const half* pyg [[buffer(7)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, n_rows = rows[0], runs = (n_rows + RUN - 1u) / RUN, unit = tg * 8u + (lid >> 5);
    if (unit >= 64u * runs) return;
    const uint u = unit & 63u, r0 = (unit >> 6) * RUN, ch = u * HEAD + 4u * lane;
    const uint wide = u < 32u ? 2u * KHEADS * HEAD : GROUP_COLS;  // q and k are y's, v is pyg's
    device const half* p = (u < 32u ? y + ch : pyg + (ch - 2u * KHEADS * HEAD)) + ulong(r0) * wide;
    float4 h[4], x[3];
    for (uint i = 0u; i < 4u; ++i) h[i] = reinterpret_cast<device const float4*>(ssm_conv1d)[ch + i];
    for (uint j = 0u; j < 3u; ++j)
        x[j] = r0 ? half4_at(p - ulong(3u - j) * wide)
                  : *reinterpret_cast<device const float4*>(gdn_conv + ulong((cursor[0] + RING - 3u + j) % RING) * CONV_DIM + ch);
    for (uint b = 0u; b < RUN; b += TB) {
        for (uint i = 0u; i < TB; ++i) {
            const uint r = r0 + b + i;
            const float4 a0 = x[0], a1 = x[1], a2 = x[2], a3 = half4_at(p + ulong(min(b + i, n_rows - 1u - r0)) * wide);
            x[0] = a1; x[1] = a2; x[2] = a3;
            const float4 v = float4(silu(a0.x * h[0].x + a1.x * h[0].y + a2.x * h[0].z + a3.x * h[0].w),
                                    silu(a0.y * h[1].x + a1.y * h[1].y + a2.y * h[1].z + a3.y * h[1].w),
                                    silu(a0.z * h[2].x + a1.z * h[2].y + a2.z * h[2].z + a3.z * h[2].w),
                                    silu(a0.w * h[3].x + a1.w * h[3].y + a2.w * h[3].z + a3.w * h[3].w));
            if (u >= 32u) { put_half4(pv + (ulong(u - 32u) * PT + r) * HEAD + 4u * lane, v); continue; }
            const float a = rsqrt(xor_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) + L2_EPS);
            put_half4(pkq + (ulong(u) * PT + r) * HEAD + 4u * lane, float4(v.x * a, v.y * a, v.z * a, v.w * a));
        }
        if (r0 + b + TB >= n_rows) break;
    }
}

// pf_tri: a head's triangle over one block of rows, a simdgroup a (head, block).
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_tri(device const half* pkq [[buffer(0)]], device const float* pba [[buffer(1)]], device const float* ssm_a [[buffer(2)]],
                   device const float* ssm_dt [[buffer(3)]], device const uint* rows [[buffer(4)]], device half* pm [[buffer(5)]],
                   device half* pe [[buffer(6)]], device float* pb [[buffer(7)]], device const uint* cursor [[buffer(8)]],
                   device float* gdn_l [[buffer(9)]], constant uint& request_run_last_prompt_position [[buffer(10)]],
                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup float gram[4][2][TB][TB];
    const PromptBlocks B(rows[0], cursor[0], request_run_last_prompt_position);
    const uint lane = lid & 31u, wid = lid >> 5, blocks = B.count(), unit = tg * 4u + wid;
    if (unit >= VHEADS * blocks) return;  // a whole simdgroup
    const uint h = unit / blocks, b = unit % blocks, kh = h % KHEADS, l = lane & 15u, which = lane >> 4;
    device const half* k = pkq + (ulong(KHEADS + kh) * PT + B.row(b, l)) * HEAD;
    device const half* other = pkq + ulong(which ? kh : KHEADS + kh) * PT * HEAD;
    float c[TB];
    for (uint t = 0u; t < TB; ++t) c[t] = 0.0f;
    for (uint x = 0u; x < HEAD; x += 4u) {
        const float4 kn = half4_at(k + x);
        for (uint t = 0u; t < TB; ++t) {
            const float4 o = half4_at(other + B.row(b, t) * HEAD + x);
            float s = c[t];
            s = fma(kn.x, o.x, s); s = fma(kn.y, o.y, s); s = fma(kn.z, o.z, s); s = fma(kn.w, o.w, s);
            c[t] = s;
        }
    }
    for (uint t = 0u; t < TB; ++t) gram[wid][which][l][t] = c[t];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    // The decay multiplies the state on every row, so it is the one factor computed to the last bit it has.
    const uint at = B.first(b) + l;
    float a = 1.0f, step = 0.0f;
    if (at < B.end(b)) {
        a = gdn_decay(ssm_a[h], pba[ulong(at) * BA_OUT + VHEADS + h] + ssm_dt[h]);
        step = sigmoidf(pba[ulong(at) * BA_OUT + h]);
        if (B.tail(b) && lane < TB) gdn_l[((cursor[0] + at) % RING) * VHEADS + h] = a;
    }
    // Lane n: f(n, t) for every t >= n, then the row of F and of E.
    const ulong blk = (ulong(h) * PBLOCKS + b) * (TB * TB);
    float m[TB], F[TB], cum = 1.0f, f = 1.0f;
    for (uint i = 0u; i < TB; ++i) {
        const float ai = simd_shuffle(a, ushort(i)), bi = simd_shuffle(step, ushort(i));
        if (i <= l) cum *= ai;
        if (i > l) f *= ai;
        const float e = i < l ? 0.0f : f * gram[wid][1][l][i];
        F[i] = i <= l ? 0.0f : bi * f * gram[wid][0][l][i];
        if (lane < TB) pe[blk + i * TB + l] = half(e);
        m[i] = i == l ? 1.0f : 0.0f;
    }
    if (lane < TB) reinterpret_cast<device float4*>(pb)[(ulong(h) * PBLOCKS + b) * TB + l] = float4(step, step * cum, cum, f);
    // M (I + F) = I, a row of M a lane: right-looking, so a step's updates are independent.
    for (uint i = 0u; i < TB; ++i) {
        const float xi = m[i];
        for (uint j = i + 1u; j < TB; ++j) m[j] -= xi * simd_shuffle(F[j], ushort(i));
        if (lane < TB) pm[blk + i * TB + l] = half(xi);
    }
}

// pf_scan: the state's walk.
#define SCAN_ROWS 32u
#define SCAN_THREADS 128u
struct ScanStep {
    half kq[2u * TB * HEAD];  // rows 0..15 the block's keys, 16..31 its queries
    half sh[SCAN_ROWS * HEAD];  // S as half; then Y [32][32] floats and G [32][16] halves
    half v[TB * SCAN_ROWS];  // [t][row]
    half m[TB * TB];
    half e[TB * TB];
    float4 p[TB];
};
[[max_total_threads_per_threadgroup(128)]]
kernel void pf_scan(device const half* pkq [[buffer(0)]], device const half* pv [[buffer(1)]], device const half* pm [[buffer(2)]],
                    device const half* pe [[buffer(3)]], device const float* pb [[buffer(4)]], device const uint* rows [[buffer(5)]],
                    device float* gdn_s [[buffer(6)]], device half* po [[buffer(7)]], device const uint* cursor [[buffer(8)]],
                    device float* gdn_k [[buffer(9)]], device float* gdn_d [[buffer(10)]], constant uint& request_run_last_prompt_position [[buffer(11)]],
                    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup ScanStep st;
    constexpr ushort R = ushort(SCAN_ROWS), D = ushort(HEAD), T = ushort(TB);
    const PromptBlocks B(rows[0], cursor[0], request_run_last_prompt_position);
    const uint h = tg >> 2, side = tg & 3u, kh = h % KHEADS, blocks = B.count();
    const uint lr = lid >> 2, part = lid & 3u, row = side * SCAN_ROWS + lr;
    device float* home = gdn_s + (ulong(h) * HEAD + side * SCAN_ROWS) * HEAD;
    threadgroup float* yt = reinterpret_cast<threadgroup float*>(st.sh);
    threadgroup half* gt = st.sh + 2u * SCAN_ROWS * 2u * TB;  // G [32][16], after Y's 4 KB

    const uint lane = lid & 31u, sid = lid >> 5, er = a9_row(lane), ec = a9_col(lane), c0 = 32u * sid;
    simdgroup_float8x8 S[4][4];  // [row tile][column tile]
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 4u; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 4u; ++j) simdgroup_load(S[i][j], home + 8u * i * HEAD + c0 + 8u * j, HEAD);
    device const half* q0 = pkq + ulong(kh) * PT * HEAD;
    device const half* k0 = pkq + ulong(KHEADS + kh) * PT * HEAD;
    device const half* v0 = pv + ulong(h) * PT * HEAD + side * SCAN_ROWS;
    for (uint b = 0u; b < blocks; ++b) {
        const uint r0 = B.first(b);
        const bool tail = B.tail(b);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // the last update has read kq and G
        for (uint i = lid; i < 2u * TB * HEAD / 8u; i += SCAN_THREADS) {  // 32 rows x 16 runs of 8 halves
            const uint r = i >> 4, c8 = (i & 15u) * 8u;
            device const half* src = (r < TB ? k0 : q0) + ulong(B.row(b, r & (TB - 1u))) * HEAD + c8;
            *reinterpret_cast<threadgroup uint4*>(st.kq + r * HEAD + c8) = *reinterpret_cast<device const uint4*>(src);
        }
        if (lid < TB * SCAN_ROWS / 8u) {  // 16 rows x 8 runs of 8 values
            const uint vr = lid / (SCAN_ROWS / 8u), vc = (lid % (SCAN_ROWS / 8u)) * 8u;
            *reinterpret_cast<threadgroup uint4*>(st.v + vr * SCAN_ROWS + vc) = *reinterpret_cast<device const uint4*>(v0 + ulong(B.row(b, vr)) * HEAD + vc);
        }
        {
            const ulong blk = (ulong(h) * PBLOCKS + b) * (TB * TB);
            for (uint i = lid; i < TB * TB; i += SCAN_THREADS) { st.m[i] = pm[blk + i]; st.e[i] = pe[blk + i]; }
            if (lid < 4u * TB) reinterpret_cast<threadgroup float*>(st.p)[lid] = pb[(ulong(h) * PBLOCKS + b) * TB * 4u + lid];
        }
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j)
                *reinterpret_cast<threadgroup half2*>(st.sh + (8u * i + er) * HEAD + c0 + 8u * j + ec) =
                    half2(S[i][j].thread_elements()[0], S[i][j].thread_elements()[1]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {  // Y = S [K; Q]'
            simdgroup_float8x8 y[4];
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) y[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < HEAD; kk += 8u) {
                simdgroup_half8x8 a, bk;
                simdgroup_load(a, st.sh + 8u * sid * HEAD + kk, HEAD);
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_load(bk, st.kq + 8u * j * HEAD + kk, HEAD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(y[j], a, bk, y[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup has read S's halves
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_store(y[j], yt + 8u * sid * 2u * TB + 8u * j, 2u * TB);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // W = b v - b c S k (half), D = W M, out = c S q + D E, the update's G = D diag(g) (half).
        float w[TB];
        for (uint t = 0u; t < TB; ++t) w[t] = float(half(st.p[t].x * float(st.v[t * SCAN_ROWS + lr]) - st.p[t].y * yt[lr * 2u * TB + t]));
        float d4[4];  // this lane's D[i], i = 4 part + j
        for (uint j = 0u; j < 4u; ++j) {
            const uint i = 4u * part + j;
            float x = 0.0f;
            for (uint n = 0u; n < TB; ++n) x = fma(w[n], float(st.m[i * TB + n]), x);
            d4[j] = x;
        }
        float dh[TB];  // the row's D as halves, from its four lanes
        for (uint src = 0u; src < 4u; ++src)
            for (uint j = 0u; j < 4u; ++j) dh[4u * src + j] = float(half(simd_shuffle(d4[j], ushort((lid & 31u & ~3u) + src))));
        for (uint j = 0u; j < 4u; ++j) {
            const uint t = 4u * part + j;
            float o = st.p[t].z * yt[lr * 2u * TB + TB + t];
            for (uint n = 0u; n < TB; ++n) o = fma(dh[n], float(st.e[t * TB + n]), o);
            if (r0 + t < B.end(b)) {
                po[(ulong(h) * PT + r0 + t) * HEAD + row] = half(o);
                if (tail) gdn_d[((cursor[0] + r0 + t) % RING) * (VHEADS * HEAD) + h * HEAD + row] = d4[j];
            }
            gt[lr * TB + t] = half(d4[j] * st.p[t].w);
        }
        if (tail) {  // pending: S stays the state before it
            if (h < KHEADS && side == 0u)
                for (uint i = lid; i < (B.rows - B.set) * (HEAD / 4u); i += SCAN_THREADS) {
                    const uint t = r0 + i / (HEAD / 4u), c4 = 4u * (i % (HEAD / 4u));
                    *reinterpret_cast<device float4*>(gdn_k + ((cursor[0] + t) % RING) * (KHEADS * HEAD) + h * HEAD + c4) = half4_at(k0 + ulong(t) * HEAD + c4);
                }
            break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float all = st.p[TB - 1u].z;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < 4u; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) { S[i][j].thread_elements()[0] *= all; S[i][j].thread_elements()[1] *= all; }
        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < TB; kk += 8u) {
            simdgroup_half8x8 ga[4], kb[4];
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ga[i], gt + 8u * i * TB + kk, TB);
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(kb[j], st.kq + kk * HEAD + c0 + 8u * j, HEAD);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_multiply_accumulate(S[i][j], ga[i], kb[j], S[i][j]);
        }
        if (b + 1u == B.full)
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 4u; ++j) simdgroup_store(S[i][j], home + 8u * i * HEAD + c0 + 8u * j, HEAD);
    }
}

// pf_gated: the heads' norm, the gate, and the output projection's half input (`xq` [4128][4096]).
[[max_total_threads_per_threadgroup(256)]]
kernel void pf_gated(device const half* po [[buffer(0)]], device const half* y [[buffer(1)]], device const float* ssm_norm [[buffer(2)]],
                     device const uint* cursor [[buffer(3)]], device const uint* rows [[buffer(4)]], device half* xq [[buffer(5)]],
                     device float* gdn_conv [[buffer(6)]], device const half* pyg [[buffer(7)]],
                     uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, n_rows = rows[0], unit = tg * 8u + (lid >> 5);
    if (unit >= 16u * n_rows) {
        const uint i = unit - 16u * n_rows, back = 1u + (i >> 6), ch = (i & 63u) * HEAD + 4u * lane;
        if (back > PROMPT_TAIL + 3u || back > n_rows) return;
        *reinterpret_cast<device float4*>(gdn_conv + ulong((cursor[0] + n_rows - back) % RING) * CONV_DIM + ch) =
            half4_at(ch < 2u * KHEADS * HEAD ? y + ulong(n_rows - back) * (2u * KHEADS * HEAD) + ch : pyg + ulong(n_rows - back) * GROUP_COLS + ch - 2u * KHEADS * HEAD);
        return;
    }
    const uint sb = unit & 15u, r = unit >> 4;
    const float4 nm = reinterpret_cast<device const float4*>(ssm_norm)[lane];
    for (uint i = 0u; i < 2u; ++i) {
        const uint h = 2u * sb + i, ch = VHEADS * HEAD + h * HEAD + 4u * lane;  // pyg: v, then the gate
        const float4 v = half4_at(po + (ulong(h) * PT + r) * HEAD + 4u * lane), z = half4_at(pyg + ulong(r) * GROUP_COLS + ch);
        const float k = rsqrt(xor_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) * (1.0f / (HEAD * HEAD)) + RMS_EPS) * 0.08838834764831845f;
        const half4 hv = half4(float4(v.x * k * nm.x * sigmoidf(z.x), v.y * k * nm.y * sigmoidf(z.y), v.z * k * nm.z * sigmoidf(z.z), v.w * k * nm.w * sigmoidf(z.w)));
        *reinterpret_cast<device half4*>(xq + ulong(r) * (VHEADS * HEAD) + h * HEAD + 4u * lane) = hv;
    }
}
