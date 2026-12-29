// Prefill, Gated DeltaNet: pf_attn_qkv_gate -> pf_conv -> pf_tri -> pf_scan -> pf_gated -> pf_ssm_out -> pf_res, pf_lo.
#include "prefill.cuh"

// What a launch overwrites, whatever its buffers held (prefill.cu).
//! entry pf_conv
//! The convolution, and the unit keys and queries.
//! produces: pkq, pkt, pv
//! entry pf_tri
//! The blocks' triangles.
//! produces: pm, pe, pb
//! entry pf_scan
//! The state's walk.
//! produces: po
//! entry pf_gated
//! The heads' output, gated and quantized.
//! produces: xq, xs, xd

#define RING 16u
#define KHEADS 16u
#define VHEADS 32u
#define HEAD 128u
#define CONV_DIM 8192u
#define QKVZ 12288u
#define L2_EPS 1e-6f
#define TB 16u  // rows a step of the recurrence
#define RUN 64u
#define PBLOCKS (PT / TB + 1u)  // the tail is a block of its own

// The prompt's last PROMPT_TAIL rows (forge.toml `prompt_tail`) stay out of `gdn_s`.
struct PromptBlocks {
    u32 rows, set, full;  // the chunk's rows, those settled, the settled rows' blocks
    __device__ PromptBlocks(u32 rows, u32 base, u32 last)
        : rows(rows), set(base + rows > last ? rows - min(rows, PROMPT_TAIL) : rows), full((set + TB - 1u) / TB) {}
    __device__ u32 count() const { return full + (set < rows ? 1u : 0u); }
    __device__ bool tail(u32 b) const { return b == full; }
    __device__ u32 first(u32 b) const { return tail(b) ? set : b * TB; }
    __device__ u32 end(u32 b) const { return tail(b) ? rows : set; }  // a block's rows from here on are none (b = 0, a = 1)
    __device__ u32 row(u32 b, u32 i) const { return min(first(b) + i, rows - 1u); }
};

// Where index y of sixteen sits in a B fragment of m16n8k16: lane t's four are contiguous.
__device__ __forceinline__ u32 arr16(u32 y) { return (y & 6u) * 2u + (y >> 3) * 2u + (y & 1u); }

// The convolution (four taps a channel), the SiLU, and the unit q and k.
extern "C" __global__ void pf_conv(const half* __restrict__ y, const float4* __restrict__ ssm_conv1d, const u32* __restrict__ cursor, const u32* __restrict__ rows,
                                   const float* __restrict__ gdn_conv, half* __restrict__ pkq, half* __restrict__ pkt, half* __restrict__ pv) {
    const u32 lane = threadIdx.x & 31u, n_rows = rows[0], runs = (n_rows + RUN - 1u) / RUN, unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= 64u * runs) return;
    const u32 u = unit & 63u, r0 = (unit >> 6) * RUN, ch = u * HEAD + 4u * lane;
    const half* p = y + (size_t)r0 * QKVZ + ch;
    float4 h[4], x[3];
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) h[i] = ssm_conv1d[ch + i];
    #pragma unroll
    for (u32 j = 0u; j < 3u; j++) {
        x[j] = r0 ? half4(p - (size_t)(3u - j) * QKVZ) : *reinterpret_cast<const float4*>(gdn_conv + (size_t)((cursor[0] + RING - 3u + j) % RING) * CONV_DIM + ch);
    }
    #pragma unroll 1
    for (u32 b = 0u; b < RUN; b += TB) {  // a block's loads together
        uint2 z[TB];
        u32 kt[4][TB / 2u];  // the block's keys by channel: a whole sector a channel
        #pragma unroll
        for (u32 i = 0u; i < TB; i++) z[i] = *reinterpret_cast<const uint2*>(p + (size_t)min(b + i, n_rows - 1u - r0) * QKVZ);
        #pragma unroll
        for (u32 i = 0u; i < TB; i++) {
            const u32 r = r0 + b + i;
            const float4 a0 = x[0], a1 = x[1], a2 = x[2], a3 = make_float4(lo16(z[i].x), hi16(z[i].x), lo16(z[i].y), hi16(z[i].y));
            x[0] = a1; x[1] = a2; x[2] = a3;
            const float4 v = make_float4(silu(a0.x * h[0].x + a1.x * h[0].y + a2.x * h[0].z + a3.x * h[0].w), silu(a0.y * h[1].x + a1.y * h[1].y + a2.y * h[1].z + a3.y * h[1].w),
                                         silu(a0.z * h[2].x + a1.z * h[2].y + a2.z * h[2].z + a3.z * h[2].w), silu(a0.w * h[3].x + a1.w * h[3].y + a2.w * h[3].z + a3.w * h[3].w));
            if (u >= 32u) { put_half4(pv + ((size_t)(u - 32u) * PT + r) * HEAD + 4u * lane, v); continue; }
            const float a = rsqrtf(warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) + L2_EPS);
            const u32 lo = h2(v.x * a, v.y * a), hi = h2(v.z * a, v.w * a), d = 4u * lane;
            half* o = pkq + ((size_t)u * PT + r) * HEAD + (d & ~15u);
            *reinterpret_cast<u32*>(o + arr16(d & 15u)) = lo;
            *reinterpret_cast<u32*>(o + arr16((d & 15u) + 2u)) = hi;
            const u32 w = arr16(i) >> 1, odd = i & 1u;  // arr16 keeps pairs together: row i is half `odd` of word w
            const u32 c[4] = {lo & 0xffffu, lo >> 16, hi & 0xffffu, hi >> 16};
            #pragma unroll
            for (u32 e = 0u; e < 4u; e++) kt[e][w] = odd ? kt[e][w] | (c[e] << 16) : c[e];
        }
        if (u >= KHEADS && u < 32u) {
            uint4* k = reinterpret_cast<uint4*>(pkt + (((size_t)(u - KHEADS) * (PT / TB) + (r0 + b) / TB) * HEAD + 4u * lane) * TB);
            #pragma unroll
            for (u32 e = 0u; e < 4u; e++) {
                k[2u * e] = make_uint4(kt[e][0], kt[e][1], kt[e][2], kt[e][3]);
                k[2u * e + 1u] = make_uint4(kt[e][4], kt[e][5], kt[e][6], kt[e][7]);
            }
        }
        if (r0 + b + TB >= n_rows) break;
    }
}

// A head's triangle over one block of rows (`PromptBlocks`).
extern "C" __global__ void pf_tri(const half* __restrict__ pkq, const float* __restrict__ pba, const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt,
                                  const u32* __restrict__ rows, half* __restrict__ pm, half* __restrict__ pe, float4* __restrict__ pb,
                                  const u32* __restrict__ cursor, float* __restrict__ gdn_l, u32 request_run_last_prompt_position) {
    __shared__ float gram[4][2][TB][TB];  // k_n.k_t, k_n.q_t, then f(n, t)
    const PromptBlocks B(rows[0], cursor[0], request_run_last_prompt_position);
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, wid = threadIdx.x >> 5, blocks = B.count();
    const u32 unit = blockIdx.x * (blockDim.x >> 5) + wid;
    if (unit >= VHEADS * blocks) return;
    const u32 h = unit / blocks, b = unit % blocks, kh = h % KHEADS;
    float(&G)[TB][TB] = gram[wid][0];
    float(&H)[TB][TB] = gram[wid][1];
    const half* q = pkq + (size_t)kh * PT * HEAD;
    const half* k = pkq + (size_t)(KHEADS + kh) * PT * HEAD;
    const size_t lo = (size_t)B.row(b, g) * HEAD, hi = (size_t)B.row(b, g + 8u) * HEAD;
    float c[4][4];
    #pragma unroll
    for (u32 n = 0u; n < 4u; n++) { c[n][0] = c[n][1] = c[n][2] = c[n][3] = 0.0f; }
    #pragma unroll
    for (u32 x = 0u; x < 8u; x++) {
        const u32 at = x * 16u + 4u * t;
        const uint2 k0 = *reinterpret_cast<const uint2*>(k + lo + at), k1 = *reinterpret_cast<const uint2*>(k + hi + at);
        const uint2 q0 = *reinterpret_cast<const uint2*>(q + lo + at), q1 = *reinterpret_cast<const uint2*>(q + hi + at);
        const uint4 a = make_uint4(k0.x, k1.x, k0.y, k1.y);
        mma_16<false>(c[0], a, k0); mma_16<false>(c[1], a, k1); mma_16<false>(c[2], a, q0); mma_16<false>(c[3], a, q1);
    }
    #pragma unroll
    for (u32 n = 0u; n < 2u; n++) {
        const u32 col = 8u * n + 2u * t;
        G[g][col] = c[n][0]; G[g][col + 1u] = c[n][1]; G[g + 8u][col] = c[n][2]; G[g + 8u][col + 1u] = c[n][3];
        H[g][col] = c[2u + n][0]; H[g][col + 1u] = c[2u + n][1]; H[g + 8u][col] = c[2u + n][2]; H[g + 8u][col + 1u] = c[2u + n][3];
    }
    // The decay multiplies the state on every row, so it is the one factor computed to the last bit it has.
    const u32 l = lane & 15u, at = B.first(b) + l;
    float a = 1.0f, step = 0.0f;
    if (at < B.end(b)) {
        a = 1.0f + expm1f(ssm_a[h] * log1pf(expf(pba[(size_t)at * 64u + VHEADS + h] + ssm_dt[h])));
        step = sigmoidf(pba[(size_t)at * 64u + h]);
        if (B.tail(b) && lane < TB) gdn_l[((cursor[0] + at) % RING) * VHEADS + h] = a;
    }
    __syncwarp();
    // Lane n: f(n, t) for every t >= n, then the row of F and of E.
    float m[TB], F[TB], cum = 1.0f, f = 1.0f;
    #pragma unroll
    for (u32 i = 0u; i < TB; i++) {
        const float ai = __shfl_sync(0xffffffffu, a, i), bi = __shfl_sync(0xffffffffu, step, i);
        if (i <= l) cum *= ai;
        if (i > l) f *= ai;
        const float e = i < l ? 0.0f : f * H[l][i];
        F[i] = i <= l ? 0.0f : bi * f * G[l][i];
        if (lane < TB) pe[(((size_t)h * PBLOCKS + b) * TB + i) * TB + arr16(l)] = __float2half_rn(e);
        m[i] = i == l ? 1.0f : 0.0f;
    }
    if (lane < TB) pb[((size_t)h * PBLOCKS + b) * TB + l] = make_float4(step, step * cum, cum, f);
    // M (I + F) = I, a row of M a lane, every lane the column's row of F by a shuffle.
    #pragma unroll
    for (u32 i = 0u; i < TB; i++) {
        const float x = m[i];
        #pragma unroll
        for (u32 j = i + 1u; j < TB; j++) m[j] -= x * __shfl_sync(0xffffffffu, F[j], i);
        if (lane < TB) pm[(((size_t)h * PBLOCKS + b) * TB + i) * TB + arr16(l)] = __float2half_rn(x);
    }
}

// A step's operands for a head's eight warps.
struct ScanStep {
    uint4 k[256], q[256], kt[256], v[256], m[32], e[32];
    float4 p[16];
};
// The state's walk
extern "C" __global__ void pf_scan(const half* __restrict__ pkq, const half* __restrict__ pkt, const half* __restrict__ pv, const half* __restrict__ pm, const half* __restrict__ pe,
                                   const float4* __restrict__ pb, const u32* __restrict__ rows, float* __restrict__ gdn_s, half* __restrict__ po,
                                   const u32* __restrict__ cursor, float* __restrict__ gdn_k, float* __restrict__ gdn_d, u32 request_run_last_prompt_position) {
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, th = threadIdx.x, h = blockIdx.x >> 1, tile = (blockIdx.x & 1u) * 4u + (th >> 5);
    __shared__ ScanStep st[2];
    const PromptBlocks B(rows[0], cursor[0], request_run_last_prompt_position);
    const u32 kh = h % KHEADS, blocks = B.count(), row = tile * 16u + g;
    float* home = gdn_s + ((size_t)h * HEAD + row) * HEAD + 2u * t;
    float s[16][4];
    #pragma unroll
    for (u32 n = 0u; n < 16u; n++) {
        const float2 a = *reinterpret_cast<const float2*>(home + 8u * n), b = *reinterpret_cast<const float2*>(home + 8u * HEAD + 8u * n);
        s[n][0] = a.x; s[n][1] = a.y; s[n][2] = b.x; s[n][3] = b.y;
    }
    const uint4* q0 = reinterpret_cast<const uint4*>(pkq + (size_t)kh * PT * HEAD) + (th & 15u);
    const uint4* k0 = q0 + (size_t)KHEADS * PT * (HEAD / 8u);
    const uint4* v0 = reinterpret_cast<const uint4*>(pv + (size_t)h * PT * HEAD) + (th & 15u);
    const uint4* t0 = reinterpret_cast<const uint4*>(pkt + (size_t)kh * (PT / TB) * (HEAD * TB)) + th;
    const size_t tri = (size_t)h * PBLOCKS;
    uint4 n[2][5];
    const auto load = [&](u32 b) {
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            const size_t at = (size_t)B.row(b, (128u * i + th) >> 4) * (HEAD / 8u);  // a row's 16 words; the tail's own rows
            n[i][0] = k0[at]; n[i][1] = q0[at]; n[i][3] = v0[at];
            if (!B.tail(b)) n[i][2] = t0[b * 256u + 128u * i];  // the tail does not move S: no keys by channel
        }
        if (th < 32u) n[0][4] = reinterpret_cast<const uint4*>(pm + (tri + b) * (TB * TB))[th];
        else if (th < 64u) n[0][4] = reinterpret_cast<const uint4*>(pe + (tri + b) * (TB * TB))[th - 32u];
        else if (th < 80u) n[0][4] = reinterpret_cast<const uint4*>(pb + (tri + b) * TB)[th - 64u];
    };
    const auto store = [&](ScanStep& s) {
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) { const u32 at = th + 128u * i; s.k[at] = n[i][0]; s.q[at] = n[i][1]; s.kt[at] = n[i][2]; s.v[at] = n[i][3]; }
        if (th < 32u) s.m[th] = n[0][4];
        else if (th < 64u) s.e[th - 32u] = n[0][4];
        else if (th < 80u) reinterpret_cast<uint4*>(s.p)[th - 64u] = n[0][4];
    };
    load(0u);
    store(st[0]);
    __syncthreads();
    #pragma unroll 1
    for (u32 b = 0u; b < blocks; b++) {
        const ScanStep& a = st[b & 1u];
        if (b + 1u < blocks) load(b + 1u);
        const auto frag = [&](const uint4* m, u32 col) { return reinterpret_cast<const uint2*>(m)[(col * TB >> 2) + t]; };
        float4 p[2][2];
        float v[2][4];
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {  // rows 2 t, 2 t + 1 and 2 t + 8, 2 t + 9 of the block
            #pragma unroll
            for (u32 j = 0u; j < 2u; j++) {
                const u32 r = 8u * i + 2u * t + j;
                const half* z = reinterpret_cast<const half*>(a.v) + r * HEAD + row;
                p[i][j] = a.p[r];
                v[i][j] = __half2float(z[0]); v[i][2u + j] = __half2float(z[8]);
            }
        }
        float y[4][4];
        #pragma unroll
        for (u32 n = 0u; n < 4u; n++) { y[n][0] = y[n][1] = y[n][2] = y[n][3] = 0.0f; }
        #pragma unroll
        for (u32 x = 0u; x < 8u; x++) {
            const uint4 f = make_uint4(h2(s[2u * x][0], s[2u * x][1]), h2(s[2u * x][2], s[2u * x][3]), h2(s[2u * x + 1u][0], s[2u * x + 1u][1]), h2(s[2u * x + 1u][2], s[2u * x + 1u][3]));
            mma_16<false>(y[0], f, frag(a.k, 8u * g + x)); mma_16<false>(y[1], f, frag(a.k, 64u + 8u * g + x));
            mma_16<false>(y[2], f, frag(a.q, 8u * g + x)); mma_16<false>(y[3], f, frag(a.q, 64u + 8u * g + x));
        }
        float w[2][4];
        #pragma unroll
        for (u32 n = 0u; n < 2u; n++) {
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) w[n][i] = p[n][i & 1u].x * v[n][i] - p[n][i & 1u].y * y[n][i];
        }
        const uint4 wa = make_uint4(h2(w[0][0], w[0][1]), h2(w[0][2], w[0][3]), h2(w[1][0], w[1][1]), h2(w[1][2], w[1][3]));
        float d[2][4], o[2][4];
        #pragma unroll
        for (u32 n = 0u; n < 2u; n++) {
            d[n][0] = d[n][1] = d[n][2] = d[n][3] = 0.0f;
            mma_16<false>(d[n], wa, frag(a.m, 8u * n + g));
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) o[n][i] = p[n][i & 1u].z * y[2u + n][i];
        }
        const uint4 da = make_uint4(h2(d[0][0], d[0][1]), h2(d[0][2], d[0][3]), h2(d[1][0], d[1][1]), h2(d[1][2], d[1][3]));
        #pragma unroll
        for (u32 n = 0u; n < 2u; n++) mma_16<false>(o[n], da, frag(a.e, 8u * n + g));
        // S <- c_15 S + (D diag(g)) K'.
        const uint4 ga = make_uint4(h2(d[0][0] * p[0][0].w, d[0][1] * p[0][1].w), h2(d[0][2] * p[0][0].w, d[0][3] * p[0][1].w),
                                    h2(d[1][0] * p[1][0].w, d[1][1] * p[1][1].w), h2(d[1][2] * p[1][0].w, d[1][3] * p[1][1].w));
        const u32 r0 = B.first(b);
        #pragma unroll
        for (u32 n = 0u; n < 2u; n++) {
            #pragma unroll
            for (u32 i = 0u; i < 2u; i++) {
                const u32 r = r0 + 8u * n + 2u * t + i;
                if (r >= B.end(b)) continue;
                half* z = po + ((size_t)h * PT + r) * HEAD + row;
                z[0] = __float2half_rn(o[n][i]); z[8] = __float2half_rn(o[n][2u + i]);
                if (B.tail(b)) {  // the deltas a step's pending rows hold (gdn.cu)
                    float* e = gdn_d + (size_t)((cursor[0] + r) % RING) * (VHEADS * HEAD) + h * HEAD + row;
                    e[0] = d[n][i]; e[8] = d[n][2u + i];
                }
            }
        }
        if (B.tail(b)) {  // pending: S stays the state before it
            if (h < KHEADS && (blockIdx.x & 1u) == 0u)
                for (u32 i = th; i < (B.rows - B.set) * (HEAD / 4u); i += blockDim.x) {
                    const u32 r = r0 + i / (HEAD / 4u), c4 = 4u * (i % (HEAD / 4u));  // dims c4 .. c4 + 3, in arr16 order in pkq
                    const half* x = pkq + ((size_t)(KHEADS + h) * PT + r) * HEAD + (c4 & ~15u);
                    const u32 lo = *reinterpret_cast<const u32*>(x + arr16(c4 & 15u)), hi = *reinterpret_cast<const u32*>(x + arr16((c4 & 15u) + 2u));
                    *reinterpret_cast<float4*>(gdn_k + (size_t)((cursor[0] + r) % RING) * (KHEADS * HEAD) + h * HEAD + c4) =
                        make_float4(lo16(lo), hi16(lo), lo16(hi), hi16(hi));
                }
            break;
        }
        const float all = __shfl_sync(0xffffffffu, p[1][1].z, 3u);  // lane 3's last row is the block's
        #pragma unroll
        for (u32 n = 0u; n < 16u; n++) {
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) s[n][i] *= all;
            mma_16<false>(s[n], ga, frag(a.kt, 8u * n + g));
        }
        if (b + 1u < blocks) store(st[(b + 1u) & 1u]);
        __syncthreads();
    }
    #pragma unroll
    for (u32 n = 0u; n < 16u; n++) {
        *reinterpret_cast<float2*>(home + 8u * n) = make_float2(s[n][0], s[n][1]);
        *reinterpret_cast<float2*>(home + 8u * HEAD + 8u * n) = make_float2(s[n][2], s[n][3]);
    }
}

// The heads' norm, the gate, and the output projection's input under Q8_K.
extern "C" __global__ void pf_gated(const half* __restrict__ po, const half* __restrict__ y, const float4* __restrict__ ssm_norm, const u32* __restrict__ cursor,
                                    const u32* __restrict__ rows, u8* __restrict__ xq, half* __restrict__ xs, float* __restrict__ xd, float* __restrict__ gdn_conv) {
    const u32 lane = threadIdx.x & 31u, n_rows = rows[0], unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (unit >= 16u * n_rows) {
        const u32 i = unit - 16u * n_rows, back = 1u + (i >> 6), ch = (i & 63u) * HEAD + 4u * lane;
        if (back > PROMPT_TAIL + 3u || back > n_rows) return;
        *reinterpret_cast<float4*>(gdn_conv + (size_t)((cursor[0] + n_rows - back) % RING) * CONV_DIM + ch) = half4(y + (size_t)(n_rows - back) * QKVZ + ch);
        return;
    }
    const u32 sb = unit & 15u, r = unit >> 4;
    const float4 nm = ssm_norm[lane];
    float4 o[2];
    #pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        const u32 h = 2u * sb + i, ch = CONV_DIM + h * HEAD + 4u * lane;
        const float4 v = half4(po + ((size_t)h * PT + r) * HEAD + 4u * lane), z = half4(y + (size_t)r * QKVZ + ch);
        const float k = rsqrtf(warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) * (1.0f / (HEAD * HEAD)) + RMS_EPS) * 0.08838834764831845f;
        o[i] = make_float4(v.x * k * nm.x * sigmoidf(z.x), v.y * k * nm.y * sigmoidf(z.y), v.z * k * nm.z * sigmoidf(z.z), v.w * k * nm.w * sigmoidf(z.w));
    }
    // Lane l holds values 4 l .. of both heads.
    const u32 i = lane & 15u, e = lane >> 4;
    const auto take = [&](float a, float b, u32 from) { const float x = __shfl_sync(0xffffffffu, a, from), z = __shfl_sync(0xffffffffu, b, from); return e ? z : x; };
    float v[8];
    #pragma unroll
    for (u32 j = 0u; j < 2u; j++) {
        const u32 from = 2u * i + j;
        v[4u * j] = take(o[0].x, o[1].x, from); v[4u * j + 1u] = take(o[0].y, o[1].y, from);
        v[4u * j + 2u] = take(o[0].z, o[1].z, from); v[4u * j + 3u] = take(o[0].w, o[1].w, from);
    }
    put_sb(v, sb, r, PT, xq, xs, xd);  // Q8_K: ssm_out is a K-quant or IQ4_XS
}
