// Gated DeltaNet, one layer, ROWS token rows: hc_up_gdn (mixer.cu) -> gdn_in -> gdn_step -> gdn_out.
#include "mixer.cuh"

#define RING 16u
#define KHEADS 16u
#define VHEADS 32u
#define HEAD 128u
#define CONV_DIM 8192u
#define L2_EPS 1e-6f

// 320 threads (352 with the tap): a warp a 16-row tile of the 12288 x 2048 projection.
#define IN_WARPS 10u
template<class W, bool TAP> __device__ __forceinline__ void gdn_in_body(const u32* __restrict__ verify_rows, const u8* __restrict__ mix_q8, const u8* __restrict__ attn_qkv_gate,
                                  const float4* __restrict__ ssm_conv1d, const u32* __restrict__ cursor, float* __restrict__ gdn_conv,
                                  float* __restrict__ co, float* __restrict__ gz, const u8* __restrict__ df_fc, float* __restrict__ df_c, const u32* __restrict__ tree) {
    __shared__ ActStage<ROWS, 8u> act;
    constexpr u32 WARPS = TAP ? IN_WARPS + 1u : IN_WARPS;
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, tile = blockIdx.x * WARPS + (threadIdx.x >> 5);
    const bool live = tile < 768u, conv = tile < CONV_DIM / 16u;
    const u32 ch = tile * 16u + g;
    const u8* p = attn_qkv_gate + (size_t)tile * 8u * W::BYTES;
    W w;
    if (live) w.load(p, lane);
    for (u32 i = threadIdx.x; i < sizeof(act) / 16u; i += blockDim.x) reinterpret_cast<uint4*>(&act)[i] = __ldcg(reinterpret_cast<const uint4*>(mix_q8) + i);
    float4 taps[2] = {};
    float hist[2][3] = {};
    if (conv) {
        #pragma unroll
        for (u32 e = 0u; e < 2u; e++) {
            taps[e] = ssm_conv1d[ch + 8u * e];
            #pragma unroll
            for (u32 j = 0u; j < 3u; j++) hist[e][j] = gdn_conv[(size_t)((cursor[0] + RING - 3u + j) % RING) * CONV_DIM + ch + 8u * e];
        }
    }
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (TAP) {
        if (tile >= 768u && tile < 896u) {
            const u8* f = df_fc + (size_t)(tile - 768u) * 8u * TileG::BYTES;
            TileG v;
            v.load(f, lane);
            #pragma unroll 1
            for (u32 s = 0u; s < 8u; s++) {
                TileG next = v;
                if (s < 7u) next.load(f + (s + 1u) * TileG::BYTES, lane);
                tile_sb(v, act, s, acc, Cols::plain(ROWS));
                v = next;
            }
            #pragma unroll
            for (u32 i = 0u; i < 4u; i++) {
                const u32 r = 2u * t + (i & 1u);
                if (r < verify_rows[0]) df_c[(size_t)r * HIDDEN + ch - 12288u + 8u * (i >> 1)] += acc[i];
            }
        }
    }
    if (!live) return;
    #pragma unroll 1
    for (u32 s = 0u; s < 8u; s++) {
        W next = w;
        if (s < 7u) next.load(p + (s + 1u) * W::BYTES, lane);
        tile_sb(w, act, s, acc);
        w = next;
    }
    if (!conv) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            const u32 r = 2u * t + (i & 1u);
            if (r < verify_rows[0]) gz[(size_t)r * (VHEADS * HEAD) + ch - CONV_DIM + 8u * (i >> 1)] = sigmoidf(acc[i]);
        }
        return;
    }
    // The channel's rows: a lane holds two of the step's (r = 2t, 2t + 1).
    const u32 nrows = verify_rows[0], base = cursor[0];
    u32 anc[2][3], dep[2];
    #pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        const u32 r = 2u * t + i;
        u32 at = r;
        dep[i] = r < nrows ? (tree[r] >> 8) & 0xffu : 0u;
        #pragma unroll
        for (u32 j = 0u; j < 3u; j++) { if (j < dep[i]) at = (tree[at] >> 16) & 0xffu; anc[i][j] = at; }
    }
    #pragma unroll
    for (u32 e = 0u; e < 2u; e++) {
        const float4 h = taps[e];
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            const u32 r = 2u * t + i;
            float w[3];
            #pragma unroll
            for (u32 j = 1u; j <= 3u; j++) {
                const u32 at = anc[i][j - 1u], src = (lane & ~3u) | ((at >> 1) & 3u);
                const float v0 = __shfl_sync(0xffffffffu, acc[2u * e], src), v1 = __shfl_sync(0xffffffffu, acc[2u * e + 1u], src);
                float v = (at & 1u) ? v1 : v0;
                if (j > dep[i]) { const u32 k = 3u + dep[i] - j; v = k == 0u ? hist[e][0] : k == 1u ? hist[e][1] : hist[e][2]; }
                w[3u - j] = v;
            }
            const float self = acc[2u * e + i];
            if (r < nrows) {
                gdn_conv[(size_t)((base + r) % RING) * CONV_DIM + ch + 8u * e] = self;
                co[(size_t)r * CONV_DIM + ch + 8u * e] = silu(w[0] * h.x + w[1] * h.y + w[2] * h.z + self * h.w);
            }
        }
    }
}

// Grid 77 (770 warps, 768 tiles).
extern "C" __global__ void gdn_in_q4k(const u32* __restrict__ verify_rows, const u8* __restrict__ mix_q8, const u8* __restrict__ attn_qkv_gate,
                                  const float4* __restrict__ ssm_conv1d, const u32* __restrict__ cursor, float* __restrict__ gdn_conv, float* __restrict__ co, float* __restrict__ gz, const u32* __restrict__ tree) {
    gdn_in_body<TileK<0u>, false>(verify_rows, mix_q8, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, nullptr, nullptr, tree);
}
extern "C" __global__ void gdn_in_q5k(const u32* __restrict__ verify_rows, const u8* __restrict__ mix_q8, const u8* __restrict__ attn_qkv_gate,
                                  const float4* __restrict__ ssm_conv1d, const u32* __restrict__ cursor, float* __restrict__ gdn_conv, float* __restrict__ co, float* __restrict__ gz, const u32* __restrict__ tree) {
    gdn_in_body<TileK<1u>, false>(verify_rows, mix_q8, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, nullptr, nullptr, tree);
}
extern "C" __global__ void gdn_in_iq4xs(const u32* __restrict__ verify_rows, const u8* __restrict__ mix_q8, const u8* __restrict__ attn_qkv_gate,
                                  const float4* __restrict__ ssm_conv1d, const u32* __restrict__ cursor, float* __restrict__ gdn_conv, float* __restrict__ co, float* __restrict__ gz, const u32* __restrict__ tree) {
    gdn_in_body<TileI4, false>(verify_rows, mix_q8, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, nullptr, nullptr, tree);
}
extern "C" __global__ void gdn_in_tap_q5k(const u32* __restrict__ verify_rows, const u8* __restrict__ mix_q8, const u8* __restrict__ attn_qkv_gate,
                                      const float4* __restrict__ ssm_conv1d, const u32* __restrict__ cursor, float* __restrict__ gdn_conv, float* __restrict__ co, float* __restrict__ gz,
                                      const u8* __restrict__ df_fc, float* __restrict__ df_c, const u32* __restrict__ tree) {
    gdn_in_body<TileK<1u>, true>(verify_rows, mix_q8, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, df_fc, df_c, tree);
}
extern "C" __global__ void gdn_in_tap_iq4xs(const u32* __restrict__ verify_rows, const u8* __restrict__ mix_q8, const u8* __restrict__ attn_qkv_gate,
                                      const float4* __restrict__ ssm_conv1d, const u32* __restrict__ cursor, float* __restrict__ gdn_conv, float* __restrict__ co, float* __restrict__ gz,
                                      const u8* __restrict__ df_fc, float* __restrict__ df_c, const u32* __restrict__ tree) {
    gdn_in_body<TileI4, true>(verify_rows, mix_q8, attn_qkv_gate, ssm_conv1d, cursor, gdn_conv, co, gz, df_fc, df_c, tree);
}

// Sums of 32 values a lane over the warp, value i left in lane i.
template<u32 N> __device__ __forceinline__ void scatter_step(float* v) {
    const bool up = (threadIdx.x & N) != 0u;
    #pragma unroll
    for (u32 i = 0u; i < N; i++) {
        const float keep = up ? v[i + N] : v[i], give = up ? v[i] : v[i + N];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, give, N);
    }
}
__device__ __forceinline__ float scatter32(float* v) {
    scatter_step<16u>(v); scatter_step<8u>(v); scatter_step<4u>(v); scatter_step<2u>(v); scatter_step<1u>(v);
    return v[0];
}
__device__ __forceinline__ float dot4(const float4& a, const float4& b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// Grid VHEADS * GDN_SPLIT, 256 threads: a value head's 128 x 128 state in GDN_SPLIT parts of state rows, a CTA a part.
#ifndef GDN_SPLIT
#define GDN_SPLIT 2u
#endif
#ifndef GDN_OUT_PF
#define GDN_OUT_PF 32768u
#endif
#define SPLIT_ROWS (HEAD / GDN_SPLIT)  // state rows of a CTA
#define SPLIT_ROUNDS (SPLIT_ROWS / 32u)  // rounds of four state rows a warp, 8 warps
static_assert(GDN_SPLIT == 1u || GDN_SPLIT == 2u || GDN_SPLIT == 4u, "a part holds whole rounds of every warp");
static_assert(sizeof(ActStage<ROWS, 16u>) <= ROWS * 4608u, "planes.cuh gated_q8");
template<class W, u32 R> __device__ __forceinline__ void step_part(u32 rows, const float* __restrict__ co, const float* __restrict__ gz, const i64* __restrict__ ba_sum,
                                   const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_norm,
                                   const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, float* __restrict__ gdn_s,
                                   float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                   float* __restrict__ gated, u8* __restrict__ gated_q8, u32* __restrict__ gated_ticket, const u32* __restrict__ tree, const u8* __restrict__ ssm_out) {
    // A state row's items padded by one: the recurrence's reads, a thread a state row, then fall in distinct banks.
    constexpr u32 GRAM_ITEMS = R * (R + 2u), UWS = 2u * R + 1u;
    __shared__ float uw[SPLIT_ROWS * UWS + 32u];  // [state row of the part][u_0.., w_0..]: S k_r, S q_r
    __shared__ float gram[(GRAM_ITEMS + 31u) / 32u * 32u];
    __shared__ float decay[R], beta[R];
    __shared__ u32 last;
    const u32 th = threadIdx.x, lane = th & 31u, wid = th >> 5, h = blockIdx.x / GDN_SPLIT, part = blockIdx.x % GDN_SPLIT, kh = h % KHEADS;
    const u32 round0 = part * (SPLIT_ROWS / 4u) + wid * SPLIT_ROUNDS;
    const u32 p0 = cursor[0], prev = gdn_prev[0], pending = p0 - prev;
    float4* s = reinterpret_cast<float4*>(gdn_s) + (size_t)h * HEAD * 32u;
    float4 v[SPLIT_ROUNDS][4];
    #pragma unroll
    for (u32 i = 0u; i < 4u * SPLIT_ROUNDS; i++) v[i >> 2][i & 3u] = s[(round0 * 4u + i) * 32u + lane];
    float4 q[R], k[R];
    #pragma unroll
    for (u32 r = 0u; r < R; r++) {
        q[r] = reinterpret_cast<const float4*>(co + (size_t)r * CONV_DIM)[kh * 32u + lane];
        k[r] = reinterpret_cast<const float4*>(co + (size_t)r * CONV_DIM + KHEADS * HEAD)[kh * 32u + lane];
    }
    if (th < rows) {
        // The decay multiplies the state on every token, so it is the one factor computed to the last bit it has.
        const float a = fix_get(ba_sum[th * 64u + VHEADS + h], FIX) + ssm_dt[h];
        decay[th] = 1.0f + expm1f(ssm_a[h] * log1pf(expf(a)));
        beta[th] = sigmoidf(fix_get(ba_sum[th * 64u + h], FIX));
    }
    // The pending rows, oldest first.
    float4 pk[R];
    float ps[R], scale = 1.0f;
    #pragma unroll
    for (u32 i = R; i-- > 0u;) {
        const bool on = i < pending;
        const u32 at = (prev + i) % RING;
        pk[i] = on ? reinterpret_cast<const float4*>(gdn_k + (size_t)at * (KHEADS * HEAD))[kh * 32u + lane] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        ps[i] = scale;
        if (on) scale *= gdn_l[at * VHEADS + h];
    }
    // Gram products: k_i . k_t (t >= i) at [i][t + 1], k_i . q_t at [R - 1 - i][R - 1 - t], q_t . q_t after them.
    #pragma unroll
    for (u32 b = 0u; b < GRAM_ITEMS; b += 32u) {
        if (wid != b / 32u) continue;
        {
            float it[32];
            #pragma unroll
            for (u32 j = 0u; j < 32u; j++) {
                const u32 n = b + j, i = n / (R + 1u), c = n % (R + 1u);
                it[j] = n >= GRAM_ITEMS ? 0.0f : n >= R * (R + 1u) ? dot4(q[(n - R * (R + 1u)) % R], q[(n - R * (R + 1u)) % R])
                        : c > i ? dot4(k[i % R], k[(c - 1u) % R]) : dot4(k[(R - 1u - i) % R], q[(R - 1u - c) % R]);
            }
            gram[b + lane] = scatter32(it);
        }
    }
    constexpr u32 CHUNK = 2u * R >= 32u ? 1u : 32u / (2u * R);
    #pragma unroll
    for (u32 j = 0u; j < SPLIT_ROUNDS; j++) {
        float4 pd[R];
        #pragma unroll
        for (u32 n = 0u; n < R; n++) {
            pd[n] = n < pending ? reinterpret_cast<const float4*>(gdn_d + (size_t)((prev + n) % RING) * (VHEADS * HEAD))[h * 32u + round0 + j] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        #pragma unroll
        for (u32 c = 0u; c < 4u; c += CHUNK) {
            float it[32];
            #pragma unroll
            for (u32 n = 2u * R * CHUNK; n < 32u; n++) it[n] = 0.0f;
            #pragma unroll
            for (u32 i = c; i < c + CHUNK; i++) {
                float4 x = v[j][i];
                x.x *= scale; x.y *= scale; x.z *= scale; x.w *= scale;
                #pragma unroll
                for (u32 n = 0u; n < R; n++) {
                    const float d = ps[n] * (i == 0u ? pd[n].x : i == 1u ? pd[n].y : i == 2u ? pd[n].z : pd[n].w);
                    x.x += d * pk[n].x; x.y += d * pk[n].y; x.z += d * pk[n].z; x.w += d * pk[n].w;
                }
                if (pending) s[((round0 + j) * 4u + i) * 32u + lane] = x;
                #pragma unroll
                for (u32 r = 0u; r < R; r++) {
                    it[(i - c) * 2u * R + r] = dot4(x, k[r]);
                    it[(i - c) * 2u * R + R + r] = dot4(x, q[r]);
                }
            }
            const float y = scatter32(it);
            if (lane < 2u * R * CHUNK) uw[(((wid * SPLIT_ROUNDS + j) * 4u + c) + lane / (2u * R)) * UWS + lane % (2u * R)] = y;
        }
    }
    __syncthreads();
    if (th >= SPLIT_ROWS) {  // idle through the recurrence, and so is DRAM
        const u8* nb = ssm_out + (size_t)blockIdx.x * 32u * W::BYTES;
        for (u32 o = (th - SPLIT_ROWS) * 128u; o < GDN_OUT_PF; o += (blockDim.x - SPLIT_ROWS) * 128u) asm volatile("prefetch.global.L2 [%0];" :: "l"(nb + o));
    }
    const u32 r = wid;
    {
        float ik[R], iq[R];
        #pragma unroll
        for (u32 n = 0u; n < R; n++) {
            ik[n] = rsqrtf(gram[n * (R + 1u) + n + 1u] + L2_EPS);
            iq[n] = rsqrtf(gram[R * (R + 1u) + n] + L2_EPS);
        }
        // The recurrence once, a thread a state row.
        if (th < SPLIT_ROWS) {
            const u32 row = th, col = h * HEAD + part * SPLIT_ROWS + row;
            float vv[R], d[R];
            #pragma unroll
            for (u32 t = 0u; t < R; t++) vv[t] = t < rows ? co[(size_t)t * CONV_DIM + 2u * KHEADS * HEAD + col] : 0.0f;
            #pragma unroll
            for (u32 t = 0u; t < R; t++) {
                if (t >= rows) break;
                const u32 anc = tree[t] & 0xffu;
                float cum = 1.0f;
                #pragma unroll
                for (u32 n = 0u; n <= t; n++) if ((anc >> n) & 1u) cum *= decay[n];
                const float yx = __fmul_rn(uw[row * UWS + t], ik[t]), zx = __fmul_rn(uw[row * UWS + R + t], iq[t]);
                float y = __fmul_rn(cum, yx), z = __fmul_rn(cum, zx), f = 1.0f;
                u32 after = t;
                #pragma unroll
                for (u32 n = t; n-- > 0u;) {
                    if (!((anc >> n) & 1u)) continue;
                    f = __fmul_rn(f, decay[after]);
                    after = n;
                    const float fd = __fmul_rn(f, d[n]);
                    const float gy = __fmul_rn(__fmul_rn(gram[n * (R + 1u) + t + 1u], ik[n]), ik[t]), gz2 = __fmul_rn(__fmul_rn(gram[(R - 1u - n) * (R + 1u) + R - 1u - t], ik[n]), iq[t]);
                    y = __fmaf_rn(fd, gy, y);
                    z = __fmaf_rn(fd, gz2, z);
                }
                d[t] = __fmul_rn(beta[t], __fsub_rn(vv[t], y));
                const float c = __fmul_rn(__fmul_rn(gram[(R - 1u - t) * (R + 1u) + R - 1u - t], ik[t]), iq[t]);
                const float o = __fmaf_rn(d[t], c, z);
                gdn_d[(size_t)((p0 + t) % RING) * (VHEADS * HEAD) + col] = d[t];
                gated[(size_t)t * (VHEADS * HEAD) + col] = o;
            }
        }
        if (r < rows) {
            const u32 at = (p0 + r) % RING;
            if (part == 0u && lane == 0u) gdn_l[at * VHEADS + h] = decay[r];
            if (part == 0u && h < KHEADS) {
                const float4 x = reinterpret_cast<const float4*>(co + (size_t)r * CONV_DIM + KHEADS * HEAD)[kh * 32u + lane];
                reinterpret_cast<float4*>(gdn_k + (size_t)at * (KHEADS * HEAD))[kh * 32u + lane] = make_float4(x.x * ik[r], x.y * ik[r], x.z * ik[r], x.w * ik[r]);
            }
        }
    }
    // The head's norm and gdn_out's stage in one finish.
    {
        __threadfence();
        __syncthreads();
        if (th == 0u) {
            last = atomicAdd(gated_ticket + h / 2u, 1u) == 2u * GDN_SPLIT - 1u;
            if (last) gated_ticket[h / 2u] = 0u;
        }
        __syncthreads();
        if (!last || r >= rows) return;
        __threadfence();
    }
    const u32 sb = h / 2u;
    float4* prow = reinterpret_cast<float4*>(gated + (size_t)r * (VHEADS * HEAD)) + sb * 64u + lane;
    float4 pv[2] = {__ldcg(prow), __ldcg(prow + 32u)};
    const float4 nw = reinterpret_cast<const float4*>(ssm_norm)[lane];
    #pragma unroll
    for (u32 e = 0u; e < 2u; e++) {
        const float4 x = pv[e];
        float sq = __fmaf_rn(x.w, x.w, __fmaf_rn(x.z, x.z, __fmaf_rn(x.y, x.y, __fmul_rn(x.x, x.x))));
        #pragma unroll
        for (u32 k = 16u; k; k >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, k);
        const float inv = rsqrtf(sq * (1.0f / (HEAD * HEAD)) + RMS_EPS) * 0.08838834764831845f;  // out / sqrt(128), then its RMS
        const float4 gate = reinterpret_cast<const float4*>(gz + (size_t)r * (VHEADS * HEAD))[(2u * sb + e) * 32u + lane];
        pv[e] = make_float4(x.x * inv * nw.x * gate.x, x.y * inv * nw.y * gate.y, x.z * inv * nw.z * gate.z, x.w * inv * nw.w * gate.w);
        __stcg(prow + 32u * e, pv[e]);
    }
    const float4 v0 = pv[0], v1 = pv[1];
    float a = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))), fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    #pragma unroll
    for (u32 k = 16u; k; k >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, k));
    auto* img = reinterpret_cast<ActStage<ROWS, 16u>*>(gated_q8);
    const u32 bits = __float_as_uint(a);
    img->put(r, sb * 64u + lane, v0, q8_inv(bits));
    img->put(r, sb * 64u + lane + 32u, v1, q8_inv(bits));
    if (lane == 0u) img->dx[sb][r] = q8_step(bits);
}

// An entry a format of ssm_out, whose first bytes the idle threads prefetch.
template<class W> __device__ __forceinline__ void gdn_step_body(const u32* __restrict__ verify_rows, const float* __restrict__ co, const float* __restrict__ gz, const i64* __restrict__ ba_sum,
                                   const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_norm,
                                   const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, float* __restrict__ gdn_s,
                                   float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                   float* __restrict__ gated, u8* __restrict__ gated_q8, u32* __restrict__ gated_ticket, const u32* __restrict__ tree, const u8* __restrict__ ssm_out) {
    const u32 rows = verify_rows[0];
    if (rows <= 4u && cursor[0] - gdn_prev[0] <= 4u) step_part<W, 4u>(rows, co, gz, ba_sum, ssm_a, ssm_dt, ssm_norm, cursor, gdn_prev, gdn_s, gdn_k, gdn_d, gdn_l, gated, gated_q8, gated_ticket, tree, ssm_out);
    else step_part<W, 8u>(rows, co, gz, ba_sum, ssm_a, ssm_dt, ssm_norm, cursor, gdn_prev, gdn_s, gdn_k, gdn_d, gdn_l, gated, gated_q8, gated_ticket, tree, ssm_out);
}
extern "C" __launch_bounds__(256) __global__ void gdn_step_q4k(const u32* __restrict__ verify_rows, const float* __restrict__ co, const float* __restrict__ gz, const i64* __restrict__ ba_sum,
                                   const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_norm,
                                   const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, float* __restrict__ gdn_s,
                                   float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                   float* __restrict__ gated, u8* __restrict__ gated_q8, u32* __restrict__ gated_ticket, const u32* __restrict__ tree, const u8* __restrict__ ssm_out) { gdn_step_body<TileK<0u>>(verify_rows, co, gz, ba_sum, ssm_a, ssm_dt, ssm_norm, cursor, gdn_prev, gdn_s, gdn_k, gdn_d, gdn_l, gated, gated_q8, gated_ticket, tree, ssm_out); }
extern "C" __launch_bounds__(256) __global__ void gdn_step_q5k(const u32* __restrict__ verify_rows, const float* __restrict__ co, const float* __restrict__ gz, const i64* __restrict__ ba_sum,
                                   const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_norm,
                                   const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, float* __restrict__ gdn_s,
                                   float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                   float* __restrict__ gated, u8* __restrict__ gated_q8, u32* __restrict__ gated_ticket, const u32* __restrict__ tree, const u8* __restrict__ ssm_out) { gdn_step_body<TileK<1u>>(verify_rows, co, gz, ba_sum, ssm_a, ssm_dt, ssm_norm, cursor, gdn_prev, gdn_s, gdn_k, gdn_d, gdn_l, gated, gated_q8, gated_ticket, tree, ssm_out); }
extern "C" __launch_bounds__(256) __global__ void gdn_step_q6k(const u32* __restrict__ verify_rows, const float* __restrict__ co, const float* __restrict__ gz, const i64* __restrict__ ba_sum,
                                   const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_norm,
                                   const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, float* __restrict__ gdn_s,
                                   float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                   float* __restrict__ gated, u8* __restrict__ gated_q8, u32* __restrict__ gated_ticket, const u32* __restrict__ tree, const u8* __restrict__ ssm_out) { gdn_step_body<Tile6>(verify_rows, co, gz, ba_sum, ssm_a, ssm_dt, ssm_norm, cursor, gdn_prev, gdn_s, gdn_k, gdn_d, gdn_l, gated, gated_q8, gated_ticket, tree, ssm_out); }
extern "C" __launch_bounds__(256) __global__ void gdn_step_iq4xs(const u32* __restrict__ verify_rows, const float* __restrict__ co, const float* __restrict__ gz, const i64* __restrict__ ba_sum,
                                   const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_norm,
                                   const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, float* __restrict__ gdn_s,
                                   float* __restrict__ gdn_k, float* __restrict__ gdn_d, float* __restrict__ gdn_l,
                                   float* __restrict__ gated, u8* __restrict__ gated_q8, u32* __restrict__ gated_ticket, const u32* __restrict__ tree, const u8* __restrict__ ssm_out) { gdn_step_body<TileI4>(verify_rows, co, gz, ba_sum, ssm_a, ssm_dt, ssm_norm, cursor, gdn_prev, gdn_s, gdn_k, gdn_d, gdn_l, gated, gated_q8, gated_ticket, tree, ssm_out); }

// Grid HIDDEN_BLOCKS, 512 threads: the out-projection into the streams, then the FFN half's input (mixer.cuh `ffn_up`).
template<class W> __device__ __forceinline__ void gdn_out_body(const u32* __restrict__ verify_rows, const u8* __restrict__ gated_q8, const u8* __restrict__ ssm_out,
                                   float* __restrict__ hc_gains, float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                   const u8* __restrict__ hc_ffn_up, const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                   i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, i64* __restrict__ ba_sum,
                                   u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                   u32* __restrict__ grid_bar) {
    __shared__ union { OutShared<W> out; UpShared<Tile8> up; } sh;
    mixer_out<W>(sh.out, nullptr, ssm_out, hc_gains, res, hc_ffn_norm, hc_ffn_down, ffn_lo, ffn_ss, verify_rows[0], gated_q8,
                 hc_ffn_up + (size_t)blockIdx.x * 8u * Tile8::BYTES, 8u * Tile8::BYTES,
                 ffn_router + (size_t)blockIdx.x * (EXPERTS + 1u) * HIDDEN_BLOCK * 2u, (EXPERTS + 1u) * HIDDEN_BLOCK * 2u);
    ffn_up(sh.up, verify_rows[0], ffn_lo, ffn_ss, res, hc_ffn_norm, hc_ffn_up, ffn_router, mix, ffn_amax, hc_gains, router_sum, attn_lo, attn_ss, ba_sum, attn_amax, qsa_max, mix_q8, ffn_ticket, grid_bar);
}
extern "C" __launch_bounds__(512) __global__ void gdn_out_q4k(const u32* __restrict__ verify_rows, const u8* __restrict__ gated_q8, const u8* __restrict__ ssm_out,
                                   float* __restrict__ hc_gains, float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                   const u8* __restrict__ hc_ffn_up, const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                   i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, i64* __restrict__ ba_sum,
                                   u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                   u32* __restrict__ grid_bar) {
    gdn_out_body<TileK<0u>>(verify_rows, gated_q8, ssm_out, hc_gains, res, hc_ffn_norm, hc_ffn_down, ffn_lo, ffn_ss, hc_ffn_up, ffn_router, mix, ffn_amax, router_sum, attn_lo, attn_ss, ba_sum, attn_amax, qsa_max, mix_q8, ffn_ticket, grid_bar);
}
extern "C" __launch_bounds__(512) __global__ void gdn_out_q5k(const u32* __restrict__ verify_rows, const u8* __restrict__ gated_q8, const u8* __restrict__ ssm_out,
                                   float* __restrict__ hc_gains, float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                   const u8* __restrict__ hc_ffn_up, const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                   i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, i64* __restrict__ ba_sum,
                                   u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                   u32* __restrict__ grid_bar) {
    gdn_out_body<TileK<1u>>(verify_rows, gated_q8, ssm_out, hc_gains, res, hc_ffn_norm, hc_ffn_down, ffn_lo, ffn_ss, hc_ffn_up, ffn_router, mix, ffn_amax, router_sum, attn_lo, attn_ss, ba_sum, attn_amax, qsa_max, mix_q8, ffn_ticket, grid_bar);
}
extern "C" __launch_bounds__(512) __global__ void gdn_out_q6k(const u32* __restrict__ verify_rows, const u8* __restrict__ gated_q8, const u8* __restrict__ ssm_out,
                                   float* __restrict__ hc_gains, float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                   const u8* __restrict__ hc_ffn_up, const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                   i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, i64* __restrict__ ba_sum,
                                   u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                   u32* __restrict__ grid_bar) {
    gdn_out_body<Tile6>(verify_rows, gated_q8, ssm_out, hc_gains, res, hc_ffn_norm, hc_ffn_down, ffn_lo, ffn_ss, hc_ffn_up, ffn_router, mix, ffn_amax, router_sum, attn_lo, attn_ss, ba_sum, attn_amax, qsa_max, mix_q8, ffn_ticket, grid_bar);
}
extern "C" __launch_bounds__(512) __global__ void gdn_out_iq4xs(const u32* __restrict__ verify_rows, const u8* __restrict__ gated_q8, const u8* __restrict__ ssm_out,
                                   float* __restrict__ hc_gains, float* __restrict__ res, const float* __restrict__ hc_ffn_norm, const u8* __restrict__ hc_ffn_down, i64* __restrict__ ffn_lo, i64* __restrict__ ffn_ss,
                                   const u8* __restrict__ hc_ffn_up, const u8* __restrict__ ffn_router, float* __restrict__ mix, u32* __restrict__ ffn_amax,
                                   i64* __restrict__ router_sum, i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, i64* __restrict__ ba_sum,
                                   u32* __restrict__ attn_amax, u32* __restrict__ qsa_max, u8* __restrict__ mix_q8, u32* __restrict__ ffn_ticket,
                                   u32* __restrict__ grid_bar) {
    gdn_out_body<TileI4>(verify_rows, gated_q8, ssm_out, hc_gains, res, hc_ffn_norm, hc_ffn_down, ffn_lo, ffn_ss, hc_ffn_up, ffn_router, mix, ffn_amax, router_sum, attn_lo, attn_ss, ba_sum, attn_amax, qsa_max, mix_q8, ffn_ticket, grid_bar);
}
