// The DFlash2 drafter
#pragma once
#include "head.cuh"
#include "kv.cuh"

#define DF_ROWS 8u
#define DF_DYN 512u  // a row's kernel: side * 256 + tap * 128 + channel / 16
#define DF_MASK 248077u
#define DF_RING 2048u
// A step writes every verified row's key and value at its position's slot, rejected rows included.
#define DF_WINDOW (DF_RING - STEP_ROWS)
#define DF_HEADS 16u
#define DF_DIM 128u
#define DF_TOP 16u
#define DF_SQ 1048576.0f
#if ROWS != 8
#error "the drafter proposes seven rows"
#endif

// Where halves sit in the fragments of m16n8k16: row n of sixteen (column n of eight), k-index y of sixteen.
__device__ __forceinline__ u32 a_half(u32 n, u32 y) { return (n & 7u) * 32u + (y & 6u) * 4u + ((n >> 3) + 2u * (y >> 3)) * 2u + (y & 1u); }
__device__ __forceinline__ u32 b_half16(u32 n, u32 y) { return n * 16u + (y & 6u) * 2u + (y >> 3) * 2u + (y & 1u); }
__device__ __forceinline__ float bf(const unsigned short* p, u32 i) { return __uint_as_float((u32)p[i] << 16); }
__device__ __forceinline__ float4 bf4(const unsigned short* p, u32 i4) {
    const uint2 x = reinterpret_cast<const uint2*>(p)[i4];
    return make_float4(__uint_as_float(x.x << 16), __uint_as_float(x.x & 0xffff0000u), __uint_as_float(x.y << 16), __uint_as_float(x.y & 0xffff0000u));
}
__device__ __forceinline__ float df_inv(const i64* ss, u32 r) { return rsqrtf(fix_get(ss[r], DF_SQ) * (1.0f / HIDDEN) + RMS_EPS); }

// A staging loop's loads go out DF_BATCH items a thread before any is quantized.
#define DF_BATCH 4u
// The block's input rows as B fragments: the normalized h through the first convolution.
template<u32 S, u32 N> __device__ __forceinline__ void df_stage(ActStage8<DF_ROWS, S>& act, const float* __restrict__ h, const unsigned short* __restrict__ norm,
                                                                const unsigned short* __restrict__ base, const i64* __restrict__ dyn, const i64* __restrict__ ss) {
    constexpr u32 TOTAL = DF_ROWS * (HIDDEN / 4u);
    #pragma unroll 1
    for (u32 i0 = threadIdx.x; i0 < TOTAL; i0 += DF_BATCH * N) {
        float4 x[DF_BATCH], p[DF_BATCH], n[DF_BATCH], b0[DF_BATCH], b1[DF_BATCH];
        i64 s0[DF_BATCH], s1[DF_BATCH], d0[DF_BATCH], d1[DF_BATCH];
        #pragma unroll
        for (u32 b = 0u; b < DF_BATCH; b++) {
            const u32 i = i0 + b * N, r = i / (HIDDEN / 4u), w = i % (HIDDEN / 4u), g = w >> 2;
            if (i >= TOTAL) continue;
            s0[b] = ss[r]; s1[b] = ss[r ? r - 1u : 0u];
            d0[b] = dyn[r * DF_DYN + g]; d1[b] = dyn[r * DF_DYN + DF_DYN / 4u + g];
            n[b] = bf4(norm, w); b0[b] = bf4(base, w); b1[b] = bf4(base, HIDDEN / 4u + w);
            x[b] = reinterpret_cast<const float4*>(h)[i]; p[b] = reinterpret_cast<const float4*>(h)[r ? i - HIDDEN / 4u : i];
        }
        #pragma unroll
        for (u32 b = 0u; b < DF_BATCH; b++) {
            const u32 i = i0 + b * N, r = i / (HIDDEN / 4u), w = i % (HIDDEN / 4u);
            if (i >= TOTAL) continue;
            const float inv = rsqrtf(fix_get(s0[b], DF_SQ) * (1.0f / HIDDEN) + RMS_EPS), prev = r ? rsqrtf(fix_get(s1[b], DF_SQ) * (1.0f / HIDDEN) + RMS_EPS) : 0.0f;
            const float k0 = fix_get(d0[b], FIX) * inv, k1 = fix_get(d1[b], FIX) * inv;
            const float4 v = x[b], q = p[b], m = n[b], c0 = b0[b], c1 = b1[b];
            act.put(r, w, make_float4(m.x * ((c0.x + k0) * v.x * inv + (c1.x + k1) * q.x * prev), m.y * ((c0.y + k0) * v.y * inv + (c1.y + k1) * q.y * prev),
                                      m.z * ((c0.z + k0) * v.z * inv + (c1.z + k1) * q.z * prev), m.w * ((c0.w + k0) * v.w * inv + (c1.w + k1) * q.w * prev)));
        }
    }
}
template<u32 S, u32 N> __device__ __forceinline__ void df_load8(ActStage8<DF_ROWS, S>& act, const float* __restrict__ x) {
    constexpr u32 TOTAL = DF_ROWS * S * 64u;
    #pragma unroll 1
    for (u32 i0 = threadIdx.x; i0 < TOTAL; i0 += DF_BATCH * N) {
        float4 v[DF_BATCH];
        #pragma unroll
        for (u32 b = 0u; b < DF_BATCH; b++) if (i0 + b * N < TOTAL) v[b] = reinterpret_cast<const float4*>(x)[i0 + b * N];
        #pragma unroll
        for (u32 b = 0u; b < DF_BATCH; b++) if (i0 + b * N < TOTAL) act.put((i0 + b * N) / (S * 64u), (i0 + b * N) % (S * 64u), v[b]);
    }
}

// What a writer of h leaves behind.
struct DfRows { float v[DF_ROWS][HIDDEN_BLOCK]; half x[2][DF_ROWS * 16u]; };
template<u32 OUT, u32 W> struct DfNext {
    static constexpr u32 TILES = OUT / 16u, MINE = (TILES + W - 1u) / W;
    uint4 a[MINE][2];
    __device__ __forceinline__ void load(u32 hb, const u8* __restrict__ project) {
        const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
        #pragma unroll
        for (u32 i = 0u; i < MINE; i++) {
            const u32 tile = wid + i * W;
            if (tile >= TILES) continue;
            const uint4* p = reinterpret_cast<const uint4*>(project) + (size_t)(hb * TILES + tile) * 64u + lane;
            a[i][0] = __ldcs(p); a[i][1] = __ldcs(p + 32u);
        }
    }
};
// h[r][i] of a row is in st.v when this is called (no barrier since).
template<u32 OUT, u32 W> __device__ __forceinline__ void df_write(DfRows& st, const DfNext<OUT, W>& next, u32 hb, const unsigned short* __restrict__ norm, i64* __restrict__ dyn,
                                                                  i64* __restrict__ ss, u32* __restrict__ amax = nullptr) {
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, g = lane >> 2, t = lane & 3u;
    const float n = bf(norm, hb * HIDDEN_BLOCK + lane);
    for (u32 r = wid; r < DF_ROWS; r += W) {
        const float v = st.v[r][lane], x = v * n;
        reinterpret_cast<unsigned short*>(st.x[lane >> 4])[b_half16(r, lane & 15u)] = (unsigned short)bf16(x);
        float sq = v * v, a = fabsf(x);
        #pragma unroll
        for (u32 k = 16u; k; k >>= 1) { sq += __shfl_xor_sync(0xffffffffu, sq, k); a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, k)); }
        if (lane == 0u) { fix_add(ss + r, sq, DF_SQ); if (amax) amax_put(amax + r * 8u + (hb >> 3), a); }
    }
    __syncthreads();
    #pragma unroll
    for (u32 i = 0u; i < DfNext<OUT, W>::MINE; i++) {
        const u32 tile = wid + i * W;
        if (tile >= DfNext<OUT, W>::TILES) continue;
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_16<true>(c, next.a[i][0], reinterpret_cast<const uint2*>(st.x[0])[lane]);
        mma_16<true>(c, next.a[i][1], reinterpret_cast<const uint2*>(st.x[1])[lane]);
        #pragma unroll
        for (u32 e = 0u; e < 4u; e++) fix_add(dyn + (2u * t + (e & 1u)) * DF_DYN + tile * 16u + g + 8u * (e >> 1), c[e], FIX);
    }
}
// The block's output through the second convolution and into h: out(r, i) of the 32 channels a CTA owns.
template<u32 W, class Out> __device__ __forceinline__ void df_residual(DfRows& st, const Out& out, u32 hb, float* __restrict__ h, const unsigned short* __restrict__ base,
                                                                       const i64* __restrict__ dyn, const i64* __restrict__ ss) {
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, c = hb * HIDDEN_BLOCK + lane, g = c >> 4;
    const float b0 = bf(base, 2u * HIDDEN + c), b1 = bf(base, 3u * HIDDEN + c);
    for (u32 r = wid; r < DF_ROWS; r += W) {
        const float inv = df_inv(ss, r), k0 = fix_get(dyn[r * DF_DYN + 256u + g], FIX) * inv, k1 = fix_get(dyn[r * DF_DYN + 384u + g], FIX) * inv;
        const float v = h[r * HIDDEN + c] + (b0 + k0) * out(r, lane) + (r ? (b1 + k1) * out(r - 1u, lane) : 0.0f);
        h[r * HIDDEN + c] = v;
        st.v[r][lane] = v;
    }
}

static const __device__ double DF_FREQ[64] = {
    1.0, 0.7773650302387758, 0.6042963902381329, 0.46975888167064916, 0.3651741272548377, 0.28387359647587546,
    0.220673406908459, 0.1715437896342879, 0.1333521432163324, 0.1036632928437698, 0.08058421877614819, 0.06264335366568856,
    0.04869675251658631, 0.0378551524925863, 0.029427271762092817, 0.022875732003183956, 0.01778279410038923, 0.013823722273578996,
    0.010746078283213174, 0.008353625469578262, 0.006493816315762113, 0.005048065716667471, 0.003924189758484536, 0.0030505278902670254,
    0.0023713737056616554, 0.0018434229924091106, 0.0014330125702369627, 0.0011139738599948025, 0.0008659643233600654, 0.0006731703824144982,
    0.0005232991146814947, 0.00040679443210830474, 0.00031622776601683794, 0.00024582440689201976, 0.00019109529749704405, 0.0001485508017172775,
    0.00011547819846894582, 8.976871324473142e-05, 6.978305848598664e-05, 5.424690937011326e-05, 4.216965034285822e-05, 3.2781211513934585e-05,
    2.5482967479793464e-05, 1.9809567785503387e-05, 1.539926526059492e-05, 1.19708503049573e-05, 9.30572040929699e-06, 7.233941627366747e-06,
    5.623413251903491e-06, 4.37144481261109e-06, 3.3982083289425593e-06, 2.6416483203860926e-06, 2.053525026457146e-06, 1.5963385442879422e-06,
    1.2409377607517195e-06, 9.646616199111991e-07, 7.498942093324558e-07, 5.829415347136074e-07, 4.531583637600818e-07, 3.5226946514731013e-07,
    2.7384196342643614e-07, 2.1287516617963726e-07, 1.6548170999431814e-07, 1.2863969449369746e-07};
// Pair (d, d + 64) of a head at a position: theta 1e7 over the head's 128 dims.
__device__ __forceinline__ void df_rope(u32 at, u32 d, float& a, float& b) {
    double x = (double)at * DF_FREQ[d];
    x -= 6.283185307179586476925 * rint(x * 0.15915494309189533576888);
    float c, s;
    sincosf((float)x, &s, &c);
    const float y = a * c - b * s;
    b = a * s + b * c;
    a = y;
}

// Unit `u` of a draft layer's queries, keys and values, 256 threads.
__device__ __forceinline__ u32 df_row(const u32* __restrict__ tree_path, u32 k) { return tree_path ? tree_path[k] : k; }
__device__ __forceinline__ void df_qkv_unit(u32 u, u32 rows, u32 p0, const float* __restrict__ df_h, const unsigned short* __restrict__ df_attn_norm, const unsigned short* __restrict__ df_attn_base,
                                            const i64* __restrict__ df_dyn, const i64* __restrict__ df_ss, const u8* __restrict__ df_qkv_proj, const unsigned short* __restrict__ df_q_norm,
                                            const unsigned short* __restrict__ df_k_norm, const float* __restrict__ df_c, const unsigned short* __restrict__ df_context_norm, half* __restrict__ df_q,
                                            half* __restrict__ df_bk, half* __restrict__ df_bv, half* __restrict__ df_k, half* __restrict__ df_v, const u32* __restrict__ tree_path = nullptr) {
    __shared__ ActStage8<DF_ROWS, 8u> act;
    __shared__ float part[8][DF_ROWS];
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, x = threadIdx.x >> 5;
    const bool context = u >= 20u, query = u < 16u, key = u >= 16u && ((u - 16u) & 2u) == 0u;
    const u32 unit = context ? u - 4u : u;
    const u8* p = df_qkv_proj + (size_t)(unit * 8u + x) * 8u * TileG::BYTES;
    TileG w[3];  // three superblocks in flight
    #pragma unroll
    for (u32 i = 0u; i < 3u; i++) w[i].load(p + i * TileG::BYTES, lane);
    if (context) {  // rmsnorm(df_c) norm
        #pragma unroll 1
        for (u32 i0 = threadIdx.x; i0 < DF_ROWS * (HIDDEN / 4u); i0 += DF_BATCH * 256u) {
            float4 c[DF_BATCH], n[DF_BATCH];
            #pragma unroll
            for (u32 b = 0u; b < DF_BATCH; b++) { c[b] = reinterpret_cast<const float4*>(df_c)[df_row(tree_path, (i0 + b * 256u) / (HIDDEN / 4u)) * (HIDDEN / 4u) + (i0 + b * 256u) % (HIDDEN / 4u)]; n[b] = bf4(df_context_norm, (i0 + b * 256u) % (HIDDEN / 4u)); }
            #pragma unroll
            for (u32 b = 0u; b < DF_BATCH; b++) {
                const u32 i = i0 + b * 256u;
                act.put(i / (HIDDEN / 4u), i % (HIDDEN / 4u), make_float4(c[b].x * n[b].x, c[b].y * n[b].y, c[b].z * n[b].z, c[b].w * n[b].w));
            }
        }
    } else df_stage<8u, 256u>(act, df_h, df_attn_norm, df_attn_base, df_dyn, df_ss);
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (u32 s = 0u; s < 8u; s++) {
        tile_sb(w[s % 3u], act, s, acc, Cols::plain(DF_ROWS));
        if (s + 3u < 8u) w[s % 3u].load(p + (s + 3u) * TileG::BYTES, lane);
    }
    if (query || key) {  // a head's rms
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            float v = acc[i] * acc[i] + acc[2u + i] * acc[2u + i];
            #pragma unroll
            for (u32 k = 4u; k < 32u; k <<= 1) v += __shfl_xor_sync(0xffffffffu, v, k);
            if (g == 0u) part[x][2u * t + i] = v;
        }
    } else if (context) {  // the row's rms
        float sq = 0.0f;
        for (u32 i = 0u; i < HIDDEN / 32u; i += 1u) { const float c = df_c[df_row(tree_path, x) * HIDDEN + i * 32u + lane]; sq += c * c; }
        #pragma unroll
        for (u32 k = 16u; k; k >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, k);
        if (lane == 0u) part[0][x] = sq;
    }
    __syncthreads();
    const u32 d0 = 8u * x + g, d1 = d0 + 64u;
    const unsigned short* n = query ? df_q_norm : df_k_norm;
    #pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        const u32 r = 2u * t + i, at = p0 + r;
        if (r >= rows) continue;
        float a = acc[i], b = acc[2u + i];
        if (query || key) {
            float v = 0.0f;
            #pragma unroll
            for (u32 j = 0u; j < 8u; j++) v += part[j][r];
            const float inv = rsqrtf(v * (1.0f / DF_DIM) + RMS_EPS);
            a *= inv * bf(n, d0); b *= inv * bf(n, d1);
            df_rope(at, d0, a, b);
        } else if (context) {
            const float inv = rsqrtf(part[0][r] * (1.0f / HIDDEN) + RMS_EPS);
            a *= inv; b *= inv;
        }
        #pragma unroll
        for (u32 e = 0u; e < 2u; e++) {
            const u32 d = e ? d1 : d0;
            const half v = __float2half_rn(e ? b : a);
            if (query) { df_q[(u * 8u + (d >> 4)) * 128u + b_half16(r, d & 15u)] = v; continue; }
            const u32 kv = unit & 1u, slot = context ? at % DF_RING : r;
            half* o = (context ? (key ? df_k : df_v) : key ? df_bk : df_bv) + ((size_t)(context ? kv * (DF_RING / 16u) + (slot >> 4) : kv) * 8u + (d >> 4)) * 256u;
            o[key ? a_half(slot & 15u, d & 15u) : a_half(d & 15u, slot & 15u)] = v;
        }
    }
}
