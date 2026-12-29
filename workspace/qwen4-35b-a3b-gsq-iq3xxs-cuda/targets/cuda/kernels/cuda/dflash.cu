// The DFlash2 drafter's launches (dflash.cuh).
#include "dflash.cuh"
#include "embed.cuh"

#define DF_NODE_FLOOR 0.15f

// Grid HIDDEN_BLOCKS, 256 threads: the committed token's embedding and seven masks'.
extern "C" __global__ void df_embed(const u32* __restrict__ row_tok, const u8* __restrict__ token_embd, float* __restrict__ df_h, const unsigned short* __restrict__ df_first_norm,
                                    const u8* __restrict__ df_first_kernel, i64* __restrict__ df_dyn, i64* __restrict__ df_ss,
                                    i64* __restrict__ attn_lo, i64* __restrict__ attn_ss, u32* __restrict__ attn_amax) {
    grid_zero(attn_lo, DF_ROWS * HC_LO);
    grid_zero(attn_ss, DF_ROWS * STREAMS);
    grid_zero(attn_amax, DF_ROWS * 8u);
    __shared__ DfRows st;
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, hb = blockIdx.x;
    DfNext<DF_DYN, 8u> next;
    next.load(hb, df_first_kernel);
    const float v = bf16f(reinterpret_cast<const unsigned short*>(token_embd)[(size_t)(wid ? DF_MASK : row_tok[0]) * HIDDEN + hb * HIDDEN_BLOCK + lane]);
    st.v[wid][lane] = v;
    df_h[wid * HIDDEN + hb * HIDDEN_BLOCK + lane] = v;
    df_write(st, next, hb, df_first_norm, df_dyn, df_ss);
}

// Grid 24, 256 threads.
extern "C" __global__ void df_qkv(const float* __restrict__ df_h, const unsigned short* __restrict__ df_attn_norm, const unsigned short* __restrict__ df_attn_base, const i64* __restrict__ df_dyn,
                                  const i64* __restrict__ df_ss, const u8* __restrict__ df_qkv_proj, const unsigned short* __restrict__ df_q_norm, const unsigned short* __restrict__ df_k_norm,
                                  const float* __restrict__ df_c, const unsigned short* __restrict__ df_context_norm, const u32* __restrict__ cursor, const u32* __restrict__ draft_pos,
                                  const u32* __restrict__ verify_rows, half* __restrict__ df_q, half* __restrict__ df_bk, half* __restrict__ df_bv, half* __restrict__ df_k, half* __restrict__ df_v,
                                  i64* __restrict__ df_fdyn, i64* __restrict__ df_fss, const u32* __restrict__ tree_path) {
    grid_zero(df_fdyn, DF_ROWS * DF_DYN);
    grid_zero(df_fss, DF_ROWS);
    const bool context = blockIdx.x >= 20u;
    const u32 rows = context ? verify_rows[0] : DF_ROWS;
    if (rows) df_qkv_unit(blockIdx.x, rows, context ? draft_pos[0] : cursor[0], df_h, df_attn_norm, df_attn_base, df_dyn, df_ss, df_qkv_proj, df_q_norm, df_k_norm, df_c, df_context_norm, df_q, df_bk, df_bv, df_k, df_v, tree_path);
}

// Grid 32 (a head's half of the dims), 512 threads.
extern "C" __global__ void df_attn(const half* __restrict__ df_q, const half* __restrict__ df_bk, const half* __restrict__ df_bv, const half* __restrict__ df_k, const half* __restrict__ df_v,
                                   const u32* __restrict__ cursor, float* __restrict__ df_ao) {
    __shared__ float part[16][4][32][4], top_of[16][DF_ROWS], mass_of[16][DF_ROWS];
    __shared__ half weight[16][128];
    const u32 lane = threadIdx.x & 31u, g = lane >> 2, t = lane & 3u, wid = threadIdx.x >> 5, head = blockIdx.x >> 1, side = blockIdx.x & 1u, kv = head >> 3, a = cursor[0];
    const uint2* qp = reinterpret_cast<const uint2*>(df_q) + (size_t)head * 256u + lane;
    uint2 q[8];
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) q[j] = qp[32u * j];
    float top[2] = {MASKED, MASKED}, mass[2] = {0.0f, 0.0f}, acc[4][4] = {};
    #pragma unroll 1
    for (u32 n = wid; n <= DF_RING / 16u; n += 16u) {
        const bool own = n == DF_RING / 16u;
        if (!own && n * 16u >= a) continue;  // slots the sequence has not reached
        const uint4* kp = (own ? reinterpret_cast<const uint4*>(df_bk) + kv * 256u : reinterpret_cast<const uint4*>(df_k) + (size_t)(kv * (DF_RING / 16u) + n) * 256u) + lane;
        const uint4* vp = (own ? reinterpret_cast<const uint4*>(df_bv) + kv * 256u : reinterpret_cast<const uint4*>(df_v) + (size_t)(kv * (DF_RING / 16u) + n) * 256u) + 128u * side + lane;
        uint4 k[8], v[4];
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) k[j] = kp[32u * j];
        #pragma unroll
        for (u32 j = 0u; j < 4u; j++) v[j] = vp[32u * j];
        float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) mma_16<false>(c, k[j], q[j]);
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) {
            const u32 r = 2u * t + i;
            bool on[2];
            float m = top[i];
            #pragma unroll
            for (u32 e = 0u; e < 2u; e++) {
                const u32 slot = n * 16u + g + 8u * e;
                on[e] = own ? g + 8u * e <= r : (a - 1u - slot) % DF_RING < min(a, DF_WINDOW);
                c[2u * e + i] = on[e] ? c[2u * e + i] * 0.08838834764831845f : MASKED;
                m = fmaxf(m, c[2u * e + i]);
            }
            #pragma unroll
            for (u32 x = 4u; x < 32u; x <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, x));
            const float f = __expf(top[i] - m);
            float s = 0.0f;
            #pragma unroll
            for (u32 e = 0u; e < 2u; e++) {
                const float w = on[e] ? __expf(c[2u * e + i] - m) : 0.0f;
                s += w;
                weight[wid][b_half16(r, g + 8u * e)] = __float2half_rn(w);
            }
            #pragma unroll
            for (u32 x = 4u; x < 32u; x <<= 1) s += __shfl_xor_sync(0xffffffffu, s, x);
            mass[i] = mass[i] * f + s;
            top[i] = m;
            #pragma unroll
            for (u32 j = 0u; j < 4u; j++) { acc[j][i] *= f; acc[j][2u + i] *= f; }
        }
        __syncwarp();
        const uint2 b = reinterpret_cast<const uint2*>(weight[wid])[lane];
        #pragma unroll
        for (u32 j = 0u; j < 4u; j++) mma_16<false>(acc[j], v[j], b);
        __syncwarp();
    }
    #pragma unroll
    for (u32 j = 0u; j < 4u; j++) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) part[wid][j][lane][i] = acc[j][i];
    }
    if (g == 0u) {
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) { top_of[wid][2u * t + i] = top[i]; mass_of[wid][2u * t + i] = mass[i]; }
    }
    __syncthreads();
    if (wid >= 4u) return;
    #pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        const u32 r = 2u * t + i;
        float m = MASKED, s = 0.0f, o[2] = {0.0f, 0.0f};
        #pragma unroll
        for (u32 j = 0u; j < 16u; j++) m = fmaxf(m, top_of[j][r]);
        #pragma unroll
        for (u32 j = 0u; j < 16u; j++) {
            const float f = __expf(top_of[j][r] - m);
            s += f * mass_of[j][r];
            o[0] += f * part[j][wid][lane][i]; o[1] += f * part[j][wid][lane][2u + i];
        }
        float* out = df_ao + r * HIDDEN + head * DF_DIM + side * 64u + wid * 16u + g;
        out[0] = o[0] / s; out[8] = o[1] / s;
    }
}

// Grid HIDDEN_BLOCKS, 256 threads.
extern "C" __global__ void df_out(const float* __restrict__ df_ao, const u8* __restrict__ df_out_proj, const unsigned short* __restrict__ df_attn_base, const i64* __restrict__ df_dyn, const i64* __restrict__ df_ss,
                                  float* __restrict__ df_h, const unsigned short* __restrict__ df_ffn_norm, const u8* __restrict__ df_ffn_kernel, i64* __restrict__ df_fdyn, i64* __restrict__ df_fss) {
    __shared__ ActStage8<DF_ROWS, 8u> act;
    __shared__ float part[8][32][4];
    __shared__ DfRows st;
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, hb = blockIdx.x;
    const u8* p = df_out_proj + ((size_t)(2u * hb + (wid >> 2)) * 8u + 2u * (wid & 3u)) * TileG::BYTES;
    TileG a, b;
    a.load(p, lane);
    b.load(p + TileG::BYTES, lane);
    DfNext<DF_DYN, 8u> next;
    next.load(hb, df_ffn_kernel);
    df_load8<8u, 256u>(act, df_ao);
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    tile_sb(a, act, 2u * (wid & 3u), acc, Cols::plain(DF_ROWS));
    tile_sb(b, act, 2u * (wid & 3u) + 1u, acc, Cols::plain(DF_ROWS));
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) part[wid][lane][i] = acc[i];
    __syncthreads();
    const auto out = [&](u32 r, u32 i) {
        const u32 l = (i & 7u) * 4u + (r >> 1), c = ((i >> 3) & 1u) * 2u + (r & 1u), at = (i >> 4) * 4u;
        return part[at][l][c] + part[at + 1u][l][c] + part[at + 2u][l][c] + part[at + 3u][l][c];
    };
    df_residual<8u>(st, out, hb, df_h, df_attn_base, df_dyn, df_ss);
    df_write(st, next, hb, df_ffn_norm, df_fdyn, df_fss);
}

// Grid 64, 384 threads.
#define DF_UNITS 3u
extern "C" __launch_bounds__(384) __global__ void df_gate_up(const float* __restrict__ df_h, const unsigned short* __restrict__ df_ffn_norm, const unsigned short* __restrict__ df_ffn_base, const i64* __restrict__ df_fdyn, const i64* __restrict__ df_fss,
                                                             const u8* __restrict__ df_gu_proj, u8* __restrict__ df_mid, float* __restrict__ df_mid_d, i64* __restrict__ df_dyn, i64* __restrict__ df_ss) {
    grid_zero(df_dyn, DF_ROWS * DF_DYN);
    grid_zero(df_ss, DF_ROWS);
    __shared__ ActStage8<DF_ROWS, 8u> act;
    __shared__ float part[DF_UNITS][2][2][32][4];  // [unit][gate, up][tile]
    const u32 lane = threadIdx.x & 31u, wid = threadIdx.x >> 5, u = wid >> 2, m = (wid >> 1) & 1u, e = wid & 1u, unit = blockIdx.x * DF_UNITS;
    const u8* p = df_gu_proj + (size_t)(m * 384u + (unit + u) * 2u + e) * 8u * TileG::BYTES;
    TileG w;
    w.load(p, lane);
    df_stage<8u, 384u>(act, df_h, df_ffn_norm, df_ffn_base, df_fdyn, df_fss);
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (u32 s = 0u; s < 8u; s++) {
        TileG next = w;
        if (s < 7u) next.load(p + (s + 1u) * TileG::BYTES, lane);
        tile_sb(w, act, s, acc, Cols::plain(DF_ROWS));
        w = next;
    }
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) part[u][m][e][lane][i] = acc[i];
    __syncthreads();
    #pragma unroll 1
    for (u32 task = wid; task < DF_UNITS * DF_ROWS; task += 12u) {
        const u32 n = task / DF_ROWS, r = task % DF_ROWS, l = (lane & 7u) * 4u + (r >> 1), c = ((lane >> 3) & 1u) * 2u + (r & 1u);
        const float v = silu(part[n][0][lane >> 4][l][c]) * part[n][1][lane >> 4][l][c];
        float a = fabsf(v);
        #pragma unroll
        for (u32 x = 16u; x; x >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, x));
        df_mid[((unit + n) * DF_ROWS + r) * 32u + lane] = (u8)__float_as_uint(v * (a > 0.0f ? 127.0f / a : 0.0f) + 12582912.0f);
        if (lane == 0u) df_mid_d[(unit + n) * DF_ROWS + r] = a * (1.0f / 127.0f);
    }
}

// Grid HIDDEN_BLOCKS, 512 threads: 32 rows of the down projection, a warp three of 2 x 24 superblocks, then as df_out.
struct DfDownStage { ActStage8<DF_ROWS, 24u> act; float part[16][32][4]; DfRows rows; };  // launch-time shared memory
template<u32 OUT> __device__ __forceinline__ void df_down_body(const u8* __restrict__ df_mid, const float* __restrict__ df_mid_d, const u8* __restrict__ df_down_proj, const unsigned short* __restrict__ df_ffn_base,
                                                               const i64* __restrict__ df_fdyn, const i64* __restrict__ df_fss, float* __restrict__ df_h, const unsigned short* __restrict__ norm,
                                                               const u8* __restrict__ project, i64* __restrict__ df_dyn, i64* __restrict__ df_ss, u32* __restrict__ amax) {
    extern __shared__ __align__(16) u8 df_shared[];
    DfDownStage& st = *reinterpret_cast<DfDownStage*>(df_shared);
    static_assert(sizeof(st) <= 65536u, "gen_reflection.py DYNAMIC");
    const u32 th = threadIdx.x, lane = th & 31u, wid = th >> 5, hb = blockIdx.x, e = wid >> 3, s0 = wid & 7u;
    const u8* p = df_down_proj + (size_t)(2u * hb + e) * 24u * TileG::BYTES;
    TileG w;
    w.load(p + s0 * TileG::BYTES, lane);
    DfNext<OUT, 16u> next;
    next.load(hb, project);
    {  // 512 threads: every load out before any store
        uint4 b[192u * DF_ROWS * 2u / 512u];
        float d[192u * DF_ROWS / 512u];
        #pragma unroll
        for (u32 j = 0u; j < 192u * DF_ROWS * 2u / 512u; j++) b[j] = reinterpret_cast<const uint4*>(df_mid)[th + 512u * j];
        #pragma unroll
        for (u32 j = 0u; j < 192u * DF_ROWS / 512u; j++) d[j] = df_mid_d[th + 512u * j];
        #pragma unroll
        for (u32 j = 0u; j < 192u * DF_ROWS * 2u / 512u; j++) reinterpret_cast<uint4*>(st.act.b)[th + 512u * j] = b[j];
        #pragma unroll
        for (u32 j = 0u; j < 192u * DF_ROWS / 512u; j++) reinterpret_cast<float*>(st.act.dx)[th + 512u * j] = d[j];
    }
    __syncthreads();
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (u32 s = s0; s < 24u; s += 8u) {
        TileG after = w;
        if (s + 8u < 24u) after.load(p + (s + 8u) * TileG::BYTES, lane);
        tile_sb(w, st.act, s, acc, Cols::plain(DF_ROWS));
        w = after;
    }
    #pragma unroll
    for (u32 i = 0u; i < 4u; i++) st.part[wid][lane][i] = acc[i];
    __syncthreads();
    const auto out = [&](u32 r, u32 i) {
        const u32 l = (i & 7u) * 4u + (r >> 1), c = ((i >> 3) & 1u) * 2u + (r & 1u), at = (i >> 4) * 8u;
        float v = st.part[at][l][c];
        #pragma unroll
        for (u32 j = 1u; j < 8u; j++) v += st.part[at + j][l][c];
        return v;
    };
    df_residual<16u>(st.rows, out, hb, df_h, df_ffn_base, df_fdyn, df_fss);
    df_write(st.rows, next, hb, norm, df_dyn, df_ss, amax);
}
extern "C" __launch_bounds__(512) __global__ void df_down(const u8* __restrict__ df_mid, const float* __restrict__ df_mid_d, const u8* __restrict__ df_down_proj, const unsigned short* __restrict__ df_ffn_base,
                                                          const i64* __restrict__ df_fdyn, const i64* __restrict__ df_fss, float* __restrict__ df_h, const unsigned short* __restrict__ df_next_norm,
                                                          const u8* __restrict__ df_next_kernel, i64* __restrict__ df_dyn, i64* __restrict__ df_ss) {
    df_down_body<DF_DYN>(df_mid, df_mid_d, df_down_proj, df_ffn_base, df_fdyn, df_fss, df_h, df_next_norm, df_next_kernel, df_dyn, df_ss, nullptr);
}
// The last layer's: the output norm, the selector's projection of it, and the maxima of the head's superblocks.
extern "C" __launch_bounds__(512) __global__ void df_down_last(const u8* __restrict__ df_mid, const float* __restrict__ df_mid_d, const u8* __restrict__ df_down_proj, const unsigned short* __restrict__ df_ffn_base,
                                                               const i64* __restrict__ df_fdyn, const i64* __restrict__ df_fss, float* __restrict__ df_h, const unsigned short* __restrict__ df_output_norm,
                                                               const u8* __restrict__ df_gate_proj, i64* __restrict__ df_dyn, i64* __restrict__ df_ss, u32* __restrict__ df_amax) {
    df_down_body<256u>(df_mid, df_mid_d, df_down_proj, df_ffn_base, df_fdyn, df_fss, df_h, df_output_norm, df_gate_proj, df_dyn, df_ss, df_amax);
}

// Grid 82, 320 threads: the model's own output projection over the ids a draft may take.
#define DF_WARPS 820u
#define DF_TREE_T 1.3f  // df_select's tree: rows 2.. at this temperature
#define DF_PART (DF_TOP * DF_TOP + DF_TOP)  // df_select's row: its scores, then its sixteen ids
#define DF_LOW (DF_DRAFT_ROWS / 16u)  // the narrow head
#define SPECIAL_TILES (VOCAB_TILES - ADDED_TOKENS_BASE / 16u)
extern "C" __global__ void df_vocab(const float* __restrict__ df_h, const unsigned short* __restrict__ df_output_norm, const i64* __restrict__ df_ss, const u32* __restrict__ df_amax,
                                    const u8* __restrict__ output_proj, u64* __restrict__ df_best, float* __restrict__ df_c, const u32* __restrict__ df_wide) {
    const bool wide = df_wide[0] != 0u;
    const u32 tiles = wide ? VOCAB_TILES : DF_LOW + SPECIAL_TILES;
    grid_zero(df_c, DF_ROWS * HIDDEN);  // read by five layers; the next step's taps add to it
    __shared__ ActStage<DF_ROWS, 8u> act;
    const u32 th = threadIdx.x, lane = th & 31u, g = lane >> 2, t = lane & 3u, wid = blockIdx.x * OUT_WARPS_V + (th >> 5);
    #pragma unroll 1
    for (u32 i0 = th; i0 < DF_ROWS * (HIDDEN / 4u); i0 += DF_BATCH * 320u) {  // loads batched as df_stage's
        float4 x[DF_BATCH], n[DF_BATCH];
        u32 a[DF_BATCH];
        #pragma unroll
        for (u32 b = 0u; b < DF_BATCH; b++) {
            const u32 i = i0 + b * 320u, r = i / (HIDDEN / 4u), w = i % (HIDDEN / 4u);
            if (i < DF_ROWS * (HIDDEN / 4u)) { x[b] = reinterpret_cast<const float4*>(df_h)[i]; n[b] = bf4(df_output_norm, w); a[b] = df_amax[r * 8u + (w >> 6)]; }
        }
        #pragma unroll
        for (u32 b = 0u; b < DF_BATCH; b++) {
            const u32 i = i0 + b * 320u, r = i / (HIDDEN / 4u), w = i % (HIDDEN / 4u);
            if (i < DF_ROWS * (HIDDEN / 4u)) act.put(r, w, make_float4(x[b].x * n[b].x, x[b].y * n[b].y, x[b].z * n[b].z, x[b].w * n[b].w), q8_inv(a[b]));
        }
    }
    if (th < DF_ROWS * 8u) act.dx[th & 7u][th >> 3] = q8_step(df_amax[th]) * df_inv(df_ss, th >> 3);
    __syncthreads();
    float top[2] = {-INFINITY, -INFINITY};
    u32 id[2] = {0u, 0u};
    #pragma unroll 1
    for (u32 n = wid; n < tiles; n += DF_WARPS) {
        const u32 tile = wide || n < DF_LOW ? n : n + (VOCAB_TILES - SPECIAL_TILES - DF_LOW);
        const u8* p = output_proj + (size_t)tile * (8u * Tile6::BYTES);
        Tile6 w;
        w.load(p, lane);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (u32 s = 0u; s < 8u; s++) {
            Tile6 next = w;
            if (s < 7u) next.load(p + (s + 1u) * Tile6::BYTES, lane);
            tile_sb(w, act, s, acc);
            w = next;
        }
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) if (acc[i] > top[i & 1u]) { top[i & 1u] = acc[i]; id[i & 1u] = tile * 16u + g + 8u * (i >> 1); }
    }
    #pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        u64 k = rank_key(top[i], id[i]);
        #pragma unroll
        for (u32 x = 4u; x < 32u; x <<= 1) { const u64 y = __shfl_xor_sync(0xffffffffu, k, x); k = y > k ? y : k; }
        if (g == 0u) df_best[(2u * t + i) * DF_WARPS + wid] = k;
    }
}

// Grid DF_ROWS - 1, 256 threads.
extern "C" __global__ void df_select(const u64* __restrict__ df_best, i64* __restrict__ df_dyn, i64* __restrict__ df_ss, u32* __restrict__ df_amax, const unsigned short* __restrict__ df_before,
                                     const unsigned short* __restrict__ df_after, const u32* __restrict__ cursor, const u32* __restrict__ generation_end, u32* __restrict__ row_tok, u32* __restrict__ verify_rows, float* __restrict__ df_p, u32* __restrict__ tree,
                                     float* __restrict__ df_part, u32* __restrict__ df_ticket) {
    __shared__ u32 ids[DF_ROWS][DF_TOP];
    __shared__ float logit[DF_ROWS][DF_TOP], score[DF_ROWS][DF_TOP * DF_TOP];
    __shared__ u64 cand[2][4][DF_TOP];
    __shared__ uint4 after_s[DF_TOP][32];
    __shared__ u32 last;
    const u32 lane = threadIdx.x & 31u, w = threadIdx.x >> 5, row = blockIdx.x + 1u;
    // The sixteen best of a row.
    const auto best16 = [&](auto& key, u32 count, auto&& out) {
        #pragma unroll 1
        for (u32 n = 0u; n < DF_TOP; n++) {
            u64 b = 0ull;
            #pragma unroll
            for (u32 i = 0u; i < count; i++) b = key[i] > b ? key[i] : b;
            #pragma unroll
            for (u32 x = 16u; x; x >>= 1) { const u64 y = __shfl_xor_sync(0xffffffffu, b, x); b = y > b ? y : b; }
            #pragma unroll
            for (u32 i = 0u; i < count; i++) if (key[i] == b) key[i] = 0ull;
            if (lane == 0u) out(n, b);
        }
    };
    {
        constexpr u32 SLICE = (DF_WARPS + 3u) / 4u, PER = (SLICE + 31u) / 32u;
        const u32 side = w >> 2, part = w & 3u, k = row - side;
        if (k) {
            u64 key[PER];
            #pragma unroll
            for (u32 i = 0u; i < PER; i++) {
                const u32 at = i * 32u + lane, j = part * SLICE + at;
                key[i] = at < SLICE && j < DF_WARPS ? df_best[k * DF_WARPS + j] : 0ull;
            }
            best16(key, PER, [&](u32 n, u64 b) { cand[side][part][n] = b; });
        }
    }
    __syncthreads();
    if ((w & 3u) == 0u) {
        const u32 side = w >> 2, k = row - side;
        if (k == 0u) { if (lane < DF_TOP) ids[0][lane] = row_tok[0]; }
        else {
            u64 key[2] = {cand[side][lane >> 3][2u * (lane & 7u)], cand[side][lane >> 3][2u * (lane & 7u) + 1u]};
            best16(key, 2u, [&](u32 n, u64 b) {
                const u32 v = (u32)(b >> 32);
                ids[k][n] = rank_id(b);
                logit[k][n] = __uint_as_float((v & 0x80000000u) ? v ^ 0x80000000u : ~v);
            });
        }
    }
    __syncthreads();
    // The row's scores
    {
        const u32 r = row, preds = r == 1u ? 1u : DF_TOP, q = 2u * w;
        for (u32 i = threadIdx.x; i < DF_TOP * 32u; i += blockDim.x) after_s[i >> 5][i & 31u] = reinterpret_cast<const uint4*>(df_after + (size_t)ids[r][i >> 5] * 256u)[i & 31u];
        uint4 before[2];
        #pragma unroll
        for (u32 j = 0u; j < 2u; j++) before[j] = reinterpret_cast<const uint4*>(df_before + (size_t)ids[r - 1u][q + j < preds ? q + j : 0u] * 256u)[lane];
        const float inv = df_inv(df_ss, r);
        float gate[8];
        #pragma unroll
        for (u32 i = 0u; i < 8u; i++) gate[i] = fix_get(df_dyn[r * DF_DYN + 8u * lane + i], FIX) * inv;
        __syncthreads();
        const auto eight = [](const uint4& x, float (&v)[8]) {
            v[0] = __uint_as_float(x.x << 16); v[1] = __uint_as_float(x.x & 0xffff0000u); v[2] = __uint_as_float(x.y << 16); v[3] = __uint_as_float(x.y & 0xffff0000u);
            v[4] = __uint_as_float(x.z << 16); v[5] = __uint_as_float(x.z & 0xffff0000u); v[6] = __uint_as_float(x.w << 16); v[7] = __uint_as_float(x.w & 0xffff0000u);
        };
        if (q < preds) {
            float it[32];
            #pragma unroll
            for (u32 j = 0u; j < 2u; j++) {
                float b[8];
                eight(before[j], b);
                #pragma unroll
                for (u32 i = 0u; i < 8u; i++) b[i] *= gate[i];
                #pragma unroll
                for (u32 c = 0u; c < DF_TOP; c++) {
                    float a[8];
                    eight(after_s[c][lane], a);
                    float v = 0.0f;
                    #pragma unroll
                    for (u32 i = 0u; i < 8u; i++) v += b[i] * a[i];
                    it[j * DF_TOP + c] = v;
                }
            }
            #pragma unroll
            for (u32 n = 16u; n; n >>= 1) {  // value i of 32 summed into lane i
                const bool up = (lane & n) != 0u;
                #pragma unroll
                for (u32 i = 0u; i < n; i++) { const float keep = up ? it[i + n] : it[i], give = up ? it[i] : it[i + n]; it[i] = keep + __shfl_xor_sync(0xffffffffu, give, n); }
            }
            df_part[r * DF_PART + q * DF_TOP + lane] = it[0] + logit[r][lane & 15u];
        }
        if (threadIdx.x < DF_TOP) df_part[r * DF_PART + DF_TOP * DF_TOP + threadIdx.x] = __uint_as_float(ids[r][threadIdx.x]);
    }
    // The last row to finish (a ticket in `df_ticket`, reset by it) gathers every row's scores and ids and chooses the rows.
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        last = atomicAdd(df_ticket, 1u) == DF_ROWS - 2u;
        if (last) df_ticket[0] = 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (u32 i = threadIdx.x; i < (DF_ROWS - 1u) * DF_PART; i += blockDim.x) {
        const u32 k = 1u + i / DF_PART, e = i % DF_PART;
        const float v = __ldcg(df_part + k * DF_PART + e);
        if (e < DF_TOP * DF_TOP) score[k][e] = v;
        else ids[k][e - DF_TOP * DF_TOP] = __float_as_uint(v);
    }
    if (threadIdx.x < DF_TOP) ids[0][threadIdx.x] = row_tok[0];
    __syncthreads();
    const u32 r = w;
    if (r == 0u) {
        const u32 p = cursor[0], deepest = p < generation_end[0] ? min(DF_ROWS - 1u, generation_end[0] - p - 1u) : 0u;
        const auto lse = [&](u32 k, u32 q) {
            const float v = lane < DF_TOP ? score[k][q * DF_TOP + lane] * (k >= 2u ? 1.0f / DF_TREE_T : 1.0f) : -INFINITY;
            float m = v;
            #pragma unroll
            for (u32 x = 16u; x; x >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, x));
            float s = lane < DF_TOP ? __expf(v - m) : 0.0f;
            #pragma unroll
            for (u32 x = 16u; x; x >>= 1) s += __shfl_xor_sync(0xffffffffu, s, x);
            return __shfl_sync(0xffffffffu, m + __logf(s), 0u);  // lane 0's: a butterfly's sums differ by lane in the last bit
        };
        u32 cand[DF_ROWS], depth[DF_ROWS], anc[DF_ROWS], used[DF_ROWS], n = 1u;
        float lp[DF_ROWS], norm[DF_ROWS];
        cand[0] = 0u; depth[0] = 0u; anc[0] = 1u; used[0] = 0u; lp[0] = 0.0f; norm[0] = deepest ? lse(1u, 0u) : 0.0f;
        #pragma unroll 1
        for (; n < DF_ROWS; n++) {
            float best = -INFINITY;
            u32 from = 0u, pick = 0u;
            #pragma unroll 1
            for (u32 i = 0u; i < n; i++) {
                if (depth[i] >= deepest) continue;
                const float v = lane < DF_TOP && !((used[i] >> lane) & 1u) ? score[depth[i] + 1u][cand[i] * DF_TOP + lane] * (depth[i] >= 1u ? 1.0f / DF_TREE_T : 1.0f) : -INFINITY;
                float m = v;
                #pragma unroll
                for (u32 x = 16u; x; x >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, x));
                const float at = lp[i] + m - norm[i];
                const u32 c = __ffs(__ballot_sync(0xffffffffu, v == m)) - 1u;
                if (m > -INFINITY && at > best) { best = at; from = i; pick = c; }
            }
            if (best == -INFINITY || best < __logf(DF_NODE_FLOOR)) break;
            used[from] |= 1u << pick;
            cand[n] = pick; depth[n] = depth[from] + 1u; anc[n] = anc[from] | (1u << n); used[n] = 0u; lp[n] = best;
            norm[n] = depth[n] < deepest ? lse(depth[n] + 1u, pick) : 0.0f;
            if (lane == 0u) { row_tok[n] = ids[depth[n]][pick]; tree[n] = anc[n] | (depth[n] << 8) | (from << 16); df_p[n] = __expf(best); }
        }
        if (lane == 0u) { tree[0] = 1u; verify_rows[0] = n; }
    }
    for (u32 i = threadIdx.x; i < DF_ROWS * DF_DYN; i += blockDim.x) df_dyn[i] = 0;
    if (threadIdx.x < DF_ROWS) df_ss[threadIdx.x] = 0;
    if (threadIdx.x < DF_ROWS * 8u) df_amax[threadIdx.x] = 0u;
}
