#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint WG_SIZE = 256u;
constant uint NUM_SG = 8u;
constant uint HIDDEN = 5120u;
constant uint H4 = HIDDEN / 4u;
constant uint BPR_H = HIDDEN / 32u;
constant uint Q_WIDTH = 4096u;
constant uint KV_WIDTH = 1024u;
constant uint HEAD_DIM = 128u;
constant uint INTERMEDIATE = 17408u;
constant uint VOCAB = 248320u;
constant uint DSPINE_Q_HEADS = 32u;
constant uint DSPINE_KV_HEADS = 8u;
constant uint DSPINE_FEATURES = 5u * HIDDEN;
// The prompt's context projections take eight prompt rows a tile (lanes.metalh lw_draft_rows).
constant uint DSPINE_TILE_ROWS = 8u;
constant float EPS = 1e-6f;

//! plane dspine_block_ids: 16 * 4 bytes
//! plane dspine_hidden: 16 * 5120 * 4 bytes
//! plane dspine_residual: 16 * 5120 * 4 bytes
//! plane dspine_projected: 16 * 5120 * 4 bytes
//! plane dspine_raw: 16 * 5120 * 4 bytes
//! plane dspine_xh: 36 * 5120 bytes
//! plane dspine_xa: 36 * 4096 bytes
//! plane dspine_xi: 36 * 17408 bytes
//! plane dspine_xf: 36 * 25600 bytes
//! plane dspine_q: 16 * 4096 * 4 bytes
//! plane dspine_k: 16 * 1024 * 4 bytes
//! plane dspine_v: 16 * 1024 * 4 bytes
//! plane dspine_attention_partials: 33 * 8 * 64 * 130 * 4 bytes
//! plane dspine_bridge_rms: 16 * 4 bytes
//! plane dspine_xn: 16 * 5120 * 2 bytes
//! plane dspine_xc: 16 * 1024 * 2 bytes
//! plane dspine_xm: 16 * 512 * 2 bytes
//! plane dspine_bridge_q: 16 * 512 * 4 bytes
//! plane dspine_logits: 16 * 248320 * 4 bytes
//! plane dspine_partial_ids: 16 * 243 * 16 * 4 bytes
//! plane dspine_partial_values: 16 * 243 * 16 * 4 bytes
//! plane dspine_top_ids: 16 * 16 * 4 bytes
//! plane dspine_top_values: 16 * 16 * 4 bytes
//! plane dspine_cand_ids: 16 * 16 * 4 bytes
//! plane dspine_cand_base: 16 * 16 * 4 bytes
//! plane dspine_xe: 16 * 16 * 1024 * 2 bytes
//! plane dspine_head_rows: 16 * 16 * 5120 * 4 bytes
//! plane dspine_xr: 16 * 16 * 512 * 2 bytes
//! plane dspine_refine_u: 16 * 16 * 5120 * 4 bytes
//! plane dspine_refine_logits: 16 * 16 * 16 * 4 bytes
//! plane dspine_context_hidden: 16 * 5120 * 4 bytes
//! plane dspine_context_k: 16 * 1024 * 4 bytes
//! plane dspine_context_v: 16 * 1024 * 4 bytes
//! plane dspine_ring: 5 * 2 * 8192 * 1024 * 2 bytes

// Two of the five layers hold attn_v and ffn_down at Q6_K, the rest at Q4_K.

//! specialize DSPINE_V_FMT: weight dspine_attn_v {q4k.lw8: 17, q6k.lw6: 5}
constant uint DSPINE_V_FMT [[function_constant(0)]];
//! specialize DSPINE_DOWN_FMT: weight dspine_ffn_down {q4k.lw8: 17, q6k.lw6: 5}
constant uint DSPINE_DOWN_FMT [[function_constant(1)]];

// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/mixed.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/lanes.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/dspine_shape.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/sample.metalh"

// The rows a cycle drafts.
inline uint dspine_draft_rows(uint verify_rows) { return min(verify_rows, DSPINE_ROWS); }
inline uint dspine_rgs(uint rows) { return (min(rows, DSPINE_ROWS) + 7u) / 8u; }

// The draft block's projections.
#define DSPINE_TG_MEMORY \
    threadgroup uint4 tables4[(LW_SIGN_BYTES + 1024u) / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4); \
    threadgroup float2 part[8u * 2u * 32u];
template <uint F, uint NF, uint KS>
inline void dspine_project(device const uint* w, uint M, uint K, device const uint* xt, device float* out, uint rgs,
                           uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float2* part) {
    lw_tables<F, F>(tables, tid, WG_SIZE);
    lw_project<F, F, false, NF, KS, DSPINE_RG>(LwMat<F>(w, M, K), LwMat<F>(w, M, K), K, xt, gid.x * (8u / KS), sg, lane, tables, part,
        [&](uint tile, uint fm, uint fn, float2 a, float2) {
            for (uint e = 0u; e < 2u; ++e) out[(fn + e) * M + 8u * tile + fm] = a[e];
        }, rgs);
}
// The same, in the format a layer's specialization constant names (Q4_K or Q6_K).
template <uint NF, uint KS>
inline void dspine_project_as(uint fmt, device const uint* w, uint M, uint K, device const uint* xt, device float* out, uint rgs,
                              uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float2* part) {
    if (fmt == FMT_Q6K) dspine_project<FMT_Q6K, NF, KS>(w, M, K, xt, out, rgs, tid, sg, lane, gid, tables, part);
    else dspine_project<FMT_Q4K_AL, NF, KS>(w, M, K, xt, out, rgs, tid, sg, lane, gid, tables, part);
}

// The prompt's context projections.
template <uint F, typename T>
inline void dspine_mma_project(device const uint* w, uint M, uint K, device const T* input, device float* output,
                               uint lane, uint sg_id, uint3 gid, uint3 nwg, uint rows_valid) {
    uint fm = lw_row(lane), fn = lw_col(lane);
    LwMat<F> W(w, M, K);
    for (uint tile = gid.x * NUM_SG + sg_id; tile < M / 8u; tile += nwg.x * NUM_SG) {
        float2 v = lw_draft_rows<F, F, false>(W, W, tile, K, input, lane, rows_valid).xy;
        for (uint e = 0u; e < 2u; ++e)
            if (fn + e < rows_valid) output[(fn + e) * M + 8u * tile + fm] = v[e];
    }
}
// Grid y's tile of eight prompt rows.
template <uint F, typename T>
inline void dspine_prompt_tile(device const uint* w, uint M, uint K, device const T* input, device float* output,
                               uint rows, uint lane, uint sg_id, uint3 gid, uint3 nwg) {
    uint row0 = DSPINE_TILE_ROWS * gid.y;
    if (row0 >= rows) return;
    dspine_mma_project<F>(w, M, K, input + row0 * K, output + row0 * M, lane, sg_id, gid, nwg, min(DSPINE_TILE_ROWS, rows - row0));
}

//! entry dspine_fc
//! Project each prompt row's five target features into the draft hidden width.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_fc(device const uint* dspine_fc [[buffer(0)]],
                      device const half* dflash_features [[buffer(1)]],
                      device float* dflash_context_hidden [[buffer(2)]],
                      constant uint& tokens [[buffer(3)]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg_id [[simdgroup_index_in_threadgroup]],
                      uint3 gid [[threadgroup_position_in_grid]],
                      uint3 nwg [[threadgroups_per_grid]]) {
    dspine_prompt_tile<FMT_Q4K_AL>(dspine_fc, HIDDEN, DSPINE_FEATURES, dflash_features, dflash_context_hidden, tokens, lane, sg_id, gid, nwg);
}

//! entry dspine_context_k
//! Project one draft layer's context keys for the prompt rows.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_context_k(device const uint* dspine_attn_k [[buffer(0)]],
                             device const float* dflash_context_hidden [[buffer(1)]],
                             device float* dflash_context_k [[buffer(2)]],
                             constant uint& tokens [[buffer(3)]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg_id [[simdgroup_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]],
                             uint3 nwg [[threadgroups_per_grid]]) {
    dspine_prompt_tile<FMT_Q4K_AL>(dspine_attn_k, KV_WIDTH, HIDDEN, dflash_context_hidden, dflash_context_k, tokens, lane, sg_id, gid, nwg);
}

//! entry dspine_context_v
//! Project one draft layer's context values for the prompt rows, in the layer's format.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_context_v(device const uint* dspine_attn_v [[buffer(0)]],
                             device const float* dflash_context_hidden [[buffer(1)]],
                             device float* dflash_context_v [[buffer(2)]],
                             constant uint& tokens [[buffer(3)]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg_id [[simdgroup_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]],
                             uint3 nwg [[threadgroups_per_grid]]) {
    if (DSPINE_V_FMT == FMT_Q6K)
        dspine_prompt_tile<FMT_Q6K>(dspine_attn_v, KV_WIDTH, HIDDEN, dflash_context_hidden, dflash_context_v, tokens, lane, sg_id, gid, nwg);
    else
        dspine_prompt_tile<FMT_Q4K_AL>(dspine_attn_v, KV_WIDTH, HIDDEN, dflash_context_hidden, dflash_context_v, tokens, lane, sg_id, gid, nwg);
}

// The draft layers

// A row's sum of squares from each thread's sum over its words tid, tid + WG_SIZE, ... in that order.
inline float dspine_square_sum(float sum, uint tid, threadgroup float* partials) {
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) partials[tid >> 5u] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < NUM_SG; ++i) total += partials[i];
    return total;
}
inline float dspine_rms(device const float4* row, uint tid, threadgroup float* partials) {
    float sum = 0.0f;
    for (uint word = tid; word < H4; word += WG_SIZE)
        sum += dot(row[word], row[word]);
    return rsqrt(dspine_square_sum(sum, tid, partials) / float(HIDDEN) + EPS);
}

//! entry dspine_attn_norm_quant
//! Normalize the sixteen draft rows for attention, into the projections' activation table.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_attn_norm_quant(device const float4* dspine_hidden [[buffer(0)]],
                                   device const float* dspine_attn_norm [[buffer(1)]],
                                   device uint* dspine_xh [[buffer(2)]],
                                   constant uint& verify_rows [[buffer(3)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.x;
    if (row >= dspine_draft_rows(verify_rows)) return;
    device const float4* input = dspine_hidden + row * H4;
    device const float4* norm = reinterpret_cast<device const float4*>(dspine_attn_norm);
    threadgroup float partials[NUM_SG];
    float rms = dspine_rms(input, tid, partials);
    for (uint word = tid; word < H4; word += WG_SIZE)
        xt_word(dspine_xh, HIDDEN, row, word, input[word] * rms * norm[word]);
}

//! entry dspine_qkv_project
//! Project the draft rows' 32 query, eight key and eight value heads in one dispatch.
// Threadgroups 0..127 are Q's (one fragment, K split two ways), 128..255 K's and 256..383 V's.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_qkv_project(device const uint* dspine_attn_q [[buffer(0)]],
                               device const uint* dspine_attn_k [[buffer(1)]],
                               device const uint* dspine_attn_v [[buffer(2)]],
                               device const uint* dspine_xh [[buffer(3)]],
                               device float* dspine_q [[buffer(4)]],
                               device float* dspine_k [[buffer(5)]],
                               device float* dspine_v [[buffer(6)]],
                               constant uint& verify_rows [[buffer(7)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    DSPINE_TG_MEMORY
    uint rgs = dspine_rgs(verify_rows);
    if (gid.x < 128u)
        dspine_project<FMT_Q4K_AL, 1u, 2u>(dspine_attn_q, Q_WIDTH, HIDDEN, dspine_xh, dspine_q, rgs, tid, sg_id, lane, gid, tables, part);
    else if (gid.x < 256u)
        dspine_project<FMT_Q4K_AL, 1u, 8u>(dspine_attn_k, KV_WIDTH, HIDDEN, dspine_xh, dspine_k, rgs, tid, sg_id, lane,
                                           uint3(gid.x - 128u, gid.y, gid.z), tables, part);
    else
        dspine_project_as<1u, 8u>(DSPINE_V_FMT, dspine_attn_v, KV_WIDTH, HIDDEN, dspine_xh, dspine_v, rgs, tid, sg_id, lane,
                                  uint3(gid.x - 256u, gid.y, gid.z), tables, part);
}

//! entry dspine_qk_prepare
//! Apply per-head RMSNorm and full 128-dimensional RoPE to the proposal Q/K rows.
[[max_total_threads_per_threadgroup(128)]]
kernel void dspine_qk_prepare(device float* dspine_q [[buffer(0)]],
                              device float* dspine_k [[buffer(1)]],
                              device const float* dspine_attn_q_norm [[buffer(2)]],
                              device const float* dspine_attn_k_norm [[buffer(3)]],
                              device const uint* pos [[buffer(4)]],
                              constant uint& verify_rows [[buffer(5)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    uint head = gid.x, row = gid.y;
    if (row >= dspine_draft_rows(verify_rows)) return;
    bool query = head < DSPINE_Q_HEADS;
    uint local_head = query ? head : head - DSPINE_Q_HEADS;
    device float* vector = query
        ? dspine_q + row * Q_WIDTH + local_head * HEAD_DIM
        : dspine_k + row * KV_WIDTH + local_head * HEAD_DIM;
    device const float* norm = query ? dspine_attn_q_norm : dspine_attn_k_norm;
    float x = vector[tid];
    float sum = simd_sum(x * x);
    threadgroup float partials[4];
    if (lane == 0u) partials[tid / 32u] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt((partials[0] + partials[1] + partials[2] + partials[3]) / float(HEAD_DIM) + EPS);
    threadgroup float normalized[HEAD_DIM];
    normalized[tid] = x * scale * norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_dim = HEAD_DIM / 2u, frequency_index = tid % half_dim;
    float frequency = pow(10000000.0f, -float(2u * frequency_index) / float(HEAD_DIM));
    float angle = float(pos[0] + row) * frequency;
    float first = normalized[frequency_index], second = normalized[frequency_index + half_dim];
    vector[tid] = tid < half_dim
        ? first * cos(angle) - second * sin(angle)
        : second * cos(angle) + first * sin(angle);
}

// The attention's key blocks: the ring's 32 chunks of 256 slots, then the block's own rows.
constant uint DSPINE_CHUNK = 256u;
constant uint DSPINE_KEY_BLOCKS = DSPINE_RING / DSPINE_CHUNK + 1u;
constant uint DSPINE_GROUP = DSPINE_Q_HEADS / DSPINE_KV_HEADS;
constant uint DSPINE_FUSED = DSPINE_ROWS * DSPINE_GROUP;
// A threadgroup's rows: eight block rows, 32 fused rows.
constant uint DSPINE_TG_ROWS = 8u;
constant uint DSPINE_TG_FUSED = DSPINE_TG_ROWS * DSPINE_GROUP;
constant uint DSPINE_STEP = 64u;
constant uint DSPINE_LPR = 8u;  // the softmax's threads a fused row
constant uint DSPINE_TPL = DSPINE_STEP / DSPINE_LPR;
inline device float* dspine_part_o(device float* p, uint block, uint kvh) {
    return p + (block * DSPINE_KV_HEADS + kvh) * DSPINE_FUSED * HEAD_DIM;
}
inline device float* dspine_part_stat(device float* p, uint block, uint kvh) {
    return p + DSPINE_KEY_BLOCKS * DSPINE_KV_HEADS * DSPINE_FUSED * HEAD_DIM + (block * DSPINE_KV_HEADS + kvh) * DSPINE_FUSED * 2u;
}

//! entry dspine_attention
//! Attend eight block rows' queries to one 256-slot chunk of the draft context ring, or to the block's own rows up to each row.
// A threadgroup a (KV head, row group, key block), its 32 fused rows the row group's eight rows' four query heads.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_attention(device const float* dspine_q [[buffer(0)]],
                             device const float* dspine_k [[buffer(1)]],
                             device const float* dspine_v [[buffer(2)]],
                             device const half* dspine_ring [[buffer(3)]],
                             device const uint* pos [[buffer(4)]],
                             device float* dspine_attention_partials [[buffer(5)]],
                             constant uint& layer_index [[buffer(6)]],
                             constant uint& verify_rows [[buffer(7)]],
                             uint lidx [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg_id [[simdgroup_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint M = DSPINE_TG_FUSED, N = DSPINE_STEP, D = HEAD_DIM;
    uint kvh = gid.x, r0 = DSPINE_TG_ROWS * gid.y, f0 = DSPINE_GROUP * r0, block = gid.z, anchor = pos[0];
    if (kvh >= DSPINE_KV_HEADS || r0 >= dspine_draft_rows(verify_rows) || block >= DSPINE_KEY_BLOCKS) return;
    device float* part_o = dspine_part_o(dspine_attention_partials, block, kvh) + f0 * HEAD_DIM;
    device float* part_stat = dspine_part_stat(dspine_attention_partials, block, kvh) + f0 * 2u;
    float qscale = rsqrt(float(HEAD_DIM));
    // Fused row f of this threadgroup.
    auto query = [&](uint f) {
        return reinterpret_cast<device const float4*>(dspine_q + (r0 + f / DSPINE_GROUP) * Q_WIDTH
                                                      + (kvh * DSPINE_GROUP + f % DSPINE_GROUP) * HEAD_DIM);
    };
    if (block == DSPINE_KEY_BLOCKS - 1u) {
        // The block's rows
        threadgroup float probs[DSPINE_TG_FUSED * DSPINE_ROWS];
        uint f = lidx / 8u, l = lidx % 8u, row = r0 + f / DSPINE_GROUP;
        device const float4* q4 = query(f);
        float score[2], m = -INFINITY;
        for (uint i = 0u; i < 2u; ++i) {
            uint j = l + 8u * i;
            device const float4* k4 = reinterpret_cast<device const float4*>(dspine_k + j * KV_WIDTH + kvh * HEAD_DIM);
            float s = 0.0f;
            for (uint d4 = 0u; d4 < HEAD_DIM / 4u; ++d4) s += dot(q4[d4] * qscale, k4[d4]);
            score[i] = j <= row ? s : -INFINITY;
            m = max(m, score[i]);
        }
        for (ushort x = 1; x < 8; x <<= 1) m = max(m, simd_shuffle_xor(m, x));
        float mass = 0.0f;
        for (uint i = 0u; i < 2u; ++i) {
            float e = score[i] == -INFINITY ? 0.0f : exp(score[i] - m);
            probs[f * DSPINE_ROWS + l + 8u * i] = e;
            mass += e;
        }
        for (ushort x = 1; x < 8; x <<= 1) mass += simd_shuffle_xor(mass, x);
        if (l == 0u) { part_stat[2u * f] = m; part_stat[2u * f + 1u] = mass; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint d0 = 16u * l;
        float4 acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint r = 0u; r <= row; ++r) {
            device const float4* v4 = reinterpret_cast<device const float4*>(dspine_v + r * KV_WIDTH + kvh * HEAD_DIM + d0);
            float pr = probs[f * DSPINE_ROWS + r];
            for (uint i = 0u; i < 4u; ++i) acc[i] = fma(float4(pr), v4[i], acc[i]);
        }
        for (uint i = 0u; i < 4u; ++i) reinterpret_cast<device float4*>(part_o + f * HEAD_DIM + d0)[i] = acc[i];
        return;
    }
    // The window: slot s holds position anchor - 1 - d, d = (anchor - 1 - s) mod the ring, in it when d < w.
    uint w = anchor - dspine_window_first(anchor);
    auto distance = [&](uint s) { return (anchor + DSPINE_RING - 1u - s) & (DSPINE_RING - 1u); };
    auto any_in_window = [&](uint s, uint n) { uint a = distance(s + n - 1u); return w != 0u && (a < w || a + n - 1u >= DSPINE_RING); };
    // A chunk with none (short context) leaves its rows' maxima at -inf, which the reduce skips.
    if (!any_in_window(DSPINE_CHUNK * block, DSPINE_CHUNK)) {
        if (lidx < M) { part_stat[2u * lidx] = -INFINITY; part_stat[2u * lidx + 1u] = 0.0f; }
        return;
    }
    threadgroup half qs[M * D];
    threadgroup float scores[M * N];
    threadgroup half probs[M * N];
    threadgroup float row_max[M], row_sum[M], row_scale[M];
    threadgroup atomic_uint rescale[2];
    for (uint i = lidx; i < M * D / 4u; i += WG_SIZE) {
        uint f = i / (D / 4u), d4 = i % (D / 4u);
        reinterpret_cast<threadgroup half4*>(qs)[i] = half4(query(f)[d4] * qscale);
    }
    if (lidx < M) { row_max[lidx] = -INFINITY; row_sum[lidx] = 0.0f; }
    if (lidx < 2u) atomic_store_explicit(rescale + lidx, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The ring's keys and values of this layer and KV head, [slot][KV_WIDTH] halves each (dspine_shape.metalh).
    device const half* keys = dspine_ring_layer(dspine_ring, layer_index) + kvh * HEAD_DIM;
    device const half* values = keys + ulong(DSPINE_RING) * KV_WIDTH;
    // o[2 g + e] is fused-row tile g against dimension tile 2 sg_id + e.
    simdgroup_float8x8 o[8];
    for (uint t = 0u; t < 8u; ++t) o[t] = simdgroup_float8x8(0.0f);
    uint par = 0u;
    for (uint p = DSPINE_CHUNK * block; p < DSPINE_CHUNK * (block + 1u); p += DSPINE_STEP) {
        if (!any_in_window(p, DSPINE_STEP)) continue;
        {
            // Slot tile sg_id against the four fused-row tiles: s[g] is (g, sg_id).
            simdgroup_float8x8 s[4];
            for (uint g = 0u; g < 4u; ++g) s[g] = simdgroup_float8x8(0.0f);
            for (uint d = 0u; d < D; d += 8u) {
                simdgroup_half8x8 b;
                simdgroup_load(b, keys + ulong(p + 8u * sg_id) * KV_WIDTH + d, KV_WIDTH, ulong2(0, 0), true);
                for (uint g = 0u; g < 4u; ++g) {
                    simdgroup_half8x8 a;
                    simdgroup_load(a, qs + g * 8u * D + d, D);
                    simdgroup_multiply_accumulate(s[g], a, b, s[g]);
                }
            }
            for (uint g = 0u; g < 4u; ++g) simdgroup_store(s[g], scores + g * 8u * N + 8u * sg_id, N);
        }
        if (lidx == 0u) atomic_store_explicit(rescale + par, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            uint f = lidx / DSPINE_LPR, c = (lidx % DSPINE_LPR) * DSPINE_TPL;
            float sc[DSPINE_TPL];
            float lm = -INFINITY;
            for (uint j = 0u; j < DSPINE_TPL; ++j) {
                sc[j] = distance(p + c + j) < w ? scores[f * N + c + j] : -INFINITY;
                lm = max(lm, sc[j]);
            }
            for (ushort x = 1; x < ushort(DSPINE_LPR); x <<= 1) lm = max(lm, simd_shuffle_xor(lm, x));
            float pm = row_max[f], nm = max(pm, lm), ls = 0.0f;
            for (uint j = 0u; j < DSPINE_TPL; ++j) {
                half e = half(sc[j] == -INFINITY ? 0.0f : exp(sc[j] - nm));
                ls += float(e);
                probs[f * N + c + j] = e;
            }
            for (ushort x = 1; x < ushort(DSPINE_LPR); x <<= 1) ls += simd_shuffle_xor(ls, x);
            if (c == 0u) {
                float scale = nm == -INFINITY || nm == pm ? 1.0f : exp(pm - nm);
                row_scale[f] = scale;
                row_sum[f] = row_sum[f] * scale + ls;
                row_max[f] = nm;
                if (scale != 1.0f) atomic_store_explicit(rescale + par, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(rescale + par, memory_order_relaxed)) {
            for (uint t = 0u; t < 8u; ++t) {
                float scale = row_scale[(t / 2u) * 8u + lw_row(lane)];
                o[t].thread_elements()[0] *= scale;
                o[t].thread_elements()[1] *= scale;
            }
        }
        for (uint k = 0u; k < N; k += 8u) {
            simdgroup_half8x8 a[4];
            for (uint g = 0u; g < 4u; ++g) simdgroup_load(a[g], probs + g * 8u * N + k, N);
            for (uint e = 0u; e < 2u; ++e) {
                simdgroup_half8x8 b;
                simdgroup_load(b, values + ulong(p + k) * KV_WIDTH + 8u * (2u * sg_id + e), KV_WIDTH);
                for (uint g = 0u; g < 4u; ++g) simdgroup_multiply_accumulate(o[2u * g + e], a[g], b, o[2u * g + e]);
            }
        }
        // The rescale flag alternates between two words, so the next step clears one no thread still reads.
        par ^= 1u;
    }
    for (uint g = 0u; g < 4u; ++g)
        for (uint e = 0u; e < 2u; ++e)
            simdgroup_store(o[2u * g + e], part_o + g * 8u * HEAD_DIM + 8u * (2u * sg_id + e), HEAD_DIM);
    if (lidx < M) { part_stat[2u * lidx] = row_max[lidx]; part_stat[2u * lidx + 1u] = row_sum[lidx]; }
}

//! entry dspine_attention_reduce
//! Combine each block row's key-block partials, in block order, into the output projection's activation table.
// A threadgroup a (block row, KV head).
[[max_total_threads_per_threadgroup(128)]]
kernel void dspine_attention_reduce(device const float* dspine_attention_partials [[buffer(0)]],
                                    device uint* dspine_xa [[buffer(1)]],
                                    constant uint& verify_rows [[buffer(2)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.x, kvh = gid.y;
    if (row >= dspine_draft_rows(verify_rows) || kvh >= DSPINE_KV_HEADS) return;
    device float* partials = const_cast<device float*>(dspine_attention_partials);
    uint word = kvh * (DSPINE_GROUP * HEAD_DIM / 4u) + tid;
    uint head = 4u * word / HEAD_DIM, d = 4u * word % HEAD_DIM;
    uint f = row * DSPINE_GROUP + head % DSPINE_GROUP;
    float m = -INFINITY;
    for (uint b = 0u; b < DSPINE_KEY_BLOCKS; ++b) m = max(m, dspine_part_stat(partials, b, kvh)[2u * f]);
    float4 acc = 0.0f; float mass = 0.0f;
    for (uint b = 0u; b < DSPINE_KEY_BLOCKS; ++b) {
        device const float* st = dspine_part_stat(partials, b, kvh) + 2u * f;
        if (st[0] == -INFINITY) continue;  // a block with no key in the window wrote no O
        float scale = exp(st[0] - m);
        mass += scale * st[1];
        acc += scale * *reinterpret_cast<device const float4*>(dspine_part_o(partials, b, kvh) + f * HEAD_DIM + d);
    }
    xt_word(dspine_xa, Q_WIDTH, row, word, acc / mass);
}

//! entry dspine_attn_output
//! Project the attention heads back to the 5120-channel draft hidden state.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_attn_output(device const uint* dspine_attn_output [[buffer(0)]],
                               device const uint* dspine_xa [[buffer(1)]],
                               device float* dspine_projected [[buffer(2)]],
                               constant uint& verify_rows [[buffer(3)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    DSPINE_TG_MEMORY
    dspine_project<FMT_Q4K_AL, 2u, 8u>(dspine_attn_output, HIDDEN, Q_WIDTH, dspine_xa, dspine_projected, dspine_rgs(verify_rows), tid, sg_id, lane, gid, tables, part);
}

//! entry dspine_attn_finish
//! Add the attention to the residual, then normalize the residual for the FFN.
// A threadgroup a block row, which owns everything its norm reads: the residual stays in registers through it.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_attn_finish(device const float4* dspine_hidden [[buffer(0)]],
                               device const float4* dspine_projected [[buffer(1)]],
                               device float4* dspine_residual [[buffer(2)]],
                               device const float* dspine_ffn_norm [[buffer(3)]],
                               device uint* dspine_xh [[buffer(4)]],
                               constant uint& verify_rows [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint WORDS = H4 / WG_SIZE;
    static_assert(WORDS * WG_SIZE == H4, "a thread's words of the row");
    uint row = gid.x;
    if (row >= dspine_draft_rows(verify_rows)) return;
    float4 residual[WORDS];
    float sum = 0.0f;
    for (uint i = 0u; i < WORDS; ++i) {
        uint index = row * H4 + tid + i * WG_SIZE;
        residual[i] = dspine_hidden[index] + dspine_projected[index];
        dspine_residual[index] = residual[i];
        sum += dot(residual[i], residual[i]);
    }
    threadgroup float partials[NUM_SG];
    float rms = rsqrt(dspine_square_sum(sum, tid, partials) / float(HIDDEN) + EPS);
    device const float4* norm = reinterpret_cast<device const float4*>(dspine_ffn_norm);
    for (uint i = 0u; i < WORDS; ++i) {
        uint word = tid + i * WG_SIZE;
        xt_word(dspine_xh, HIDDEN, row, word, residual[i] * rms * norm[word]);
    }
}

//! entry dspine_ffn_gate_up
//! Apply the parallel SwiGLU projections and publish them as the down projection's activation table.
// A threadgroup owns 64 whole intermediate channels, two 32-value blocks of the table.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_ffn_gate_up(device const uint* dspine_ffn_gate [[buffer(0)]],
                               device const uint* dspine_ffn_up [[buffer(1)]],
                               device const uint* dspine_xh [[buffer(2)]],
                               device uint* dspine_xi [[buffer(3)]],
                               constant uint& verify_rows [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    DSPINE_TG_MEMORY
    static_assert(sizeof(part) >= 16u * 64u * sizeof(float), "the partials hold sixteen rows of 64 channels");
    threadgroup float* stage = reinterpret_cast<threadgroup float*>(part);
    lw_tables<FMT_Q4K_AL, FMT_Q4K_AL>(tables, tid, WG_SIZE);
    LwMat<FMT_Q4K_AL> gate(dspine_ffn_gate, INTERMEDIATE, HIDDEN), up(dspine_ffn_up, INTERMEDIATE, HIDDEN);
    uint tile0 = gid.x * 8u;
    lw_project<FMT_Q4K_AL, FMT_Q4K_AL, true, 1u, 1u, DSPINE_RG>(gate, up, HIDDEN, dspine_xh, tile0, sg_id, lane, tables, part,
        [&](uint tile, uint fm, uint fn, float2 g, float2 u) {
            for (uint e = 0u; e < 2u; ++e)
                stage[(fn + e) * 64u + 8u * (tile - tile0) + fm] = g[e] / (1.0f + exp(-g[e])) * u[e];
        }, dspine_rgs(verify_rows));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint row = tid / 16u, word = tid % 16u;
    if (row < dspine_draft_rows(verify_rows))
        xt_word(dspine_xi, INTERMEDIATE, row, gid.x * 16u + word, reinterpret_cast<threadgroup const float4*>(stage)[row * 16u + word]);
}

//! entry dspine_ffn_down
//! Apply the down projection, in the layer's format.
// One fragment a simdgroup, K split four ways, 320 threadgroups.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_ffn_down(device const uint* dspine_ffn_down [[buffer(0)]],
                            device const uint* dspine_xi [[buffer(1)]],
                            device float* dspine_projected [[buffer(2)]],
                            constant uint& verify_rows [[buffer(3)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg_id [[simdgroup_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    DSPINE_TG_MEMORY
    dspine_project_as<1u, 4u>(DSPINE_DOWN_FMT, dspine_ffn_down, HIDDEN, INTERMEDIATE, dspine_xi, dspine_projected, dspine_rgs(verify_rows), tid, sg_id, lane, gid, tables, part);
}

//! entry dspine_ffn_finish
//! Publish this draft layer's output, its RMS and its normalized rows, the bridge's inputs.
// A threadgroup a block row, which owns everything its RMS reads: the row stays in registers through it.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_ffn_finish(device const float4* dspine_projected [[buffer(0)]],
                              device const float4* dspine_residual [[buffer(1)]],
                              device float4* dspine_hidden [[buffer(2)]],
                              device float* dspine_bridge_rms [[buffer(3)]],
                              device half* dspine_xn [[buffer(4)]],
                              constant uint& verify_rows [[buffer(5)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint WORDS = H4 / WG_SIZE;
    uint row = gid.x;
    if (row >= dspine_draft_rows(verify_rows)) return;
    float4 value[WORDS];
    float sum = 0.0f;
    for (uint i = 0u; i < WORDS; ++i) {
        uint index = row * H4 + tid + i * WG_SIZE;
        value[i] = dspine_residual[index] + dspine_projected[index];
        dspine_hidden[index] = value[i];
        sum += dot(value[i], value[i]);
    }
    threadgroup float partials[NUM_SG];
    float rms = sqrt(max(dspine_square_sum(sum, tid, partials) / float(HIDDEN), 1.1754943508222875e-38f));
    if (tid == 0u) dspine_bridge_rms[row] = rms;
    float scale = 1.0f / (rms + DSPINE_BRIDGE_EPS);
    for (uint i = 0u; i < WORDS; ++i)
        *reinterpret_cast<device half4*>(dspine_xn + row * HIDDEN + 4u * (tid + i * WG_SIZE)) = half4(value[i] * scale);
}

// The code bridge

// One row of the codebook (Q4_K, [VOCAB][1024]): value `index` of row `token`, ggml's d * (scale * q) - dmin * min.
inline float dspine_codebook_value(device const uint* codebook, uint token, uint index) {
    return LwMat<FMT_Q4K_AL>(codebook, VOCAB, DSPINE_CODE).value(token, index);
}

inline float dspine_dense_scale(device const half* w, uint M, uint K) {
    return *reinterpret_cast<device const float*>(w + M * K);
}
inline void dspine_dense(device const half* w, uint K, uint o0, device const half* x, uint xs, uint k0, uint k1,
                         thread simdgroup_float8x8 (&c)[2], uint groups = 2u) {
    c[0] = simdgroup_float8x8(0.0f);
    c[1] = simdgroup_float8x8(0.0f);
    if (groups > 1u) {
        for (uint k = k0; k < k1; k += 8u) {
            simdgroup_half8x8 b, a0, a1;
            simdgroup_load(b, w + ulong(o0) * K + k, K, ulong2(0, 0), true);
            simdgroup_load(a0, x + k, xs);
            simdgroup_load(a1, x + 8u * xs + k, xs);
            simdgroup_multiply_accumulate(c[0], a0, b, c[0]);
            simdgroup_multiply_accumulate(c[1], a1, b, c[1]);
        }
    } else {
        for (uint k = k0; k < k1; k += 8u) {
            simdgroup_half8x8 b, a0;
            simdgroup_load(b, w + ulong(o0) * K + k, K, ulong2(0, 0), true);
            simdgroup_load(a0, x + k, xs);
            simdgroup_multiply_accumulate(c[0], a0, b, c[0]);
        }
    }
}
// A simdgroup's product into threadgroup memory as [16 rows][8 outputs] floats.
inline void dspine_dense_publish(thread simdgroup_float8x8 (&c)[2], threadgroup float* out) {
    simdgroup_store(c[0], out, 8u);
    simdgroup_store(c[1], out + 64u, 8u);
}

//! entry dspine_bridge_read
//! Project each row's normalized layer output through the layer's read matrix; the anchor row takes its token's code.
// A threadgroup 16 of the 1,024 codes.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_bridge_read(device const half* dspine_xn [[buffer(0)]],
                               device const half* dspine_read [[buffer(1)]],
                               device const uint* dspine_codebook [[buffer(2)]],
                               device const uint* dspine_block_ids [[buffer(3)]],
                               device half* dspine_xc [[buffer(4)]],
                               constant uint& verify_rows [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint KS = 4u, SPAN = HIDDEN / KS;
    threadgroup float part[NUM_SG * 128u];
    uint tile = sg_id / KS, p = sg_id % KS, o0 = 16u * gid.x + 8u * tile;
    uint rows = dspine_draft_rows(verify_rows);
    simdgroup_float8x8 c[2];
    dspine_dense(dspine_read, HIDDEN, o0, dspine_xn, HIDDEN, p * SPAN, (p + 1u) * SPAN, c, dspine_rgs(rows));
    dspine_dense_publish(c, part + sg_id * 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = dspine_dense_scale(dspine_read, DSPINE_CODE, HIDDEN), root = sqrt(float(DSPINE_CODE));
    uint token = dspine_block_ids[0];
    for (uint i = tid; i < rows * 16u; i += WG_SIZE) {
        uint row = i / 16u, col = i % 16u, t = col / 8u, o = 16u * gid.x + col;
        float v;
        if (row == 0u) {
            v = root * dspine_codebook_value(dspine_codebook, token, o);
        } else {
            v = 0.0f;
            for (uint q = 0u; q < KS; ++q) v += part[(t * KS + q) * 128u + row * 8u + col % 8u];
            v *= scale;
        }
        dspine_xc[row * DSPINE_CODE + o] = half(v);
    }
}

//! entry dspine_bridge_gates
//! The gate, predecessor-gate and value products of each row's code, and from them each row's message.
// A threadgroup eight of the 512 message values.
[[max_total_threads_per_threadgroup(384)]]
kernel void dspine_bridge_gates(device const half* dspine_xc [[buffer(0)]],
                                device const half* dspine_gate [[buffer(1)]],
                                device const half* dspine_pred_gate [[buffer(2)]],
                                device const half* dspine_prev [[buffer(3)]],
                                device const float* dspine_gate_bias [[buffer(4)]],
                                device half* dspine_xm [[buffer(5)]],
                                device float* dspine_bridge_q [[buffer(6)]],
                                constant uint& verify_rows [[buffer(7)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint KS = 4u, SG = 3u * KS, SPAN = DSPINE_CODE / KS;
    threadgroup float part[SG * 128u];
    threadgroup float row_scale[DSPINE_ROWS];
    uint rows = dspine_draft_rows(verify_rows);
    for (uint row = sg_id; row < rows; row += SG) {
        device const half4* x4 = reinterpret_cast<device const half4*>(dspine_xc + row * DSPINE_CODE);
        float sum = 0.0f;
        for (uint i = lane; i < DSPINE_CODE / 4u; i += 32u) {
            float4 v = float4(x4[i]);
            sum = fma(v.x, v.x, sum); sum = fma(v.y, v.y, sum); sum = fma(v.z, v.z, sum); sum = fma(v.w, v.w, sum);
        }
        sum = simd_sum(sum);
        if (lane == 0u) row_scale[row] = row == 0u ? 1.0f : sqrt(float(DSPINE_CODE)) / (sqrt(sum) + DSPINE_BRIDGE_EPS);
    }
    uint matrix = sg_id / KS, p = sg_id % KS, r0 = 8u * gid.x;
    device const half* w = matrix == 0u ? dspine_gate : matrix == 1u ? dspine_pred_gate : dspine_prev;
    simdgroup_float8x8 c[2];
    dspine_dense(w, DSPINE_CODE, r0, dspine_xc, DSPINE_CODE, p * SPAN, (p + 1u) * SPAN, c, dspine_rgs(rows));
    dspine_dense_publish(c, part + sg_id * 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float gs = dspine_dense_scale(dspine_gate, DSPINE_RANK, DSPINE_CODE);
    float ss = dspine_dense_scale(dspine_pred_gate, DSPINE_RANK, DSPINE_CODE);
    float vs = dspine_dense_scale(dspine_prev, DSPINE_RANK, DSPINE_CODE);
    // Matrix m's product at (row, output o): its K parts' sums, in order.
    auto product = [&](uint m, uint row, uint o) {
        float s = 0.0f;
        for (uint q = 0u; q < KS; ++q) s += part[(KS * m + q) * 128u + row * 8u + o];
        return s;
    };
    if (tid < rows * 8u) {
        uint row = tid / 8u, o = tid % 8u, rank = r0 + o;
        float q = row_scale[row] * gs * product(0u, row, o), message = 0.0f;
        if (row != 0u) {
            float before = row_scale[row - 1u];
            float s = before * ss * product(1u, row - 1u, o), v = before * vs * product(2u, row - 1u, o);
            message = v / (1.0f + exp(-(q + s + dspine_gate_bias[rank])));
        }
        dspine_bridge_q[row * DSPINE_RANK + rank] = q;
        dspine_xm[row * DSPINE_RANK + rank] = half(message);
    }
}

//! entry dspine_bridge_write
//! Write each row's message from the row before it into its layer output, keeping the output before the write.
// A simdgroup an eight-channel tile over the 512 message values, eight a threadgroup.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_bridge_write(device float* dspine_hidden [[buffer(0)]],
                                device const float* dspine_bridge_rms [[buffer(1)]],
                                device const half* dspine_xm [[buffer(2)]],
                                device const half* dspine_write [[buffer(3)]],
                                device float* dspine_raw [[buffer(4)]],
                                constant uint& verify_rows [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float part[NUM_SG * 128u];
    uint c0 = 64u * gid.x;
    uint rows = dspine_draft_rows(verify_rows);
    simdgroup_float8x8 c[2];
    dspine_dense(dspine_write, DSPINE_RANK, c0 + 8u * sg_id, dspine_xm, DSPINE_RANK, 0u, DSPINE_RANK, c, dspine_rgs(rows));
    dspine_dense_publish(c, part + sg_id * 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = dspine_dense_scale(dspine_write, HIDDEN, DSPINE_RANK);
    for (uint i = tid; i < rows * 64u; i += WG_SIZE) {
        uint row = i / 64u, col = i % 64u, at = row * HIDDEN + c0 + col;
        float f = dspine_hidden[at];
        dspine_raw[at] = f;
        if (row != 0u) dspine_hidden[at] = f + dspine_bridge_rms[row] * scale * part[(col / 8u) * 128u + row * 8u + col % 8u];
    }
}

// The head

//! entry dspine_output_norm_quant
//! Apply the draft output norm into the activation table the shared output head reads.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_output_norm_quant(device const float4* dspine_hidden [[buffer(0)]],
                                     device const float* dspine_output_norm [[buffer(1)]],
                                     device uint* dspine_xh [[buffer(2)]],
                                     constant uint& verify_rows [[buffer(3)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.x;
    if (row >= dspine_draft_rows(verify_rows)) return;
    device const float4* input = dspine_hidden + row * H4;
    device const float4* norm = reinterpret_cast<device const float4*>(dspine_output_norm);
    threadgroup float partials[NUM_SG];
    float rms = dspine_rms(input, tid, partials);
    for (uint word = tid; word < H4; word += WG_SIZE)
        xt_word(dspine_xh, HIDDEN, row, word, input[word] * rms * norm[word]);
}

constant uint DSPINE_PREFIX = 98304u;
constant uint DSPINE_ADDED = 248044u;
constant uint DSPINE_TAIL_TILE = DSPINE_ADDED / 8u;
inline bool dspine_narrow_skips(uint token, bool wide) { return !wide && token >= DSPINE_PREFIX && token < DSPINE_ADDED; }

//! entry dspine_vocab_logits
//! Project the draft proposal rows through the target's output head (a prefix of it unless widened).
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_vocab_logits(device const uint* output_weight [[buffer(0)]],
                                device const uint* dspine_xh [[buffer(1)]],
                                device float* dspine_logits [[buffer(2)]],
                                device const uint* mtp_dwide [[buffer(3)]],
                                constant uint& verify_rows [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]],
                                uint3 nwg [[threadgroups_per_grid]]) {
    // Row 0 is the committed anchor.
    bool wide = mtp_dwide[0] != 0u;
    uint fm = lw_row(lane), fn = lw_col(lane), rgs = dspine_rgs(verify_rows);
    uint prefix_tiles = DSPINE_PREFIX / 8u, tiles = wide ? VOCAB / 8u : prefix_tiles + (VOCAB / 8u - DSPINE_TAIL_TILE);
    threadgroup uint4 tables4[(LW_SIGN_BYTES + 1024u) / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    lw_tables<FMT_Q4K_AL, FMT_Q4K_AL>(tables, tid, WG_SIZE);
    LwMat<FMT_Q4K_AL> W(output_weight, VOCAB, HIDDEN);
    for (uint t = gid.x * NUM_SG + sg_id; t < tiles; t += nwg.x * NUM_SG) {
        uint tile = wide || t < prefix_tiles ? t : t - prefix_tiles + DSPINE_TAIL_TILE;
        if (rgs == DSPINE_RG) {
            float2 acc[DSPINE_RG][2][1];
            lw_tiles_rg<FMT_Q4K_AL, FMT_Q4K_AL, false, 1u, DSPINE_RG>(W, W, tile, HIDDEN, dspine_xh, 0u, HIDDEN / 256u, lane,
                tables + LW_SIGN_BYTES, tables + LW_SIGN_BYTES, reinterpret_cast<threadgroup const uint4*>(tables), acc);
            for (uint r = 0u; r < DSPINE_RG; ++r)
                for (uint e = 0u; e < 2u; ++e) {
                    uint row = 8u * r + fn + e;
                    if (row >= 1u) dspine_logits[row * VOCAB + 8u * tile + fm] = acc[r][0][0][e];
                }
        } else {
            float2 acc[2][1];
            lw_tiles<FMT_Q4K_AL, FMT_Q4K_AL, false, 1u>(W, W, tile, HIDDEN, dspine_xh, 0u, HIDDEN / 256u, lane,
                tables + LW_SIGN_BYTES, tables + LW_SIGN_BYTES, reinterpret_cast<threadgroup const uint4*>(tables), acc);
            for (uint e = 0u; e < 2u; ++e)
                if (fn + e >= 1u) dspine_logits[(fn + e) * VOCAB + 8u * tile + fm] = acc[0][0][e];
        }
    }
}

inline bool dspine_better(float value, uint id, float old_value, uint old_id) {
    return value > old_value || (value == old_value && id < old_id);
}

// Insert into a best-first (value desc, id asc) list of N entries.
template <uint N>
inline void dspine_insert(thread float* values, thread uint* ids, float value, uint id) {
    if (!dspine_better(value, id, values[N - 1u], ids[N - 1u])) return;
    uint i = N - 1u;
    for (; i > 0u && dspine_better(value, id, values[i - 1u], ids[i - 1u]); --i) {
        values[i] = values[i - 1u];
        ids[i] = ids[i - 1u];
    }
    values[i] = value;
    ids[i] = id;
}

// One pop of a simdgroup's best-first lists.
template <uint N>
inline void dspine_pop(thread float* values, thread uint* ids, thread float& best, thread uint& best_id) {
    best = values[0];
    best_id = ids[0];
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        float other = simd_shuffle_xor(best, offset);
        uint other_id = simd_shuffle_xor(best_id, offset);
        if (dspine_better(other, other_id, best, best_id)) { best = other; best_id = other_id; }
    }
    if (ids[0] == best_id && values[0] == best) {
        for (uint i = 0u; i + 1u < N; ++i) { values[i] = values[i + 1u]; ids[i] = ids[i + 1u]; }
        values[N - 1u] = -INFINITY;
        ids[N - 1u] = 0xffffffffu;
    }
}

// The exact sorted top-16 in the same total order whatever the thread partition.
template <uint N>
inline void dspine_group_top16(thread float* values, thread uint* ids, uint lane,
                               uint sg_id, threadgroup float* round_values,
                               threadgroup uint* round_ids, device uint* out_ids,
                               device float* out_values) {
    for (uint rank = 0u; rank < 16u; ++rank) {
        float best;
        uint best_id;
        dspine_pop<N>(values, ids, best, best_id);
        if (lane == 0u) { round_values[sg_id * 16u + rank] = best; round_ids[sg_id * 16u + rank] = best_id; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id != 0u) return;
    static_assert(16u * NUM_SG == 4u * 32u, "simdgroup 0's lanes hold four of the published entries each");
    float merged[4];
    uint merged_ids[4];
    for (uint i = 0u; i < 4u; ++i) { merged[i] = -INFINITY; merged_ids[i] = 0xffffffffu; }
    for (uint i = 0u; i < 4u; ++i) dspine_insert<4>(merged, merged_ids, round_values[lane + 32u * i], round_ids[lane + 32u * i]);
    for (uint rank = 0u; rank < 16u; ++rank) {
        float best;
        uint best_id;
        dspine_pop<4>(merged, merged_ids, best, best_id);
        if (lane == 0u) { out_ids[rank] = best_id; out_values[rank] = best; }
    }
}

//! entry dspine_top16_shard
//! Find an exact top-16 in each contiguous 1024-token vocabulary shard.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_top16_shard(device const float* dspine_logits [[buffer(0)]],
                                device uint* dspine_partial_ids [[buffer(1)]],
                                device float* dspine_partial_values [[buffer(2)]],
                                device const uint* mtp_dwide [[buffer(3)]],
                                constant uint& verify_rows [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint SHARD = 1024u, SHARDS = (VOCAB + SHARD - 1u) / SHARD;
    bool wide = mtp_dwide[0] != 0u;
    uint shard = gid.x, row = gid.y, begin = shard * SHARD;
    // Row 0 is the committed anchor; the refinement reads the proposal rows.
    if (row == 0u || row >= dspine_draft_rows(verify_rows)) return;
    uint output = (row * SHARDS + shard) * 16u;
    // A shard inside the narrow head's gap has no candidate.
    if (dspine_narrow_skips(begin, wide) && dspine_narrow_skips(min(begin + SHARD, VOCAB) - 1u, wide)) {
        if (tid < 16u) { dspine_partial_ids[output + tid] = 0xffffffffu; dspine_partial_values[output + tid] = -INFINITY; }
        return;
    }
    float values[4];
    uint ids[4];
    for (uint i = 0u; i < 4u; ++i) { values[i] = -INFINITY; ids[i] = 0xffffffffu; }
    for (uint i = 0u; i < SHARD / WG_SIZE; ++i) {
        uint token = begin + tid + i * WG_SIZE;
        if (token < VOCAB && !dspine_narrow_skips(token, wide))
            dspine_insert<4>(values, ids, dspine_logits[row * VOCAB + token], token);
    }
    threadgroup float round_values[16u * NUM_SG];
    threadgroup uint round_ids[16u * NUM_SG];
    dspine_group_top16<4>(values, ids, lane, sg_id, round_values, round_ids,
                          dspine_partial_ids + output, dspine_partial_values + output);
}

//! entry dspine_top16_merge
//! Merge the shard winners into the exact sorted top-16 for each draft row.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_top16_merge(device const uint* dspine_partial_ids [[buffer(0)]],
                                device const float* dspine_partial_values [[buffer(1)]],
                                device uint* dspine_top_ids [[buffer(2)]],
                                device float* dspine_top_values [[buffer(3)]],
                                constant uint& verify_rows [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint SHARDS = (VOCAB + 1023u) / 1024u, ENTRIES = SHARDS * 16u;
    uint row = gid.x;
    if (row == 0u || row >= dspine_draft_rows(verify_rows)) return;
    // Shards cover disjoint token ranges, so the merged entries are distinct.
    float values[16];
    uint ids[16];
    for (uint i = 0u; i < 16u; ++i) { values[i] = -INFINITY; ids[i] = 0xffffffffu; }
    uint base = row * ENTRIES;
    for (uint index = tid; index < ENTRIES; index += WG_SIZE)
        dspine_insert<16>(values, ids, dspine_partial_values[base + index],
                          dspine_partial_ids[base + index]);
    threadgroup float round_values[16u * NUM_SG];
    threadgroup uint round_ids[16u * NUM_SG];
    dspine_group_top16<16>(values, ids, lane, sg_id, round_values, round_ids,
                           dspine_top_ids + row * 16u, dspine_top_values + row * 16u);
}

// The last-write refinement

//! entry dspine_refine_rows
//! Place a draft row's candidates in id order, with each one's head row, base score and codebook code.
// A threadgroup a (candidate, draft row): the candidate's place is its rank among the row's sixteen ids.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_refine_rows(device const uint* dspine_top_ids [[buffer(0)]],
                               device const uint* output_projection [[buffer(1)]],
                               device const float* dspine_output_norm [[buffer(2)]],
                               device const float* dspine_raw [[buffer(3)]],
                               device const uint* dspine_codebook [[buffer(4)]],
                               device uint* dspine_cand_ids [[buffer(5)]],
                               device float* dspine_cand_base [[buffer(6)]],
                               device half* dspine_xe [[buffer(7)]],
                               device float* dspine_head_rows [[buffer(8)]],
                               device const half* dspine_xc [[buffer(9)]],
                               constant uint& verify_rows [[buffer(10)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    uint t = gid.y + 1u;
    if (t >= dspine_draft_rows(verify_rows)) return;
    device const uint* ids = dspine_top_ids + t * DSPINE_TOP;
    uint id = ids[gid.x], slot = 0u;
    for (uint k = 0u; k < DSPINE_TOP; ++k) slot += ids[k] < id ? 1u : 0u;
    uint at = t * DSPINE_TOP + slot;
    LwMat<FMT_Q4K_AL> W(output_projection, VOCAB, HIDDEN);
    device const float* raw = dspine_raw + t * HIDDEN;
    device float* head = dspine_head_rows + at * HIDDEN;
    float sum = 0.0f;
    for (uint h = tid; h < HIDDEN; h += WG_SIZE) {
        float value = W.value(id, h) * dspine_output_norm[h];
        head[h] = value;
        sum = fma(raw[h], value, sum);
    }
    threadgroup float partials[NUM_SG];
    float base = dspine_square_sum(sum, tid, partials);
    if (tid == 0u) { dspine_cand_ids[at] = id; dspine_cand_base[at] = base; }
    // dspine_xe row t 16 + j is the code row t would receive from candidate j of row t - 1.
    float root = sqrt(float(DSPINE_CODE));
    for (uint c = tid; c < DSPINE_CODE; c += WG_SIZE) {
        if (t + 1u < DSPINE_ROWS) dspine_xe[(at + DSPINE_TOP) * DSPINE_CODE + c] = half(root * dspine_codebook_value(dspine_codebook, id, c));
        if (t == 1u) dspine_xe[at * DSPINE_CODE + c] = dspine_xc[c];
    }
}

//! entry dspine_refine_gates
//! The message a draft row would receive from each candidate of the row before it.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_refine_gates(device const half* dspine_xe [[buffer(0)]],
                                device const float* dspine_bridge_q [[buffer(1)]],
                                device const float* dspine_gate_bias [[buffer(2)]],
                                device const half* dspine_pred_gate [[buffer(3)]],
                                device const half* dspine_prev [[buffer(4)]],
                                device half* dspine_xr [[buffer(5)]],
                                constant uint& verify_rows [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint KS = 4u, SPAN = DSPINE_CODE / KS;
    threadgroup float part[NUM_SG * 128u];
    uint t = gid.y + 1u, r0 = 8u * gid.x, matrix = sg_id / KS, p = sg_id % KS;
    if (t >= dspine_draft_rows(verify_rows)) return;
    device const half* x = dspine_xe + t * DSPINE_TOP * DSPINE_CODE;
    simdgroup_float8x8 c[2];
    dspine_dense(matrix == 0u ? dspine_pred_gate : dspine_prev, DSPINE_CODE, r0, x, DSPINE_CODE, p * SPAN, (p + 1u) * SPAN, c);
    dspine_dense_publish(c, part + sg_id * 128u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid >= DSPINE_TOP * 8u) return;
    uint j = tid / 8u, o = tid % 8u, rank = r0 + o;
    float gate = 0.0f, value = 0.0f;
    for (uint q = 0u; q < KS; ++q) {
        gate += part[q * 128u + j * 8u + o];
        value += part[(KS + q) * 128u + j * 8u + o];
    }
    float gate_scale = dspine_dense_scale(dspine_pred_gate, DSPINE_RANK, DSPINE_CODE);
    float value_scale = dspine_dense_scale(dspine_prev, DSPINE_RANK, DSPINE_CODE);
    float q = dspine_bridge_q[t * DSPINE_RANK + rank];
    dspine_xr[(t * DSPINE_TOP + j) * DSPINE_RANK + rank] =
        half(value * value_scale / (1.0f + exp(-(q + gate * gate_scale + dspine_gate_bias[rank]))));
}

//! entry dspine_refine_write
//! The last layer's write of each candidate message, for every predecessor candidate of a draft row.
// A simdgroup an eight-channel tile over draft row t's sixteen messages (dspine_xr), eight a threadgroup.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_refine_write(device const half* dspine_xr [[buffer(0)]],
                                device const half* dspine_write [[buffer(1)]],
                                device float* dspine_refine_u [[buffer(2)]],
                                constant uint& verify_rows [[buffer(3)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half xs[DSPINE_TOP * DSPINE_RANK];
    uint t = gid.y + 1u, o0 = 64u * gid.x + 8u * sg_id;
    if (t >= dspine_draft_rows(verify_rows)) return;
    device const half4* src = reinterpret_cast<device const half4*>(dspine_xr + t * DSPINE_TOP * DSPINE_RANK);
    threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(xs);
    for (uint i = tid; i < DSPINE_TOP * DSPINE_RANK / 4u; i += WG_SIZE) dst[i] = src[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 c[2] = {simdgroup_float8x8(0.0f), simdgroup_float8x8(0.0f)};
    for (uint k = 0u; k < DSPINE_RANK; k += 8u) {
        simdgroup_half8x8 b, a0, a1;
        simdgroup_load(b, dspine_write + ulong(o0) * DSPINE_RANK + k, DSPINE_RANK, ulong2(0, 0), true);
        simdgroup_load(a0, xs + k, DSPINE_RANK);
        simdgroup_load(a1, xs + 8u * DSPINE_RANK + k, DSPINE_RANK);
        simdgroup_multiply_accumulate(c[0], a0, b, c[0]);
        simdgroup_multiply_accumulate(c[1], a1, b, c[1]);
    }
    float scale = dspine_dense_scale(dspine_write, HIDDEN, DSPINE_RANK);
    device float* u = dspine_refine_u + t * DSPINE_TOP * HIDDEN + o0;
    for (uint g = 0u; g < 2u; ++g) {
        for (uint e = 0u; e < 2u; ++e) c[g].thread_elements()[e] = scale * c[g].thread_elements()[e];
        simdgroup_store(c[g], u + 8u * g * HIDDEN, HIDDEN);
    }
}

//! entry dspine_refine_table
//! The logits of a draft row's sixteen candidates after one predecessor candidate.
// A threadgroup a (predecessor candidate j, draft row t).
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_refine_table(device const float* dspine_head_rows [[buffer(0)]],
                                device const float* dspine_refine_u [[buffer(1)]],
                                device const float* dspine_cand_base [[buffer(2)]],
                                device const float* dspine_bridge_rms [[buffer(3)]],
                                device const float* dspine_raw [[buffer(4)]],
                                device float* dspine_refine_logits [[buffer(5)]],
                                constant uint& verify_rows [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    uint j = gid.x, t = gid.y + 1u;
    if (t >= dspine_draft_rows(verify_rows)) return;
    device const float* u = dspine_refine_u + (t * DSPINE_TOP + j) * HIDDEN;
    device const float* raw = dspine_raw + t * HIDDEN;
    float rms = dspine_bridge_rms[t];
    threadgroup float partials[NUM_SG * (DSPINE_TOP + 1u)];
    float uh[HIDDEN / WG_SIZE], square = 0.0f;
    for (uint i = 0u; i < HIDDEN / WG_SIZE; ++i) {
        uh[i] = u[tid + WG_SIZE * i];
        float refined = fma(rms, uh[i], raw[tid + WG_SIZE * i]);
        square = fma(refined, refined, square);
    }
    square = simd_sum(square);
    if (lane == 0u) partials[sg_id * (DSPINE_TOP + 1u) + DSPINE_TOP] = square;
    for (uint k = 0u; k < DSPINE_TOP; ++k) {
        device const float* head = dspine_head_rows + (t * DSPINE_TOP + k) * HIDDEN + tid;
        float acc = 0.0f;
        for (uint i = 0u; i < HIDDEN / WG_SIZE; ++i) acc = fma(head[WG_SIZE * i], uh[i], acc);
        acc = simd_sum(acc);
        if (lane == 0u) partials[sg_id * (DSPINE_TOP + 1u) + k] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid > DSPINE_TOP) return;
    float sum = 0.0f;
    for (uint g = 0u; g < NUM_SG; ++g) sum += partials[g * (DSPINE_TOP + 1u) + min(tid, DSPINE_TOP)];
    // Thread k finishes candidate k.
    float total = 0.0f;
    for (uint g = 0u; g < NUM_SG; ++g) total += partials[g * (DSPINE_TOP + 1u) + DSPINE_TOP];
    if (tid < DSPINE_TOP)
        dspine_refine_logits[(t * DSPINE_TOP + j) * DSPINE_TOP + tid] =
            (dspine_cand_base[t * DSPINE_TOP + tid] + rms * sum) * rsqrt(total / float(HIDDEN) + EPS);
}

// The verified rows' context.

//! entry dspine_fc_block
//! Project the verified rows' five target features into the draft hidden width.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_fc_block(device const uint* dspine_fc [[buffer(0)]],
                            device const uint* dspine_xf [[buffer(1)]],
                            device float* dspine_context_hidden [[buffer(2)]],
                            device const uint* mtp_accept [[buffer(3)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg_id [[simdgroup_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    DSPINE_TG_MEMORY
    dspine_project<FMT_Q4K_AL, 2u, 8u>(dspine_fc, HIDDEN, DSPINE_FEATURES, dspine_xf, dspine_context_hidden,
                                       dspine_rgs(mtp_accept[0] + 1u), tid, sg_id, lane, gid, tables, part);
}

//! entry dspine_context_k_block
//! Project one draft layer's context keys for the verified rows.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_context_k_block(device const uint* dspine_attn_k [[buffer(0)]],
                                   device const uint* dspine_xh [[buffer(1)]],
                                   device float* dspine_context_k [[buffer(2)]],
                                   device const uint* mtp_accept [[buffer(3)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg_id [[simdgroup_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]]) {
    DSPINE_TG_MEMORY
    dspine_project<FMT_Q4K_AL, 1u, 8u>(dspine_attn_k, KV_WIDTH, HIDDEN, dspine_xh, dspine_context_k, dspine_rgs(mtp_accept[0] + 1u), tid, sg_id, lane, gid, tables, part);
}

//! entry dspine_context_v_block
//! Project one draft layer's context values for the verified rows, in the layer's format.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_context_v_block(device const uint* dspine_attn_v [[buffer(0)]],
                                   device const uint* dspine_xh [[buffer(1)]],
                                   device float* dspine_context_v [[buffer(2)]],
                                   device const uint* mtp_accept [[buffer(3)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint sg_id [[simdgroup_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]]) {
    DSPINE_TG_MEMORY
    dspine_project_as<1u, 8u>(DSPINE_V_FMT, dspine_attn_v, KV_WIDTH, HIDDEN, dspine_xh, dspine_context_v, dspine_rgs(mtp_accept[0] + 1u), tid, sg_id, lane, gid, tables, part);
}

// The draft tree
constant uint DSPINE_NODES = 16u;

//! entry dspine_tree
//! Grow the draft tree the verifier checks from the refinement's tables: the most probable paths from the anchor.
// A node is a candidate of a draft row.
[[max_total_threads_per_threadgroup(32)]]
kernel void dspine_tree(device const float* dspine_refine_logits [[buffer(0)]],
                        device const uint* dspine_cand_ids [[buffer(1)]],
                        device const uint* dspine_block_ids [[buffer(2)]],
                        device uint* mtp_rtree [[buffer(3)]],
                        constant uint& verify_rows [[buffer(4)]],
                        constant uint& dspine_temp [[buffer(5)]],
                        constant uint& dspine_tree_nodes [[buffer(6)]],
                        device const uint* pos [[buffer(7)]],
                        constant uint& sample_temp_think [[buffer(8)]],
                        constant uint& sample_seed [[buffer(9)]],
                        constant uint& sample_couple [[buffer(10)]],
                        constant uint& sample_cap [[buffer(11)]],
                        device const uint* sample_region [[buffer(12)]],
                        constant uint& sample_temp_answer [[buffer(13)]],
                        constant uint& sample_temp_tool [[buffer(14)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint NODES = DSPINE_NODES, FRONTIER = (NODES - 1u) * DSPINE_TOP;
    if (tid != 0u) return;
    // Selected nodes, in selection order.
    uint node_cand[NODES], node_depth[NODES], node_parent[NODES], node_main[NODES];
    float node_logp[NODES];
    uint node_region[NODES];
    // The frontier: candidates offered by expanded nodes, `taken` once selected.
    threadgroup float front_logp[FRONTIER];
    threadgroup uint front_cand[FRONTIER], front_parent[FRONTIER], front_main[FRONTIER], front_taken[FRONTIER];
    uint nodes = min(verify_rows, NODES), frontier = 0u;
    float temperature = float(dspine_temp) * 0.001f;
    bool coupled = sample_couple != 0u;
    float noise_cap = sample_cap_of(sample_cap);
    uint base_pos = pos[0];
    node_cand[0] = 0u; node_depth[0] = 0u; node_parent[0] = 0u; node_main[0] = 1u; node_logp[0] = 0.0f;
    node_region[0] = sample_region_after(sample_region[0], dspine_block_ids[0]);
    for (uint n = 0u; n + 1u < nodes; ++n) {
        // Expand node n: its children are draft row depth + 1's candidates after it (the anchor's table is row 1's 0).
        uint depth = node_depth[n];
        if (depth + 1u < DSPINE_ROWS) {
            device const float* row = dspine_refine_logits + ((depth + 1u) * DSPINE_TOP + (depth == 0u ? 0u : node_cand[n])) * DSPINE_TOP;
            // The greedy child
            float s[DSPINE_TOP];
            for (uint c = 0u; c < DSPINE_TOP; ++c) s[c] = row[c] / temperature;
            float noise_temp = sample_region_temp(node_region[n], sample_temp_think, sample_temp_answer, sample_temp_tool);
            if (coupled && noise_temp != 0.0f) {
                // The children are draft row depth + 1's candidates: the token at index pos[0] + depth + 1.
                uint key = sample_key(sample_seed, 0u, base_pos + depth + 1u);
                device const uint* ids = dspine_cand_ids + (depth + 1u) * DSPINE_TOP;
                for (uint c = 0u; c < DSPINE_TOP; ++c)
                    s[c] = (row[c] + noise_temp * sample_gumbel(key, ids[c], noise_cap)) / temperature;
            }
            uint best = 0u;
            float top = s[0];
            for (uint c = 1u; c < DSPINE_TOP; ++c) if (s[c] > top) { top = s[c]; best = c; }
            float total = 0.0f;
            for (uint c = 0u; c < DSPINE_TOP; ++c) total += exp(s[c] - top);
            float base = node_logp[n] - top - log(total);
            for (uint c = 0u; c < DSPINE_TOP; ++c) {
                if (c != best && (node_main[n] == 0u || dspine_tree_nodes == 0u)) continue;
                uint at = frontier++;
                front_logp[at] = base + s[c];
                front_cand[at] = c;
                front_parent[at] = n;
                front_main[at] = node_main[n] != 0u && c == best ? 1u : 0u;
                front_taken[at] = 0u;
            }
        }
        // The most probable untaken frontier node (the earliest offered on a tie) becomes node n + 1.
        uint pick = 0xffffffffu;
        float top = -INFINITY;
        for (uint i = 0u; i < frontier; ++i)
            if (front_taken[i] == 0u && front_logp[i] > top) { top = front_logp[i]; pick = i; }
        if (pick == 0xffffffffu) { nodes = n + 1u; break; }
        front_taken[pick] = 1u;
        uint m = n + 1u;
        node_cand[m] = front_cand[pick]; node_parent[m] = front_parent[pick];
        node_depth[m] = node_depth[front_parent[pick]] + 1u;
        node_region[m] = sample_region_after(node_region[front_parent[pick]],
                                             dspine_cand_ids[node_depth[m] * DSPINE_TOP + front_cand[pick]]);
        node_main[m] = front_main[pick]; node_logp[m] = front_logp[pick];
    }
    // Rows in the mixer's order: a main node, then each side chain leaving it, then its main child.
    uint order[NODES], row_of[NODES], count = 0u;
    uint main_node = 0u;
    while (true) {
        order[count++] = main_node;
        uint next_main = 0xffffffffu;
        for (uint v = 1u; v < nodes; ++v) {
            if (node_parent[v] != main_node) continue;
            if (node_main[v] != 0u) { next_main = v; continue; }
            // A side chain: v, then its only child while it has one.
            for (uint u = v; u != 0xffffffffu;) {
                order[count++] = u;
                uint child = 0xffffffffu;
                for (uint w = 1u; w < nodes; ++w) if (node_parent[w] == u) child = w;
                u = child;
            }
        }
        if (next_main == 0xffffffffu) break;
        main_node = next_main;
    }
    for (uint r = 0u; r < count; ++r) row_of[order[r]] = r;
    uint anchor = dspine_block_ids[0];
    for (uint r = 0u; r < count; ++r) {
        uint v = order[r], depth = node_depth[v], parent = r == 0u ? 0u : row_of[node_parent[v]];
        uint2 path = uint2(0u);
        for (uint u = v, d = depth;; u = node_parent[u], --d) {
            path[d >> 3u] |= row_of[u] << (4u * (d & 7u));
            if (d == 0u) break;
        }
        mtp_rtree[4u * r] = depth == 0u ? anchor : dspine_cand_ids[depth * DSPINE_TOP + node_cand[v]];
        mtp_rtree[4u * r + 1u] = depth | (parent << 8u);
        mtp_rtree[4u * r + 2u] = path.x;
        mtp_rtree[4u * r + 3u] = path.y;
    }
    for (uint r = count; r < NODES; ++r) {
        mtp_rtree[4u * r] = anchor;
        mtp_rtree[4u * r + 1u] = 0u;
        mtp_rtree[4u * r + 2u] = 0u;
        mtp_rtree[4u * r + 3u] = 0u;
    }
}
