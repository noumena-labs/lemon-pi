#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// The DSpine draft block.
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
//! plane dspine_ring: 5 * 2 * 8192 * 1024 * 2 bytes
// The sequence's ids by position (state), and the copy found in it this cycle (dspine_shape.metalh).
//! plane seq_tok: 4 bytes per 1 positions after 32
//! plane dspine_copy_key: 8 bytes
//! plane dspine_copy: 20 * 4 bytes
//! plane dspine_features: 2112 * 25600 * 2 bytes
//! plane dspine_context_hidden: 2048 * 5120 * 4 bytes
//! plane dspine_context_k: 2048 * 1024 * 4 bytes
//! plane dspine_context_v: 2048 * 1024 * 4 bytes
//! plane mtp_rtree: 16 * 4 * 4 bytes
//! plane mtp_depth: 2 * 4 bytes
// The decode region of the next token (sample.metalh): set by the prompt pass, advanced over committed tokens.
//! plane sample_region: 4 bytes

// Two of the five layers hold attn_v and ffn_down at Q6_K, the rest at Q4_K.

//! specialize DSPINE_V_FMT: weight dspine_attn_v {q4k.u4: 17, q6k.c8: 18}
constant uint DSPINE_V_FMT [[function_constant(0)]];
//! specialize DSPINE_DOWN_FMT: weight dspine_ffn_down {q4k.u4: 17, q6k.c8: 18}
constant uint DSPINE_DOWN_FMT [[function_constant(1)]];

// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/mixed.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/lanes.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/dspine_shape.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/sample.metalh"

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

// The draft block's projections.
#define DSPINE_TG_MEMORY threadgroup float4 part[L32_PART];
template <uint F, uint KS>
inline void dspine_project(device const uint* w, uint M, uint K, device const uint* xt, device float* out,
                           uint sg, uint lane, uint3 gid, threadgroup float4* part) {
    uint t = gid.x * (8u / KS) + sg / KS, p = sg % KS, nsb = K / 256u;
    device half* x = reinterpret_cast<device half*>(const_cast<device uint*>(xt));
    device const float* sums = reinterpret_cast<device const float*>(xt) + xt_sums_at(K, DSPINE_ROWS);
    float4 r[2u * DSPINE_RG];
    if constexpr (F == FMT_Q6K) l32_q6k_matrix<DSPINE_ROWS>(LwMat<FMT_Q6K>(w, M, K), t, x, K, p * nsb / KS, (p + 1u) * nsb / KS, lane, r);
    else l32_matrix<F, DSPINE_ROWS>(typename L32Mat<F>::T(w, M, K), t, x, K, sums, p * nsb / KS, (p + 1u) * nsb / KS, lane, nullptr, nullptr, r);
    if (KS > 1u) {
        l32_reduce<DSPINE_ROWS>(sg, lane, part, r, sg - p, KS);
        if (p != 0u) return;
    }
    for (uint g = 0u; g < DSPINE_RG; ++g) {
        device float* o = out + (l32_r0(lane) + 8u * g) * M + 32u * t + l32_c0(lane);
        *reinterpret_cast<device float4*>(o) = r[2u * g];
        *reinterpret_cast<device float4*>(o + 16u) = r[2u * g + 1u];
    }
}
// The same, in the format a layer's specialization constant names (Q4_K or Q6_K).
template <uint KS>
inline void dspine_project_as(uint fmt, device const uint* w, uint M, uint K, device const uint* xt, device float* out,
                              uint sg, uint lane, uint3 gid, threadgroup float4* part) {
    if (fmt == FMT_Q6K) dspine_project<FMT_Q6K, KS>(w, M, K, xt, out, sg, lane, gid, part);
    else dspine_project<FMT_Q4K_AL, KS>(w, M, K, xt, out, sg, lane, gid, part);
}

//! entry dspine_attn_norm_quant
//! Normalize the sixteen draft rows for attention, into the projections' activation table.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_attn_norm_quant(device const float4* dspine_hidden [[buffer(0)]],
                                   device const float* dspine_attn_norm [[buffer(1)]],
                                   device uint* dspine_xh [[buffer(2)]],
                                   device const ulong* dspine_copy_key [[buffer(3)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    uint row = gid.x;
    device const float4* input = dspine_hidden + row * H4;
    device const float4* norm = reinterpret_cast<device const float4*>(dspine_attn_norm);
    threadgroup float partials[NUM_SG];
    float rms = dspine_rms(input, tid, partials);
    for (uint word = tid; word < H4; word += WG_SIZE)
        xt_word(dspine_xh, HIDDEN, row, word, input[word] * rms * norm[word], DSPINE_ROWS);
}

//! entry dspine_qkv_project
//! Project the draft rows' 32 query heads, eight key heads and eight value heads in one dispatch.
// dspine_project's shape over the three matrices.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_qkv_project(device const uint* dspine_attn_q [[buffer(0)]],
                               device const uint* dspine_attn_k [[buffer(1)]],
                               device const uint* dspine_attn_v [[buffer(2)]],
                               device const uint* dspine_xh [[buffer(3)]],
                               device float* dspine_q [[buffer(4)]],
                               device float* dspine_k [[buffer(5)]],
                               device float* dspine_v [[buffer(6)]],
                               device const ulong* dspine_copy_key [[buffer(7)]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    DSPINE_TG_MEMORY
    constexpr uint QG = Q_WIDTH * 8u / 256u, KG = KV_WIDTH * 8u / 256u;
    if (gid.x < QG)
        dspine_project<FMT_Q4K_AL, 8u>(dspine_attn_q, Q_WIDTH, HIDDEN, dspine_xh, dspine_q, sg_id, lane, gid, part);
    else if (gid.x < QG + KG)
        dspine_project<FMT_Q4K_AL, 8u>(dspine_attn_k, KV_WIDTH, HIDDEN, dspine_xh, dspine_k, sg_id, lane,
                                       uint3(gid.x - QG, 0u, 0u), part);
    else
        dspine_project_as<8u>(DSPINE_V_FMT, dspine_attn_v, KV_WIDTH, HIDDEN, dspine_xh, dspine_v, sg_id, lane,
                              uint3(gid.x - QG - KG, 0u, 0u), part);
}

//! entry dspine_qk_prepare
//! Apply per-head RMSNorm and full 128-dimensional RoPE to the proposal Q/K rows.
[[max_total_threads_per_threadgroup(128)]]
kernel void dspine_qk_prepare(device float* dspine_q [[buffer(0)]],
                               device float* dspine_k [[buffer(1)]],
                               device const float* dspine_attn_q_norm [[buffer(2)]],
                               device const float* dspine_attn_k_norm [[buffer(3)]],
                               device const uint* pos [[buffer(4)]],
                              device const ulong* dspine_copy_key [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    uint head = gid.x, row = gid.y;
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
constant uint DSPINE_LPR = 4u;  // the softmax's lanes a fused row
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
                             device const ulong* dspine_copy_key [[buffer(7)]],
                              uint lidx [[thread_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    constexpr ushort M = ushort(DSPINE_TG_FUSED), N = ushort(DSPINE_STEP), D = ushort(HEAD_DIM);
    uint kvh = gid.x, r0 = DSPINE_TG_ROWS * gid.y, f0 = DSPINE_GROUP * r0, block = gid.z, anchor = pos[0];
    if (kvh >= DSPINE_KV_HEADS || r0 >= DSPINE_ROWS || block >= DSPINE_KEY_BLOCKS) return;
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
    threadgroup half4 q4s[DSPINE_TG_FUSED * HEAD_DIM / 4u];
    threadgroup float4 scores4[DSPINE_TG_FUSED * DSPINE_STEP / 4u];
    threadgroup half4 probs4[DSPINE_TG_FUSED * DSPINE_STEP / 4u];
    threadgroup float row_max[DSPINE_TG_FUSED], row_sum[DSPINE_TG_FUSED], row_scale[DSPINE_TG_FUSED];
    threadgroup atomic_uint rescale[2];
    threadgroup half* qs = reinterpret_cast<threadgroup half*>(q4s);
    threadgroup float* scores = reinterpret_cast<threadgroup float*>(scores4);
    threadgroup half* probs = reinterpret_cast<threadgroup half*>(probs4);
    for (uint i = lidx; i < DSPINE_TG_FUSED * HEAD_DIM / 4u; i += WG_SIZE) {
        uint f = i / (HEAD_DIM / 4u), d4 = i % (HEAD_DIM / 4u);
        q4s[i] = half4(query(f)[d4] * qscale);
    }
    if (lidx < M) { row_max[lidx] = -INFINITY; row_sum[lidx] = 0.0f; }
    if (lidx < 2u) atomic_store_explicit(rescale + lidx, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The ring's keys and values of this layer and KV head, [slot][KV_WIDTH] halves each (dspine_shape.metalh).
    device half* cache = const_cast<device half*>(dspine_ring) + layer_index * 2u * DSPINE_RING * KV_WIDTH + kvh * HEAD_DIM;
    auto kt = tensor(cache, dextents<int, 2>{int(D), int(DSPINE_RING)}, array<int, 2>{1, int(KV_WIDTH)});
    auto vt = tensor(cache + DSPINE_RING * KV_WIDTH, dextents<int, 2>{int(D), int(DSPINE_RING)}, array<int, 2>{1, int(KV_WIDTH)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> qtt(qs, dextents<int, 2>{int(D), int(M)}, array<int, 2>{1, int(D)});
    auto qt = qtt.template slice<D, M>(0, 0);
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> stt(scores, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto s0 = stt.template slice<N, M>(0, 0);
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> ptt(probs, dextents<int, 2>{int(N), int(M)}, array<int, 2>{1, int(N)});
    auto p0 = ptt.template slice<N, M>(0, 0);
    auto k0 = kt.template slice<D, N>(0, 0);
    auto v0 = vt.template slice<D, N>(0, 0);
    constexpr auto qk_desc = matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(M, D, N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<8>> qk;
    matmul2d<pv_desc, execution_simdgroups<8>> pv;
    auto o = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(v0), float>();
    for (ushort i = 0; i < o.get_capacity(); ++i) if (o.is_valid_element(i)) o[i] = 0.0f;
    uint par = 0u;
    for (uint p = DSPINE_CHUNK * block; p < DSPINE_CHUNK * (block + 1u); p += DSPINE_STEP) {
        if (!any_in_window(p, DSPINE_STEP)) continue;
        auto s = qk.template get_destination_cooperative_tensor<decltype(qt), decltype(k0), float>();
        for (ushort i = 0; i < s.get_capacity(); ++i) if (s.is_valid_element(i)) s[i] = 0.0f;
        auto kp = kt.template slice<D, N>(0, int(p));
        qk.run(qt, kp, s);
        s.store(s0);
        if (lidx == 0u) atomic_store_explicit(rescale + par, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lidx < DSPINE_LPR * M) {
            uint f = lidx / DSPINE_LPR, c = (lidx % DSPINE_LPR) * DSPINE_TPL;
            float sc[DSPINE_TPL];
            float lm = -INFINITY;
            for (uint j = 0u; j < DSPINE_TPL; j += 4u) {
                float4 v = *reinterpret_cast<threadgroup float4*>(scores + f * DSPINE_STEP + c + j);
                for (uint e = 0u; e < 4u; ++e) {
                    sc[j + e] = distance(p + c + j + e) < w ? v[e] : -INFINITY;
                    lm = max(lm, sc[j + e]);
                }
            }
            for (ushort x = 1; x < ushort(DSPINE_LPR); x <<= 1) lm = max(lm, simd_shuffle_xor(lm, x));
            float pm = row_max[f], nm = max(pm, lm), ls = 0.0f;
            for (uint j = 0u; j < DSPINE_TPL; j += 4u) {
                half4 e;
                for (uint k = 0u; k < 4u; ++k) {
                    e[k] = half(sc[j + k] == -INFINITY ? 0.0f : exp(sc[j + k] - nm));
                    ls += float(e[k]);
                }
                *reinterpret_cast<threadgroup half4*>(probs + f * DSPINE_STEP + c + j) = e;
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
            for (ushort i = 0; i < o.get_capacity(); ++i) {
                if (!o.is_valid_element(i)) continue;
                auto at = o.get_multidimensional_index(i);
                o[i] *= row_scale[at[1]];
            }
        }
        auto vp = vt.template slice<D, N>(0, int(p));
        pv.run(p0, vp, o);
        par ^= 1u;
    }
    o.store(tensor(part_o, dextents<int, 2>{int(D), int(M)}, array<int, 2>{1, int(D)}).template slice<D, M>(0, 0));
    if (lidx < M) { part_stat[2u * lidx] = row_max[lidx]; part_stat[2u * lidx + 1u] = row_sum[lidx]; }
}

//! entry dspine_attention_reduce
//! Combine each block row's key-block partials, in block order, into the output projection's activation table.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_attention_reduce(device const float* dspine_attention_partials [[buffer(0)]],
                                     device uint* dspine_xa [[buffer(1)]],
                                    device const ulong* dspine_copy_key [[buffer(2)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    uint row = gid.x;
    device float* partials = const_cast<device float*>(dspine_attention_partials);
    for (uint word = tid; word < Q_WIDTH / 4u; word += WG_SIZE) {
        uint head = 4u * word / HEAD_DIM, d = 4u * word % HEAD_DIM;
        uint kvh = head / DSPINE_GROUP, f = row * DSPINE_GROUP + head % DSPINE_GROUP;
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
        xt_word(dspine_xa, Q_WIDTH, row, word, acc / mass, DSPINE_ROWS);
    }
}

//! entry dspine_attn_output
//! Project the attention heads back to the 5120-channel draft hidden state.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_attn_output(device const uint* dspine_attn_output [[buffer(0)]],
                                device const uint* dspine_xa [[buffer(1)]],
                                device float4* dspine_projected [[buffer(2)]],
                               device const ulong* dspine_copy_key [[buffer(3)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    DSPINE_TG_MEMORY
    dspine_project<FMT_Q4K_AL, 8u>(dspine_attn_output, HIDDEN, Q_WIDTH, dspine_xa,
                                   reinterpret_cast<device float*>(dspine_projected), sg_id, lane, gid, part);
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
                               device const ulong* dspine_copy_key [[buffer(5)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    constexpr uint WORDS = H4 / WG_SIZE;
    static_assert(WORDS * WG_SIZE == H4, "a thread's words of the row");
    uint row = gid.x;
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
        xt_word(dspine_xh, HIDDEN, row, word, residual[i] * rms * norm[word], DSPINE_ROWS);
    }
}

//! entry dspine_ffn_gate_up
//! Apply the parallel SwiGLU projections into the down projection's activation table.
[[max_total_threads_per_threadgroup(128)]]
kernel void dspine_ffn_gate_up(device const uint* dspine_ffn_gate [[buffer(0)]],
                                device const uint* dspine_ffn_up [[buffer(1)]],
                                device const uint* dspine_xh [[buffer(2)]],
                                device uint* dspine_xi [[buffer(3)]],
                               device const ulong* dspine_copy_key [[buffer(4)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    // One 32-row tile a threadgroup: gate's K halves on the first two simdgroups, up's on the last two.
    threadgroup float4 part[4u * 32u * 2u];
    bool is_up = sg_id >= 2u;
    uint p = sg_id & 1u, nsb = HIDDEN / 256u;
    device half* x = reinterpret_cast<device half*>(const_cast<device uint*>(dspine_xh));
    device const float* sums = reinterpret_cast<device const float*>(dspine_xh) + xt_sums_at(HIDDEN, DSPINE_ROWS);
    float4 o[2u * DSPINE_RG];
    l32_matrix<FMT_Q4K_AL, DSPINE_ROWS>(LwMat<FMT_Q4K_AL>(is_up ? dspine_ffn_up : dspine_ffn_gate, INTERMEDIATE, HIDDEN), gid.x, x,
                                        HIDDEN, sums, p * nsb / 2u, (p + 1u) * nsb / 2u, lane, nullptr, nullptr, o);
    for (uint g = 0u; g < DSPINE_RG; ++g) {
        if (g != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        l32_publish(sg_id, lane, part, o[2u * g], o[2u * g + 1u]);
        if (sg_id != 2u) continue;
        float4 g0, g1, u0, u1;
        l32_gather(0u, 2u, lane, part, g0, g1);
        l32_gather(2u, 2u, lane, part, u0, u1);
        l32_table_out(dspine_xi, INTERMEDIATE, DSPINE_ROWS, gid.x, lane, DSPINE_ROWS, g, g0 / (1.0f + exp(-g0)) * u0,
                      g1 / (1.0f + exp(-g1)) * u1);
    }
}

//! entry dspine_ffn_down
//! Apply the down projection, in the layer's format.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_ffn_down(device const uint* dspine_ffn_down [[buffer(0)]],
                             device const uint* dspine_xi [[buffer(1)]],
                             device float4* dspine_projected [[buffer(2)]],
                            device const ulong* dspine_copy_key [[buffer(3)]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint sg_id [[simdgroup_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    DSPINE_TG_MEMORY
    dspine_project_as<8u>(DSPINE_DOWN_FMT, dspine_ffn_down, HIDDEN, INTERMEDIATE, dspine_xi,
                          reinterpret_cast<device float*>(dspine_projected), sg_id, lane, gid, part);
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
                              device const ulong* dspine_copy_key [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    constexpr uint WORDS = H4 / WG_SIZE;
    uint row = gid.x;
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
inline void dspine_dense(device const half* w, uint M, uint K, device const half* x, uint t, uint b0, uint b1, uint lane,
                         thread float4* r) {
    constexpr auto desc = matmul2d_descriptor(DSPINE_ROWS, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a = tensor(const_cast<device half*>(x), dextents<int, 2>{int(K), int(DSPINE_ROWS)}, array<int, 2>{1, int(K)});
    auto wt = tensor(const_cast<device half*>(w), dextents<int, 2>{int(K), int(M)}, array<int, 2>{1, int(K)});
    auto a0 = a.template slice<32, DSPINE_ROWS>(0, 0);
    auto w0 = wt.template slice<32, 32>(0, 0);
    auto c = op.template get_destination_cooperative_tensor<decltype(a0), decltype(w0), float>();
    bool ok = l32_dest_ok(c, lane, DSPINE_RG);
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0.0f;
    for (uint b = b0; b < b1; ++b) {
        auto ab = a.template slice<32, DSPINE_ROWS>(int(32u * b), 0);
        auto wb = wt.template slice<32, 32>(int(32u * b), int(32u * t));
        op.run(ab, wb, c);
    }
    for (uint g = 0u; g < DSPINE_RG; ++g) {
        r[2u * g] = ok ? l32_quad(c, l32_elem(g)) : float4(as_type<float>(0x7fc00000u));
        r[2u * g + 1u] = ok ? l32_quad(c, ushort(l32_elem(g) + 8u)) : float4(as_type<float>(0x7fc00000u));
    }
}

//! entry dspine_bridge_read
//! Project each row's normalized layer output through the layer's read matrix; the anchor row takes its token's code.
// A threadgroup a 32-output tile, its K over eight simdgroups.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_bridge_read(device const half* dspine_xn [[buffer(0)]],
                               device const half* dspine_read [[buffer(1)]],
                               device const uint* dspine_codebook [[buffer(2)]],
                               device const uint* dspine_block_ids [[buffer(3)]],
                               device half* dspine_xc [[buffer(4)]],
                               device const ulong* dspine_copy_key [[buffer(5)]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    DSPINE_TG_MEMORY
    constexpr uint BLOCKS = HIDDEN / 32u;
    float4 r[2u * DSPINE_RG];
    dspine_dense(dspine_read, DSPINE_CODE, HIDDEN, dspine_xn, gid.x, sg_id * BLOCKS / NUM_SG, (sg_id + 1u) * BLOCKS / NUM_SG, lane, r);
    l32_reduce<DSPINE_ROWS>(sg_id, lane, part, r, 0u, NUM_SG);
    if (sg_id != 0u) return;
    float scale = dspine_dense_scale(dspine_read, DSPINE_CODE, HIDDEN), root = sqrt(float(DSPINE_CODE));
    for (uint g = 0u; g < DSPINE_RG; ++g) {
        uint row = l32_r0(lane) + 8u * g;
        for (uint h = 0u; h < 2u; ++h) {
            uint c = 32u * gid.x + l32_c0(lane) + 16u * h;
            float4 v = r[2u * g + h] * scale;
            if (row == 0u) {
                uint token = dspine_block_ids[0];
                v = root * float4(dspine_codebook_value(dspine_codebook, token, c), dspine_codebook_value(dspine_codebook, token, c + 1u),
                                  dspine_codebook_value(dspine_codebook, token, c + 2u), dspine_codebook_value(dspine_codebook, token, c + 3u));
            }
            *reinterpret_cast<device half4*>(dspine_xc + row * DSPINE_CODE + c) = half4(v);
        }
    }
}

//! entry dspine_bridge_gates
//! The gate, predecessor-gate and value products of each row's code, and from them each row's message.
// A threadgroup 32 of the 512 message values.
[[max_total_threads_per_threadgroup(192)]]
kernel void dspine_bridge_gates(device const half* dspine_xc [[buffer(0)]],
                                device const half* dspine_gate [[buffer(1)]],
                                device const half* dspine_pred_gate [[buffer(2)]],
                                device const half* dspine_prev [[buffer(3)]],
                                device const float* dspine_gate_bias [[buffer(4)]],
                                device half* dspine_xm [[buffer(5)]],
                                device float* dspine_bridge_q [[buffer(6)]],
                                device const ulong* dspine_copy_key [[buffer(7)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    constexpr uint THREADS = 192u, SG = THREADS / 32u, BLOCKS = DSPINE_CODE / 32u, PARTS = THREADS / DSPINE_ROWS;
    threadgroup float4 part[SG * 32u * 2u];
    threadgroup float qsv[3u * DSPINE_ROWS * 32u];
    threadgroup float norm_parts[PARTS * DSPINE_ROWS], row_scale[DSPINE_ROWS];
    // Each row's |p|^2, a row over twelve threads.
    {
        uint row = tid % DSPINE_ROWS, piece = tid / DSPINE_ROWS;
        float sum = 0.0f;
        for (uint c = piece; c < DSPINE_CODE; c += PARTS) { float v = float(dspine_xc[row * DSPINE_CODE + c]); sum = fma(v, v, sum); }
        norm_parts[piece * DSPINE_ROWS + row] = sum;
    }
    uint matrix = sg_id / 2u, p = sg_id % 2u;
    device const half* w = matrix == 0u ? dspine_gate : matrix == 1u ? dspine_pred_gate : dspine_prev;
    float4 r[2u * DSPINE_RG];
    dspine_dense(w, DSPINE_RANK, DSPINE_CODE, dspine_xc, gid.x, p * BLOCKS / 2u, (p + 1u) * BLOCKS / 2u, lane, r);
    float scale = dspine_dense_scale(w, DSPINE_RANK, DSPINE_CODE);
    for (uint g = 0u; g < DSPINE_RG; ++g) {
        if (g != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        l32_publish(sg_id, lane, part, r[2u * g], r[2u * g + 1u]);
        if (p != 0u) continue;
        float4 v0, v1;
        l32_gather(sg_id, 2u, lane, part, v0, v1);
        threadgroup float* out = qsv + (matrix * DSPINE_ROWS + l32_r0(lane) + 8u * g) * 32u + l32_c0(lane);
        *reinterpret_cast<threadgroup float4*>(out) = v0 * scale;
        *reinterpret_cast<threadgroup float4*>(out + 16u) = v1 * scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < DSPINE_ROWS) {
        float sum = 0.0f;
        for (uint i = 0u; i < PARTS; ++i) sum += norm_parts[i * DSPINE_ROWS + tid];
        row_scale[tid] = tid == 0u ? 1.0f : sqrt(float(DSPINE_CODE)) / (sqrt(sum) + DSPINE_BRIDGE_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < DSPINE_ROWS * 32u; i += THREADS) {
        uint row = i / 32u, c = i % 32u, rank = 32u * gid.x + c;
        float q = row_scale[row] * qsv[row * 32u + c], message = 0.0f;
        if (row != 0u) {
            float before = row_scale[row - 1u];
            float s = before * qsv[(DSPINE_ROWS + row - 1u) * 32u + c], v = before * qsv[(2u * DSPINE_ROWS + row - 1u) * 32u + c];
            message = v / (1.0f + exp(-(q + s + dspine_gate_bias[rank])));
        }
        dspine_bridge_q[row * DSPINE_RANK + rank] = q;
        dspine_xm[row * DSPINE_RANK + rank] = half(message);
    }
}

//! entry dspine_bridge_write
//! Write each row's message from the row before it into its layer output, keeping the output before the write.
// A simdgroup a 32-channel tile, eight a threadgroup; the residual is the product's epilogue.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_bridge_write(device float* dspine_hidden [[buffer(0)]],
                                device const float* dspine_bridge_rms [[buffer(1)]],
                                device const half* dspine_xm [[buffer(2)]],
                                device const half* dspine_write [[buffer(3)]],
                                device float* dspine_raw [[buffer(4)]],
                                device const ulong* dspine_copy_key [[buffer(5)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    uint t = NUM_SG * gid.x + sg_id;
    float4 r[2u * DSPINE_RG];
    dspine_dense(dspine_write, HIDDEN, DSPINE_RANK, dspine_xm, t, 0u, DSPINE_RANK / 32u, lane, r);
    float scale = dspine_dense_scale(dspine_write, HIDDEN, DSPINE_RANK);
    for (uint g = 0u; g < DSPINE_RG; ++g) {
        uint row = l32_r0(lane) + 8u * g;
        for (uint h = 0u; h < 2u; ++h) {
            uint at = row * HIDDEN + 32u * t + l32_c0(lane) + 16u * h;
            float4 f = *reinterpret_cast<device float4*>(dspine_hidden + at);
            *reinterpret_cast<device float4*>(dspine_raw + at) = f;
            if (row != 0u) *reinterpret_cast<device float4*>(dspine_hidden + at) = f + dspine_bridge_rms[row] * scale * r[2u * g + h];
        }
    }
}

// The head

//! entry dspine_output_norm_quant
//! Apply the draft output norm into the activation table the shared output head reads.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_output_norm_quant(device const float4* dspine_hidden [[buffer(0)]],
                                      device const float* dspine_output_norm [[buffer(1)]],
                                      device uint* dspine_xh [[buffer(2)]],
                                     device const ulong* dspine_copy_key [[buffer(3)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    uint row = gid.x;
    device const float4* input = dspine_hidden + row * H4;
    device const float4* norm = reinterpret_cast<device const float4*>(dspine_output_norm);
    threadgroup float partials[NUM_SG];
    float rms = dspine_rms(input, tid, partials);
    for (uint word = tid; word < H4; word += WG_SIZE)
        xt_word(dspine_xh, HIDDEN, row, word, input[word] * rms * norm[word], DSPINE_ROWS);
}

constant uint DSPINE_PREFIX = 98304u;
constant uint DSPINE_ADDED = 248044u;
constant uint DSPINE_TAIL_TILE = DSPINE_ADDED / 32u;
inline bool dspine_narrow_skips(uint token, bool wide) { return !wide && token >= DSPINE_PREFIX && token < DSPINE_ADDED; }

//! entry dspine_vocab_logits
//! Project the draft proposal rows through the target's output head (a prefix of it unless widened).
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_vocab_logits(device const uint* output_weight [[buffer(0)]],
                                 device const uint* dspine_xh [[buffer(1)]],
                                 device float4* dspine_logits [[buffer(2)]],
                                 device const uint* mtp_dwide [[buffer(3)]],
                                device const ulong* dspine_copy_key [[buffer(4)]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg_id [[simdgroup_index_in_threadgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]],
                                 uint3 nwg [[threadgroups_per_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    // Row 0 is the committed anchor.
    bool wide = mtp_dwide[0] != 0u;
    uint prefix_tiles = DSPINE_PREFIX / 32u, tiles = wide ? VOCAB / 32u : prefix_tiles + (VOCAB / 32u - DSPINE_TAIL_TILE);
    LwMat<FMT_Q4K_AL> W(output_weight, VOCAB, HIDDEN);
    device half* x = reinterpret_cast<device half*>(const_cast<device uint*>(dspine_xh));
    device const float* sums = reinterpret_cast<device const float*>(dspine_xh) + xt_sums_at(HIDDEN, DSPINE_ROWS);
    device float* out = reinterpret_cast<device float*>(dspine_logits);
    uint c0 = l32_c0(lane);
    for (uint t = gid.x * NUM_SG + sg_id; t < tiles; t += nwg.x * NUM_SG) {
        uint tile = wide || t < prefix_tiles ? t : t - prefix_tiles + DSPINE_TAIL_TILE;
        float4 v[2u * DSPINE_RG];
        l32_matrix<FMT_Q4K_AL, DSPINE_ROWS>(W, tile, x, HIDDEN, sums, 0u, HIDDEN / 256u, lane, nullptr, nullptr, v);
        for (uint g = 0u; g < DSPINE_RG; ++g) {
            uint r = l32_r0(lane) + 8u * g;
            if (r == 0u) continue;
            device float* o = out + r * VOCAB + 32u * tile + c0;
            *reinterpret_cast<device float4*>(o) = v[2u * g];
            *reinterpret_cast<device float4*>(o + 16u) = v[2u * g + 1u];
        }
    }
}

// The draft context

//! entry dspine_fc_block
//! Project the verified rows' five target features into the draft hidden width.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_fc_block(device const uint* dspine_fc [[buffer(0)]],
                            device const uint* dspine_xf [[buffer(1)]],
                            device float* dspine_context_hidden [[buffer(2)]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg_id [[simdgroup_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    DSPINE_TG_MEMORY
    dspine_project<FMT_Q4K_AL, 8u>(dspine_fc, HIDDEN, DSPINE_FEATURES, dspine_xf, dspine_context_hidden,
                                   sg_id, lane, gid, part);
}

//! entry dspine_context_kv_block
//! Project one draft layer's context keys and values for the verified rows in one dispatch.
// Threadgroups 0..31 are K's 32-column tiles, 32..63 V's (2 KV KS / 256).
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_context_kv_block(device const uint* dspine_attn_k [[buffer(0)]],
                                    device const uint* dspine_attn_v [[buffer(1)]],
                                    device const uint* dspine_xh [[buffer(2)]],
                                    device float* dspine_context_k [[buffer(3)]],
                                    device float* dspine_context_v [[buffer(4)]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint sg_id [[simdgroup_index_in_threadgroup]],
                                    uint3 gid [[threadgroup_position_in_grid]]) {
    DSPINE_TG_MEMORY
    constexpr uint KG = KV_WIDTH * 8u / 256u;
    if (gid.x < KG)
        dspine_project<FMT_Q4K_AL, 8u>(dspine_attn_k, KV_WIDTH, HIDDEN, dspine_xh, dspine_context_k, sg_id, lane, gid,
                                       part);
    else
        dspine_project_as<8u>(DSPINE_V_FMT, dspine_attn_v, KV_WIDTH, HIDDEN, dspine_xh, dspine_context_v, sg_id,
                              lane, uint3(gid.x - KG, 0u, 0u), part);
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
                               device const ulong* dspine_copy_key [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    constexpr uint SHARD = 1024u, SHARDS = (VOCAB + SHARD - 1u) / SHARD;
    bool wide = mtp_dwide[0] != 0u;
    uint shard = gid.x, row = gid.y, begin = shard * SHARD;
    // Row 0 is the committed anchor; the refinement reads the proposal rows.
    if (row == 0u) return;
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
                               device const ulong* dspine_copy_key [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    constexpr uint SHARDS = (VOCAB + 1023u) / 1024u, ENTRIES = SHARDS * 16u;
    uint row = gid.x;
    if (row == 0u) return;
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
                               device const ulong* dspine_copy_key [[buffer(10)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    uint t = gid.y + 1u;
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
                                device const ulong* dspine_copy_key [[buffer(6)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    DSPINE_TG_MEMORY
    constexpr uint BLOCKS = DSPINE_CODE / 32u, KS = 4u;
    uint t = gid.y + 1u, matrix = sg_id / KS, p = sg_id % KS;
    device const half* x = dspine_xe + t * DSPINE_TOP * DSPINE_CODE;
    float4 r[2u * DSPINE_RG];
    dspine_dense(matrix == 0u ? dspine_pred_gate : dspine_prev, DSPINE_RANK, DSPINE_CODE, x, gid.x, p * BLOCKS / KS, (p + 1u) * BLOCKS / KS, lane, r);
    float gate_scale = dspine_dense_scale(dspine_pred_gate, DSPINE_RANK, DSPINE_CODE);
    float value_scale = dspine_dense_scale(dspine_prev, DSPINE_RANK, DSPINE_CODE);
    for (uint g = 0u; g < DSPINE_RG; ++g) {
        if (g != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        l32_publish(sg_id, lane, part, r[2u * g], r[2u * g + 1u]);
        if (sg_id != 0u) continue;
        float4 gate[2], value[2];
        l32_gather(0u, KS, lane, part, gate[0], gate[1]);
        l32_gather(KS, KS, lane, part, value[0], value[1]);
        uint j = l32_r0(lane) + 8u * g;
        for (uint h = 0u; h < 2u; ++h) {
            uint rank = 32u * gid.x + l32_c0(lane) + 16u * h;
            float4 q = *reinterpret_cast<device const float4*>(dspine_bridge_q + t * DSPINE_RANK + rank);
            float4 bias = *reinterpret_cast<device const float4*>(dspine_gate_bias + rank);
            float4 m = value[h] * value_scale / (1.0f + exp(-(q + gate[h] * gate_scale + bias)));
            *reinterpret_cast<device half4*>(dspine_xr + (t * DSPINE_TOP + j) * DSPINE_RANK + rank) = half4(m);
        }
    }
}

//! entry dspine_refine_write
//! The last layer's write of each candidate message, for every predecessor candidate of a draft row.
// A simdgroup a 32-channel tile, eight a threadgroup, over draft row t's sixteen messages (dspine_xr).
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_refine_write(device const half* dspine_xr [[buffer(0)]],
                                device const half* dspine_write [[buffer(1)]],
                                device float* dspine_refine_u [[buffer(2)]],
                                device const ulong* dspine_copy_key [[buffer(3)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    uint tile = NUM_SG * gid.x + sg_id, t = gid.y + 1u;
    float4 r[2u * DSPINE_RG];
    dspine_dense(dspine_write, HIDDEN, DSPINE_RANK, dspine_xr + t * DSPINE_TOP * DSPINE_RANK, tile, 0u, DSPINE_RANK / 32u, lane, r);
    float scale = dspine_dense_scale(dspine_write, HIDDEN, DSPINE_RANK);
    for (uint g = 0u; g < DSPINE_RG; ++g) {
        uint j = l32_r0(lane) + 8u * g;
        for (uint h = 0u; h < 2u; ++h)
            *reinterpret_cast<device float4*>(dspine_refine_u + (t * DSPINE_TOP + j) * HIDDEN + 32u * tile + l32_c0(lane) + 16u * h) = scale * r[2u * g + h];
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
                                device const ulong* dspine_copy_key [[buffer(6)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    if (dspine_copying(dspine_copy_key)) return;
    uint j = gid.x, t = gid.y + 1u;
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

// The draft tree's nodes, the verifier's rows (decode.metal's MTP_ROWS).
constant uint DSPINE_NODES = 16u;

//! entry dspine_tree
//! Grow the draft tree the verifier checks from the refinement's tables: the most probable paths from the anchor.
// A node is a candidate of a draft row.
constant uint DSPINE_CHAIN_MIN = 4u;
constant uint DSPINE_CHAIN = 15u;  // tokens a chain offers, from depth 1
constant uint DSPINE_CHAIN_FLAG = 0x100u;  // a node's candidate
constant float DSPINE_CHAIN_DECAY = 0.9f;  // the running acceptance's weight on what came before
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
                        device const uint* seq_tok [[buffer(15)]],
                        device ulong* dspine_copy_key [[buffer(16)]],
                        device uint* dspine_copy [[buffer(17)]],
                        uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint NODES = DSPINE_NODES, FRONTIER = (NODES - 1u) * DSPINE_TOP + DSPINE_CHAIN;
    if (tid != 0u) return;
    const bool copying = dspine_copying(dspine_copy_key);
    const ulong key = dspine_copy_key[0];
    const uint back = dspine_copy_back(key), matched = uint(key >> 32);
    dspine_copy_key[0] = 0ul;
    // The last offered chain, read against what the verifier committed since.
    const uint here = pos[0];
    float chain_hit = as_type<float>(dspine_copy[18]), chain_tried = as_type<float>(dspine_copy[19]);
    if (!(chain_hit >= 0.0f && chain_tried >= chain_hit && chain_tried < 1.0e6f)) chain_hit = chain_tried = 0.0f;
    {
        const uint start = dspine_copy[0], parting = dspine_copy[1], taken = dspine_copy[2];
        if (parting >= 1u && parting < DSPINE_ROWS && taken >= 1u && taken <= DSPINE_CHAIN && start >= 1u &&
            start + parting - 1u <= here) {
            bool tried = true;
            for (uint d = 1u; d < parting; ++d) tried = tried && seq_tok[start + d - 1u] == dspine_copy[3u + d - 1u];
            if (tried) {
                uint hit = 0u;
                while (hit < taken && parting - 1u + hit < DSPINE_CHAIN && start + parting - 1u + hit <= here &&
                       seq_tok[start + parting - 1u + hit] == dspine_copy[3u + parting - 1u + hit]) ++hit;
                const uint seen = start + parting - 1u + hit <= here ? min(hit + 1u, taken) : hit;
                chain_hit = DSPINE_CHAIN_DECAY * chain_hit + float(hit);
                chain_tried = DSPINE_CHAIN_DECAY * chain_tried + float(seen);
            }
        }
    }
    dspine_copy[1] = 0u;
    dspine_copy[18] = as_type<uint>(chain_hit);
    dspine_copy[19] = as_type<uint>(chain_tried);
    if (copying) {
        // Row r is the token at depth r, its parent the row before.
        const uint p = pos[0], rows = min(verify_rows, NODES);
        for (uint r = 0u; r < NODES; ++r) {
            const bool live = r < rows;
            mtp_rtree[4u * r] = r == 0u || !live ? dspine_block_ids[0] : seq_tok[p - back + 1u + (r - 1u) % back];
            mtp_rtree[4u * r + 1u] = live && r != 0u ? r | ((r - 1u) << 8u) : 0u;
            mtp_rtree[4u * r + 2u] = live ? 0x76543210u & (r < 7u ? (1u << (4u * (r + 1u))) - 1u : 0xffffffffu) : 0u;
            mtp_rtree[4u * r + 3u] = live && r > 7u ? 0xfedcba98u & (r < 15u ? (1u << (4u * (r - 7u))) - 1u : 0xffffffffu) : 0u;
        }
        return;
    }
    // The chain: what followed the match, repeating with the match's distance where it runs past the anchor.
    const float chain_logr = log((chain_hit + 1.0f) / (chain_tried + 2.0f));
    uint chain_ids[DSPINE_CHAIN], chain_count = 0u;
    if (key != 0ul && matched >= DSPINE_CHAIN_MIN && back >= 1u && back <= here)
        for (; chain_count < DSPINE_CHAIN; ++chain_count) chain_ids[chain_count] = seq_tok[here - back + 1u + chain_count % back];
    // Selected nodes, in selection order.
    uint node_cand[NODES], node_depth[NODES], node_parent[NODES], node_main[NODES], node_id[NODES];
    bool node_chain[NODES];
    uint chain_parting = 0u;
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
    node_id[0] = dspine_block_ids[0]; node_chain[0] = true;
    node_region[0] = sample_region_after(sample_region[0], dspine_block_ids[0]);
    for (uint n = 0u; n + 1u < nodes; ++n) {
        // Expand node n: its children are draft row depth + 1's candidates after it (the anchor's table is row 1's 0).
        uint depth = node_depth[n];
        if (depth + 1u < DSPINE_ROWS && (node_cand[n] & DSPINE_CHAIN_FLAG) != 0u) {
            // A chain node: its one child is the chain's next token.
            const uint k = (node_cand[n] & 0xffu) + 1u;
            if (k < chain_count) {
                const uint at = frontier++;
                front_logp[at] = node_logp[n] + chain_logr;
                front_cand[at] = DSPINE_CHAIN_FLAG | k;
                front_parent[at] = n;
                front_main[at] = 0u;
                front_taken[at] = 0u;
            }
        } else if (depth + 1u < DSPINE_ROWS) {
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
            // The chain parts from the main chain here: offered as a side chain of this main node.
            if (dspine_tree_nodes != 0u && node_main[n] != 0u && node_chain[n] && depth < chain_count && chain_parting == 0u &&
                dspine_cand_ids[(depth + 1u) * DSPINE_TOP + best] != chain_ids[depth]) {
                chain_parting = depth + 1u;
                const uint at = frontier++;
                front_logp[at] = node_logp[n] + chain_logr;
                front_cand[at] = DSPINE_CHAIN_FLAG | depth;
                front_parent[at] = n;
                front_main[at] = 0u;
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
        node_id[m] = (front_cand[pick] & DSPINE_CHAIN_FLAG) != 0u ? chain_ids[front_cand[pick] & 0xffu]
                                                                  : dspine_cand_ids[node_depth[m] * DSPINE_TOP + front_cand[pick]];
        node_chain[m] = front_main[pick] != 0u && node_chain[front_parent[pick]] && node_depth[m] <= chain_count &&
                        node_id[m] == chain_ids[node_depth[m] - 1u];
        node_region[m] = sample_region_after(node_region[front_parent[pick]], node_id[m]);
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
        mtp_rtree[4u * r] = depth == 0u ? anchor : node_id[v];
        mtp_rtree[4u * r + 1u] = depth | (parent << 8u);
        mtp_rtree[4u * r + 2u] = path.x;
        mtp_rtree[4u * r + 3u] = path.y;
    }
    // The chain offered this cycle.
    uint chain_taken = 0u;
    for (uint v = 1u; v < nodes; ++v) chain_taken += (node_cand[v] & DSPINE_CHAIN_FLAG) != 0u ? 1u : 0u;
    if (chain_taken != 0u) {
        dspine_copy[0] = here + 1u;
        dspine_copy[2] = chain_taken;
        for (uint k = 0u; k < DSPINE_CHAIN; ++k) dspine_copy[3u + k] = k < chain_count ? chain_ids[k] : 0xffffffffu;
        dspine_copy[1] = chain_parting;
    }
    for (uint r = count; r < NODES; ++r) {
        mtp_rtree[4u * r] = anchor;
        mtp_rtree[4u * r + 1u] = 0u;
        mtp_rtree[4u * r + 2u] = 0u;
        mtp_rtree[4u * r + 3u] = 0u;
    }
}
