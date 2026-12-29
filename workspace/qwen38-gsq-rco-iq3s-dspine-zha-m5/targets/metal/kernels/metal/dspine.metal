#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// The DSpine draft context's norm and its commit into the draft ring (dspine_shape.metalh).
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
constant uint DSPINE_FEATURES = 5u * HIDDEN;
constant uint DSPINE_Q_HEADS = 32u;
constant uint DSPINE_KV_HEADS = 8u;
constant float EPS = 1e-6f;

// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/mixed.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/lanes.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/dspine_shape.metalh"

//! entry dspine_context_norm_block
//! Apply the encoder norm to the verified rows' context, into the context projections' table.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_context_norm_block(device const float4* dspine_context_hidden [[buffer(0)]],
                                      device const float* dspine_enc_output_norm [[buffer(1)]],
                                      device uint* dspine_xh [[buffer(2)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint3 gid [[threadgroup_position_in_grid]]) {
    device const float4* row = dspine_context_hidden + gid.y * H4;
    threadgroup float partials[NUM_SG];
    float rms = mixed_rms(row, tid, partials);
    device const float4* norm = reinterpret_cast<device const float4*>(dspine_enc_output_norm);
    for (uint word = tid; word < H4; word += WG_SIZE) xt_word(dspine_xh, HIDDEN, gid.y, word, row[word] * rms * norm[word], DSPINE_ROWS);
}

//! entry dspine_context_kv_commit
//! Normalize and rotate draft keys, then publish draft K/V for this prompt chunk's rows in the run's last 8,192.
[[max_total_threads_per_threadgroup(128)]]
kernel void dspine_context_kv_commit(device const float* dspine_context_k [[buffer(0)]],
                                      device const float* dspine_context_v [[buffer(1)]],
                                      device const float* dspine_attn_k_norm [[buffer(2)]],
                                      device half* dspine_ring [[buffer(3)]],
                                      constant uint& tokens [[buffer(4)]],
                                      constant uint& request_last_prompt_position [[buffer(5)]],
                                      constant uint& layer_index [[buffer(6)]],
                                      constant uint& request_run_last_prompt_position [[buffer(7)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.y;
    if (row >= tokens || row < dspine_prompt_first(tokens, request_last_prompt_position, request_run_last_prompt_position))
        return;
    uint head = gid.x;
    uint position = request_last_prompt_position + 1u - tokens + row, slot = position % DSPINE_RING;
    uint plane = DSPINE_RING * KV_WIDTH;
    device half* cache = dspine_ring + layer_index * 2u * plane;
    device const float* key = dspine_context_k + row * KV_WIDTH + head * HEAD_DIM;
    device const float* value = dspine_context_v + row * KV_WIDTH + head * HEAD_DIM;
    float x = key[tid];
    float square = simd_sum(x * x);
    threadgroup float partials[4];
    if (lane == 0u) partials[tid / 32u] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = rsqrt((partials[0] + partials[1] + partials[2] + partials[3]) / float(HEAD_DIM) + EPS);
    threadgroup float normalized[HEAD_DIM];
    normalized[tid] = x * rms * dspine_attn_k_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_dim = HEAD_DIM / 2u;
    uint angle_index = tid % half_dim;
    float frequency = pow(10000000.0f, -float(2u * angle_index) / float(HEAD_DIM));
    float angle = float(position) * frequency;
    float cosine = cos(angle), sine = sin(angle);
    float first = normalized[angle_index], second = normalized[angle_index + half_dim];
    float rotated = tid < half_dim ? first * cosine - second * sine : second * cosine + first * sine;
    cache[slot * KV_WIDTH + head * HEAD_DIM + tid] = half(rotated);
    cache[plane + slot * KV_WIDTH + head * HEAD_DIM + tid] = half(value[tid]);
}

//! entry dspine_context_kv_commit_decode
//! Publish only the target-verified path's input rows. Rejected speculative rows remain
// Beyond the cursor and are overwritten by later verified input.
[[max_total_threads_per_threadgroup(128)]]
kernel void dspine_context_kv_commit_decode(device const float* dspine_context_k [[buffer(0)]],
                                             device const float* dspine_context_v [[buffer(1)]],
                                             device const float* dspine_attn_k_norm [[buffer(2)]],
                                             device half* dspine_ring [[buffer(3)]],
                                             device const uint* pos [[buffer(4)]],
                                             device const uint* mtp_accept [[buffer(5)]],
                                             constant uint& max_seq [[buffer(6)]],
                                             constant uint& layer_index [[buffer(7)]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint3 gid [[threadgroup_position_in_grid]]) {
    // Depth i of the accepted path at position pos + i: mtp_v_features gathered the path's rows in depth order.
    uint depth = gid.y, position = pos[0] + depth, row = depth;
    if (depth > mtp_accept[0] || position >= max_seq) return;
    uint head = gid.x, plane = DSPINE_RING * KV_WIDTH, slot = position % DSPINE_RING;
    device half* cache = dspine_ring + layer_index * 2u * plane;
    device const float* key = dspine_context_k + row * KV_WIDTH + head * HEAD_DIM;
    device const float* value = dspine_context_v + row * KV_WIDTH + head * HEAD_DIM;
    float x = key[tid];
    float square = simd_sum(x * x);
    threadgroup float partials[4];
    if (lane == 0u) partials[tid / 32u] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rms = rsqrt((partials[0] + partials[1] + partials[2] + partials[3]) / float(HEAD_DIM) + EPS);
    threadgroup float normalized[HEAD_DIM];
    normalized[tid] = x * rms * dspine_attn_k_norm[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_dim = HEAD_DIM / 2u;
    uint angle_index = tid % half_dim;
    float frequency = pow(10000000.0f, -float(2u * angle_index) / float(HEAD_DIM));
    float angle = float(position) * frequency;
    float first = normalized[angle_index], second = normalized[angle_index + half_dim];
    float rotated = tid < half_dim ? first * cos(angle) - second * sin(angle)
                                   : second * cos(angle) + first * sin(angle);
    cache[slot * KV_WIDTH + head * HEAD_DIM + tid] = half(rotated);
    cache[plane + slot * KV_WIDTH + head * HEAD_DIM + tid] = half(value[tid]);
}
