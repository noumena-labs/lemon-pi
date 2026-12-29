// The image tower's entries, the dispatches of the .forge's `vision.encode`.
#include "vision.metalh"

// The picture as the patches' product reads it.
[[max_total_threads_per_threadgroup(256)]]
kernel void v_pixels(device const uchar* image_pixels [[buffer(0)]], constant uint& request_image_height [[buffer(1)]],
                     constant uint& request_image_width [[buffer(2)]], device half* v_px [[buffer(3)]],
                     uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const VShape v(request_image_height, request_image_width);
    const uint i = tg * 256u + lid, p = i / 96u, e = (i % 96u) * 8u, c = e >> 8, y = (e >> 4) & 15u, x0 = e & 15u;
    if (p >= v.ST) return;
    half h[8] = {0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h, 0.0h};
    if (p < v.P) {
        const uint2 at = v_place(p, v.gw);
        device const uchar* row = image_pixels + (ulong(at.x * 16u + y) * request_image_width + at.y * 16u + x0) * 3u + c;
        for (uint j = 0u; j < 8u; j++) h[j] = half(float(row[3u * j]) * (2.0f / 255.0f) - 1.0f);
    }
    device half4* d = reinterpret_cast<device half4*>(v_px) + 2u * i;
    d[0] = half4(h[0], h[1], h[2], h[3]);
    d[1] = half4(h[4], h[5], h[6], h[7]);
}

// The patches' own product.
[[max_total_threads_per_threadgroup(256)]]
kernel void v_patch(device const half* v_px [[buffer(0)]], device const float* v_patch_w [[buffer(1)]], device half* v_y [[buffer(2)]],
                    constant uint& request_image_height [[buffer(3)]], constant uint& request_image_width [[buffer(4)]],
                    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup VDenseStage st;
    const VShape v(request_image_height, request_image_width);
    v_dense<768u, VE, V_PLAIN>(st, v_px, WPatch{v_patch_w}, v_patch_w + 2u * VE * 768u, v_y, v.P, 0u, 0u, tg, lid);
}

// The patches' product plus the learned position, bilinear over the 48 x 48 table, into x.
[[max_total_threads_per_threadgroup(256)]]
kernel void v_first(device half* v_y [[buffer(0)]], device const float* v_pos [[buffer(1)]], device float* v_x [[buffer(2)]],
                    constant uint& request_image_height [[buffer(3)]], constant uint& request_image_width [[buffer(4)]],
                    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const VShape v(request_image_height, request_image_width);
    const uint lane = lid & 31u, p = tg * 8u + (lid >> 5);
    if (p >= v.P) return;
    const uint2 at = v_place(p, v.gw);
    const float a = v.gh > 1u ? precise::divide(float(at.x) * float(V_GRID - 1u), float(v.gh - 1u)) : 0.0f;
    const float b = v.gw > 1u ? precise::divide(float(at.y) * float(V_GRID - 1u), float(v.gw - 1u)) : 0.0f;
    const uint r = min(uint(a), V_GRID - 1u), c = min(uint(b), V_GRID - 1u), r1 = min(r + 1u, V_GRID - 1u), c1 = min(c + 1u, V_GRID - 1u);
    const float u = a - float(r), w = b - float(c);
    const uint i0[4] = {r * V_GRID + c, r * V_GRID + c1, r1 * V_GRID + c, r1 * V_GRID + c1};
    const float f[4] = {(1.0f - u) * (1.0f - w), (1.0f - u) * w, u * (1.0f - w), u * w};
    for (uint i = 0u; i < 9u; i++) {
        const uint e = (i * 32u + lane) * 4u;
        device half4* yp = reinterpret_cast<device half4*>(v_y + ulong(p) * VE + e);
        float4 o = float4(*yp);
        for (uint j = 0u; j < 4u; j++) {
            const float4 q = *reinterpret_cast<device const float4*>(v_pos + ulong(i0[j]) * VE + e);
            o.x += f[j] * q.x; o.y += f[j] * q.y; o.z += f[j] * q.z; o.w += f[j] * q.w;
        }
        *reinterpret_cast<device float4*>(v_x + ulong(p) * VE + e) = o;
        *yp = half4(0.0h);
    }
}

// The norms: x += y, then layer norm 1 or 2 of the block (v_layer's floats) or the last (v_post_ln).
[[max_total_threads_per_threadgroup(256)]]
kernel void v_norm1(device const half* v_y [[buffer(0)]], device const ushort* v_layer [[buffer(1)]], device float* v_x [[buffer(2)]],
                    device half* v_xn [[buffer(3)]], constant uint& request_image_height [[buffer(4)]], constant uint& request_image_width [[buffer(5)]],
                    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const VShape v(request_image_height, request_image_width);
    v_norm(v_y, v_floats(v_layer, V_HALVES) + V_F_LN1, v_x, v_xn, v.P, tg, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void v_norm2(device const half* v_y [[buffer(0)]], device const ushort* v_layer [[buffer(1)]], device float* v_x [[buffer(2)]],
                    device half* v_xn [[buffer(3)]], constant uint& request_image_height [[buffer(4)]], constant uint& request_image_width [[buffer(5)]],
                    uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const VShape v(request_image_height, request_image_width);
    v_norm(v_y, v_floats(v_layer, V_HALVES) + V_F_LN2, v_x, v_xn, v.P, tg, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void v_norm_last(device const half* v_y [[buffer(0)]], device const float* v_post_ln [[buffer(1)]], device float* v_x [[buffer(2)]],
                        device half* v_xn [[buffer(3)]], constant uint& request_image_height [[buffer(4)]], constant uint& request_image_width [[buffer(5)]],
                        uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    const VShape v(request_image_height, request_image_width);
    v_norm(v_y, v_post_ln, v_x, v_xn, v.P, tg, lid);
}

// The block's projections.
[[max_total_threads_per_threadgroup(256)]]
kernel void v_qkv(device const half* v_xn [[buffer(0)]], device const ushort* v_layer [[buffer(1)]], device half* v_qkv_out [[buffer(2)]],
                  constant uint& request_image_height [[buffer(3)]], constant uint& request_image_width [[buffer(4)]],
                  uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup VDenseStage st;
    const VShape v(request_image_height, request_image_width);
    v_dense<VE, 3456u, V_QKV>(st, v_xn, WBf16{v_layer + V_W_QKV, VE}, v_floats(v_layer, V_HALVES) + V_F_QKV, v_qkv_out, v.P, v.gw, v.ST, tg, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void v_out(device const half* v_a [[buffer(0)]], device const ushort* v_layer [[buffer(1)]], device half* v_y [[buffer(2)]],
                  constant uint& request_image_height [[buffer(3)]], constant uint& request_image_width [[buffer(4)]],
                  uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup VDenseStage st;
    const VShape v(request_image_height, request_image_width);
    v_dense<VE, VE, V_PLAIN>(st, v_a, WBf16{v_layer + V_W_OUT, VE}, v_floats(v_layer, V_HALVES) + V_F_OUT, v_y, v.P, 0u, 0u, tg, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void v_up(device const half* v_xn [[buffer(0)]], device const ushort* v_layer [[buffer(1)]], device half* v_ff [[buffer(2)]],
                 constant uint& request_image_height [[buffer(3)]], constant uint& request_image_width [[buffer(4)]],
                 uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup VDenseStage st;
    const VShape v(request_image_height, request_image_width);
    v_dense<VE, V_FF, V_GELU>(st, v_xn, WBf16{v_layer + V_W_UP, VE}, v_floats(v_layer, V_HALVES) + V_F_UP, v_ff, v.P, 0u, 0u, tg, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void v_down(device const half* v_ff [[buffer(0)]], device const ushort* v_layer [[buffer(1)]], device half* v_y [[buffer(2)]],
                   constant uint& request_image_height [[buffer(3)]], constant uint& request_image_width [[buffer(4)]],
                   uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup VDenseStage st;
    const VShape v(request_image_height, request_image_width);
    v_dense<V_FF, VE, V_PLAIN>(st, v_ff, WBf16{v_layer + V_W_DOWN, V_FF}, v_floats(v_layer, V_HALVES) + V_F_DOWN, v_y, v.P, 0u, 0u, tg, lid);
}

// Attention, every patch to every patch.
[[max_total_threads_per_threadgroup(256)]]
kernel void v_attn(device const half* v_qkv_out [[buffer(0)]], device half* v_a [[buffer(1)]], constant uint& request_image_height [[buffer(2)]],
                   constant uint& request_image_width [[buffer(3)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup VAttnStage st;
    const VShape shape(request_image_height, request_image_width);
    const uint rows = shape.P, stride = shape.ST;
    const uint lane = lid & 31u, sg = lid >> 5, row = lane >> 1, half_ = lane & 1u;
    const uint tb = (rows + V_ROWS - 1u) / V_ROWS, p0 = (tg % tb) * V_ROWS, head = tg / tb, steps = (rows + V_KEYS - 1u) / V_KEYS;
    const uint q0 = p0 + sg * 16u;
    const bool live = q0 + row < rows;
    device const half* q = v_qkv_out + (ulong(head) * stride + q0) * V_DIM;
    device const half* k = v_qkv_out + ulong(V_HEADS + head) * stride * V_DIM;
    device const half* vv = v_qkv_out + ulong(2u * V_HEADS + head) * stride * V_DIM;
    simdgroup_half8x8 qa[2][9];
    simdgroup_float8x8 o[2][9];
    for (uint i = 0u; i < 2u; i++)
        for (uint d = 0u; d < 9u; d++) { simdgroup_load(qa[i][d], q + 8u * i * V_DIM + 8u * d, V_DIM); o[i][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); }
    threadgroup float* sc = st.s[sg];
    threadgroup half* pw = reinterpret_cast<threadgroup half*>(st.s[sg]);
    threadgroup float* dg = st.d[sg];
    for (uint i = lane; i < 128u; i += 32u) dg[i] = 0.0f;
    float top = -1e30f, sum = 0.0f;
    for (uint s = 0u; s < steps; s++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = lid; j < 2u * V_KEYS * 9u; j += 256u) {  // 16-byte pieces: the keys', then the values'
            const uint jj = j % (V_KEYS * 9u), key = jj / 9u, piece = jj % 9u, kp = s * V_KEYS + key;
            device const half* src = j < V_KEYS * 9u ? k : vv;
            threadgroup half* dst = (j < V_KEYS * 9u ? st.k : st.v) + key * V_DIM + piece * 8u;
            *reinterpret_cast<threadgroup uint4*>(dst) = kp < rows ? *reinterpret_cast<device const uint4*>(src + ulong(kp) * V_DIM + piece * 8u) : uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint n = 0u; n < V_KEYS / 8u; n++) {  // scores: 16 queries x 32 keys
            simdgroup_float8x8 e[2] = {make_filled_simdgroup_matrix<float, 8, 8>(0.0f), make_filled_simdgroup_matrix<float, 8, 8>(0.0f)};
            for (uint d = 0u; d < 9u; d++) {
                simdgroup_half8x8 kb;
                simdgroup_load(kb, st.k + 8u * n * V_DIM + 8u * d, V_DIM, ulong2(0, 0), true);  // B[dim][key] = K[key][dim]
                for (uint i = 0u; i < 2u; i++) simdgroup_multiply_accumulate(e[i], qa[i][d], kb, e[i]);
            }
            for (uint i = 0u; i < 2u; i++) simdgroup_store(e[i], sc + 8u * i * V_KEYS + 8u * n, V_KEYS);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float e[16], m = top;
        for (uint i = 0u; i < 16u; i++) {
            const uint key = s * V_KEYS + 16u * half_ + i;
            e[i] = !live ? 0.0f : key < rows ? sc[row * V_KEYS + 16u * half_ + i] * 0.11785113f : -1e30f;
            m = fmax(m, e[i]);
        }
        m = fmax(m, simd_shuffle_xor(m, ushort(1)));
        const float f = fast::exp(top - m);
        sum *= f;
        top = m;
        for (uint i = 0u; i < 16u; i++) { e[i] = fast::exp(e[i] - top); sum += e[i]; }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; i++) pw[row * V_KEYS + 16u * half_ + i] = half(e[i]);
        if (half_ == 0u) dg[(row >> 3) * 64u + (row & 7u) * 9u] = f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 2u; i++) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, dg + 64u * i, 8u);
            for (uint d = 0u; d < 9u; d++) simdgroup_multiply(o[i][d], dm, o[i][d]);
        }
        for (uint n = 0u; n < V_KEYS / 8u; n++) {  // output += weights x values, 8 keys a step
            simdgroup_half8x8 pa[2];
            for (uint i = 0u; i < 2u; i++) simdgroup_load(pa[i], pw + 8u * i * V_KEYS + 8u * n, V_KEYS);
            for (uint d = 0u; d < 9u; d++) {
                simdgroup_half8x8 vb;
                simdgroup_load(vb, st.v + 8u * n * V_DIM + 8u * d, V_DIM);
                for (uint i = 0u; i < 2u; i++) simdgroup_multiply_accumulate(o[i][d], pa[i], vb, o[i][d]);
            }
        }
    }
    sum += simd_shuffle_xor(sum, ushort(1));
    const float inv = 1.0f / sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* out = reinterpret_cast<threadgroup float*>(&st) + sg * 8u * V_DIM;
    const uint rr = lane >> 2, c0 = (lane & 3u) * 18u;
    for (uint i = 0u; i < 2u; i++) {
        for (uint d = 0u; d < 9u; d++) simdgroup_store(o[i][d], out + 8u * d, V_DIM);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const float g = simd_shuffle(inv, ushort(2u * (8u * i + rr)));
        const uint p = q0 + 8u * i + rr;
        if (p < rows) {
            device half* dst = v_a + ulong(p) * VE + head * V_DIM + c0;
            for (uint j = 0u; j < 18u; j += 2u) *reinterpret_cast<device half2*>(dst + j) = half2(half(out[rr * V_DIM + c0 + j] * g), half(out[rr * V_DIM + c0 + j + 1u] * g));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The merger, which sees four patches (a token) as one row of 4,608.
[[max_total_threads_per_threadgroup(256)]]
kernel void v_merge_up(device const half* v_xn [[buffer(0)]], device const ushort* v_merge_up_w [[buffer(1)]], device half* v_ff [[buffer(2)]],
                       constant uint& request_image_height [[buffer(3)]], constant uint& request_image_width [[buffer(4)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup VDenseStage st;
    const VShape v(request_image_height, request_image_width);
    v_dense<4608u, 4608u, V_GELU>(st, v_xn, WBf16{v_merge_up_w, 4608u}, v_floats(v_merge_up_w, 4608u * 4608u), v_ff, v.M, 0u, 0u, tg, lid);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void v_merge_down(device const half* v_ff [[buffer(0)]], device const ushort* v_merge_down_w [[buffer(1)]], device half* image_output [[buffer(2)]],
                         constant uint& request_image_height [[buffer(3)]], constant uint& request_image_width [[buffer(4)]],
                         uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup VDenseStage st;
    const VShape v(request_image_height, request_image_width);
    v_dense<4608u, 2048u, V_PLAIN>(st, v_ff, WBf16{v_merge_down_w, 4608u}, v_floats(v_merge_down_w, 2048u * 4608u), image_output, v.M, 0u, 0u, tg, lid);
}
