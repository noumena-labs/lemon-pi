// Prefill, the mixture of experts.
#include "expert.cuh"

// What a launch overwrites, whatever its buffers held (prefill.cu).
//! entry pf_route
//! The rows' experts and weights.
//! produces: pid, pp
//! entry pf_plan
//! The experts' rows and the tasks.
//! produces: plist, pplace, poff, ptask
//! entry pf_expert_gu_iq3xxs
//! The experts' gate and up.
//! produces: pmid
//! entry pf_expert_gu_iq1m
//! The experts' gate and up.
//! produces: pmid
//! entry pf_expert_gu_iq2xxs
//! The experts' gate and up.
//! produces: pmid
//! entry pf_expert_gu_iq2xs
//! The experts' gate and up.
//! produces: pmid
//! entry pf_expert_gu_iq2s
//! The experts' gate and up.
//! produces: pmid
//! entry pf_expert_gu_iq3s
//! The experts' gate and up.
//! produces: pmid
//! entry pf_mid
//! The mids quantized.
//! produces: mq, md, sq, sd
//! entry pf_expert_down_iq3s
//! The experts' down.
//! produces: eo
//! entry pf_expert_down_iq2xxs
//! The experts' down.
//! produces: eo
//! entry pf_expert_down_iq2xs
//! The experts' down.
//! produces: eo
//! entry pf_expert_down_iq2s
//! The experts' down.
//! produces: eo
//! entry pf_expert_down_iq3xxs
//! The experts' down.
//! produces: eo
//! entry pf_res_ffn
//! The experts' and the shared expert's output into the residual, and the next mixer's reading half.
//! produces: plo, psq
//! entry pf_res_ffn_last
//! The last layer's.
//! produces: plo, psq

// A row a warp: its eight best experts, best first (the lower id on a tie), and their softmax.
extern "C" __global__ void pf_route(const float* __restrict__ prt, const u32* __restrict__ rows, u32* __restrict__ pid, float* __restrict__ pp,
                                    u32* __restrict__ pchosen) {
    const u32 lane = threadIdx.x & 31u, r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows[0]) return;
    const float* z = prt + (size_t)r * 272u;
    float v[8], top = 0.0f, w = 0.0f, total = 0.0f;
    u32 id = 0u;
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) v[j] = z[8u * lane + j];
    #pragma unroll
    for (u32 k = 0u; k < EXPERTS_USED; k++) {
        float b = v[0];
        #pragma unroll
        for (u32 j = 1u; j < 8u; j++) b = fmaxf(b, v[j]);
        const float m = warp_max(b);
        const u32 src = __ffs(__ballot_sync(0xffffffffu, b == m)) - 1u;
        u32 j0 = 8u;
        #pragma unroll
        for (u32 j = 8u; j-- > 0u;) if (v[j] == m) j0 = j;
        if (lane == src) v[j0] = -3.402823466e38f;
        j0 = __shfl_sync(0xffffffffu, j0, src);
        if (k == 0u) top = m;
        const float e = __expf(m - top);
        total += e;
        if (lane == k) { w = e; id = 8u * src + j0; }
    }
    if (lane < EXPERTS_USED) {
        atomicOr(pchosen + id * (PT / 32u) + (r >> 5), 1u << (r & 31u));
        pid[r * EXPERTS_USED + lane] = id;
        pp[r * EXPERT_SLOTS + lane] = w / total;
    }
    if (lane == EXPERTS_USED) pp[r * EXPERT_SLOTS + EXPERTS_USED] = sigmoidf(z[EXPERTS]);
}
// CTA 0: the lists' places and the tasks, an expert's together.
extern "C" __global__ void pf_plan(const u32* __restrict__ rows, const u32* __restrict__ pchosen, u32* __restrict__ plist, unsigned short* __restrict__ pplace, u32* __restrict__ poff, Task* __restrict__ ptask) {
    __shared__ u32 sum[8][3];
    const u32 th = threadIdx.x, lane = th & 31u, wid = th >> 5, words = (rows[0] + 31u) / 32u;
    if (blockIdx.x) {
        const u32 id = (blockIdx.x - 1u) * 8u + wid;
        u32 before = 0u;
        for (u32 w = 0u; w < words; w += 32u) {
            u32 b = pchosen[id * (PT / 32u) + w + lane], n = __popc(b), s = n;
            #pragma unroll
            for (u32 x = 1u; x < 32u; x <<= 1) { const u32 y = __shfl_up_sync(0xffffffffu, s, x); if (lane >= x) s += y; }
            for (u32 at = before + s - n; b; b &= b - 1u, at++) {
                const u32 r = 32u * (w + lane) + __ffs(b) - 1u;
                plist[(size_t)id * PT + at] = r;
                pplace[(size_t)id * PT + r] = (unsigned short)at;
            }
            before += __shfl_sync(0xffffffffu, s, 31u);
        }
        return;
    }
    u32 sum_rows = 0u;
    #pragma unroll 1
    for (u32 i = 0u; i < words; i += 4u) {
        const uint4 b = *reinterpret_cast<const uint4*>(pchosen + th * (PT / 32u) + i);
        sum_rows += __popc(b.x) + __popc(b.y) + __popc(b.z) + __popc(b.w);
    }
    const u32 n[3] = {sum_rows, sum_rows / GB, sum_rows % GB ? 1u : 0u};
    u32 s[3] = {n[0], n[1], n[2]}, full = 0u, part = 0u;
    #pragma unroll
    for (u32 i = 0u; i < 3u; i++) {
        #pragma unroll
        for (u32 x = 1u; x < 32u; x <<= 1) { const u32 y = __shfl_up_sync(0xffffffffu, s[i], x); if (lane >= x) s[i] += y; }
        if (lane == 31u) sum[wid][i] = s[i];
    }
    __syncthreads();
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) {
        if (j < wid) { s[0] += sum[j][0]; s[1] += sum[j][1]; s[2] += sum[j][2]; }
        full += sum[j][1]; part += sum[j][2];
    }
    const u32 at = s[0] - n[0];
    poff[th] = at;
    const auto put = [&](u32 i, u32 from, u32 m) { *reinterpret_cast<uint4*>(ptask + 1u + i) = make_uint4(th, from, m, at + from); };
    const u32 first = (s[1] - n[1]) + (s[2] - n[2]);
    for (u32 b = 0u; b < n[1]; b++) put(first + b, b * GB, GB);
    if (n[2]) put(first + n[1], n[1] * GB, sum_rows - n[1] * GB);
    if (th == 255u) { poff[256] = s[0]; *reinterpret_cast<uint4*>(ptask) = make_uint4(full + part, 0u, 0u, 0u); }
}

extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_gu_iq3xxs(const u32* __restrict__ plist, const Task* __restrict__ ptask, const u8* __restrict__ xr, const float* __restrict__ xd,
                                               const u8* __restrict__ ffn_gu_exps, half* __restrict__ pmid) { expert_gu<FMT_IQ3XXS>(plist, ptask, xr, xd, ffn_gu_exps, pmid); }
extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_gu_iq1m(const u32* __restrict__ plist, const Task* __restrict__ ptask, const u8* __restrict__ xr, const float* __restrict__ xd,
                                               const u8* __restrict__ ffn_gu_exps, half* __restrict__ pmid) { expert_gu<FMT_IQ1M>(plist, ptask, xr, xd, ffn_gu_exps, pmid); }
extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_gu_iq2xxs(const u32* __restrict__ plist, const Task* __restrict__ ptask, const u8* __restrict__ xr, const float* __restrict__ xd,
                                               const u8* __restrict__ ffn_gu_exps, half* __restrict__ pmid) { expert_gu<FMT_IQ2XXS>(plist, ptask, xr, xd, ffn_gu_exps, pmid); }
extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_gu_iq2xs(const u32* __restrict__ plist, const Task* __restrict__ ptask, const u8* __restrict__ xr, const float* __restrict__ xd,
                                               const u8* __restrict__ ffn_gu_exps, half* __restrict__ pmid) { expert_gu<FMT_IQ2XS>(plist, ptask, xr, xd, ffn_gu_exps, pmid); }
extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_gu_iq2s(const u32* __restrict__ plist, const Task* __restrict__ ptask, const u8* __restrict__ xr, const float* __restrict__ xd,
                                               const u8* __restrict__ ffn_gu_exps, half* __restrict__ pmid) { expert_gu<FMT_IQ2S>(plist, ptask, xr, xd, ffn_gu_exps, pmid); }
extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_gu_iq3s(const u32* __restrict__ plist, const Task* __restrict__ ptask, const u8* __restrict__ xr, const float* __restrict__ xd,
                                               const u8* __restrict__ ffn_gu_exps, half* __restrict__ pmid) { expert_gu<FMT_IQ3S>(plist, ptask, xr, xd, ffn_gu_exps, pmid); }

// The mids under Q8_K.
extern "C" __global__ void pf_mid(const half* __restrict__ pmid, const half* __restrict__ y, const u32* __restrict__ rows, u8* __restrict__ mq, float* __restrict__ md,
                                  u8* __restrict__ sq, float* __restrict__ sd, u32* __restrict__ pchosen) {
    grid_zero(pchosen, 256u * (PT / 32u));
    const u32 lane = threadIdx.x & 31u, n_rows = rows[0], unit = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), sb = unit & 1u, at = unit >> 1;
    float v[8];
    if (at < 8u * n_rows) {
        const uint4 q = *(reinterpret_cast<const uint4*>(pmid + (size_t)at * EXPERT_WIDTH + sb * 256u) + lane);
        v[0] = lo16(q.x); v[1] = hi16(q.x); v[2] = lo16(q.y); v[3] = hi16(q.y); v[4] = lo16(q.z); v[5] = hi16(q.z); v[6] = lo16(q.w); v[7] = hi16(q.w);
        put_sb(v, sb, at, PN, nullptr, nullptr, md, mq + (size_t)at * EXPERT_WIDTH + sb * 256u);
        return;
    }
    const u32 r = at - 8u * n_rows;
    if (r >= n_rows) return;
    const u32 ch = sb * 256u + 8u * lane;
    const half* p = y + (size_t)r * (2u * EXPERT_WIDTH) + ch;
    const half* u = p + EXPERT_WIDTH;
    #pragma unroll
    for (u32 i = 0u; i < 2u; i++) {
        const float4 a = half4(p + 4u * i), b = half4(u + 4u * i);
        v[4u * i] = silu(a.x) * b.x; v[4u * i + 1u] = silu(a.y) * b.y; v[4u * i + 2u] = silu(a.z) * b.z; v[4u * i + 3u] = silu(a.w) * b.w;
    }
    put_q80(v, sb, r, sq, sd);  // the shared expert's down is Q8_0
}

extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_down_iq3s(const Task* __restrict__ ptask, const u8* __restrict__ mq, const float* __restrict__ md, const u8* __restrict__ ffn_down_exps,
                                               half* __restrict__ eo) { expert_down<FMT_IQ3S>(ptask, mq, md, ffn_down_exps, eo); }
extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_down_iq2xxs(const Task* __restrict__ ptask, const u8* __restrict__ mq, const float* __restrict__ md, const u8* __restrict__ ffn_down_exps,
                                               half* __restrict__ eo) { expert_down<FMT_IQ2XXS>(ptask, mq, md, ffn_down_exps, eo); }
extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_down_iq2xs(const Task* __restrict__ ptask, const u8* __restrict__ mq, const float* __restrict__ md, const u8* __restrict__ ffn_down_exps,
                                               half* __restrict__ eo) { expert_down<FMT_IQ2XS>(ptask, mq, md, ffn_down_exps, eo); }
extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_down_iq2s(const Task* __restrict__ ptask, const u8* __restrict__ mq, const float* __restrict__ md, const u8* __restrict__ ffn_down_exps,
                                               half* __restrict__ eo) { expert_down<FMT_IQ2S>(ptask, mq, md, ffn_down_exps, eo); }
extern "C" __launch_bounds__(256, 2) __global__ void pf_expert_down_iq3xxs(const Task* __restrict__ ptask, const u8* __restrict__ mq, const float* __restrict__ md, const u8* __restrict__ ffn_down_exps,
                                               half* __restrict__ eo) { expert_down<FMT_IQ3XXS>(ptask, mq, md, ffn_down_exps, eo); }

struct ExpertOut {
    const half *eo, *y;
    u32 at[EXPERTS_USED];  // the row's rows of eo
    float p[EXPERT_SLOTS];
    struct Raw { uint2 v[EXPERT_SLOTS]; };
    __device__ __forceinline__ Raw load(u32 i) const {
        Raw a;
        #pragma unroll
        for (u32 j = 0u; j < EXPERTS_USED; j++) a.v[j] = *reinterpret_cast<const uint2*>(eo + (size_t)at[j] * HIDDEN + i);
        a.v[EXPERTS_USED] = *reinterpret_cast<const uint2*>(y + i);
        return a;
    }
    __device__ __forceinline__ float4 value(const Raw& a) const {
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (u32 j = 0u; j < EXPERT_SLOTS; j++) { o.x += p[j] * lo16(a.v[j].x); o.y += p[j] * hi16(a.v[j].x); o.z += p[j] * lo16(a.v[j].y); o.w += p[j] * hi16(a.v[j].y); }
        return o;
    }
};
extern "C" __global__ void pf_res_ffn(const u32* __restrict__ pid, const unsigned short* __restrict__ pplace, const float* __restrict__ pp, const u32* __restrict__ poff, const half* __restrict__ eo,
                                      const half* __restrict__ y, const float* __restrict__ pgain, const u32* __restrict__ rows, const float* __restrict__ hc_next_norm, const u8* __restrict__ hc_next_down,
                                      half* __restrict__ pres, float* __restrict__ plo, float* __restrict__ psq) {
    extern __shared__ __align__(16) u8 res_shared[];
    const u32 row0 = blockIdx.x / res_parts(rows[0]) * RROWS;
    if (row0 >= rows[0]) return;
    const i32 at = res_row(rows[0]);
    const u32 r = at < 0 ? row0 : (u32)at;
    ExpertOut out;
    out.eo = eo;
    out.y = y + (size_t)r * HIDDEN;
    #pragma unroll
    for (u32 j = 0u; j < EXPERTS_USED; j++) {
        const u32 id = pid[r * EXPERTS_USED + j];
        out.at[j] = poff[id] + pplace[(size_t)id * PT + r];
        out.p[j] = pp[r * EXPERT_SLOTS + j];
    }
    out.p[EXPERTS_USED] = pp[r * EXPERT_SLOTS + EXPERTS_USED];
    res_down<true>(*reinterpret_cast<ResStage*>(res_shared), out, at, rows, pgain, hc_next_norm, hc_next_down, pres, plo, psq);
}
// Layer 39: the output's mixer (BF16 `down`) is pf_last's, for the last row alone.
extern "C" __global__ void pf_res_ffn_last(const u32* __restrict__ pid, const unsigned short* __restrict__ pplace, const float* __restrict__ pp, const u32* __restrict__ poff, const half* __restrict__ eo,
                                      const half* __restrict__ y, const float* __restrict__ pgain, const u32* __restrict__ rows,
                                      half* __restrict__ pres, float* __restrict__ plo, float* __restrict__ psq) {
    extern __shared__ __align__(16) u8 res_shared[];
    const u32 row0 = blockIdx.x / res_parts(rows[0]) * RROWS;
    if (row0 >= rows[0]) return;
    const i32 at = res_row(rows[0]);
    const u32 r = at < 0 ? row0 : (u32)at;
    ExpertOut out;
    out.eo = eo;
    out.y = y + (size_t)r * HIDDEN;
    #pragma unroll
    for (u32 j = 0u; j < EXPERTS_USED; j++) {
        const u32 id = pid[r * EXPERTS_USED + j];
        out.at[j] = poff[id] + pplace[(size_t)id * PT + r];
        out.p[j] = pp[r * EXPERT_SLOTS + j];
    }
    out.p[EXPERTS_USED] = pp[r * EXPERT_SLOTS + EXPERTS_USED];
    res_down<true, ExpertOut, false>(*reinterpret_cast<ResStage*>(res_shared), out, at, rows, pgain, nullptr, nullptr, pres, plo, psq);
}
