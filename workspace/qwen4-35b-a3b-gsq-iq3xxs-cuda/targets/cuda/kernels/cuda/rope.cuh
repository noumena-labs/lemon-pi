// The partial rotary embedding: 64 of a key's dims, in pairs (i, i + 32).
#pragma once
#include "qwen4.cuh"

// 1e7^(-i / 32), the rotation's frequencies.
static const __device__ double ROPE_FREQ[32] = {
    1.0, 0.6042963902381329, 0.3651741272548377, 0.220673406908459,
    0.1333521432163324, 0.08058421877614819, 0.04869675251658631, 0.029427271762092817,
    0.01778279410038923, 0.010746078283213174, 0.006493816315762113, 0.003924189758484536,
    0.0023713737056616554, 0.0014330125702369627, 0.0008659643233600654, 0.0005232991146814947,
    0.00031622776601683794, 0.00019109529749704405, 0.00011547819846894582, 6.978305848598664e-05,
    4.216965034285822e-05, 2.5482967479793464e-05, 1.539926526059492e-05, 9.30572040929699e-06,
    5.623413251903491e-06, 3.3982083289425593e-06, 2.053525026457146e-06, 1.2409377607517195e-06,
    7.498942093324558e-07, 4.531583637600818e-07, 2.7384196342643614e-07, 1.6548170999431814e-07};
// A position of the prompt has three coordinates, time, height and width, and frequency i turns by coordinate i % 3.
struct Place {
    u32 at, h, w, row, shift;
    __device__ __forceinline__ Place(const uint4* __restrict__ images, u32 p) : h(0u), w(0u), row(0xffffffffu), shift(0u) {
        for (u32 i = 0u, n = images[0].x; i < n; i++) {
            const uint4 m = images[1u + i];
            if (p < m.x) break;
            const u32 k = p - m.x;
            if (k < m.y * m.z) { row = m.w + k; h = k / m.z; w = k % m.z; at = m.x - shift; return; }
            shift += m.y * m.z - max(m.y, m.z);
        }
        at = p - shift;
    }
    __device__ __forceinline__ u32 coordinate(u32 i) const { const u32 a = i % 3u; return at + (a == 1u ? h : a == 2u ? w : 0u); }
};
__device__ __forceinline__ void rope_cs(u32 at, u32 i, float& c, float& s) {
    double a = (double)at * ROPE_FREQ[i];
    a -= 6.283185307179586476925 * rint(a * 0.15915494309189533576888);
    sincosf((float)a, &s, &c);
}
