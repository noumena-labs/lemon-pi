// The dense formats tile.cuh does not carry, as tile types the decode walks take (`load`, `BYTES`, `Act`, `tile_sb`).
#pragma once
#include "codes.cuh"

struct TileI4 : Codes<FMT_IQ4XS> {
    template<u32 R, u32 S> using Act = ActStage<R, S>;
    static constexpr bool SUPERBLOCK_STEP = true;
};
template<u32 R, u32 S> __device__ __forceinline__ void tile_sb(const TileI4& w, const ActStage<R, S>& a, u32 sb, float (&acc)[4], const Cols& m) {
    const u32 t = threadIdx.x & 3u;
    const CodeBook<FMT_IQ4XS> none{};
    i32 s[4] = {0, 0, 0, 0};
    #pragma unroll
    for (u32 j = 0u; j < 8u; j++) block_add(static_cast<const Codes<FMT_IQ4XS>&>(w), w.frag(none, j), j, a.b[sb * 8u + j][m.b][t], s);
    const float x0 = a.dx[sb][m.r0], x1 = a.dx[sb][m.r1];
    acc[0] += (w.d[0] * x0) * (float)s[0]; acc[1] += (w.d[0] * x1) * (float)s[1];
    acc[2] += (w.d[1] * x0) * (float)s[2]; acc[3] += (w.d[1] * x1) * (float)s[3];
}

// R rows of S superblocks as BF16 B fragments.
template<u32 R, u32 S> struct BfStage {
    static constexpr u32 COUNT = R;
    uint2 b[S * 16u][R][4];
    // Word w of row r: values 4 w .. 4 w + 3, pairs 2 q and 2 q + 1 of chunk w >> 2 (q = w & 3).
    __device__ __forceinline__ void put(u32 r, u32 w, const float4& v) {
        const u32 c = w >> 2, q = w & 3u, lo = bf16(v.x) | (bf16(v.y) << 16), hi = bf16(v.z) | (bf16(v.w) << 16);
        if (q < 2u) { b[c][r][2u * q].x = lo; b[c][r][2u * q + 1u].x = hi; }
        else { b[c][r][2u * q - 4u].y = lo; b[c][r][2u * q - 3u].y = hi; }
    }
    __device__ __forceinline__ void put(u32 r, u32 w, const float4& v, float) { put(r, w, v); }
    __device__ __forceinline__ void load(const float* __restrict__ x, const u32* __restrict__ = nullptr, u32 th = threadIdx.x, u32 n = blockDim.x, u32 rows = R) {
        for (u32 i = th; i < rows * S * 64u; i += n) put(i / (S * 64u), i % (S * 64u), reinterpret_cast<const float4*>(x)[i]);
    }
};
struct TileBF {
    template<u32 R, u32 S> using Act = BfStage<R, S>;
    static constexpr u32 BYTES = 8192u;
    static constexpr bool SUPERBLOCK_STEP = false;
    uint4 a[16];
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        #pragma unroll
        for (u32 c = 0u; c < 16u; c++) a[c] = __ldcs(reinterpret_cast<const uint4*>(p + 512u * c) + lane);
    }
};
template<u32 R, u32 S> __device__ __forceinline__ void tile_sb(const TileBF& w, const BfStage<R, S>& a, u32 sb, float (&acc)[4], const Cols& m) {
    const u32 t = threadIdx.x & 3u;
    #pragma unroll
    for (u32 c = 0u; c < 16u; c++) mma_16<true>(acc, w.a[c], a.b[sb * 16u + c][m.b][t]);
}
