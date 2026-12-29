// The experts' codebook formats as tensor-core operands, for a decode step's rows and a prompt's bands alike.
#pragma once
#include "tile.cuh"

// Four bytes of the eight in (a, b) by the nibbles of `sel`: three bits the byte, the fourth its sign bit replicated.
__device__ __forceinline__ u32 pick(u32 a, u32 b, u32 sel) { u32 r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel)); return r; }
template<u32 F> struct CodeBook;  // what a CTA stages
template<u32 F> struct Codes;  // a lane's part of a unit
__device__ __forceinline__ u32 book_at(const u32* p, u32 bytes) { return *reinterpret_cast<const u32*>(reinterpret_cast<const u8*>(p) + bytes); }
template<> struct CodeBook<FMT_IQ3XXS> {
    u32 book[256];
    __device__ __forceinline__ void stage(u32 th = threadIdx.x, u32 n = blockDim.x) { for (u32 i = th; i < 256u; i += n) book[i] = iq3xxs_grid[i]; }
};
template<> struct CodeBook<FMT_IQ3S> {
    u32 book[512];
    __device__ __forceinline__ void stage(u32 th = threadIdx.x, u32 n = blockDim.x) { for (u32 i = th; i < 512u; i += n) book[i] = iq3s_grid[i]; }
};
struct NoBook { u32 none; __device__ __forceinline__ void stage(u32 = 0u, u32 = 0u) {} };
template<> struct CodeBook<FMT_IQ4XS> : NoBook {};

// What the three share: the scales' word and d of rows g and g + 8.
struct Scales4 {
    static constexpr bool HALF = false;  // a scale a block
    u32 s[2];
    float d[2];
    __device__ __forceinline__ void load_scales(const u8* q, u32 g) {
        const uint2 v = __ldcs(reinterpret_cast<const uint2*>(q) + g);
        const u32 x = __ldcs(reinterpret_cast<const u32*>(q + 64u) + g);
        s[0] = v.x; s[1] = v.y;
        d[0] = __half2float(__ushort_as_half((unsigned short)x)); d[1] = __half2float(__ushort_as_half((unsigned short)(x >> 16)));
    }
    __device__ __forceinline__ i32 scale(u32 e, u32 j) const { return (i32)(((j ? s[e] >> (4u * j - 1u) : s[e] << 1) & 30u) | 1u); }
};
template<> struct Codes<FMT_IQ3XXS> : Scales4 {
    static constexpr u32 BYTES = 1568u;
    static constexpr float D = 0.25f;
    u32 w[8], x[2][2];  // codes; signs [k][j >> 2]
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        const uint4 a = __ldcs(reinterpret_cast<const uint4*>(p) + lane), b = __ldcs(reinterpret_cast<const uint4*>(p + 512u) + lane);
        w[0] = a.x; w[1] = a.y; w[2] = a.z; w[3] = a.w; w[4] = b.x; w[5] = b.y; w[6] = b.z; w[7] = b.w;
        const uint2 v = __ldcs(reinterpret_cast<const uint2*>(p + 1024u) + lane);
        const u32 lo = __ldcs(reinterpret_cast<const u32*>(p + 1280u) + lane), hi = __ldcs(reinterpret_cast<const unsigned short*>(p + 1408u) + lane);
        x[0][0] = v.x; x[0][1] = v.y;
        x[1][0] = lo & 0xffffffu; x[1][1] = (lo >> 24) | (hi << 8);
        #pragma unroll
        for (u32 i = 0u; i < 2u; i++) { u32 y = x[0][i] ^ x[1][i]; y ^= y >> 16; y ^= y >> 8; x[1][i] |= y << 24; }
        load_scales(p + 1472u, lane >> 2);
    }
    __device__ __forceinline__ u32 word(const CodeBook<FMT_IQ3XXS>& bk, u32 j, u32 e, u32 k) const {
        const u32 b = 2u * e + k, v = book_at(bk.book, (b ? w[j] >> (8u * b - 2u) : w[j] << 2) & 0x3fcu);
        const u32 n = (x[k][j >> 2] >> (2u * (j & 3u) + e)) & 0x01010101u;
        return (v ^ (n * 255u)) + n;
    }
    __device__ __forceinline__ uint4 frag(const CodeBook<FMT_IQ3XXS>& bk, u32 j) const { return make_uint4(word(bk, j, 0u, 0u), word(bk, j, 1u, 0u), word(bk, j, 0u, 1u), word(bk, j, 1u, 1u)); }
};
template<> struct Codes<FMT_IQ3S> : Scales4 {
    static constexpr u32 BYTES = 1760u;
    static constexpr float D = 1.0f;
    u32 w[13];  // nine of codes, four of signs
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        #pragma unroll
        for (u32 i = 0u; i < 3u; i++) {
            const uint4 a = __ldcs(reinterpret_cast<const uint4*>(p + 512u * i) + lane);
            w[4u * i] = a.x; w[4u * i + 1u] = a.y; w[4u * i + 2u] = a.z; w[4u * i + 3u] = a.w;
        }
        w[12] = __ldcs(reinterpret_cast<const u32*>(p + 1536u) + lane);
        load_scales(p + 1664u, lane >> 2);
    }
    // Code k of a combo as a byte offset.
    __device__ __forceinline__ u32 code(u32 c, u32 k) const {
        const u32 bit = 18u * c + 9u * k, i = bit >> 5, b = bit & 31u;
        return (b == 0u ? w[i] << 2 : b == 1u ? w[i] << 1 : b + 9u > 32u ? __funnelshift_r(w[i], w[i + 1u], b - 2u) : w[i] >> (b - 2u)) & 0x7fcu;
    }
    __device__ __forceinline__ u32 word(const CodeBook<FMT_IQ3S>& bk, u32 j, u32 e, u32 k) const {
        const u32 n = (w[9u + (j >> 1)] >> (4u * (j & 1u) + 2u * e + k)) & 0x01010101u;
        return book_at(bk.book, code(2u * j + e, k)) ^ (n * 254u);
    }
    __device__ __forceinline__ uint4 frag(const CodeBook<FMT_IQ3S>& bk, u32 j) const { return make_uint4(word(bk, j, 0u, 0u), word(bk, j, 1u, 0u), word(bk, j, 0u, 1u), word(bk, j, 1u, 1u)); }
};
template<> struct Codes<FMT_IQ4XS> {
    static constexpr bool HALF = false;
    static constexpr u32 BYTES = 2176u;
    static constexpr float D = 1.0f;
    u32 w[16], s[2][2];
    float d[2];
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        #pragma unroll
        for (u32 i = 0u; i < 4u; i++) {
            const uint4 a = __ldcs(reinterpret_cast<const uint4*>(p + 512u * i) + lane);
            w[4u * i] = a.x; w[4u * i + 1u] = a.y; w[4u * i + 2u] = a.z; w[4u * i + 3u] = a.w;
        }
        const uint4 v = __ldcs(reinterpret_cast<const uint4*>(p + 2048u) + (lane >> 2));
        // The scales less 32 as six-bit two's complement: the top bit of each flipped.
        s[0][0] = v.x ^ 0x20820820u; s[0][1] = v.y ^ 0x8208u; s[1][0] = v.z ^ 0x20820820u; s[1][1] = v.w ^ 0x8208u;
        d[0] = __half2float(__ushort_as_half((unsigned short)(v.y >> 16))); d[1] = __half2float(__ushort_as_half((unsigned short)(v.w >> 16)));
    }
    __device__ __forceinline__ i32 scale(u32 e, u32 j) const {
        if (j < 5u) return (i32)(s[e][0] << (26u - 6u * j)) >> 26;
        if (j == 5u) return (i32)(__funnelshift_l(s[e][0], s[e][1], 28u)) >> 26;
        return (i32)(s[e][1] << (58u - 6u * j)) >> 26;
    }
    // Codes 0, 2, .. 14 are -127 -83 -49 -22 1 25 53 89 and codes 1, 3, .. 15 -104 -65 -35 -10 13 38 69 113.
    __device__ __forceinline__ uint4 frag(const CodeBook<FMT_IQ4XS>&, u32 j) const {
        const u32 a = w[2u * j], b = w[2u * j + 1u], an = a ^ 0x88888888u, bn = b ^ 0x88888888u;
        const auto two = [](u32 n, u32 m) { return pick(0x1530527eu, 0x59351901u, n) ^ pick(0xf6ddbf98u, 0x7145260du, m); };
        return make_uint4(two(a, an), two(b, bn), two(a >> 16, an >> 16), two(b >> 16, bn >> 16));
    }
};

// The eight-value codebooks
template<u32 F> struct Field;
template<> struct Field<FMT_IQ1M> { static constexpr u32 BITS = 12u, INDEX = 11u, SIGNS = 0u, SCALE_BYTES = 6u; static constexpr bool HALF = true; };
template<> struct Field<FMT_IQ2XXS> { static constexpr u32 BITS = 15u, INDEX = 8u, SIGNS = 128u, SCALE_BYTES = 4u; static constexpr bool HALF = false; };
template<> struct Field<FMT_IQ2XS> { static constexpr u32 BITS = 16u, INDEX = 9u, SIGNS = 128u, SCALE_BYTES = 8u; static constexpr bool HALF = true; };
template<> struct Field<FMT_IQ2S> { static constexpr u32 BITS = 18u, INDEX = 10u, SIGNS = 256u, SCALE_BYTES = 8u; static constexpr bool HALF = true; };
__device__ __forceinline__ u32 nibbles(u32 bytes) {  // a byte's two low bits -> a nibble, four of them
    const u32 x = bytes | (bytes >> 4);
    return (x & 0x33u) | ((x >> 8) & 0x3300u);
}
// The places of an entry's eight values, value i in nibble i.
template<u32 F> struct FieldBook {
    static constexpr u32 N = 1u << Field<F>::INDEX, S = Field<F>::SIGNS;
    u32 book[N], signs[S ? S : 1u];
    __device__ __forceinline__ void stage(u32 th = threadIdx.x, u32 n = blockDim.x) {
        if constexpr (F == FMT_IQ1M) {
            for (u32 i = th; i < N; i += n) { const u32 v = iq1s_grid_gpu[i]; book[i] = nibbles(v & 0x03030303u) | (nibbles((v >> 4) & 0x03030303u) << 16); }
        } else {
            for (u32 i = th; i < N; i += n) {
                const uint64_t v = F == FMT_IQ2XXS ? iq2xxs_grid[i] : F == FMT_IQ2XS ? iq2xs_grid[i] : iq2s_grid[i];
                book[i] = nibbles(((u32)v >> 4) & 0x03030303u) | (nibbles(((u32)(v >> 32) >> 4) & 0x03030303u) << 16);
            }
            for (u32 i = th; i < S; i += n) {  // sign k on bit 2 of nibble k
                const u32 b = S == 128u ? i | ((__popc(i) & 1u) << 7) : i;
                u32 x = 0u;
                #pragma unroll
                for (u32 k = 0u; k < 8u; k++) x |= ((b >> k) & 1u) << (4u * k + 2u);
                signs[i] = x;
            }
        }
    }
};
template<> struct CodeBook<FMT_IQ1M> : FieldBook<FMT_IQ1M> {};
template<> struct CodeBook<FMT_IQ2XXS> : FieldBook<FMT_IQ2XXS> {};
template<> struct CodeBook<FMT_IQ2XS> : FieldBook<FMT_IQ2XS> {};
template<> struct CodeBook<FMT_IQ2S> : FieldBook<FMT_IQ2S> {};

template<u32 F> struct FieldCodes {
    typedef Field<F> Q;
    static constexpr bool HALF = Q::HALF;
    static constexpr u32 BITS = Q::BITS, CODES = 64u * BITS, BYTES = CODES + 16u * Q::SCALE_BYTES + 32u;
    static constexpr float D = 0.125f;
    u32 w[(BITS + 1u) / 2u + 1u], s[2][2];
    float d[2];
    __device__ __forceinline__ void load(const u8* p, u32 lane) {
        const u32 g = lane >> 2;
        u32 i = 0u;  // half words of the lane's
        #pragma unroll
        for (; i + 8u <= BITS; i += 8u) { const uint4 v = __ldcs(reinterpret_cast<const uint4*>(p + 64u * i) + lane); w[i / 2u] = v.x; w[i / 2u + 1u] = v.y; w[i / 2u + 2u] = v.z; w[i / 2u + 3u] = v.w; }
        if constexpr ((BITS & 4u) != 0u) { constexpr u32 A = BITS & ~7u; const uint2 v = __ldcs(reinterpret_cast<const uint2*>(p + 64u * A) + lane); w[A / 2u] = v.x; w[A / 2u + 1u] = v.y; }
        if constexpr ((BITS & 2u) != 0u) { constexpr u32 A = BITS & ~3u; w[A / 2u] = __ldcs(reinterpret_cast<const u32*>(p + 64u * A) + lane); }
        if constexpr ((BITS & 1u) != 0u) { constexpr u32 A = BITS & ~1u; w[A / 2u] = __ldcs(reinterpret_cast<const unsigned short*>(p + 64u * A) + lane); }
        w[(BITS + 1u) / 2u] = 0u;
        const u8* q = p + CODES;
        if constexpr (Q::SCALE_BYTES == 4u) { const uint2 v = __ldcs(reinterpret_cast<const uint2*>(q) + g); s[0][0] = v.x; s[1][0] = v.y; s[0][1] = s[1][1] = 0u; }
        else if constexpr (Q::SCALE_BYTES == 8u) { const uint4 v = __ldcs(reinterpret_cast<const uint4*>(q) + g); s[0][0] = v.x; s[0][1] = v.y; s[1][0] = v.z; s[1][1] = v.w; }
        else {  // two rows of 48 bits: a plane of eight bytes and one of four
            const uint2 v = __ldcs(reinterpret_cast<const uint2*>(q) + g);
            const u32 x = __ldcs(reinterpret_cast<const u32*>(q + 64u) + g);
            s[0][0] = v.x; s[0][1] = v.y & 0xffffu; s[1][0] = (v.y >> 16) | (x << 16); s[1][1] = x >> 16;
        }
        const u32 v = __ldcs(reinterpret_cast<const u32*>(q + 16u * Q::SCALE_BYTES) + g);
        d[0] = __half2float(__ushort_as_half((unsigned short)v)); d[1] = __half2float(__ushort_as_half((unsigned short)(v >> 16)));
    }
    // The field of row g + 8 e at block j, from bit 2 (a byte offset into a table of words).
    __device__ __forceinline__ u32 code4(u32 j, u32 e) const {
        const u32 bit = BITS * (2u * j + e);
        if (bit == 0u) return w[0] << 2;
        const u32 i = (bit - 2u) >> 5, b = (bit - 2u) & 31u;
        return b + BITS + 2u > 32u ? __funnelshift_r(w[i], w[i + 1u], b) : w[i] >> b;
    }
    // 2 s + 1 of row g + 8 e: k the block (IQ2_XXS) or the half block 2 j + y.
    __device__ __forceinline__ i32 scale(u32 e, u32 k) const {
        if constexpr (F == FMT_IQ1M) { const u32 b = 3u * k, lo = s[e][0], hi = s[e][1]; return (i32)((((b < 30u ? lo >> b : b == 30u ? (lo >> 30) | (hi << 2) : hi >> (b - 32u)) & 7u) << 1) | 1u); }
        else return (i32)((((s[e][k >> 3] >> (4u * (k & 7u))) & 15u) << 1) | 1u);
    }
    // Block j's A fragment: rows g (x, z) and g + 8 (y, w), values 0..3 and 4..7 of group t.
    __device__ __forceinline__ uint4 frag(const CodeBook<F>& bk, u32 j) const {
        const u32 f0 = code4(j, 0u), f1 = code4(j, 1u);
        constexpr u32 IX = (4u << Q::INDEX) - 4u;
        if constexpr (F == FMT_IQ1M) {
            const u32 v0 = book_at(bk.book, f0 & IX), v1 = book_at(bk.book, f1 & IX);
            const u32 k0 = (f0 >> 13) & 1u ? 0x0007fff7u : 0x000901f9u, k1 = (f1 >> 13) & 1u ? 0x0007fff7u : 0x000901f9u;
            return make_uint4(pick(k0, 0u, v0), pick(k1, 0u, v1), pick(k0, 0u, v0 >> 16), pick(k1, 0u, v1 >> 16));
        } else {
            constexpr u32 SX = 4u * Q::SIGNS - 4u;
            const u32 v0 = book_at(bk.book, f0 & IX) | book_at(bk.signs, (f0 >> Q::INDEX) & SX), v1 = book_at(bk.book, f1 & IX) | book_at(bk.signs, (f1 >> Q::INDEX) & SX);
            const auto word = [](u32 sel) { return pick(0x002b1908u, 0x00d5e7f8u, sel); };
            return make_uint4(word(v0), word(v1), word(v0 >> 16), word(v1 >> 16));
        }
    }
};
template<> struct Codes<FMT_IQ1M> : FieldCodes<FMT_IQ1M> {};
template<> struct Codes<FMT_IQ2XXS> : FieldCodes<FMT_IQ2XXS> {};
template<> struct Codes<FMT_IQ2XS> : FieldCodes<FMT_IQ2XS> {};
template<> struct Codes<FMT_IQ2S> : FieldCodes<FMT_IQ2S> {};

// A unit's block products, scaled and summed: s[2 e + i] += scale .
template<class C, class B> __device__ __forceinline__ void block_add(const C& c, const uint4& f, u32 j, const B& b, i32 (&s)[4]) {
    if constexpr (C::HALF) {
        const bool second = (threadIdx.x & 2u) != 0u;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        i32 r[4], q[4];
        mma_s8(r, second ? z : f, b.x, b.y);
        mma_s8(q, second ? f : z, b.x, b.y);
        const i32 a0 = c.scale(0u, 2u * j), a1 = c.scale(1u, 2u * j), b0 = c.scale(0u, 2u * j + 1u), b1 = c.scale(1u, 2u * j + 1u);
        s[0] += a0 * r[0] + b0 * q[0]; s[1] += a0 * r[1] + b0 * q[1]; s[2] += a1 * r[2] + b1 * q[2]; s[3] += a1 * r[3] + b1 * q[3];
    } else {
        i32 r[4];
        mma_s8(r, f, b.x, b.y);
        const i32 s0 = c.scale(0u, j), s1 = c.scale(1u, j);
        s[0] += s0 * r[0]; s[1] += s0 * r[1]; s[2] += s1 * r[2]; s[3] += s1 * r[3];
    }
}

// A unit of an expert's matrix against superblock `sb` of the stage: acc[2 e + i] += row g + 8 e . output row i.
template<u32 F> struct ExpertUnit : Codes<F> {
    template<class A> __device__ __forceinline__ void mul(const CodeBook<F>& bk, const A& a, u32 sb, const Cols& m, float (&acc)[4]) const {
        const u32 t = threadIdx.x & 3u;
        i32 s[4] = {0, 0, 0, 0};
        #pragma unroll
        for (u32 j = 0u; j < 8u; j++) block_add(static_cast<const Codes<F>&>(*this), this->frag(bk, j), j, a.b[sb * 8u + j][m.b][t], s);
        const float x0 = a.dx[sb][m.r0] * Codes<F>::D, x1 = a.dx[sb][m.r1] * Codes<F>::D;
        acc[0] += (this->d[0] * x0) * (float)s[0]; acc[1] += (this->d[0] * x1) * (float)s[1];
        acc[2] += (this->d[1] * x0) * (float)s[2]; acc[3] += (this->d[1] * x1) * (float)s[3];
    }
};
template<u32 F> constexpr u32 EXPERT_TILE = ExpertUnit<F>::BYTES;
// Sixteen rows of an expert's gate or up (eight superblocks) against the stage.
template<u32 F, class A> __device__ __forceinline__ void expert_rows(const u8* p, const CodeBook<F>& bk, const A& a, const Cols& m, float (&acc)[4]) {
    const u32 lane = threadIdx.x & 31u;
    ExpertUnit<F> w;
    w.load(p, lane);
    #pragma unroll 1
    for (u32 s = 0u; s < 8u; s++) {
        ExpertUnit<F> next = w;
        if (s < 7u) next.load(p + (s + 1u) * EXPERT_TILE<F>, lane);
        w.mul(bk, a, s, m, acc);
        w = next;
    }
}
