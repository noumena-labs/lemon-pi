// What turns token ids into values: the n-gram memory's hash and its table's rows.
#pragma once
#include "qwen4.cuh"

// A row of the n-gram table.
#define NGRAM_ROW 136u
__device__ __forceinline__ float ngram_value(const u8* row, u32 i) {
    const u8* p = row + (i >> 5) * 34u;
    return half_at(reinterpret_cast<const half*>(p), 0u) * (float)(signed char)p[2u + (i & 31u)];
}
// Values k and k + 1 (k even) of the 16 rows of 128 at `rows`, as the BF16 pair the n-gram memory's products read.
__device__ __forceinline__ u32 ngram_pair(const u8* rows, u32 k) {
    const u8* row = rows + (k >> 7) * NGRAM_ROW;
    const u32 a = __float_as_uint(ngram_value(row, k & 127u)), b = __float_as_uint(ngram_value(row, (k & 127u) + 1u));
    return ((a + 0x7fffu + ((a >> 16) & 1u)) >> 16) | ((b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u);
}

#define PLE_TOKEN_EOS 248044u
static const __device__ u64 PLE_MULT[3] = {23703573157769ull, 20109073645365ull, 8052911324071ull};
static const __device__ u32 PLE_OFFSET[16] = {0u, 10000019u, 20000098u, 30000201u, 40000322u, 50000461u, 60000602u, 70000771u,
                                              80000960u, 90001183u, 100001412u, 110001659u, 120001912u, 130002173u, 140002444u, 150002747u};
static const __device__ u32 PLE_SIZE[16] = {10000019u, 10000079u, 10000103u, 10000121u, 10000139u, 10000141u, 10000169u, 10000189u,
                                            10000223u, 10000229u, 10000247u, 10000253u, 10000261u, 10000271u, 10000303u, 10000339u};
// The ids a row hashes: its own and the two before it; from an EOS, or the start, back everything reads as EOS.
__device__ __forceinline__ void ple_ids(const u32* __restrict__ row_ids, const u32* __restrict__ all_ids, u32 p0, u32 r, u64 (&ctx)[3]) {
    ctx[0] = row_ids[r];
    bool cut = false;
    #pragma unroll
    for (u32 back = 1u; back < 3u; back++) {
        const u32 at = p0 + r;
        cut = cut || at < back;
        const u32 id = cut ? PLE_TOKEN_EOS : r >= back ? row_ids[r - back] : all_ids[at - back];
        cut = cut || id == PLE_TOKEN_EOS;
        ctx[back] = id;
    }
}
