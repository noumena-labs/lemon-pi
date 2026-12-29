// A step verifies a tree of drafts (dflash.cu df_select).
#pragma once
#include "qwen4.cuh"

__device__ __forceinline__ u32 tree_anc(const u32* tree, u32 r) { return tree[r] & 0xffu; }
__device__ __forceinline__ u32 tree_depth(const u32* tree, u32 r) { return (tree[r] >> 8) & 0xffu; }
__device__ __forceinline__ u32 tree_parent(const u32* tree, u32 r) { return (tree[r] >> 16) & 0xffu; }
// The row `back` places before row r on its path, or ROWS when that position is before the step.
__device__ __forceinline__ u32 tree_back(const u32* tree, u32 r, u32 back) {
    if (back > tree_depth(tree, r)) return ROWS;
    for (u32 j = 0u; j < back; j++) r = tree_parent(tree, r);
    return r;
}

// The step before's accepted rows to their positions.
template<class F> __device__ __forceinline__ void tree_moves(const u32* __restrict__ cursor, const u32* __restrict__ gdn_prev, const u32* __restrict__ tree_path, u32 elements, F move) {
    const u32 prev = gdn_prev[0], n = min(cursor[0] - prev, ROWS);
    u32 path[ROWS];
    bool any = false;
    #pragma unroll
    for (u32 k = 1u; k < ROWS; k++) { path[k] = tree_path[k]; any = any || (k < n && path[k] > k); }
    if (!any) return;
    for (u32 e = blockIdx.x * blockDim.x + threadIdx.x; e < elements; e += gridDim.x * blockDim.x) {
        #pragma unroll
        for (u32 k = 1u; k < ROWS; k++) if (k < n && path[k] > k) move(e, prev + path[k], prev + k);
    }
}
