#pragma once
// Qwen3.8-27B GSQ/RCO mixed-format CUDA primitives.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "iq_tables.cuh"

typedef unsigned int u32;
typedef int i32;

#define FULL_MASK 0xffffffffu
#define WG_SIZE 256u
#define NUM_SG 8u
#define HIDDEN 5120u
#define Q_WIDTH 6144u
#define KV_WIDTH 1024u
#define HEAD_DIM 256u
#define INTERMEDIATE 17408u
#define VOCAB 248320u
#define GROUP_SIZE 6u
#define Q_HEADS 24u
#define KV_HEADS 4u
#define ROT_DIMS 64u
#define GDN_VHEADS 48u
#define GDN_KHEADS 16u
#define GDN_HDIM 128u
#define GDN_KDIM 2048u
#define GDN_VDIM 6144u
#define CONV_DIM 10240u
#define NUM_VOCAB_WGS 960u
#define EPS 1e-6f
#define NEG_INF -3.4e38f
#define BPR_H 160u
#define BPR_QW 192u
#define H4 1280u
#define Q4 1536u
#define BPR_I 544u
#define I4 4352u
#define HD4 64u

#define FMT_Q6K 5u
#define FMT_Q2K 8u
#define FMT_IQ2XXS 9u
#define FMT_IQ2XS 10u
#define FMT_IQ2S 11u
#define FMT_IQ1M 13u
#define FMT_IQ3S_AL 14u
#define FMT_IQ3XXS_AL 15u
#define FMT_IQ4XS_AL 16u
#define FMT_Q4K_AL 17u
// The DFlash2 drafter's projections in GPTQ's own shape, `gptq.lanes.tiles`.
#define FMT_GPTQ_AL 18u
__device__ __forceinline__ const uint4* gptq_record(const uint4* w, u32 sbi) { return w + (size_t)(sbi >> 4u) * 132u; }
__host__ __device__ __forceinline__ u32 sb_index(u32 row, u32 sb, u32 S) { return ((row >> 4u) * S + sb) * 16u + (row & 15u); }

__device__ __constant__ unsigned char QG_FMT[64] = {
    255,255,255,9,255,255,255,8,255,255,255,8,255,255,255,8,255,255,255,8,255,255,255,14,255,255,255,16,255,255,255,8,255,255,255,14,255,255,255,14,255,255,255,16,255,255,255,15,255,255,255,15,255,255,255,15,255,255,255,8,255,255,255,17};
__device__ __constant__ unsigned char WQKV_FMT[64] = {
    16,14,15,255,14,14,14,255,14,14,15,255,15,15,10,255,15,14,8,255,15,14,15,255,14,15,14,255,14,15,14,255,16,14,14,255,16,14,16,255,14,15,16,255,16,14,15,255,15,17,16,255,14,14,16,255,14,14,9,255,14,15,16,255};
__device__ __constant__ unsigned char K_FMT[64] = {
    255,255,255,14,255,255,255,16,255,255,255,11,255,255,255,17,255,255,255,15,255,255,255,17,255,255,255,16,255,255,255,16,255,255,255,16,255,255,255,16,255,255,255,17,255,255,255,16,255,255,255,17,255,255,255,17,255,255,255,16,255,255,255,16};
__device__ __constant__ unsigned char Z_FMT[64] = {
    16,15,14,255,15,14,14,255,14,8,8,255,8,8,15,255,16,11,15,255,17,16,14,255,14,14,16,255,14,15,14,255,14,14,15,255,14,17,14,255,15,14,15,255,16,15,14,255,11,14,16,255,16,17,16,255,16,14,16,255,16,16,14,255};
__device__ __constant__ unsigned char V_FMT[64] = {
    255,255,255,14,255,255,255,14,255,255,255,15,255,255,255,14,255,255,255,14,255,255,255,17,255,255,255,17,255,255,255,17,255,255,255,17,255,255,255,16,255,255,255,17,255,255,255,17,255,255,255,17,255,255,255,17,255,255,255,14,255,255,255,14};
__device__ __constant__ unsigned char O_FMT[64] = {
    255,255,255,14,255,255,255,15,255,255,255,14,255,255,255,14,255,255,255,14,255,255,255,14,255,255,255,14,255,255,255,14,255,255,255,16,255,255,255,17,255,255,255,16,255,255,255,14,255,255,255,17,255,255,255,17,255,255,255,14,255,255,255,14};
__device__ __constant__ unsigned char SSMO_FMT[64] = {
    16,17,16,255,14,16,14,255,15,15,14,255,14,14,14,255,14,15,14,255,14,14,14,255,14,14,14,255,16,16,16,255,16,15,14,255,16,16,14,255,16,14,14,255,16,14,17,255,17,17,16,255,16,16,16,255,17,16,17,255,14,14,14,255};
__device__ __constant__ unsigned char GATE_FMT[64] = {
    10,10,15,15,15,14,14,11,15,11,15,10,11,13,9,15,10,11,15,15,15,15,15,14,14,14,15,15,8,15,15,15,15,15,15,15,14,17,14,16,16,14,14,16,14,14,14,17,16,15,16,14,16,16,16,14,14,16,16,16,16,16,16,16};
__device__ __constant__ unsigned char UP_FMT[64] = {
    9,9,14,15,15,11,14,15,15,14,15,15,10,11,11,15,15,14,11,15,15,15,14,14,14,14,16,16,14,15,15,15,15,11,16,14,17,16,15,14,16,15,16,16,16,15,14,14,14,14,14,14,14,14,14,14,14,16,17,14,14,14,17,16};
__device__ __constant__ unsigned char DOWN_FMT[64] = {
    11,14,14,14,15,16,14,11,15,14,11,10,15,15,11,10,8,10,14,14,15,16,14,14,16,14,14,14,17,15,14,14,14,15,14,16,16,16,16,16,16,14,17,14,16,14,14,16,14,16,16,17,17,17,16,16,17,16,16,16,16,16,14,16};

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(FULL_MASK,v,16); v += __shfl_xor_sync(FULL_MASK,v,8);
    v += __shfl_xor_sync(FULL_MASK,v,4); v += __shfl_xor_sync(FULL_MASK,v,2);
    return v + __shfl_xor_sync(FULL_MASK,v,1);
}
__device__ __forceinline__ float warp_max(float v) {
    v=fmaxf(v,__shfl_xor_sync(FULL_MASK,v,16)); v=fmaxf(v,__shfl_xor_sync(FULL_MASK,v,8));
    v=fmaxf(v,__shfl_xor_sync(FULL_MASK,v,4)); v=fmaxf(v,__shfl_xor_sync(FULL_MASK,v,2));
    return fmaxf(v,__shfl_xor_sync(FULL_MASK,v,1));
}
__device__ __forceinline__ float bcast0(float v) { return __shfl_sync(FULL_MASK,v,0); }
__device__ __forceinline__ float4 warp_sum4(float4 v) { return make_float4(warp_sum(v.x),warp_sum(v.y),warp_sum(v.z),warp_sum(v.w)); }
// Four warp sums as a reduce-scatter.
__device__ __forceinline__ float warp_sum4_scatter(float4 v) {
    const u32 lane = threadIdx.x & 31u;
    const bool b4 = lane & 16u, b3 = lane & 8u;
    float a0 = b4 ? v.z : v.x, a1 = b4 ? v.w : v.y;
    a0 += __shfl_xor_sync(FULL_MASK, b4 ? v.x : v.z, 16);
    a1 += __shfl_xor_sync(FULL_MASK, b4 ? v.y : v.w, 16);
    float k = b3 ? a1 : a0;
    k += __shfl_xor_sync(FULL_MASK, b3 ? a0 : a1, 8);
    k += __shfl_xor_sync(FULL_MASK, k, 4);
    k += __shfl_xor_sync(FULL_MASK, k, 2);
    return k + __shfl_xor_sync(FULL_MASK, k, 1);
}
// warp_sum4 by reduce-scatter and all-gather: every lane gets the four sums, bit for bit warp_sum4's, in nine shuffles.
__device__ __forceinline__ float4 warp_sum4_all(float4 v) {
    const u32 lane = threadIdx.x & 31u;
    const bool b4 = lane & 16u, b3 = lane & 8u;
    const float k = warp_sum4_scatter(v), o = __shfl_xor_sync(FULL_MASK, k, 8);
    const float p0 = b3 ? o : k, p1 = b3 ? k : o;  // values 2 b4, 2 b4 + 1
    const float q0 = __shfl_xor_sync(FULL_MASK, p0, 16), q1 = __shfl_xor_sync(FULL_MASK, p1, 16);
    return b4 ? make_float4(q0, q1, p0, p1) : make_float4(p0, p1, q0, q1);
}
__device__ __forceinline__ float dot4(float4 a,float4 b) { return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w; }
__device__ __forceinline__ float4 f4_mul(float4 a,float b) { return make_float4(a.x*b,a.y*b,a.z*b,a.w*b); }
__device__ __forceinline__ float silu(float v) { return v/(1.0f+__expf(-v)); }
__device__ __forceinline__ float sigmoidf_(float v) { return 1.0f/(1.0f+__expf(-v)); }
__device__ __forceinline__ bool better_value(float v,u32 i,float cv,u32 ci) { return v>cv || (v==cv && i<ci); }
__device__ __forceinline__ float4 load_h4(const __half2* p,u32 i) { float2 a=__half22float2(p[2*i]),b=__half22float2(p[2*i+1]);return make_float4(a.x,a.y,b.x,b.y); }
__device__ __forceinline__ u32 k_t_index(u32 row,u32 pos,u32 max_seq) { u32 h=row/HEAD_DIM,d=row%HEAD_DIM;return 4u*((h*HD4+d/4u)*max_seq+pos)+(d&3u); }

// q8_0 K/V cache The opt-in KV format (`tuning.kv_format = 1`).
#define KV8_BLOCKS (KV_WIDTH / 32u)
__device__ __forceinline__ size_t kv8_k_scales(u32 max_seq) { return (size_t)max_seq * KV_WIDTH; }
__device__ __forceinline__ size_t kv8_v_values(u32 max_seq) { return (size_t)max_seq * (KV_WIDTH + 2u * KV8_BLOCKS); }
__device__ __forceinline__ size_t kv8_v_scales(u32 max_seq) { return (size_t)max_seq * (2u * KV_WIDTH + 2u * KV8_BLOCKS); }
__device__ __forceinline__ float4 i8x4_scaled(u32 q, float d) {
    return make_float4((float)(signed char)(q & 0xffu) * d, (float)(signed char)((q >> 8u) & 0xffu) * d,
                       (float)(signed char)((q >> 16u) & 0xffu) * d, (float)(signed char)(q >> 24u) * d);
}
// One block, one value per lane of a full warp: this lane's q, and the block's scale in `d`.
__device__ __forceinline__ int q8_0_lane(float x, float& d) {
    const float amax = warp_max(fabsf(x));
    d = __half2float(__float2half_rn(__fdiv_rn(amax, 127.0f)));
    const float id = amax != 0.0f ? __fdiv_rn(127.0f, amax) : 0.0f;
    return __float2int_rn(__fmul_rn(x, id));
}
__device__ __forceinline__ u32 k8_word(const unsigned char* kv8, u32 h, u32 w, u32 key, u32 max_seq) {
    return reinterpret_cast<const u32*>(kv8)[(size_t)(h * HD4 + w) * max_seq + key];
}
// The scale of 32-dim block `b` of head `h`'s K at `key`.
__device__ __forceinline__ float k8_scale(const unsigned char* kv8, u32 h, u32 b, u32 key, u32 max_seq) {
    return __half2float(reinterpret_cast<const __half*>(kv8 + kv8_k_scales(max_seq))[(size_t)key * KV8_BLOCKS + h * (HEAD_DIM / 32u) + b]);
}
__device__ __forceinline__ uint4 v8_halves(const unsigned char* kv8, u32 h, u32 col, u32 slot, u32 max_seq) {
    const size_t e = (size_t)slot * KV_WIDTH + h * HEAD_DIM + 8u * col;
    const uint2 q = *reinterpret_cast<const uint2*>(kv8 + kv8_v_values(max_seq) + e);
    const float d = __half2float(reinterpret_cast<const __half*>(kv8 + kv8_v_scales(max_seq))[e / 32u]);
    const float4 lo = i8x4_scaled(q.x, d), hi = i8x4_scaled(q.y, d);
    uint4 o;
    *reinterpret_cast<__half2*>(&o.x) = __floats2half2_rn(lo.x, lo.y);
    *reinterpret_cast<__half2*>(&o.y) = __floats2half2_rn(lo.z, lo.w);
    *reinterpret_cast<__half2*>(&o.z) = __floats2half2_rn(hi.x, hi.y);
    *reinterpret_cast<__half2*>(&o.w) = __floats2half2_rn(hi.z, hi.w);
    return o;
}
// Four values of a q8_0 block as its int8 word.
__device__ __forceinline__ u32 i8x4_pack_rn(float4 x, float id) {
    return ((u32)__float2int_rn(__fmul_rn(x.x, id)) & 0xffu) | (((u32)__float2int_rn(__fmul_rn(x.y, id)) & 0xffu) << 8u) |
           (((u32)__float2int_rn(__fmul_rn(x.z, id)) & 0xffu) << 16u) | ((u32)__float2int_rn(__fmul_rn(x.w, id)) << 24u);
}
// Quantize K dim `dim` of head `h` at position `p` (the warp holds its whole block) and store it when `store`.
__device__ __forceinline__ float kv8_k(unsigned char* kv, u32 h, u32 dim, u32 p, u32 max_seq, float x, bool store) {
    float d;
    const int q = q8_0_lane(x, d);
    if (store) {
        kv[((size_t)(h * HD4 + dim / 4u) * max_seq + p) * 4u + (dim & 3u)] = (unsigned char)(signed char)q;
        if ((dim & 31u) == 0u)
            reinterpret_cast<__half*>(kv + kv8_k_scales(max_seq))[(size_t)p * KV8_BLOCKS + (h * HEAD_DIM + dim) / 32u] = __float2half_rn(d);
    }
    return (float)q * d;
}
// Quantize and store head `h`'s V at position `p` from its f32 row.
__device__ __forceinline__ void kv8_v_head(const float* v_row, u32 h, u32 p, unsigned char* kv, u32 max_seq) {
    #pragma unroll
    for (u32 half = 0u; half < 2u; ++half) {
        const u32 dim = threadIdx.x + half * (HEAD_DIM / 2u);
        float d;
        const int q = q8_0_lane(v_row[h * HEAD_DIM + dim], d);
        const size_t e = (size_t)p * KV_WIDTH + h * HEAD_DIM + dim;
        kv[kv8_v_values(max_seq) + e] = (unsigned char)(signed char)q;
        if ((dim & 31u) == 0u) reinterpret_cast<__half*>(kv + kv8_v_scales(max_seq))[e / 32u] = __float2half_rn(d);
    }
}
__device__ __forceinline__ u32 u4(const uint4* p,u32 i) { uint4 v=__ldcs(p+(i>>2u));return (i&3u)==0?v.x:(i&3u)==1?v.y:(i&3u)==2?v.z:v.w; }
__device__ __forceinline__ u32 c4(uint4 v,u32 i) { return i==0?v.x:i==1?v.y:i==2?v.z:v.w; }
__device__ __forceinline__ float hlow(u32 w) { return __half2float(*reinterpret_cast<__half*>(&w)); }
__device__ __forceinline__ float hhalf(u32 w,u32 hi) { __half2 h=*reinterpret_cast<__half2*>(&w);float2 f=__half22float2(h);return hi?f.y:f.x; }

__device__ __forceinline__ u32 q8_pack(float4 v,float id) {
    return (u32)(__float2int_rn(v.x*id)&255)|((u32)(__float2int_rn(v.y*id)&255)<<8)|((u32)(__float2int_rn(v.z*id)&255)<<16)|((u32)(__float2int_rn(v.w*id)&255)<<24);
}
__device__ __forceinline__ float4 normalized4(const float4* x,const float4* norm,u32 word,float scale) {
    float4 v=x[word],n=norm[word];return make_float4(v.x*scale*n.x,v.y*scale*n.y,v.z*scale*n.z,v.w*scale*n.w);
}
__device__ __forceinline__ void q8_quant_word(u32 word,float4 v,u32 bpr,u32* kq,i32* ksum,float* kd) {
    float a=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,1));a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,2));a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,4));
    float d=__fdiv_rn(a,127.0f),id=d!=0.0f?__fdiv_rn(1.0f,d):0.0f;u32 q=q8_pack(v,id),block=word>>3u;
    kq[(word&7u)*bpr+block]=q;i32 sum=__dp4a((i32)q,0x01010101,0);
    sum+=__shfl_xor_sync(FULL_MASK,sum,1);sum+=__shfl_xor_sync(FULL_MASK,sum,2);sum+=__shfl_xor_sync(FULL_MASK,sum,4);
    if((word&7u)==0u){ksum[block]=sum;kd[block]=__half2float(__float2half_rn(d));}
}
// q8_quant_word's arithmetic for a caller with its own layout: the word, its block's sum and f16-rounded scale.
struct Q8Word{u32 q;i32 sum;float d;};
__device__ __forceinline__ Q8Word q8_word(float4 v) {
    float a=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,1));a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,2));a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,4));
    float d=__fdiv_rn(a,127.0f),id=d!=0.0f?__fdiv_rn(1.0f,d):0.0f;u32 q=q8_pack(v,id);i32 sum=__dp4a((i32)q,0x01010101,0);
    sum+=__shfl_xor_sync(FULL_MASK,sum,1);sum+=__shfl_xor_sync(FULL_MASK,sum,2);sum+=__shfl_xor_sync(FULL_MASK,sum,4);
    return {q,sum,__half2float(__float2half_rn(d))};
}
// Block-contiguous q8_1 staging, the rows kernels' layout.
__device__ __forceinline__ u32 q8_bc_index(u32 block,u32 j){return 8u*block+(((j>>2u)^((block>>2u)&1u))<<2u)+(j&3u);}
__device__ __forceinline__ void q8_quant_word_bc(u32 word,float4 v,u32* kq,i32* ksum,float* kd) {
    float a=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,1));a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,2));a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,4));
    float d=__fdiv_rn(a,127.0f),id=d!=0.0f?__fdiv_rn(1.0f,d):0.0f;u32 q=q8_pack(v,id),block=word>>3u;
    kq[q8_bc_index(block,word&7u)]=q;i32 sum=__dp4a((i32)q,0x01010101,0);
    sum+=__shfl_xor_sync(FULL_MASK,sum,1);sum+=__shfl_xor_sync(FULL_MASK,sum,2);sum+=__shfl_xor_sync(FULL_MASK,sum,4);
    if((word&7u)==0u){ksum[block]=sum;kd[block]=__half2float(__float2half_rn(d));}
}
// One activation block's eight words in either layout: plane-major (LAYOUT 0) or block-contiguous (1).
template<u32 LAYOUT>
__device__ __forceinline__ void load_act_block(const u32* act,u32 bpr,u32 kk,uint4& a0,uint4& a1){
    if constexpr(LAYOUT==0){a0=make_uint4(act[kk],act[bpr+kk],act[2*bpr+kk],act[3*bpr+kk]);a1=make_uint4(act[4*bpr+kk],act[5*bpr+kk],act[6*bpr+kk],act[7*bpr+kk]);}
    else{const uint4* av=reinterpret_cast<const uint4*>(act+8u*kk);const u32 sw=(kk>>2u)&1u;a0=av[sw];a1=av[sw^1u];}
}
__device__ __forceinline__ float rms_scale(const float4* x,u32 lidx,float* sg) {
    float s=0;for(u32 w=lidx;w<H4;w+=WG_SIZE){float4 v=x[w];s+=dot4(v,v);}s=warp_sum(s);if((lidx&31u)==0)sg[lidx>>5u]=s;__syncthreads();float r=0;
    if((lidx&31u)==0){float t=0;for(u32 i=0;i<NUM_SG;i++)t+=sg[i];r=rsqrtf(t/(float)HIDDEN+EPS);}return bcast0(r);
}
__device__ __forceinline__ void stage_norm_k(const float4* x,const float4* norm,float scale,u32 lidx,u32* kq,i32* ksum,float* kd) {
    for(u32 word=lidx;word<H4;word+=WG_SIZE)q8_quant_word(word,normalized4(x,norm,word,scale),BPR_H,kq,ksum,kd);
    __syncthreads();
}
__device__ __forceinline__ void stage_raw_k(const float4* src,u32 bpr,u32 lidx,u32* kq,i32* ksum,float* kd) {
    for(u32 word=lidx;word<8u*bpr;word+=WG_SIZE)q8_quant_word(word,src[word],bpr,kq,ksum,kd);
    __syncthreads();
}
__device__ __forceinline__ int2 iq4_quads(u32 q4) {const u32 t0=0xBFAD9881u,t1=0xF6EADDCFu,t2=0x26190D01u,t3=0x71594535u,sel=0x32103210u|((q4&0x88888888u)>>1);u32 lo0=__byte_perm(t0,t1,q4),hi0=__byte_perm(t2,t3,q4),lo1=__byte_perm(t0,t1,q4>>16),hi1=__byte_perm(t2,t3,q4>>16),a=__byte_perm(lo0,hi0,sel),b=__byte_perm(lo1,hi1,sel>>16);return make_int2(__byte_perm(a,b,0x6420),__byte_perm(a,b,0x7531));}
// The lane-major block's four lane words (nib_lm_word): fragment words t and t + 4 of lane t.
__device__ __forceinline__ int dot_iq4_lm(uint4 w,uint4 a0,uint4 a1){int s=0;for(u32 t=0;t<4;t++){int2 q=iq4_quads(c4(w,t));s=__dp4a(q.x,(i32)c4(a0,t),s);s=__dp4a(q.y,(i32)c4(a1,t),s);}return s;}
__device__ __forceinline__ int dot_q4_lm(uint4 w,uint4 a0,uint4 a1){int s=0;for(u32 t=0;t<4;t++){u32 x=c4(w,t);s=__dp4a((i32)(x&0x0f0f0f0fu),(i32)c4(a0,t),s);s=__dp4a((i32)((x>>4)&0x0f0f0f0fu),(i32)c4(a1,t),s);}return s;}

// IQ codebooks a matvec reads per K32 block.
struct Codebooks { const u32* iq3s; const u32* iq3xxs; const uint2* iq2xxs; const uint2* iq2xs; const uint2* iq2s; const u32* iq1s; };
#define CONSTANT_CODEBOOKS Codebooks{iq3s_grid, iq3xxs_grid, (const uint2*)iq2xxs_grid, (const uint2*)iq2xs_grid, (const uint2*)iq2s_grid, iq1s_grid_gpu}
__host__ __device__ constexpr u32 codebook_need(u32 fmt) { return fmt < 32u ? (1u << fmt) : 0u; }
// The staged tables are carved from one buffer sized to the ones `need` names.
__host__ __device__ constexpr u32 codebook_words(u32 need) {
    return ((need >> 14u) & 1u) * 512u + ((need >> 15u) & 1u) * 256u + ((need >> 9u) & 1u) * 512u
         + ((need >> 10u) & 1u) * 1024u + ((need >> 11u) & 1u) * 2048u + ((need >> 13u) & 1u) * NGRID_IQ1S;
}
__device__ __forceinline__ Codebooks carve_codebooks(u32 need, u32* raw) {
    Codebooks cb = CONSTANT_CODEBOOKS;
    u32 off = 0u;
    if ((need >> 14u) & 1u) { cb.iq3s = raw + off; off += 512u; }
    if ((need >> 15u) & 1u) { cb.iq3xxs = raw + off; off += 256u; }
    if ((need >> 9u) & 1u) { cb.iq2xxs = (const uint2*)(raw + off); off += 512u; }
    if ((need >> 10u) & 1u) { cb.iq2xs = (const uint2*)(raw + off); off += 1024u; }
    if ((need >> 11u) & 1u) { cb.iq2s = (const uint2*)(raw + off); off += 2048u; }
    if ((need >> 13u) & 1u) { cb.iq1s = raw + off; }
    return cb;
}
// Copies the codebooks named by `need` (codebook_need bits) into the CTA's shared tables.
template<u32 TH> __device__ __forceinline__ void stage_codebooks(u32 need, u32 lidx, const Codebooks& cb);
#define SHARED_CODEBOOKS(cb, need, threads) __shared__ u32 cb##_raw[codebook_words(need) ? codebook_words(need) : 1u]; \
    const Codebooks cb = carve_codebooks(need, cb##_raw); stage_codebooks<threads>(need, threadIdx.x, cb)
template<u32 TH> __device__ __forceinline__ void stage_codebooks(u32 need, u32 lidx, const Codebooks& cb) {
    u32* t3s = (u32*)cb.iq3s; u32* t3x = (u32*)cb.iq3xxs; uint2* t2xx = (uint2*)cb.iq2xxs; uint2* t2x = (uint2*)cb.iq2xs; uint2* t2s = (uint2*)cb.iq2s; u32* t1 = (u32*)cb.iq1s;
    for (u32 i = lidx; i < ((need >> 14u) & 1u) * 512u; i += TH) t3s[i] = iq3s_grid[i];
    for (u32 i = lidx; i < ((need >> 15u) & 1u) * 256u; i += TH) t3x[i] = iq3xxs_grid[i];
    for (u32 i = lidx; i < ((need >> 9u) & 1u) * 256u; i += TH) t2xx[i] = ((const uint2*)iq2xxs_grid)[i];
    for (u32 i = lidx; i < ((need >> 10u) & 1u) * 512u; i += TH) t2x[i] = ((const uint2*)iq2xs_grid)[i];
    for (u32 i = lidx; i < ((need >> 11u) & 1u) * 1024u; i += TH) t2s[i] = ((const uint2*)iq2s_grid)[i];
    for (u32 i = lidx; i < ((need >> 13u) & 1u) * NGRID_IQ1S; i += TH) t1[i] = iq1s_grid_gpu[i];
}
__device__ __forceinline__ u32 raw_byte(const unsigned char* p) { return (u32)__ldcs(p); }
__device__ __forceinline__ u32 raw_u16(const unsigned char* p) { return (u32)__ldcs((const unsigned short*)p); }
// Ggml's ksigns_iq2xs table holds v ^ (parity(v) << 7) for every 7-bit v (checked against the source table).
__device__ __forceinline__ u32 ksigns7(u32 v){return v^((__popc(v)&1u)<<7);}
__device__ __forceinline__ u32 act_word(uint4 a0,uint4 a1,u32 i){return i<4?c4(a0,i):c4(a1,i-4);}
// Four ggml sign bits (bit j negates byte j) applied to a word of IQ grid magnitudes.
__device__ __forceinline__ u32 apply_signs(u32 grid,u32 nibble){u32 m=(nibble*0x00204081u)&0x01010101u;return (grid^(m*0xFFu))+m;}
// `signs` is one byte: its low nibble signs the first word of the pair, its high nibble the second.
__device__ __forceinline__ i32 dot_grid8(uint2 grid,u32 signs,uint4 a0,uint4 a1,u32 group){u32 lo=apply_signs(grid.x,signs&15u),hi=apply_signs(grid.y,signs>>4u);return __dp4a((i32)hi,(i32)act_word(a0,a1,2*group+1),__dp4a((i32)lo,(i32)act_word(a0,a1,2*group),0));}
// IQ3_S signs in one LOP3 (IQ3_S grids only).
__device__ __forceinline__ u32 iq3s_sign_mask(u32 nibble_bits){u32 m;asm("prmt.b32 %0,%1,0,0xBA98;":"=r"(m):"r"(nibble_bits));return m;}
__device__ __forceinline__ u32 iq3s_signed_lo(u32 grid,u32 signs){return (grid^iq3s_sign_mask((signs&0x0Fu)*0x10204080u))|0x01010101u;}
__device__ __forceinline__ u32 iq3s_signed_hi(u32 grid,u32 signs){return (grid^iq3s_sign_mask((signs&0xF0u)*0x01020408u))|0x01010101u;}
__device__ __forceinline__ u32 iq3s_qh_bytes(u32 nibble){return (nibble*0x00204081u)&0x01010101u;}
__device__ __forceinline__ u32 iq3s_index(u32 index_bytes,u32 qh_bytes,u32 k){u32 m;asm("prmt.b32 %0,%1,%2,%3;":"=r"(m):"r"(index_bytes),"r"(qh_bytes),"r"(0xCC40u+0x11u*k));return m;}
__device__ __forceinline__ i32 dot_grid_pair(u32 grid0,u32 grid1,u32 signs,u32 act0,u32 act1){u32 q0=apply_signs(grid0,signs&15u),q1=apply_signs(grid1,signs>>4u);return __dp4a((i32)q1,(i32)act1,__dp4a((i32)q0,(i32)act0,0));}
// IQ dots.
__device__ __forceinline__ u32 nib_lm_word(const u32* sw, u32 j, u32 t) { return __ldcg(sw + 4u + 8u * t + j); }
// Fragment word `word` (0..7) of block j: IQ4_XS through the table, Q4_K as nibbles.
__device__ __forceinline__ u32 iq4xs_lm_frag(const u32* sw, u32 j, u32 word) {
    const int2 q = iq4_quads(nib_lm_word(sw, j, word & 3u));
    return (word >> 2u) ? (u32)q.y : (u32)q.x;
}
__device__ __forceinline__ u32 q4k_lm_frag(const u32* sw, u32 j, u32 word) {
    const u32 u = nib_lm_word(sw, j, word & 3u);
    return (word >> 2u) ? ((u >> 4u) & 0x0f0f0f0fu) : (u & 0x0f0f0f0fu);
}
// IQ3_XXS lane-major superblock (26 words).
__device__ __forceinline__ u32 iq3xxs_lm_index(const u32* sw, u32 j, u32 word) {
    const u32 t = word & 3u, y = word >> 2u;
    return (__ldcg(sw + 4u * t + (j >> 1u)) >> (16u * (j & 1u) + 8u * y)) & 255u;
}
// IQ3_S lane-major superblock.
__device__ __forceinline__ u32 iq3s_lm_index(const u32* sw, u32 j, u32 word) {
    const u32 t = word & 3u, y = word >> 2u;
    const u32 byte = (__ldcg(sw + 4u + 4u * t + (j >> 1u)) >> (16u * (j & 1u) + 8u * y)) & 255u;
    const u32 qh = (__ldcg(sw + (t >> 1u)) >> (16u * (t & 1u) + 2u * j + y)) & 1u;
    return byte | (qh << 8u);
}
__device__ __forceinline__ u32 iq3s_lm_signs(const u32* sw, u32 j, u32 word) {
    const u32 t = word & 3u, y = word >> 2u;
    return (__ldcg(sw + 20u + 2u * t + (j >> 2u)) >> (8u * (j & 3u) + 4u * y)) & 15u;
}
// IQ2_XXS, IQ2_XS and IQ2_S lane-major.
__host__ __device__ __forceinline__ u32 iq2_lane_group(u32 t) { return (t >> 1u) + 2u * (t & 1u); }
__device__ __forceinline__ float iq2_lm_d(const unsigned char* raw, size_t plane, u32 i) { return hlow((u32)__ldcg(reinterpret_cast<const unsigned short*>(raw + plane) + i)); }
__device__ __forceinline__ u32 iq2xxs_lm_index(const unsigned char* raw, u32 i, u32 j, u32 g) { return (u32)__ldcg(raw + 64u * (size_t)i + 8u * iq2_lane_group(g) + j); }
__device__ __forceinline__ u32 iq2xxs_lm_aux(const unsigned char* raw, u32 i, u32 j) { return __ldcg(reinterpret_cast<const u32*>(raw + 64u * (size_t)i + 32u) + j); }
__device__ __forceinline__ u32 iq2xs_lm_field(const unsigned char* raw, u32 i, u32 j, u32 g) { return (u32)__ldcg(reinterpret_cast<const unsigned short*>(raw + 64u * (size_t)i + 16u * iq2_lane_group(g)) + j); }
__device__ __forceinline__ u32 iq2xs_lm_scale(const unsigned char* raw, size_t n, u32 i, u32 j) { return (u32)__ldcg(raw + 64u * n + 8u * (size_t)i + j); }
__device__ __forceinline__ u32 iq2s_lm_field(const unsigned char* raw, u32 i, u32 j, u32 g) { return (u32)__ldcg(reinterpret_cast<const unsigned short*>(raw + 80u * (size_t)i + 16u * iq2_lane_group(g)) + j); }
// Group g's ten-bit codebook index from its field's low byte and its lane's index-high bits.
__device__ __forceinline__ u32 iq2s_lm_index(const unsigned char* raw, u32 i, u32 j, u32 g, u32 field) {
    const u32 hb = (u32)__ldcg(reinterpret_cast<const unsigned short*>(raw + 80u * (size_t)i + 64u) + iq2_lane_group(g));
    return (field & 255u) | (((hb >> (2u * j)) & 3u) << 8u);
}
__device__ __forceinline__ u32 iq2s_lm_scale(const unsigned char* raw, u32 i, u32 j) { return (u32)__ldcg(raw + 80u * (size_t)i + 72u + j); }
// `n` is the matrix's superblock count (the IQ2 formats' planes).
__device__ __forceinline__ float native_iq_dot(const unsigned char* raw,u32 fmt,size_t n,u32 sbi,u32 j,uint4 a0,uint4 a1,const Codebooks& cb){
    if(fmt==FMT_IQ2XXS){u32 aux=iq2xxs_lm_aux(raw,sbi,j);i32 sum=0;for(u32 g=0;g<4;g++){u32 index=iq2xxs_lm_index(raw,sbi,j,g),signs=ksigns7((aux>>(7*g))&127u);sum+=dot_grid8(cb.iq2xxs[index],signs,a0,a1,g);}return iq2_lm_d(raw,64u*n,sbi)*(float)((aux>>27)|1u)*0.125f*(float)sum;}
    if(fmt==FMT_IQ2XS){u32 sc=iq2xs_lm_scale(raw,n,sbi,j);i32 sums2[2]={0,0};for(u32 g=0;g<4;g++){u32 q=iq2xs_lm_field(raw,sbi,j,g),signs=ksigns7(q>>9);sums2[g>>1]+=dot_grid8(cb.iq2xs[q&511u],signs,a0,a1,g);}return iq2_lm_d(raw,72u*n,sbi)*0.125f*(float)(sums2[0]*(i32)(2u*(sc&15u)+1u)+sums2[1]*(i32)(2u*(sc>>4)+1u));}
    if(fmt==FMT_IQ2S){u32 sc=iq2s_lm_scale(raw,sbi,j);i32 sums2[2]={0,0};for(u32 g=0;g<4;g++){u32 f=iq2s_lm_field(raw,sbi,j,g),q=iq2s_lm_index(raw,sbi,j,g,f),signs=f>>8;sums2[g>>1]+=dot_grid8(cb.iq2s[q],signs,a0,a1,g);}return iq2_lm_d(raw,80u*n,sbi)*0.125f*(float)(sums2[0]*(i32)(2u*(sc&15u)+1u)+sums2[1]*(i32)(2u*(sc>>4)+1u));}
    // Word-aligned IQ3 super-blocks (lkl_core `iq3_*_aligned_transcode`): IQ3_S 28 words, IQ3_XXS 26.
    if(fmt==FMT_IQ3XXS_AL){const u32* sw=(const u32*)raw+(size_t)sbi*26u;uint2 ix=make_uint2(0u,0u);for(u32 w=0;w<4u;w++){ix.x|=iq3xxs_lm_index(sw,j,w)<<(8u*w);ix.y|=iq3xxs_lm_index(sw,j,w+4u)<<(8u*w);}u32 d=__ldcs(sw+24u),aux=__ldcs(sw+16u+j);i32 sum=0;for(u32 g=0;g<4;g++){u32 signs=ksigns7((aux>>(7*g))&127u),pair=((g<2u?ix.x:ix.y)>>(16u*(g&1u)))&0xffffu;sum+=dot_grid_pair(cb.iq3xxs[pair&255u],cb.iq3xxs[pair>>8],signs,act_word(a0,a1,2*g),act_word(a0,a1,2*g+1));}return hlow(d)*(float)(2u*(aux>>28)+1u)*0.25f*(float)sum;}
    if(fmt==FMT_IQ3S_AL){const u32* sw=(const u32*)raw+(size_t)sbi*28u;const u32 sc=(__ldcg(sw+2u)>>(4u*j))&15u,d=__ldcg(sw+3u);i32 sum=0;for(u32 w=0;w<8u;w++)sum=__dp4a((i32)iq3s_signed_lo(cb.iq3s[iq3s_lm_index(sw,j,w)],iq3s_lm_signs(sw,j,w)),(i32)act_word(a0,a1,w),sum);return hlow(d)*(float)((1+2*(i32)sc)*sum);}
    const unsigned char* b=raw+56u*sbi;u32 scale_bits=(raw_u16(b+48u)>>12)|((raw_u16(b+50u)>>8)&0x00f0u)|((raw_u16(b+52u)>>4)&0x0f00u)|(raw_u16(b+54u)&0xf000u),sc16=raw_u16(b+48u+2u*(j>>1)),tmp=sc16>>(6u*(j&1u));i32 scale0=2*(i32)(tmp&7u)+1,scale1=2*(i32)((tmp>>3)&7u)+1;float accum[2]={0,0};for(u32 g=0;g<4;g++){u32 qhl=(raw_byte(b+32u+2u*j+(g>>1))>>(4u*(g&1u)))&15u,grid=cb.iq1s[raw_byte(b+4u*j+g)|((qhl&7u)<<8)],x0=act_word(a0,a1,2*g),x1=act_word(a0,a1,2*g+1);i32 dot=__dp4a((i32)((grid>>4)&0x0f0f0f0f),(i32)x1,__dp4a((i32)(grid&0x0f0f0f0f),(i32)x0,0));i32 sy=__dp4a((i32)x1,0x01010101,__dp4a((i32)x0,0x01010101,0));float delta=-1.0f+IQ1M_DELTA-(qhl&8u)*(2.0f*IQ1M_DELTA/8.0f);accum[g>>1]+=(float)dot+delta*(float)sy;}return hlow(scale_bits)*(accum[0]*(float)scale0+accum[1]*(float)scale1);
}

__device__ __forceinline__ u32 q2_quad(u32 word,u32 group){u32 q=(word>>(8u*group))&255u;return(q&3u)|((q&12u)<<6)|((q&48u)<<12)|((q&192u)<<18);}
__device__ __forceinline__ int2 dot_q2_half(u32 word,uint4 x){i32 a=0,s=0;for(u32 g=0;g<4;g++){u32 xv=c4(x,g);a=__dp4a((i32)q2_quad(word,g),(i32)xv,a);s=__dp4a(0x01010101,(i32)xv,s);}return make_int2(a,s);}

// `nr` weight rows per task.
template<u32 F,u32 LAYOUT=0>
__device__ __forceinline__ float4 mixed_dot4_format(const uint4* w,u32 rows,u32 K,u32 nr,u32 t,u32 lane,const u32* act,const i32* sums,const float* scales,const Codebooks& cb) {
    u32 bpr=K/32u,spr=K/256u,e=rows*K,iters=(bpr+31u)/32u;float4 out=make_float4(0,0,0,0);float* ov=&out.x;
    for(u32 it=0;it<iters;it++){u32 k=it*32u+lane;bool live=k<bpr;u32 kk=live?k:0,j=kk&7u;uint4 a0,a1;load_act_block<LAYOUT>(act,bpr,kk,a0,a1);float dx=live?scales[kk]:0.0f;
      for(u32 r=0;r<nr;r++){u32 row=nr*t+r,sbi=sb_index(row,kk>>3,spr);uint4 nw=make_uint4(0,0,0,0);if constexpr(F==FMT_IQ4XS_AL||F==FMT_Q4K_AL){const u32* sw=(const u32*)w+(size_t)sbi*36u;nw=make_uint4(nib_lm_word(sw,j,0u),nib_lm_word(sw,j,1u),nib_lm_word(sw,j,2u),nib_lm_word(sw,j,3u));}i32 ba=0,bm=0;float part=0,dw=0,dm=0;
        if constexpr(F==FMT_IQ4XS_AL){uint4 hd=__ldcs(w+sbi*9u);ba=((i32)(((j<4u?hd.x:hd.y)>>(8*(j&3)))&255)-32)*dot_iq4_lm(nw,a0,a1);dw=hlow(hd.z);}
        else if constexpr(F==FMT_Q4K_AL){uint4 h0=__ldcs(w+sbi*9u);u32 k8=8u*(j&3u),yb=(h0.y>>k8)&255u,zb=(h0.z>>k8)&255u,wb=(h0.w>>k8)&255u,sc=j<4u?(yb&63u):((wb&15u)|((yb>>6u)<<4u)),mi=j<4u?(zb&63u):((wb>>4u)|((zb>>6u)<<4u));ba=(i32)sc*dot_q4_lm(nw,a0,a1);bm=(i32)mi*sums[kk];dw=hlow(h0.x);dm=hhalf(h0.x,1);}
        else if constexpr(F==FMT_Q2K){u32 plane=e/16,z=plane+5*sbi,scw0=u4(w,z+1+((2*j)>>2)),scw1=u4(w,z+1+((2*j+1)>>2));i32 sc0=(i32)((scw0>>(8*((2*j)&3)))&255),sc1=(i32)((scw1>>(8*((2*j+1)&3)))&255);int2 p0=dot_q2_half(u4(w,16*sbi+2*j),a0),p1=dot_q2_half(u4(w,16*sbi+2*j+1),a1);ba=(sc0&15)*p0.x+(sc1&15)*p1.x;bm=(sc0>>4)*p0.y+(sc1>>4)*p1.y;u32 d=u4(w,z);dw=hlow(d);dm=hhalf(d,1);}
        else if constexpr(F>=FMT_IQ2XXS&&F<=FMT_IQ3XXS_AL){part=live?dx*native_iq_dot((const unsigned char*)w,F,(size_t)rows*spr,sbi,j,a0,a1,cb):0.0f;}
        if constexpr(F>=FMT_IQ2XXS&&F<=FMT_IQ3XXS_AL){if(live)ov[r]+=part;}else if(live){ov[r]+=dw*dx*(float)ba-dm*dx*(float)bm;}
      }
    }return out;
}
__device__ __forceinline__ float4 mixed_dot4(const uint4* w,u32 fmt,u32 rows,u32 K,u32 nr,u32 t,u32 lane,const u32* act,const i32* sums,const float* scales,const Codebooks& cb) {
    switch(fmt){
      case FMT_IQ4XS_AL:return mixed_dot4_format<FMT_IQ4XS_AL>(w,rows,K,nr,t,lane,act,sums,scales,cb);
      case FMT_Q4K_AL:return mixed_dot4_format<FMT_Q4K_AL>(w,rows,K,nr,t,lane,act,sums,scales,cb);
      case FMT_Q2K:return mixed_dot4_format<FMT_Q2K>(w,rows,K,nr,t,lane,act,sums,scales,cb);
      case FMT_IQ2XXS:return mixed_dot4_format<FMT_IQ2XXS>(w,rows,K,nr,t,lane,act,sums,scales,cb);
      case FMT_IQ2XS:return mixed_dot4_format<FMT_IQ2XS>(w,rows,K,nr,t,lane,act,sums,scales,cb);
      case FMT_IQ2S:return mixed_dot4_format<FMT_IQ2S>(w,rows,K,nr,t,lane,act,sums,scales,cb);
      case FMT_IQ3XXS_AL:return mixed_dot4_format<FMT_IQ3XXS_AL>(w,rows,K,nr,t,lane,act,sums,scales,cb);
      case FMT_IQ1M:return mixed_dot4_format<FMT_IQ1M>(w,rows,K,nr,t,lane,act,sums,scales,cb);
      case FMT_IQ3S_AL:return mixed_dot4_format<FMT_IQ3S_AL>(w,rows,K,nr,t,lane,act,sums,scales,cb);
      default:return make_float4(0,0,0,0);
    }
}
__device__ __forceinline__ float4 mixed_dot4_cache(const uint4* w,u32 fmt,u32 rows,u32 K,u32 nr,u32 t,u32 lane,const u32* c,const Codebooks& cb){u32 b=K/32;return mixed_dot4(w,fmt,rows,K,nr,t,lane,c,(const i32*)(c+8*b),(const float*)(c+9*b),cb);}
__device__ __forceinline__ void mixed_dot4_smem_b4(const uint4* w,u32 fmt,u32 rows,u32 K,u32 t,u32 lane,const u32* kq,const i32* ksum,const float* kd,float4 (&acc)[4]){
    u32 b=K/32u,words=8u*b;
    #pragma unroll
    for(u32 i=0;i<4u;i++)acc[i]=warp_sum4(mixed_dot4(w,fmt,rows,K,4u,t,lane,kq+i*words,ksum+i*b,kd+i*b,CONSTANT_CODEBOOKS));
}
__device__ __forceinline__ void mixed_dot4_cache_b4(const uint4* w,u32 fmt,u32 rows,u32 K,u32 t,u32 lane,const u32* c,float4 (&acc)[4]){
    u32 b=K/32u,stride=10u*b;
    #pragma unroll
    for(u32 i=0;i<4u;i++)acc[i]=warp_sum4(mixed_dot4_cache(w,fmt,rows,K,4u,t,lane,c+i*stride,CONSTANT_CODEBOOKS));
}

// Group q of a token's IQ2_S embedding row (token_embd, lane-major).
__device__ __forceinline__ void iq2s_embedding_group(const unsigned char* raw,u32 token,u32 q,float4& lo,float4& hi){
    const u32 sb=sb_index(token,q>>5,HIDDEN/256u),j=(q>>2)&7u,g=q&3u,f=iq2s_lm_field(raw,sb,j,g),signs=f>>8,sc=iq2s_lm_scale(raw,sb,j),ls=(g<2u)?(sc&15u):(sc>>4);
    const uint64_t grid=iq2s_grid[iq2s_lm_index(raw,sb,j,g,f)];
    const float s=iq2_lm_d(raw,80u*(size_t)VOCAB*(HIDDEN/256u),sb)*(0.5f+(float)ls)*0.25f;
    float v[8];
    #pragma unroll
    for(u32 k=0;k<8u;k++){i32 b=(i32)((grid>>(8u*k))&255u);if(signs&(1u<<k))b=-b;v[k]=s*(float)b;}
    lo=make_float4(v[0],v[1],v[2],v[3]);hi=make_float4(v[4],v[5],v[6],v[7]);
}
__device__ void decode_embedding_row(u32 token,u32 lidx,const uint4* w,float4* x){const unsigned char* raw=(const unsigned char*)w;for(u32 q=lidx;q<HIDDEN/8u;q+=WG_SIZE){float4 lo,hi;iq2s_embedding_group(raw,token,q,lo,hi);x[2u*q]=lo;x[2u*q+1u]=hi;}}

#define GDN_SLOT_WORDS (GDN_VHEADS * GDN_HDIM * (GDN_HDIM / 4u))
#define CONV_SLOT (CONV_DIM * 3u)
#define GDN_PEND_ROWS 16u  // rows a head's pending region holds
#define GDN_PEND_ROW 65u  // k (32 float4s), v (32), (exp(g), beta, 0, 0)
// The slots the program's `state` block keeps (`gdn_state = sequence(2)`, `conv_state = sequence(7)`).
#define GDN_STATE_SLOTS 2u
#define CONV_STATE_SLOTS 7u
static_assert(GDN_VHEADS * GDN_PEND_ROWS * GDN_PEND_ROW <= (GDN_STATE_SLOTS - 1u) * GDN_SLOT_WORDS, "the pending rows fit behind the base");
static_assert(GDN_PEND_ROWS * CONV_DIM <= (CONV_STATE_SLOTS - 1u) * CONV_SLOT, "the pending conv inputs fit behind the base");
__device__ __forceinline__ const float4* gdn_pending(const float4* gdn_state, u32 h) { return gdn_state + GDN_SLOT_WORDS + h * GDN_PEND_ROWS * GDN_PEND_ROW; }
__device__ __forceinline__ float4* gdn_pending(float4* gdn_state, u32 h) { return gdn_state + GDN_SLOT_WORDS + h * GDN_PEND_ROWS * GDN_PEND_ROW; }
__device__ __forceinline__ const float* conv_pending(const float* conv_state) { return conv_state + CONV_SLOT; }  // row r at + r CONV_DIM
__device__ __forceinline__ float* conv_pending(float* conv_state) { return conv_state + CONV_SLOT; }
// A root path through a step's rows: nibble j is the row at depth j, row 0 (the committed token's) at depth 0.
__device__ __forceinline__ u32 path_row(uint2 path, u32 depth) {
    return ((depth < 8u ? path.x : path.y) >> (4u * (depth & 7u))) & 15u;
}
__device__ __forceinline__ uint2 path_with(uint2 path, u32 depth, u32 row) {
    if (depth < 8u) path.x |= row << (4u * depth);
    else path.y |= row << (4u * (depth - 8u));
    return path;
}
// Rows in the order they replay: a count and a root path, three words in a plane -- the count, then the path.
struct Pend {
    u32 count;
    uint2 path;
};
__device__ __forceinline__ Pend pend_load(const u32* words) {
    Pend p;
    p.count = words[0];
    p.path = make_uint2(words[1], words[2]);
    return p;
}
__device__ __forceinline__ void pend_store(u32* words, u32 count, uint2 path) {
    words[0] = count;
    words[1] = path.x;
    words[2] = path.y;
}
__device__ __forceinline__ u32 pend_count(const Pend& p) { return p.count; }
__device__ __forceinline__ u32 pend_row(const Pend& p, u32 i) { return path_row(p.path, i); }
// Rows 0, 1, 2, ... in order: pend_row(pend_in_order(n), i) == i.
__device__ __forceinline__ Pend pend_in_order(u32 n) {
    Pend p;
    p.count = n;
    p.path = make_uint2(0x76543210u, 0xfedcba98u);
    return p;
}
template<u32 N, u32 STRIDE = NUM_SG>
__device__ __forceinline__ void gdn_replay_rows(float4 (&n)[N], const float4* pend, const Pend& slot, u32 r0, u32 lane,
                                                u32 first = 0u) {
    static_assert(N % 4u == 0u, "whole groups of four rows");
    for (u32 p = first; p < pend_count(slot); p++) {
        const float4* row = pend + pend_row(slot, p) * GDN_PEND_ROW;
        const float4 ka = row[lane], eb = row[64];
        const float* vp = reinterpret_cast<const float*>(row + 32);
        #pragma unroll
        for (u32 g = 0u; g < N; g += 4u) {
            float4 s[4];
            #pragma unroll
            for (u32 i = 0u; i < 4u; i += 1u) s[i] = f4_mul(n[g + i], eb.x);
            const float4 sk = warp_sum4_all(make_float4(dot4(s[0], ka), dot4(s[1], ka), dot4(s[2], ka), dot4(s[3], ka)));
            const float* skp = &sk.x;
            #pragma unroll
            for (u32 i = 0u; i < 4u; i += 1u) {
                const float dd = eb.y * (vp[r0 + (g + i) * STRIDE] - skp[i]);
                n[g + i] = make_float4(s[i].x + ka.x * dd, s[i].y + ka.y * dd, s[i].z + ka.z * dd, s[i].w + ka.w * dd);
            }
        }
    }
}
template<u32 N, u32 STRIDE = NUM_SG>
__device__ __forceinline__ void gdn_replay_rows_prefetch(float4 (&n)[N], const float4* pend, const Pend& slot, u32 r0,
                                                         u32 lane, u32 first) {
    static_assert(N % 4u == 0u, "whole groups of four rows");
    const u32 count = pend_count(slot);
    if (first >= count) return;
    float4 ka, eb;
    float v[N];
    auto load = [&](u32 p, float4& k_, float4& e_, float (&v_)[N]) {
        const float4* row = pend + pend_row(slot, p) * GDN_PEND_ROW;
        k_ = row[lane];
        e_ = row[64];
        const float* vp = reinterpret_cast<const float*>(row + 32);
        #pragma unroll
        for (u32 i = 0u; i < N; i += 1u) v_[i] = vp[r0 + i * STRIDE];
    };
    load(first, ka, eb, v);
    for (u32 p = first; p < count; p++) {
        float4 kn = ka, en = eb;
        float vn[N];
        #pragma unroll
        for (u32 i = 0u; i < N; i += 1u) vn[i] = v[i];
        if (p + 1u < count) load(p + 1u, kn, en, vn);
        #pragma unroll
        for (u32 g = 0u; g < N; g += 4u) {
            float4 s[4];
            #pragma unroll
            for (u32 i = 0u; i < 4u; i += 1u) s[i] = f4_mul(n[g + i], eb.x);
            const float4 sk = warp_sum4_all(make_float4(dot4(s[0], ka), dot4(s[1], ka), dot4(s[2], ka), dot4(s[3], ka)));
            const float* skp = &sk.x;
            #pragma unroll
            for (u32 i = 0u; i < 4u; i += 1u) {
                const float dd = eb.y * (v[g + i] - skp[i]);
                n[g + i] = make_float4(s[i].x + ka.x * dd, s[i].y + ka.y * dd, s[i].z + ka.z * dd, s[i].w + ka.w * dd);
            }
        }
        ka = kn;
        eb = en;
        #pragma unroll
        for (u32 i = 0u; i < N; i += 1u) v[i] = vn[i];
    }
}
// The conv window after the pending rows `slot` names: tap j (oldest first) of [base taps 0..2 | those rows].
__device__ __forceinline__ float conv_base_tap(u32 c, const Pend& slot, u32 j, const float* base, const float* pend) {
    const u32 k = pend_count(slot) + j;
    return k < 3u ? base[c * 3u + k] : pend[pend_row(slot, k - 3u) * CONV_DIM + c];
}
