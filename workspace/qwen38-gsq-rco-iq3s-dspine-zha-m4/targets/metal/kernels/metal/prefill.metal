#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Qwen3.8 base-model prompt rows.

constant uint WG_SIZE = 256u;
constant uint NUM_SG = 8u;
constant uint HIDDEN = 5120u;
constant uint Q_WIDTH = 6144u;
constant uint KV_WIDTH = 1024u;
constant uint HEAD_DIM = 256u;
constant uint INTERMEDIATE = 17408u;
constant uint VOCAB = 248320u;
constant uint GROUP_SIZE = 6u;
constant uint Q_HEADS = 24u;
constant uint KV_HEADS = 4u;
constant uint ROT_DIMS = 64u;
constant uint GDN_VHEADS = 48u;
constant uint GDN_KHEADS = 16u;
constant uint GDN_HDIM = 128u;
constant uint GDN_KDIM = 2048u;
constant uint GDN_VDIM = 6144u;
constant uint CONV_DIM = 10240u;
constant uint NUM_VOCAB_WGS = 960u;
constant float EPS = 1e-6f;
constant float NEG_INF = -3.4e38f;
constant uint BPR_H = 160u;
constant uint H4 = 1280u;
constant uint Q4 = 1536u;
constant uint BPR_QW = 192u;
constant uint BPR_I = 544u;
constant uint I4 = 4352u;
constant uint HD4 = 64u;

constant uint QKV_ROWS = 2u;
constant uint GDN_PROJ_ROWS = 2u;
constant uint FFN_ROWS = 2u;
constant uint SSM_OUT_ROWS = 1u;
constant uint ATTN_OUT_ROWS = 1u;
constant uint DOWN_ROWS = 4u;

constant uchar QG_FMT[64] = {
    255,255,255,9,255,255,255,8,255,255,255,8,255,255,255,8,255,255,255,8,255,255,255,14,255,255,255,16,255,255,255,8,255,255,255,14,255,255,255,14,255,255,255,16,255,255,255,15,255,255,255,15,255,255,255,15,255,255,255,8,255,255,255,17};
constant uchar WQKV_FMT[64] = {
    16,14,15,255,14,14,14,255,14,14,15,255,15,15,10,255,15,14,8,255,15,14,15,255,14,15,14,255,14,15,14,255,16,14,14,255,16,14,16,255,14,15,16,255,16,14,15,255,15,17,16,255,14,14,16,255,14,14,9,255,14,15,16,255};
constant uchar K_FMT[64] = {
    255,255,255,14,255,255,255,16,255,255,255,11,255,255,255,17,255,255,255,15,255,255,255,17,255,255,255,16,255,255,255,16,255,255,255,16,255,255,255,16,255,255,255,17,255,255,255,16,255,255,255,17,255,255,255,17,255,255,255,16,255,255,255,16};
constant uchar Z_FMT[64] = {
    16,15,14,255,15,14,14,255,14,8,8,255,8,8,15,255,16,11,15,255,17,16,14,255,14,14,16,255,14,15,14,255,14,14,15,255,14,17,14,255,15,14,15,255,16,15,14,255,11,14,16,255,16,17,16,255,16,14,16,255,16,16,14,255};
constant uchar V_FMT[64] = {
    255,255,255,14,255,255,255,14,255,255,255,15,255,255,255,14,255,255,255,14,255,255,255,17,255,255,255,17,255,255,255,17,255,255,255,17,255,255,255,16,255,255,255,17,255,255,255,17,255,255,255,17,255,255,255,17,255,255,255,14,255,255,255,14};
constant uchar O_FMT[64] = {
    255,255,255,14,255,255,255,15,255,255,255,14,255,255,255,14,255,255,255,14,255,255,255,14,255,255,255,14,255,255,255,14,255,255,255,16,255,255,255,17,255,255,255,16,255,255,255,14,255,255,255,17,255,255,255,17,255,255,255,14,255,255,255,14};
constant uchar SSMO_FMT[64] = {
    16,17,16,255,14,16,14,255,15,15,14,255,14,14,14,255,14,15,14,255,14,14,14,255,14,14,14,255,16,16,16,255,16,15,14,255,16,16,14,255,16,14,14,255,16,14,17,255,17,17,16,255,16,16,16,255,17,16,17,255,14,14,14,255};
constant uchar GATE_FMT[64] = {
    10,10,15,15,15,14,14,11,15,11,15,10,11,13,9,15,10,11,15,15,15,15,15,14,14,14,15,15,8,15,15,15,15,15,15,15,14,17,14,16,16,14,14,16,14,14,14,17,16,15,16,14,16,16,16,14,14,16,16,16,16,16,16,16};
constant uchar UP_FMT[64] = {
    9,9,14,15,15,11,14,15,15,14,15,15,10,11,11,15,15,14,11,15,15,15,14,14,14,14,16,16,14,15,15,15,15,11,16,14,17,16,15,14,16,15,16,16,16,15,14,14,14,14,14,14,14,14,14,14,14,16,17,14,14,14,17,16};
constant uchar DOWN_FMT[64] = {
    11,14,14,14,15,16,14,11,15,14,11,10,15,15,11,10,8,10,14,14,15,16,14,14,16,14,14,14,17,15,14,14,14,15,14,16,16,16,16,16,16,14,17,14,16,14,14,16,14,16,16,17,17,17,16,16,17,16,16,16,16,16,14,16};

// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/mixed.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/lanes.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/lora.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/gdn.metalh"
constant uint MTP_ROWS = 8u;
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/attention.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/zha.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/zha_prompt.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/ane_split.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/sample.metalh"

inline float prefill_iq2s_embedding_value(device const uchar* raw, uint token, uint element) {
    uint sb=token*(HIDDEN/256u)+(element>>8u), local=element&255u;
    uint j=local>>5u,g=(local>>3u)&3u,qj=local&7u;
    device const uchar* b=raw+82ul*sb;
    uint q=uint(b[2u+4u*j+g])|((uint(b[66u+j])<<(8u-2u*g))&0x300u);
    uint signs=uint(b[34u+4u*j+g]),sc=uint(b[74u+j]);
    uint ls=g<2u?sc&15u:sc>>4u;
    int v=int((iq2s_grid[q]>>(8u*qj))&255ul);
    if ((signs&(1u<<qj))!=0u) v=-v;
    return mixed_raw_half(b)*(0.5f+float(ls))*0.25f*float(v);
}

// Expand only the weight values the current K32 matrix tile consumes.
template<uint F>
inline void prefill_mma_weight16(device const uint* w,uint rows,uint K,uint row,uint kk,uint h,thread half4* out) {
    LwMat<F> W(w,rows,K);
    float4 v0,v1;
    W.group(row,kk,2u*h,v0,v1); out[0]=half4(v0); out[1]=half4(v1);
    W.group(row,kk,2u*h+1u,v0,v1); out[2]=half4(v0); out[3]=half4(v1);
}

template<bool STORE_BF16>
inline void prefill_norm_quant_row(device const float4* x_rows,
                                   device const half* norm,
                                   device uint* q8_rows,
                                   uint token,uint tokens,uint lidx,threadgroup float* partials) {
    device const float4* x=x_rows+token*H4;
    device half4* cache=reinterpret_cast<device half4*>(q8_rows)+token*H4;
    device ushort4* bf16=reinterpret_cast<device ushort4*>(q8_rows)+(tokens+token)*H4;
    float rms=mixed_rms(x,lidx,partials);
    for(uint word=lidx;word<H4;word+=WG_SIZE) {
        uint e=4u*word;
        float4 n=float4(norm[e],norm[e+1u],norm[e+2u],norm[e+3u]);
        float4 v=x[word]*rms*n;
        cache[word]=half4(v);
        if(STORE_BF16) {
            uint4 bits=as_type<uint4>(v);
            bits+=uint4(0x7fffu)+(bits>>16u&uint4(1u));
            bf16[word]=ushort4(bits>>16u);
        }
    }
}

//! entry ffn_norm_quant_prefill
//! Publish one f16 normalized FFN activation per prompt row.
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_norm_quant_prefill(device const float4* x_rows [[buffer(0)]],
                                   device const half* ffn_norm [[buffer(1)]],
                                   device uint* quant_cache [[buffer(2)]],
                                   constant uint& tokens [[buffer(3)]],
                                   uint lidx [[thread_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float partials[NUM_SG];
    if(gid.x<tokens)prefill_norm_quant_row<false>(x_rows,ffn_norm,quant_cache,gid.x,tokens,lidx,partials);
}

//! entry attn_norm_quant_prefill
//! Publish f16 MMA inputs and BF16 GDN inputs once per prompt row.
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_norm_quant_prefill(device const float4* x_rows [[buffer(0)]],
                                    device const half* attn_norm [[buffer(1)]],
                                    device uint* quant_cache [[buffer(2)]],
                                    constant uint& tokens [[buffer(3)]],
                                    uint lidx [[thread_index_in_threadgroup]],
                                    uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float partials[NUM_SG];
    if(gid.x<tokens)prefill_norm_quant_row<true>(x_rows,attn_norm,quant_cache,gid.x,tokens,lidx,partials);
}

// Kend: the K loop's end.
template<uint BM,uint OUT,uint IN,bool ADD,bool FUSE_UP,bool GATE,uint STATIC_FMT>
inline void prefill_mma_project(uint tokens,device const uint* q8_rows,
                                device const uint* weight,uint fmt,
                                device float* output,uint tile,uint token_tile,
                                uint tid,threadgroup half* scratch,LoraB lb,
                                thread float* gate = nullptr, uint kend = IN) {
    constexpr uint BN=64u,BK=32u,MF=BM/8u,NF=2u;
    uint m0=token_tile*BM,n0=tile*BN;
    if(m0>=tokens||n0>=OUT)return;
    // Four SIMD groups own distinct 16-column stripes of the same row tile.
    uint sg=tid>>5u,sm=0u,sn=sg*16u;
    threadgroup half* sa=scratch;
    threadgroup half* sb=scratch+BM*BK;
    simdgroup_float8x8 accum[MF*NF];
    for(uint i=0u;i<MF*NF;++i)accum[i]=make_filled_simdgroup_matrix<float,8>(0.0f);
    for(uint k0=0u;k0<kend;k0+=BK) {
        for(uint i=tid;i<BM*(BK/4u);i+=128u) {
            uint m=i/(BK/4u),k=4u*(i%(BK/4u));
            half4 v=0.0h;
            if(m0+m<tokens) {
                device const half4* q=reinterpret_cast<device const half4*>(q8_rows)
                                     +(m0+m)*(IN/4u);
                v=q[(k0+k)/4u];
            }
            uint off=(k/8u)*(BM*8u)+(m/8u)*64u+(m&7u)*8u+(k&7u);
            *reinterpret_cast<threadgroup half4*>(sa+off)=v;
        }
        for(uint i=tid;i<BN*(BK/16u);i+=128u) {
            uint n=i/(BK/16u),k=16u*(i%(BK/16u));
            half4 vals[4];
            prefill_mma_weight16<STATIC_FMT>(weight,OUT,IN,n0+n,(k0+k)/32u,(k&31u)/16u,vals);
            for(uint t=0u;t<4u;++t) {
                uint kk=k+4u*t;
                uint off=(kk/8u)*(BN*8u)+(n/8u)*64u+(n&7u)*8u+(kk&7u);
                *reinterpret_cast<threadgroup half4*>(sb+off)=vals[t];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint kk=0u;kk<BK/8u;++kk) {
            if(BM<=32u) {
                simdgroup_half8x8 a[MF];
                simdgroup_barrier(mem_flags::mem_none);
                for(uint mi=0u;mi<MF;++mi)
                    simdgroup_load(a[mi],sa+kk*(BM*8u)+(sm/8u+mi)*64u,8u);
                for(uint ni=0u;ni<NF;++ni) {
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_half8x8 b;
                    simdgroup_load(b,sb+kk*(BN*8u)+(sn/8u+ni)*64u,8u,0u,true);
                    simdgroup_barrier(mem_flags::mem_none);
                    for(uint mi=0u;mi<MF;++mi)
                        simdgroup_multiply_accumulate(accum[mi*NF+ni],a[mi],b,accum[mi*NF+ni]);
                }
            } else {
                simdgroup_half8x8 b[NF];
                simdgroup_barrier(mem_flags::mem_none);
                for(uint ni=0u;ni<NF;++ni)
                    simdgroup_load(b[ni],sb+kk*(BN*8u)+(sn/8u+ni)*64u,8u,0u,true);
                for(uint mi=0u;mi<MF;++mi) {
                    simdgroup_barrier(mem_flags::mem_none);
                    simdgroup_half8x8 a;
                    simdgroup_load(a,sa+kk*(BM*8u)+(sm/8u+mi)*64u,8u);
                    simdgroup_barrier(mem_flags::mem_none);
                    for(uint ni=0u;ni<NF;++ni)
                        simdgroup_multiply_accumulate(accum[mi*NF+ni],a,b[ni],accum[mi*NF+ni]);
                }
            }
        }
        if(k0+BK<kend)threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint lane=tid&31u,fr=((lane/4u)&4u)+(lane/2u)%4u;
    uint fc=((lane/4u)&2u)*2u+(lane&1u)*2u;
    // The lane's own sums leave the matrices before the adapter's loop.
    float own[MF*NF*2u];
    for(uint i=0u;i<MF*NF;++i)for(uint e=0u;e<2u;++e)own[2u*i+e]=accum[i].thread_elements()[e];
    for(uint mi=0u;mi<MF;++mi) {
        uint m=m0+sm+8u*mi+fr;
        if(m<tokens)for(uint ni=0u;ni<NF;++ni)for(uint e=0u;e<2u;++e) {
            uint n=n0+sn+8u*ni+fc+e;
            if(n<OUT) {
                uint at=ulong(m)*OUT+n;
                float v=own[2u*(mi*NF+ni)+e];
                if(lb.on())v+=lb.at(m,n);
                if(FUSE_UP) {
                    float g=gate[2u*(mi*NF+ni)+e];
                    // The up projection publishes the final f16 SwiGLU value directly for the down projection.
                    reinterpret_cast<device half*>(output)[at]=half((g/(1.0f+exp(-g)))*v);
                } else if(ADD) output[at]+=v;
                else if(GATE)gate[2u*(mi*NF+ni)+e]=v;
                else output[at]=v;
            }
        }
    }
}

template<uint BM,uint OUT,uint IN,bool ADD,bool FUSE_UP = false,bool GATE = false>
inline void prefill_mma_project_format(uint tokens,device const uint* q8_rows,
                                    device const uint* weight,uint fmt,
                                    device float* output,uint tile,uint token_tile,
                                    uint tid,threadgroup half* scratch,LoraB lb,
                                    thread float* gate = nullptr, uint kend = IN) {
    switch(fmt) {
        case FMT_Q2K:
            prefill_mma_project<BM,OUT,IN,ADD,FUSE_UP,GATE,FMT_Q2K>(tokens,q8_rows,weight,fmt,output,tile,token_tile,tid,scratch,lb,gate,kend);
            break;
        case FMT_IQ2XXS:
            prefill_mma_project<BM,OUT,IN,ADD,FUSE_UP,GATE,FMT_IQ2XXS>(tokens,q8_rows,weight,fmt,output,tile,token_tile,tid,scratch,lb,gate,kend);
            break;
        case FMT_IQ2XS:
            prefill_mma_project<BM,OUT,IN,ADD,FUSE_UP,GATE,FMT_IQ2XS>(tokens,q8_rows,weight,fmt,output,tile,token_tile,tid,scratch,lb,gate,kend);
            break;
        case FMT_IQ2S:
            prefill_mma_project<BM,OUT,IN,ADD,FUSE_UP,GATE,FMT_IQ2S>(tokens,q8_rows,weight,fmt,output,tile,token_tile,tid,scratch,lb,gate,kend);
            break;
        case FMT_IQ1M:
            prefill_mma_project<BM,OUT,IN,ADD,FUSE_UP,GATE,FMT_IQ1M>(tokens,q8_rows,weight,fmt,output,tile,token_tile,tid,scratch,lb,gate,kend);
            break;
        case FMT_IQ3S_AL:
            prefill_mma_project<BM,OUT,IN,ADD,FUSE_UP,GATE,FMT_IQ3S_AL>(tokens,q8_rows,weight,fmt,output,tile,token_tile,tid,scratch,lb,gate,kend);
            break;
        case FMT_IQ3XXS_AL:
            prefill_mma_project<BM,OUT,IN,ADD,FUSE_UP,GATE,FMT_IQ3XXS_AL>(tokens,q8_rows,weight,fmt,output,tile,token_tile,tid,scratch,lb,gate,kend);
            break;
        case FMT_IQ4XS_AL:
            prefill_mma_project<BM,OUT,IN,ADD,FUSE_UP,GATE,FMT_IQ4XS_AL>(tokens,q8_rows,weight,fmt,output,tile,token_tile,tid,scratch,lb,gate,kend);
            break;
        case FMT_Q4K_AL:
            prefill_mma_project<BM,OUT,IN,ADD,FUSE_UP,GATE,FMT_Q4K_AL>(tokens,q8_rows,weight,fmt,output,tile,token_tile,tid,scratch,lb,gate,kend);
            break;
        default: break;
    }
}

template<uint OUT>
inline void prefill_mma_project_rows(uint tokens,device const uint* q8_rows,
                                     device const uint* weight,uint fmt,
                                     device float* output,uint tid,uint3 gid,
                                     threadgroup half* scratch,LoraB lb = lora_none()) {
    uint base=gid.y*64u,remain=tokens-min(base,tokens);
    if(remain<=16u)
        prefill_mma_project_format<16u,OUT,HIDDEN,false>(tokens,q8_rows,weight,fmt,
            output,gid.x,base/16u,tid,scratch,lb);
    else if(remain<=32u)
        prefill_mma_project_format<32u,OUT,HIDDEN,false>(tokens,q8_rows,weight,fmt,
            output,gid.x,base/32u,tid,scratch,lb);
    else
        prefill_mma_project_format<64u,OUT,HIDDEN,false>(tokens,q8_rows,weight,fmt,
            output,gid.x,base/64u,tid,scratch,lb);
}

//! entry attn_q_prefill_mma
//! Tiled attention Q/gate projection into all prompt rows.
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_q_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                               device const uint* q_w [[buffer(1)]],
                               device float* q_cur [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               constant uint& layer_index [[buffer(4)]],
                               device const half* lora_qkv_b [[buffer(5)]],
                               device const half* lora_qkv_ax [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half scratch[64u*32u+64u*32u];
    prefill_mma_project_rows<2u*Q_WIDTH>(tokens,quant_cache,q_w,QG_FMT[layer_index],q_cur,tid,gid,scratch,
        LoraB{lora_qkv_b,lora_qkv_ax,LORA_QKV_RANKS});
}

//! entry attn_k_prefill_mma
//! Tiled attention K projection into all prompt rows.
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_k_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                               device const uint* k_w [[buffer(1)]],
                               device float* k_cur [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               constant uint& layer_index [[buffer(4)]],
                               device const half* lora_qkv_b [[buffer(5)]],
                               device const half* lora_qkv_ax [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half scratch[64u*32u+64u*32u];
    prefill_mma_project_rows<KV_WIDTH>(tokens,quant_cache,k_w,K_FMT[layer_index],k_cur,tid,gid,scratch,
        LoraB{lora_qkv_b+(2u*Q_WIDTH)*LORA_RANK,lora_qkv_ax+LORA_RANK,LORA_QKV_RANKS});
}

//! entry attn_v_prefill_mma
//! Tiled attention V projection into all prompt rows.
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_v_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                               device const uint* v_w [[buffer(1)]],
                               device float* v [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               constant uint& layer_index [[buffer(4)]],
                               device const half* lora_qkv_b [[buffer(5)]],
                               device const half* lora_qkv_ax [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half scratch[64u*32u+64u*32u];
    prefill_mma_project_rows<KV_WIDTH>(tokens,quant_cache,v_w,V_FMT[layer_index],v,tid,gid,scratch,
        LoraB{lora_qkv_b+(2u*Q_WIDTH+KV_WIDTH)*LORA_RANK,lora_qkv_ax+2u*LORA_RANK,LORA_QKV_RANKS});
}

//! entry gdn_qkv_prefill_mma
//! Tiled gated-delta convolution input projection.
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_qkv_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                                device const uint* wqkv_w [[buffer(1)]],
                                device float* qkv_cur [[buffer(2)]],
                                constant uint& tokens [[buffer(3)]],
                                constant uint& layer_index [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half scratch[64u*32u+64u*32u];
    prefill_mma_project_rows<CONV_DIM>(tokens,quant_cache,wqkv_w,WQKV_FMT[layer_index],qkv_cur,tid,gid,scratch);
}

//! entry gdn_z_prefill_mma
//! Tiled gated-delta z projection.
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_z_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                              device const uint* z_w [[buffer(1)]],
                              device float* z_cur [[buffer(2)]],
                              constant uint& tokens [[buffer(3)]],
                              constant uint& layer_index [[buffer(4)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half scratch[64u*32u+64u*32u];
    prefill_mma_project_rows<GDN_VDIM>(tokens,quant_cache,z_w,Z_FMT[layer_index],z_cur,tid,gid,scratch);
}

inline float prefill_silu(float v) { return v/(1.0f+exp(-v)); }
inline float prefill_sigmoid(float v) { return 1.0f/(1.0f+exp(-v)); }
inline float prefill_bf16_to_float(ushort v) { return as_type<float>(uint(v)<<16u); }
inline float prefill_round_bf16(float v) {
    uint u=as_type<uint>(v);u+=0x7fffu+((u>>16u)&1u);
    return as_type<float>(u&0xffff0000u);
}
//! entry qk_norm_rope_prefill
//! Finish tiled Q/K projections and publish every prompt K/V cache row (int8, attention.metalh).
[[max_total_threads_per_threadgroup(128)]]
kernel void qk_norm_rope_prefill(device const float* q_cur [[buffer(0)]],
                                 device const float* k_cur [[buffer(1)]],
                                 device const float* v [[buffer(2)]],
                                 device const half* q_norm [[buffer(3)]],
                                 device const half* k_norm [[buffer(4)]],
                                 device const float* rope_cos [[buffer(5)]],
                                 device const float* rope_sin [[buffer(6)]],
                                 device uchar* kvq8 [[buffer(7)]],
                                 constant uint& max_seq [[buffer(8)]],
                                 constant uint& tokens [[buffer(9)]],
                                 constant uint& request_last_prompt_position [[buffer(10)]],
                                 device half* mixer_in [[buffer(11)]],
                                 uint lidx [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]]) {
    uint token=gid.y;if(token>=tokens)return;
    uint flat=gid.x;bool is_q=flat<Q_HEADS;
    uint head=is_q?flat:flat-Q_HEADS,base=request_last_prompt_position+1u-tokens;
    uint position=base+token,half_d=HEAD_DIM/2u,d=lidx;
    device const float* q=q_cur+token*2u*Q_WIDTH;
    device const float* k=k_cur+token*KV_WIDTH;
    threadgroup float sg[4],red[HEAD_DIM],kvr[8];
    uint qbase=head*2u*HEAD_DIM;
    float r0=is_q?q[qbase+d]:k[head*HEAD_DIM+d];
    float r1=is_q?q[qbase+d+half_d]:k[head*HEAD_DIM+d+half_d];
    float ss=simd_sum(r0*r0+r1*r1);
    if(lane==0u)sg[lidx>>5u]=ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=0.0f;for(uint j=0u;j<4u;++j)total+=sg[j];
    float rms=rsqrt(total/float(HEAD_DIM)+EPS);
    red[d]=r0*rms*float(is_q?q_norm[d]:k_norm[d]);
    red[d+half_d]=r1*rms*float(is_q?q_norm[d+half_d]:k_norm[d+half_d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rot_half=ROT_DIMS/2u;float o0=red[d];
    if(d<ROT_DIMS) {
        uint j=d%rot_half,ri=position*rot_half+j;
        float c=rope_cos[ri],sn=rope_sin[ri];
        o0=d<rot_half?red[j]*c-red[j+rot_half]*sn:red[j]*sn+red[j+rot_half]*c;
    }
    float o1=red[d+half_d];
    if(is_q) {
        for(uint e=0u;e<2u;++e) {
            ulong i=((ulong(head/GROUP_SIZE)*tokens+token)*GROUP_SIZE+head%GROUP_SIZE)*HEAD_DIM+d+e*half_d;
            mixer_in[i]=half((e==0u?o0:o1)*0.0625f);
        }
    }
    else {
        // The int8 cache's rows at `position`: K's, then V's.
        ulong row=ulong(position)*KV_WIDTH+head*HEAD_DIM, blocks=ulong(position)*KV8_BLOCKS+head*KV8_HEAD_BLOCKS;
        kv8_put(o0,o1,kv8_k(kvq8)+row,kv8_ks(kvq8,max_seq)+blocks,d,lane,kvr);
        kv8_put(v[token*KV_WIDTH+head*HEAD_DIM+d],v[token*KV_WIDTH+head*HEAD_DIM+d+half_d],
                kv8_v(kvq8,max_seq)+row,kv8_vs(kvq8,max_seq)+blocks,d,lane,kvr+4);
    }
}

//! entry attention_prefill
//! Causal attention by KV head: four prompt rows of a KV head's six query heads a threadgroup, on the simdgroup matrices.
// Grid (KV head, 4-row tile).
constant uint PATT_RT = 4u;
constant uint PATT_M = PATT_RT * GROUP_SIZE;
struct CausalMask {
    uint pos0, rows;  // the tile's first row's position, and its rows
    bool sees(uint f, uint key) const thread { uint i = f / GROUP_SIZE; return i < rows && key <= pos0 + i; }
};
[[max_total_threads_per_threadgroup(256)]]
kernel void attention_prefill(device const float* q_cur [[buffer(0)]],
                              device const half* mixer_in [[buffer(1)]],
                              device const uchar* kvq8 [[buffer(2)]],
                              device uint* quant_cache [[buffer(3)]],
                              device const uchar* zha_tree [[buffer(4)]],
                              constant uint& max_seq [[buffer(5)]],
                              constant uint& tokens [[buffer(6)]],
                              constant uint& request_last_prompt_position [[buffer(7)]],
                              constant uint& zha_prompt_p [[buffer(8)]],
                              constant uint& zha_prompt_keep [[buffer(9)]],
                              constant uint& zha_prompt_refs [[buffer(10)]],
                              constant uint& zha_prompt_from [[buffer(11)]],
                              uint lidx [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    uint tiles = (tokens + PATT_RT - 1u) / PATT_RT;
    uint kvh = gid.x, r0 = PATT_RT * (tiles - 1u - gid.y);
    if (r0 >= tokens) return;
    uint start = request_last_prompt_position + 1u - tokens;
    uint rows = min(PATT_RT, tokens - r0), pos0 = start + r0;
    threadgroup float4 scores4[PATT_M * ATT_N / 4u];
    threadgroup float4 region4[ZHA_MAX_LEAVES / 4u];  // the routing's region; the attention's probabilities
    threadgroup float row_max[PATT_M], row_sum[PATT_M], row_scale[PATT_M];
    threadgroup atomic_uint rescale[2];
    threadgroup float4 step_ks4[ATT_N / 4u], step_vs4[ATT_N / 4u];
    threadgroup uint bits[ZHA_MAX_LEAVES / 32u], count[1];
    threadgroup atomic_uint u2[2];
    threadgroup float red[8];
    threadgroup float* region = reinterpret_cast<threadgroup float*>(region4);
    CausalMask mask{pos0, rows};
    device const half* q = mixer_in + (ulong(kvh) * tokens + r0) * GROUP_SIZE * HEAD_DIM;
    device half* table = reinterpret_cast<device half*>(quant_cache);
    auto emit = [&](uint f, uint d, float v) {
        uint r = f / GROUP_SIZE, qh = kvh * GROUP_SIZE + f % GROUP_SIZE;
        if (r >= rows) return;
        float gate = q_cur[(r0 + r) * 2u * Q_WIDTH + qh * 2u * HEAD_DIM + HEAD_DIM + d];
        table[ulong(r0 + r) * Q_WIDTH + qh * HEAD_DIM + d] = half(v / row_sum[f] * prefill_sigmoid(gate));
    };
    auto attend = [&](thread const auto& keys) {
        att_tile<PATT_M>(q, kvq8, max_seq, kvh, keys, pos0 + rows, mask, emit, lidx, lane, sg,
                         reinterpret_cast<threadgroup float*>(scores4), reinterpret_cast<threadgroup half*>(region + ZHA_PROBS_AT),
                         row_max, row_sum, row_scale, rescale, reinterpret_cast<threadgroup float*>(step_ks4),
                         reinterpret_cast<threadgroup float*>(step_vs4));
    };
    uint n_c = min(start / ZHA_C, ZHA_MAX_LEAVES);
    if (zha_prompt_keep >= 1000u || start < zha_prompt_from || n_c < 2u) {
        AttRange keys{0u, pos0 + rows};
        attend(keys);
        return;
    }
    ZhaPromptTG m{reinterpret_cast<threadgroup float*>(scores4), region, reinterpret_cast<threadgroup float*>(step_ks4),
                  reinterpret_cast<threadgroup float*>(step_vs4), bits, u2, red, count};
    uint n = zha_prompt_route(q, rows * GROUP_SIZE, const_cast<device uchar*>(zha_tree), max_seq, kvh, n_c,
                              (pos0 + rows + ZHA_C - 1u) / ZHA_C, float(zha_prompt_p) / 1000.0f,
                              float(zha_prompt_keep) / 1000.0f, clamp(zha_prompt_refs, 1u, ZHA_RP), m, lidx, lane, sg);
    AttListTG keys{reinterpret_cast<threadgroup const ushort*>(region), n};
    attend(keys);
}

inline float prefill_conv_channel(uint c,uint token,device const float* qkv_cur,
                                  device const float* conv_state,device const float* conv_w) {
    float a=token>=3u?qkv_cur[(token-3u)*CONV_DIM+c]:conv_state[c*3u+token];
    float b=token>=2u?qkv_cur[(token-2u)*CONV_DIM+c]:conv_state[c*3u+token+1u];
    float d=token>=1u?qkv_cur[(token-1u)*CONV_DIM+c]:conv_state[c*3u+2u];
    return a*conv_w[c*4u]+b*conv_w[c*4u+1u]+d*conv_w[c*4u+2u]
         +qkv_cur[token*CONV_DIM+c]*conv_w[c*4u+3u];
}

//! entry gdn_mix_prefill
//! Each value head owns its recurrence rows for the entire prompt. The source
// Decode arithmetic is retained; state stays register-resident across rows.
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_mix_prefill(device const float4* x_rows [[buffer(0)]],
                            device const ushort4* quant_cache [[buffer(1)]],
                            device const uint* ba_w [[buffer(2)]],
                            device const float* qkv_cur [[buffer(3)]],
                            device const float* z_cur [[buffer(4)]],
                            device const float* conv_w [[buffer(5)]],
                            device const float* conv_state [[buffer(6)]],
                            device float4* gdn_state [[buffer(7)]],
                            device const float* ssm_dt [[buffer(8)]],
                            device const float* ssm_a [[buffer(9)]],
                            device const float* ssm_norm [[buffer(10)]],
                            device float4* attn_acc4 [[buffer(11)]],
                            constant uint& tokens [[buffer(12)]],
                            device const uint* mtp_slot [[buffer(13)]],
                            uint lidx [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg_id [[simdgroup_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    conv_state+=mtp_slot[0]*CONV_DIM*3u;
    uint h=gid.x,kh=h%GDN_KHEADS,cols4=GDN_HDIM/4u;
    uint state_base=h*GDN_HDIM*cols4;
    float4 state_regs[16];
    for(uint r=0u;r<16u;++r)
        state_regs[r]=gdn_state[state_base+(sg_id+r*NUM_SG)*cols4+lane];
    // The last decode step's committed rows, pending behind the base (lazy settle, gdn.metalh).
    gdn_replay_pending(state_regs,reinterpret_cast<device float*>(gdn_state),mtp_slot,h,lane,sg_id);
    threadgroup float q_sg[NUM_SG],k_sg[NUM_SG],
                      b_sg[NUM_SG],a_sg[NUM_SG];
    threadgroup float gq[GDN_HDIM],gk[GDN_HDIM],gv[GDN_HDIM],go[GDN_HDIM];
    threadgroup float2 eb;
    device const ushort* bw=reinterpret_cast<device const ushort*>(ba_w);
    for(uint token=0u;token<tokens;++token) {
        float qd=0.0f,kd=0.0f,vd=0.0f;
        if(lidx<GDN_HDIM) {
            qd=prefill_silu(prefill_conv_channel(kh*GDN_HDIM+lidx,token,qkv_cur,conv_state,conv_w));
            kd=prefill_silu(prefill_conv_channel(GDN_KDIM+kh*GDN_HDIM+lidx,token,qkv_cur,conv_state,conv_w));
            vd=prefill_silu(prefill_conv_channel(2u*GDN_KDIM+h*GDN_HDIM+lidx,token,qkv_cur,conv_state,conv_w));
        }
        float bdot=0.0f,adot=0.0f;
        for(uint w=lidx;w<H4;w+=WG_SIZE) {
            uint4 bits=uint4(quant_cache[(tokens+token)*H4+w]);
            float4 xf=as_type<float4>(bits<<16u);
            ulong bi=4ul*(ulong(h)*H4+w),ai=4ul*(ulong(GDN_VHEADS+h)*H4+w);
            bdot+=xf.x*prefill_bf16_to_float(bw[bi])+xf.y*prefill_bf16_to_float(bw[bi+1ul])
                 +xf.z*prefill_bf16_to_float(bw[bi+2ul])+xf.w*prefill_bf16_to_float(bw[bi+3ul]);
            adot+=xf.x*prefill_bf16_to_float(bw[ai])+xf.y*prefill_bf16_to_float(bw[ai+1ul])
                 +xf.z*prefill_bf16_to_float(bw[ai+2ul])+xf.w*prefill_bf16_to_float(bw[ai+3ul]);
        }
        float4 sums=float4(simd_sum(qd*qd),simd_sum(kd*kd),simd_sum(bdot),simd_sum(adot));
        if(lane==0u) {q_sg[sg_id]=sums.x;k_sg[sg_id]=sums.y;b_sg[sg_id]=sums.z;a_sg[sg_id]=sums.w;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float qsum=0.0f,ksum=0.0f;
        for(uint j=0u;j<4u;++j){qsum+=q_sg[j];ksum+=k_sg[j];}
        float qs=1.0f/max(sqrt(qsum),EPS)*rsqrt(float(GDN_HDIM));
        float ks=1.0f/max(sqrt(ksum),EPS);
        if(lidx<GDN_HDIM){gq[lidx]=qd*qs;gk[lidx]=kd*ks;gv[lidx]=vd;}
        if(lidx==0u) {
            float br=0.0f,ar=0.0f;
            for(uint j=0u;j<NUM_SG;++j){br+=b_sg[j];ar+=a_sg[j];}
            float alpha=ar+ssm_dt[h],sp=alpha>20.0f?alpha:log(1.0f+exp(alpha));
            eb=float2(exp(ssm_a[h]*sp),prefill_sigmoid(br));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint i0=4u*lane;
        float4 k4=float4(gk[i0],gk[i0+1u],gk[i0+2u],gk[i0+3u]);
        float4 q4=float4(gq[i0],gq[i0+1u],gq[i0+2u],gq[i0+3u]);
        for(uint r=0u;r<16u;r+=2u) {
            uint ra=sg_id+r*NUM_SG,rb=ra+NUM_SG;
            float4 sa=state_regs[r]*eb.x,sb=state_regs[r+1u]*eb.x;
            float da=eb.y*(gv[ra]-simd_sum(dot(sa,k4)));
            float db=eb.y*(gv[rb]-simd_sum(dot(sb,k4)));
            float4 na=sa+k4*da,nb=sb+k4*db;
            state_regs[r]=na;state_regs[r+1u]=nb;
            float oa=simd_sum(dot(na,q4)),ob=simd_sum(dot(nb,q4));
            if(lane==0u){go[ra]=oa;go[rb]=ob;}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float od=lidx<GDN_HDIM?go[lidx]:0.0f,so=simd_sum(od*od);
        if(lane==0u)q_sg[sg_id]=so;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float osum=0.0f;for(uint j=0u;j<4u;++j)osum+=q_sg[j];
        if(lidx<GDN_HDIM)
            go[lidx]=od*rsqrt(osum/float(GDN_HDIM)+EPS)*ssm_norm[lidx]
                    *prefill_silu(z_cur[token*GDN_VDIM+h*GDN_HDIM+lidx]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(lidx<cols4) {
            uint j=4u*lidx;
            attn_acc4[token*Q4+(h*GDN_HDIM)/4u+lidx]
                =float4(go[j],go[j+1u],go[j+2u],go[j+3u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint r=0u;r<16u;++r)
        gdn_state[state_base+(sg_id+r*NUM_SG)*cols4+lane]=state_regs[r];
}

//! entry gdn_conv_commit_prefill
//! Publish the terminal three convolution taps after all prompt rows are consumed.
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_conv_commit_prefill(device const float* qkv_cur [[buffer(0)]],
                                    device float* conv_state [[buffer(1)]],
                                    constant uint& tokens [[buffer(2)]],
                                    device const uint* mtp_slot [[buffer(3)]],
                                    uint lidx [[thread_index_in_threadgroup]],
                                    uint3 gid [[threadgroup_position_in_grid]]) {
    uint c=gid.x*WG_SIZE+lidx;if(c>=CONV_DIM)return;
    conv_state+=mtp_slot[0]*CONV_DIM*3u;
    float a=conv_state[c*3u],b=conv_state[c*3u+1u],d=conv_state[c*3u+2u];
    conv_state[c*3u]=tokens>=3u?qkv_cur[(tokens-3u)*CONV_DIM+c]:tokens==2u?d:b;
    conv_state[c*3u+1u]=tokens>=2u?qkv_cur[(tokens-2u)*CONV_DIM+c]:d;
    conv_state[c*3u+2u]=qkv_cur[(tokens-1u)*CONV_DIM+c];
    (void)a;
}

//! entry output_quant_prefill
//! Attention and GDN both publish an already-gated 6144-wide float row.
[[max_total_threads_per_threadgroup(256)]]
kernel void output_quant_prefill(device const float4* attn_acc4 [[buffer(0)]],
                                 device uint* quant_cache [[buffer(1)]],
                                 constant uint& tokens [[buffer(2)]],
                                 uint lidx [[thread_index_in_threadgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]]) {
    uint token=gid.x;if(token>=tokens)return;
    device const float4* row=attn_acc4+token*Q4;
    device half4* cache=reinterpret_cast<device half4*>(quant_cache)+token*Q4;
    for(uint word=lidx;word<Q4;word+=WG_SIZE)
        cache[word]=half4(row[word]);
}

inline void prefill_output_project(uint tokens,device const uint* output_q8,
                                   device const uint* weight,uint fmt,device float* x_rows,
                                   uint tid,uint3 gid,threadgroup half* scratch,
                                   LoraB lb = lora_none()) {
    uint base=gid.y*64u,remain=tokens-min(base,tokens);
    if(remain<=16u)
        prefill_mma_project_format<16u,HIDDEN,Q_WIDTH,true>(tokens,output_q8,weight,fmt,
            x_rows,gid.x,base/16u,tid,scratch,lb);
    else if(remain<=32u)
        prefill_mma_project_format<32u,HIDDEN,Q_WIDTH,true>(tokens,output_q8,weight,fmt,
            x_rows,gid.x,base/32u,tid,scratch,lb);
    else
        prefill_mma_project_format<64u,HIDDEN,Q_WIDTH,true>(tokens,output_q8,weight,fmt,
            x_rows,gid.x,base/64u,tid,scratch,lb);
}

//! entry attn_out_prefill_mma
//! Tiled attention output projection and residual.
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_out_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                                 device const uint* o_w [[buffer(1)]],
                                 device float* x_rows [[buffer(2)]],
                                 constant uint& tokens [[buffer(3)]],
                                 constant uint& layer_index [[buffer(4)]],
                                 device const half* lora_out_b [[buffer(5)]],
                                 device const half* lora_out_ax [[buffer(6)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half scratch[64u*32u+64u*32u];
    prefill_output_project(tokens,quant_cache,o_w,O_FMT[layer_index],x_rows,tid,gid,scratch,
        LoraB{lora_out_b,lora_out_ax,LORA_RANK});
}

//! entry gdn_out_prefill_mma
//! Tiled gated-delta output projection and residual.
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_out_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                                device const uint* o_w [[buffer(1)]],
                                device float* x_rows [[buffer(2)]],
                                constant uint& tokens [[buffer(3)]],
                                constant uint& layer_index [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half scratch[64u*32u+64u*32u];
    prefill_output_project(tokens,quant_cache,o_w,SSMO_FMT[layer_index],x_rows,tid,gid,scratch);
}

//! entry ffn_gateup_prefill_mma
//! Expand source-format gate/up tiles once per prompt-row tile and reuse via Metal SIMD MMA.
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_gateup_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                                   device const uint* ffn_gate_weight [[buffer(1)]],
                                   device const uint* ffn_up_weight [[buffer(2)]],
                                   device half* mid_quant [[buffer(3)]],
                                   constant uint& tokens [[buffer(4)]],
                                   constant uint& layer_index [[buffer(5)]],
                                   device const half* lora_ffn_b [[buffer(6)]],
                                   device const half* lora_ffn_ax [[buffer(7)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half scratch[64u*32u+64u*32u];
    float gate[(64u/8u)*2u*2u];
    const LoraB lg{lora_ffn_b,lora_ffn_ax,LORA_FFN_RANKS};
    const LoraB lu{lora_ffn_b+INTERMEDIATE*LORA_RANK,lora_ffn_ax+LORA_RANK,LORA_FFN_RANKS};
    uint base=gid.y*64u,remain=tokens-min(base,tokens);
    if(remain<=16u) {
        prefill_mma_project_format<16u,INTERMEDIATE,HIDDEN,false,false,true>(tokens,quant_cache,ffn_gate_weight,GATE_FMT[layer_index],
            nullptr,gid.x,base/16u,tid,scratch,lg,gate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefill_mma_project_format<16u,INTERMEDIATE,HIDDEN,false,true>(tokens,quant_cache,ffn_up_weight,UP_FMT[layer_index],
            reinterpret_cast<device float*>(mid_quant),gid.x,base/16u,tid,scratch,lu,gate);
    } else if(remain<=32u) {
        prefill_mma_project_format<32u,INTERMEDIATE,HIDDEN,false,false,true>(tokens,quant_cache,ffn_gate_weight,GATE_FMT[layer_index],
            nullptr,gid.x,base/32u,tid,scratch,lg,gate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefill_mma_project_format<32u,INTERMEDIATE,HIDDEN,false,true>(tokens,quant_cache,ffn_up_weight,UP_FMT[layer_index],
            reinterpret_cast<device float*>(mid_quant),gid.x,base/32u,tid,scratch,lu,gate);
    } else {
        prefill_mma_project_format<64u,INTERMEDIATE,HIDDEN,false,false,true>(tokens,quant_cache,ffn_gate_weight,GATE_FMT[layer_index],
            nullptr,gid.x,base/64u,tid,scratch,lg,gate);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefill_mma_project_format<64u,INTERMEDIATE,HIDDEN,false,true>(tokens,quant_cache,ffn_up_weight,UP_FMT[layer_index],
            reinterpret_cast<device float*>(mid_quant),gid.x,base/64u,tid,scratch,lu,gate);
    }
}

//! entry ffn_down_prefill_mma
//! Tiled source-format down projection; each output row is owned by one tile.
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_down_prefill_mma(device const uint* mid_q [[buffer(0)]],
                                 device const uint* down_w [[buffer(1)]],
                                 device float* x_rows [[buffer(2)]],
                                 constant uint& tokens [[buffer(3)]],
                                 constant uint& layer_index [[buffer(4)]],
                                 device const half* lora_down_b [[buffer(5)]],
                                 device const half* lora_down_ax [[buffer(6)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup half scratch[64u*32u+64u*32u];
    const LoraB lb{lora_down_b,lora_down_ax,LORA_RANK};
    uint base=gid.y*64u,remain=tokens-min(base,tokens);
    if(remain<=16u)
        prefill_mma_project_format<16u,HIDDEN,INTERMEDIATE,true>(tokens,mid_q,down_w,DOWN_FMT[layer_index],
            x_rows,gid.x,base/16u,tid,scratch,lb);
    else if(remain<=32u)
        prefill_mma_project_format<32u,HIDDEN,INTERMEDIATE,true>(tokens,mid_q,down_w,DOWN_FMT[layer_index],
            x_rows,gid.x,base/32u,tid,scratch,lb);
    else
        prefill_mma_project_format<64u,HIDDEN,INTERMEDIATE,true>(tokens,mid_q,down_w,DOWN_FMT[layer_index],
            x_rows,gid.x,base/64u,tid,scratch,lb);
}

// The Pi adapter's A x over the prompt's rows (lora.metalh).
template<uint K>
inline void lora_prompt_ax(device const uint* table,device const half* a,device const float* on,device half* out,uint ranks,
                           uint tokens,uint tid,uint3 gid,threadgroup float* red) {
    if(LORA_TILE_ROWS*gid.y>=tokens)return;
    lora_ax_tile<K>(reinterpret_cast<device const half*>(table),a,LORA_RANK*gid.x,LORA_TILE_ROWS*gid.y,tokens,out,ranks,on,tid,red);
}

//! entry lora_qkv_prefill
//! The Pi adapter's (alpha / rank) A x of the prompt rows' attention input, for q, k and v.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(256)]]
kernel void lora_qkv_prefill(device const uint* quant_cache [[buffer(0)]],
                             device const half* lora_qkv_a [[buffer(1)]],
                             device half* lora_qkv_ax [[buffer(2)]],
                             constant uint& tokens [[buffer(3)]],
                             constant uint& layer_index [[buffer(4)]],
                             device const float* lora_on [[buffer(5)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float red[LORA_TILE_RED];
    lora_prompt_ax<HIDDEN>(quant_cache,lora_qkv_a,lora_on,lora_qkv_ax,LORA_QKV_RANKS,tokens,tid,gid,red);
}

//! entry lora_out_prefill
//! The Pi adapter's (alpha / rank) A x of the prompt rows' gated attention output.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(256)]]
kernel void lora_out_prefill(device const uint* quant_cache [[buffer(0)]],
                             device const half* lora_out_a [[buffer(1)]],
                             device half* lora_out_ax [[buffer(2)]],
                             constant uint& tokens [[buffer(3)]],
                             constant uint& layer_index [[buffer(4)]],
                             device const float* lora_on [[buffer(5)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float red[LORA_TILE_RED];
    lora_prompt_ax<Q_WIDTH>(quant_cache,lora_out_a,lora_on,lora_out_ax,LORA_RANK,tokens,tid,gid,red);
}

//! entry lora_ffn_prefill
//! The Pi adapter's (alpha / rank) A x of the prompt rows' FFN input, for gate and up.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(256)]]
kernel void lora_ffn_prefill(device const uint* quant_cache [[buffer(0)]],
                             device const half* lora_ffn_a [[buffer(1)]],
                             device half* lora_ffn_ax [[buffer(2)]],
                             constant uint& tokens [[buffer(3)]],
                             constant uint& layer_index [[buffer(4)]],
                             device const float* lora_on [[buffer(5)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float red[LORA_TILE_RED];
    lora_prompt_ax<HIDDEN>(quant_cache,lora_ffn_a,lora_on,lora_ffn_ax,LORA_FFN_RANKS,tokens,tid,gid,red);
}

//! entry lora_down_prefill
//! The Pi adapter's (alpha / rank) A x of the prompt rows' SwiGLU, for down.
//! halo ffn_mid: after 32
[[max_total_threads_per_threadgroup(256)]]
kernel void lora_down_prefill(device const uint* ffn_mid [[buffer(0)]],
                              device const half* lora_down_a [[buffer(1)]],
                              device half* lora_down_ax [[buffer(2)]],
                              constant uint& tokens [[buffer(3)]],
                              constant uint& layer_index [[buffer(4)]],
                              device const float* lora_on [[buffer(5)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float red[LORA_TILE_RED];
    lora_prompt_ax<INTERMEDIATE>(ffn_mid,lora_down_a,lora_on,lora_down_ax,LORA_RANK,tokens,tid,gid,red);
}

// The GPU side of the Neural Engine split, adapted from Splash's ane_ffn.metal
// (https://github.com/incoai/splash). Apache License 2.0, modified for these weight layouts.
constant float ANE_INT8_PEAK = 127.0f;
constant float ANE_INT8_UNIT = 128.0f;
constant float ANE_PEAK_FLOOR = 0x1p-14f;
constant uint ANE_SEGMENT = 2560u;  // the Neural Engine's K segments
constant uint ANE_INPUTS = HIDDEN + LORA_FFN_RANKS;  // an input row: the FFN input, then gate's and up's ranks
constant uint ANE_OUTPUTS = HIDDEN + LORA_RANK;  // the partial's rows under both scales: down's, then A_down's
static_assert(ANE_LORA_RANK == LORA_RANK, "tools/ane_split.py widens the program by the adapter's rank");

inline void ane_presign(thread float (&v)[4], uint bits) {
    if (!ANE_PRESIGN) return;
    #pragma unroll
    for (uint e = 0u; e < 4u; ++e) v[e] = as_type<float>(as_type<uint>(v[e]) ^ (((bits >> e) & 1u) << 31u));
}
inline void ane_presign(thread float4& v, uint bits) {
    if (!ANE_PRESIGN) return;
    v = as_type<float4>(as_type<uint4>(v) ^ (((uint4(bits) >> uint4(0u, 1u, 2u, 3u)) & 1u) << 31u));
}

// One block of K * 128 values held four values per lane in each 128 (value k * 128 + lane * 4 + e).
template <uint K>
inline void ane_rotate_block(thread float (&value)[K][4], uint lane) {
    #pragma unroll
    for (uint k = 0u; k < K; ++k) ane_presign(value[k], ANE_PRESIGN_BITS[4u * k + (lane >> 3u)] >> ((lane & 7u) * 4u));
    #pragma unroll
    for (uint k = 0u; k < K; ++k) {
        thread float (&v)[4] = value[k];
        #pragma unroll
        for (uint half_span = 1u; half_span < 4u; half_span <<= 1u)
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e)
                if (!(e & half_span)) {
                    const float a = v[e], b = v[e + half_span];
                    v[e] = a + b;
                    v[e + half_span] = a - b;
                }
        #pragma unroll
        for (uint mask = 1u; mask < 32u; mask <<= 1u)
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) {
                const float other = simd_shuffle_xor(v[e], ushort(mask));
                v[e] = (lane & mask) ? other - v[e] : v[e] + other;
            }
    }
    #pragma unroll
    for (uint half_span = 1u; half_span < K; half_span <<= 1u)
        #pragma unroll
        for (uint k = 0u; k < K; ++k)
            if (!(k & half_span))
                #pragma unroll
                for (uint e = 0u; e < 4u; ++e) {
                    const float a = value[k][e], b = value[k + half_span][e];
                    value[k][e] = a + b;
                    value[k + half_span][e] = a - b;
                }
    const float norm = rsqrt(float(K * 128u));
    #pragma unroll
    for (uint k = 0u; k < K; ++k) {
        const uint bits = ANE_SIGN_BITS[4u * k + (lane >> 3u)] >> ((lane & 7u) * 4u);
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) value[k][e] *= (((bits >> e) & 1u) ? -norm : norm);
    }
}

// The model's row-scale table, written once a load by its preparation.
inline uint ane_scale_row(uint layer, uint part) {
    return layer * (2u * ANE_CHANNELS_MAX + ANE_OUTPUTS + LORA_FFN_RANKS) + (part < 3u ? part * ANE_CHANNELS_MAX : 2u * ANE_CHANNELS_MAX + ANE_OUTPUTS);
}

template <uint F>
inline void ane_decode_group(device const uint* w, uint rows, uint K, uint n, uint k, thread float4& a, thread float4& b) {
    LwMat<F>(w, rows, K).group(n, k / 32u, (k / 8u) & 3u, a, b);
}
inline void ane_weight_group(uint fmt, device const uint* w, uint rows, uint K, uint n, uint k, thread float4 (&x)[2]) {
    float4 a = 0.0f, b = 0.0f;
    switch (fmt) {
        case FMT_Q2K: ane_decode_group<FMT_Q2K>(w, rows, K, n, k, a, b); break;
        case FMT_IQ2XXS: ane_decode_group<FMT_IQ2XXS>(w, rows, K, n, k, a, b); break;
        case FMT_IQ2XS: ane_decode_group<FMT_IQ2XS>(w, rows, K, n, k, a, b); break;
        case FMT_IQ2S: ane_decode_group<FMT_IQ2S>(w, rows, K, n, k, a, b); break;
        case FMT_IQ1M: ane_decode_group<FMT_IQ1M>(w, rows, K, n, k, a, b); break;
        case FMT_IQ3S_AL: ane_decode_group<FMT_IQ3S_AL>(w, rows, K, n, k, a, b); break;
        case FMT_IQ3XXS_AL: ane_decode_group<FMT_IQ3XXS_AL>(w, rows, K, n, k, a, b); break;
        case FMT_IQ4XS_AL: ane_decode_group<FMT_IQ4XS_AL>(w, rows, K, n, k, a, b); break;
        case FMT_Q4K_AL: ane_decode_group<FMT_Q4K_AL>(w, rows, K, n, k, a, b); break;
        default: break;
    }
    x[0] = a;
    x[1] = b;
}
inline void ane_weight_values(uint fmt, device const uint* w, uint rows, uint K, uint n, uint k, thread float (&v)[4]) {
    float4 x[2];
    ane_weight_group(fmt, w, rows, K, n, k & ~7u, x);
    const float4 h = (k & 4u) ? x[1] : x[0];
    for (uint e = 0u; e < 4u; ++e) v[e] = h[e];
}

inline void ane_down_group(uint fmt, device const uint* w, device const half* lora_down_a, uint n, uint k, thread float4 (&x)[2]) {
    if (n < HIDDEN) {
        ane_weight_group(fmt, w, HIDDEN, INTERMEDIATE, n, k, x);
        return;
    }
    device const half4* a = reinterpret_cast<device const half4*>(lora_down_a + ulong(n - HIDDEN) * INTERMEDIATE + k);
    x[0] = float4(a[0]);
    x[1] = float4(a[1]);
}

// A lane holds eight values a group decodes.
inline void ane_rotate_lane(thread float4 (&x)[2]) {
    #pragma unroll
    for (uint q = 0u; q < 2u; ++q) {
        float4 a = x[q];
        a = float4(a.x + a.y, a.x - a.y, a.z + a.w, a.z - a.w);
        x[q] = float4(a.x + a.z, a.y + a.w, a.x - a.z, a.y - a.w);
    }
    const float4 a = x[0], b = x[1];
    x[0] = a + b;
    x[1] = a - b;
}
// The stage over lane bit `mask`: the lower lane's a + b, the upper's a - b.
inline void ane_rotate_across(thread float4 (&x)[2], uint lane, uint mask) {
    const float s = (lane & mask) ? -1.0f : 1.0f;
    #pragma unroll
    for (uint q = 0u; q < 2u; ++q) x[q] = fma(float4(s), x[q], simd_shuffle_xor(x[q], ushort(mask)));
}
// Four rotated values as int8: clamp(rint((v * (+-norm)) * inverse)), sign i bit i of `bits`.
inline uint ane_weight_bytes(float4 v, uint bits, float norm, float inverse) {
    #pragma clang fp contract(off)
    int4 i;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const float t = as_type<float>(as_type<uint>(v[c] * norm) ^ (((bits >> c) & 1u) << 31u));
        i[c] = as_type<int>(t * inverse + 12582912.0f) - as_type<int>(12582912.0f);
    }
    return as_type<uint>(char4(clamp(i, -127, 127)));
}

//! entry ane_rotate_prefill
//! The FFN input rows rotated in 128-value blocks and scaled to int8's peak, token-major, with each token's scale; the Pi adapter's A x after them.
// One threadgroup a prompt row, each simdgroup rotating five of its forty blocks.
//! plane ane_rotated: 5184 * 2 bytes per prompt row
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_rotate_prefill(device const uint* quant_cache [[buffer(0)]],
                               device half* ane_rotated [[buffer(1)]],
                               device half* ane_tx [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               device const half* lora_ffn_ax [[buffer(4)]],
                               device const half* ane_row_scales [[buffer(5)]],
                               constant uint& layer_index [[buffer(6)]],
                               uint3 gid [[threadgroup_position_in_grid]],
                               uint simd_group [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[NUM_SG];
    const uint row = gid.x;
    if (row >= tokens) return;
    const uint blocks = HIDDEN / 128u / NUM_SG;
    device const half* table = reinterpret_cast<device const half*>(quant_cache);
    float value[HIDDEN / 128u / NUM_SG][1][4];
    float peak = 0.0f;
    for (uint block = 0u; block < blocks; ++block) {
        const uint k = (simd_group * blocks + block) * 128u + lane * 4u;
        const half4 x = *reinterpret_cast<device const half4*>(table + ulong(row) * HIDDEN + k);
        for (uint e = 0u; e < 4u; ++e) value[block][0][e] = float(x[e]);
        ane_rotate_block<1>(value[block], lane);
        for (uint e = 0u; e < 4u; ++e) peak = max(peak, fabs(value[block][0][e]));
    }
    float rank = 0.0f;
    const uint r = simd_group * 32u + lane;
    if (r < LORA_FFN_RANKS) {
        rank = float(lora_ffn_ax[row * LORA_FFN_RANKS + r]) * float(ane_row_scales[ane_scale_row(layer_index, 3u) + r]);
        peak = max(peak, fabs(rank));
    }
    peak = simd_max(peak);
    if (lane == 0u) peaks[simd_group] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = 0.0f;
    for (uint group = 0u; group < NUM_SG; ++group) peak = max(peak, peaks[group]);
    const float scale = max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK, inverse = 1.0f / scale;
    for (uint block = 0u; block < blocks; ++block) {
        const uint k = (simd_group * blocks + block) * 128u + lane * 4u;
        for (uint e = 0u; e < 4u; ++e) ane_rotated[ulong(row) * ANE_INPUTS + k + e] = half(value[block][0][e] * inverse);
    }
    if (r < LORA_FFN_RANKS) ane_rotated[ulong(row) * ANE_INPUTS + HIDDEN + r] = half(rank * inverse);
    if (simd_group == 0u && lane == 0u) ane_tx[row] = half(scale * ANE_INT8_UNIT);
}

//! entry ane_pack_prefill
//! The rotated rows as the Neural Engine's channel-major int8 inputs, in 32 x 32 tiles of rows by channels.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_pack_prefill(device const half* ane_rotated [[buffer(0)]],
                             device char* ane_x0 [[buffer(1)]],
                             device char* ane_x1 [[buffer(2)]],
                             constant uint& tokens [[buffer(3)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint3 tile [[threadgroup_position_in_grid]]) {
    threadgroup half staged[32][33];
    constexpr uint tiles = ANE_SEGMENT / 32u + 1u;
    const uint segment = tile.y / tiles, local = tile.y % tiles * 32u;
    const uint channel = local < ANE_SEGMENT ? segment * ANE_SEGMENT + local : HIDDEN + segment * LORA_RANK;
    const uint row = tile.x * 32u, x = tid & 31u, y = tid >> 5u;
    for (uint j = y; j < 32u; j += 8u)
        staged[j][x] = row + j < tokens ? ane_rotated[ulong(row + j) * ANE_INPUTS + channel + x] : half(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device char* packed = segment == 0u ? ane_x0 : ane_x1;
    for (uint j = y; j < 32u; j += 8u)
        packed[ulong(local + j) * ANE_X_PITCH + row + x] = char(clamp(rint(float(staged[x][j])), -ANE_INT8_PEAK, ANE_INT8_PEAK));
}

//! entry ane_gateup_scale_prepare
//! Gate's and up's Neural Engine rows: each row's peak over its rotated 128-value blocks, as its int8 scale.
// One simdgroup a row, eight rows a threadgroup; grid y 0 gate, 1 up.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_gateup_scale_prepare(device const uint* ffn_gate_weight [[buffer(0)]],
                                     device const uint* ffn_up_weight [[buffer(1)]],
                                     device half* ane_row_scales [[buffer(2)]],
                                     constant uint& layer_index [[buffer(3)]],
                                     constant uint& ane_channels [[buffer(4)]],
                                     uint3 gid [[threadgroup_position_in_grid]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint ane_lead = INTERMEDIATE - ane_channels;
    const uint row = gid.x * NUM_SG + simd_group, up = gid.y;
    if (ane_lead + row >= INTERMEDIATE) return;
    const uint fmt = up ? UP_FMT[layer_index] : GATE_FMT[layer_index];
    device const uint* weight = up ? ffn_up_weight : ffn_gate_weight;
    float peak = 0.0f;
    for (uint block = 0u; block < HIDDEN / 128u; ++block) {
        float value[1][4];
        ane_weight_values(fmt, weight, INTERMEDIATE, HIDDEN, ane_lead + row, block * 128u + lane * 4u, value[0]);
        ane_rotate_block<1>(value, lane);
        for (uint e = 0u; e < 4u; ++e) peak = max(peak, fabs(value[0][e]));
    }
    peak = simd_max(peak);
    if (lane == 0u)
        ane_row_scales[ane_scale_row(layer_index, up) + row] = half(max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK * ANE_INT8_UNIT);
}

//! entry ane_lora_scale_prepare
//! The gains of the adapter's gate and up ranks: the least that fits each column of B, over the engine's channels, in int8 under the weight rows' scales.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_lora_scale_prepare(device const half* lora_ffn_b [[buffer(0)]],
                                   device half* ane_row_scales [[buffer(1)]],
                                   constant uint& layer_index [[buffer(2)]],
                                   constant uint& ane_channels [[buffer(3)]],
                                   uint3 gid [[threadgroup_position_in_grid]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint ane_lead = INTERMEDIATE - ane_channels;
    threadgroup float peaks[NUM_SG][32];
    const uint up = gid.x;
    float peak = 0.0f;
    for (uint row = simd_group; row < ane_channels; row += NUM_SG)
        peak = max(peak, fabs(float(lora_ffn_b[(up * INTERMEDIATE + ane_lead + row) * LORA_RANK + lane]))
                             / float(ane_row_scales[ane_scale_row(layer_index, up) + row]));
    peaks[simd_group][lane] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group != 0u) return;
    for (uint group = 1u; group < NUM_SG; ++group) peak = max(peak, peaks[group][lane]);
    ane_row_scales[ane_scale_row(layer_index, 3u) + up * LORA_RANK + lane] = half(max(peak * ANE_INT8_UNIT / ANE_INT8_PEAK, ANE_PEAK_FLOOR));
}

//! entry ane_gateup_weights_prefill
//! Gate's and up's Neural Engine rows rotated in 128-value blocks, as int8 under their row scales, in 2,560-input segments; the Pi adapter's B after them.
// A simdgroup takes a row's 512-input step, a lane its inputs 8 lane + e and 256 + 8 lane + e.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_gateup_weights_prefill(device const uint* ffn_gate_weight [[buffer(0)]],
                                       device const uint* ffn_up_weight [[buffer(1)]],
                                       device const half* ane_row_scales [[buffer(2)]],
                                       device char* ane_wg0 [[buffer(3)]],
                                       device char* ane_wg1 [[buffer(4)]],
                                       device char* ane_wu0 [[buffer(5)]],
                                       device char* ane_wu1 [[buffer(6)]],
                                       constant uint& layer_index [[buffer(7)]],
                                       device half* ane_sg [[buffer(8)]],
                                       device half* ane_su [[buffer(9)]],
                                       device const half* lora_ffn_b [[buffer(10)]],
                                       constant uint& ane_channels [[buffer(11)]],
                                       uint3 gid [[threadgroup_position_in_grid]],
                                       uint simd_group [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint ane_lead = INTERMEDIATE - ane_channels;
    const uint row = gid.x * NUM_SG + simd_group, input = gid.y * 512u + lane * 8u, up = gid.z;
    if (ane_lead + row >= INTERMEDIATE) return;
    const uint fmt = up ? UP_FMT[layer_index] : GATE_FMT[layer_index];
    device const uint* weight = up ? ffn_up_weight : ffn_gate_weight;
    float4 value[2][2];
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        ane_weight_group(fmt, weight, INTERMEDIATE, HIDDEN, ane_lead + row, input + h * 256u, value[h]);
        const uint pre = ANE_PRESIGN_BITS[(lane % 16u) / 4u] >> (lane % 4u * 8u);
        ane_presign(value[h][0], pre);
        ane_presign(value[h][1], pre >> 4u);
        ane_rotate_lane(value[h]);
    }
    #pragma unroll
    for (uint mask = 1u; mask < 16u; mask <<= 1u)
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) ane_rotate_across(value[h], lane, mask);
    const half scale = ane_row_scales[ane_scale_row(layer_index, up) + row];
    const float norm = rsqrt(128.0f), inverse = ANE_INT8_UNIT / float(scale);
    if (gid.y == 0u) {
        if (lane == 0u) (up ? ane_su : ane_sg)[row * (ANE_SCALE_PITCH / 2u)] = scale;
        const float b = float(lora_ffn_b[(up * INTERMEDIATE + ane_lead + row) * LORA_RANK + lane])
                      / float(ane_row_scales[ane_scale_row(layer_index, 3u) + up * LORA_RANK + lane]);
        const ulong at = ulong(row) * ANE_W_PITCH + ANE_SEGMENT + lane;
        (up ? ane_wu1 : ane_wg0)[at] = char(clamp(rint(b * inverse), -ANE_INT8_PEAK, ANE_INT8_PEAK));
        (up ? ane_wu0 : ane_wg1)[at] = char(0);
    }
    const uint bits = ANE_SIGN_BITS[(lane % 16u) / 4u] >> (lane % 4u * 8u);
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        const uint k = input + h * 256u;
        device char* output = up ? (k < ANE_SEGMENT ? ane_wu0 : ane_wu1) : (k < ANE_SEGMENT ? ane_wg0 : ane_wg1);
        *reinterpret_cast<device uint2*>(output + ulong(row) * ANE_W_PITCH + k % ANE_SEGMENT) =
            uint2(ane_weight_bytes(value[h][0], bits, norm, inverse), ane_weight_bytes(value[h][1], bits >> 4u, norm, inverse));
    }
}

//! entry ane_down_scale_prepare
//! Down's rows over the Neural Engine's inputs, then the Pi adapter's A_down's: each row's peak over its rotated 512-value blocks, as its int8 scale.
// Run once a load by the model's preparation, into the layer's rows of the scale table.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_down_scale_prepare(device const uint* down_w [[buffer(0)]],
                                   device half* ane_row_scales [[buffer(1)]],
                                   constant uint& layer_index [[buffer(2)]],
                                   device const half* lora_down_a [[buffer(3)]],
                                   constant uint& ane_channels [[buffer(4)]],
                                   uint3 gid [[threadgroup_position_in_grid]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint ane_lead = INTERMEDIATE - ane_channels;
    const uint row = gid.x * NUM_SG + simd_group, fmt = DOWN_FMT[layer_index];
    float peak = 0.0f;
    for (uint block = ane_lead; block < INTERMEDIATE; block += 512u) {
        float value[4][4];
        for (uint k = 0u; k < 4u; ++k) {
            const uint at = block + k * 128u + lane * 4u;
            float4 x[2];
            ane_down_group(fmt, down_w, lora_down_a, row, at & ~7u, x);
            for (uint e = 0u; e < 4u; ++e) value[k][e] = x[(at >> 2u) & 1u][e];
        }
        ane_rotate_block<4>(value, lane);
        for (uint k = 0u; k < 4u; ++k)
            for (uint e = 0u; e < 4u; ++e) peak = max(peak, fabs(value[k][e]));
    }
    peak = simd_max(peak);
    if (lane == 0u)
        ane_row_scales[ane_scale_row(layer_index, 2u) + row] = half(max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK * ANE_INT8_UNIT);
}

static_assert(ANE_DOWN_SEGMENTS == 6u, "ane_down_weights_prefill declares 6 down segments");

//! entry ane_down_weights_prefill
//! Down's rows over the Neural Engine's inputs, then the Pi adapter's A_down's, rotated in 512-value blocks, as int8 under their row scales, in segments of the lines' width.
// A simdgroup takes a row's 512-value block, a lane its values 8 lane + e and 256 + 8 lane + e.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_down_weights_prefill(device const uint* down_w [[buffer(0)]],
                                     device const half* ane_row_scales [[buffer(1)]],
                                     device half* ane_sd [[buffer(2)]],
                                     constant uint& layer_index [[buffer(3)]],
                                     device char* ane_wd0 [[buffer(4)]],
                                     device char* ane_wd1 [[buffer(5)]],
                                     device char* ane_wd2 [[buffer(6)]],
                                     device char* ane_wd3 [[buffer(7)]],
                                     device char* ane_wd4 [[buffer(8)]],
                                     device char* ane_wd5 [[buffer(9)]],
                                     device const half* lora_down_a [[buffer(10)]],
                                     constant uint& ane_channels [[buffer(11)]],
                                     uint3 gid [[threadgroup_position_in_grid]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint ane_lead = INTERMEDIATE - ane_channels;
    const uint row = gid.x * NUM_SG + simd_group, input = gid.y * 512u + lane * 8u;
    if (ane_lead + input >= INTERMEDIATE) return;
    const half scale = ane_row_scales[ane_scale_row(layer_index, 2u) + row];
    if (gid.y == 0u && lane == 0u) ane_sd[row * (ANE_SCALE_PITCH / 2u)] = scale;
    const float norm = rsqrt(512.0f), inverse = ANE_INT8_UNIT / float(scale);
    const uint fmt = DOWN_FMT[layer_index];
    const uint start = ane_lead + gid.y * 512u + lane * 8u;
    float4 value[2][2];
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        ane_down_group(fmt, down_w, lora_down_a, row, start + h * 256u, value[h]);
        const uint pre = ANE_PRESIGN_BITS[h * 8u + lane / 4u] >> (lane % 4u * 8u);
        ane_presign(value[h][0], pre);
        ane_presign(value[h][1], pre >> 4u);
        ane_rotate_lane(value[h]);
    }
    #pragma unroll
    for (uint mask = 1u; mask < 32u; mask <<= 1u)
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) ane_rotate_across(value[h], lane, mask);
    #pragma unroll
    for (uint q = 0u; q < 2u; ++q) {
        const float4 a = value[0][q], b = value[1][q];
        value[0][q] = a + b;
        value[1][q] = a - b;
    }
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        const uint bits = ANE_SIGN_BITS[h * 8u + lane / 4u] >> (lane % 4u * 8u);
        const uint k = input + h * 256u, segment = k / ANE_WD_PITCH, local = k - segment * ANE_WD_PITCH;
        device char* output = segment == 0u ? ane_wd0 : segment == 1u ? ane_wd1 : segment == 2u ? ane_wd2 : segment == 3u ? ane_wd3 : segment == 4u ? ane_wd4 : ane_wd5;
        *reinterpret_cast<device uint2*>(output + ulong(row) * ANE_WD_PITCH + local) =
            uint2(ane_weight_bytes(value[h][0], bits, norm, inverse), ane_weight_bytes(value[h][1], bits >> 4u, norm, inverse));
    }
}

//! entry lora_down_lead_prefill
//! The Pi adapter's A x of the prompt rows' SwiGLU over the GPU's channels of the FFN split, fp32 for the join; and down's B kept for it.
//! halo ffn_mid: after 32
// The split route's down.
//! plane lora_down_part: 2048 * 32 * 4 bytes
//! plane lora_down_held: 5120 * 32 * 2 bytes
[[max_total_threads_per_threadgroup(256)]]
kernel void lora_down_lead_prefill(device const uint* ffn_mid [[buffer(0)]],
                                   device const half* lora_down_a [[buffer(1)]],
                                   device float* lora_down_part [[buffer(2)]],
                                   constant uint& tokens [[buffer(3)]],
                                   constant uint& layer_index [[buffer(4)]],
                                   device const half* lora_down_b [[buffer(5)]],
                                   device half* lora_down_held [[buffer(6)]],
                                   constant uint& ane_channels [[buffer(7)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]],
                                   uint3 tiles [[threadgroups_per_grid]]) {
    const uint ane_lead = INTERMEDIATE - ane_channels;
    threadgroup float red[LORA_TILE_RED];
    for (uint i = gid.y * 256u + tid; i < HIDDEN * LORA_RANK / 4u; i += tiles.y * 256u)
        reinterpret_cast<device half4*>(lora_down_held)[i] = reinterpret_cast<device const half4*>(lora_down_b)[i];
    const uint row0 = LORA_TILE_ROWS * gid.y;
    if (row0 >= tokens) return;
    lora_ax_sums<INTERMEDIATE>(reinterpret_cast<device const half*>(ffn_mid), lora_down_a, 0u, row0, ane_lead / 8u, tid, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = tid; o < LORA_TILE_ROWS * LORA_RANK; o += 256u) {
        float sum = red[o];
        for (uint g = 1u; g < 8u; ++g) sum += red[g * LORA_TILE_ROWS * LORA_RANK + o];
        if (row0 + o / LORA_RANK < tokens) lora_down_part[(row0 + o / LORA_RANK) * LORA_RANK + o % LORA_RANK] = sum;
    }
}

//! entry ffn_down_lead_prefill_mma
//! The FFN split's GPU down: the leading inputs only, the intermediate the Neural Engine does not take.
// Without the Pi adapter's term: its A x needs both halves' inputs, so the join adds it (ffn_down_ane_join_prefill).
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_down_lead_prefill_mma(device const uint* ffn_mid [[buffer(0)]],
                                      device const uint* down_w [[buffer(1)]],
                                      device float* x_rows [[buffer(2)]],
                                      constant uint& tokens [[buffer(3)]],
                                      constant uint& layer_index [[buffer(4)]],
                                      constant uint& ane_channels [[buffer(5)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint3 gid [[threadgroup_position_in_grid]]) {
    const uint ane_lead = INTERMEDIATE - ane_channels;
    threadgroup half scratch[64u*32u+64u*32u];
    uint base=gid.y*64u,remain=tokens-min(base,tokens);
    if(remain<=16u)
        prefill_mma_project_format<16u,HIDDEN,INTERMEDIATE,true,false>(tokens,ffn_mid,down_w,DOWN_FMT[layer_index],
            x_rows,gid.x,base/16u,tid,scratch,lora_none(),nullptr,ane_lead);
    else if(remain<=32u)
        prefill_mma_project_format<32u,HIDDEN,INTERMEDIATE,true,false>(tokens,ffn_mid,down_w,DOWN_FMT[layer_index],
            x_rows,gid.x,base/32u,tid,scratch,lora_none(),nullptr,ane_lead);
    else
        prefill_mma_project_format<64u,HIDDEN,INTERMEDIATE,true,false>(tokens,ffn_mid,down_w,DOWN_FMT[layer_index],
            x_rows,gid.x,base/64u,tid,scratch,lora_none(),nullptr,ane_lead);
}

//! entry ffn_down_ane_join_prefill
//! The Neural Engine's partial down projection under its tokens' scales, and the Pi adapter's down, added into the residual.
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_down_ane_join_prefill(device float* x_rows [[buffer(0)]],
                                      device const half* ane_partial [[buffer(1)]],
                                      device const half* ane_tx [[buffer(2)]],
                                      constant uint& tokens [[buffer(3)]],
                                      device const float* lora_down_part [[buffer(4)]],
                                      device const half* lora_down_held [[buffer(5)]],
                                      device const float* lora_on [[buffer(6)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint3 tile [[threadgroup_position_in_grid]]) {
    threadgroup float staged[32][33];
    threadgroup float scale[32];
    threadgroup half axs[32][33], bs[32][33];
    const uint row = tile.x * 32u, channel = tile.y * 32u, x = tid & 31u, y = tid >> 5u;
    const uint token = row + x, stride = ANE_PARTIAL_PITCH / 2u;
    for (uint j = y; j < 32u; j += 8u) staged[j][x] = float(ane_partial[ulong(channel + j) * stride + token]);
    if (y == 0u) scale[x] = float(ane_partial[ulong(ANE_OUTPUTS) * stride + token]) * float(ane_tx[token]);
    for (uint j = y; j < 32u; j += 8u) {
        const float engine = float(ane_partial[ulong(HIDDEN + x) * stride + row + j])
                           * (float(ane_partial[ulong(ANE_OUTPUTS) * stride + row + j]) * float(ane_tx[row + j]));
        axs[j][x] = row + j < tokens ? half(LORA_SCALE * lora_on[row + j] * (lora_down_part[(row + j) * LORA_RANK + x] + engine))
                                     : half(0.0f);
        bs[j][x] = lora_down_held[(channel + j) * LORA_RANK + x];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = y; j < 32u; j += 8u) {
        if (row + j >= tokens) continue;
        float lora = 0.0f;
        for (uint r = 0u; r < LORA_RANK; ++r) lora += float(bs[x][r]) * float(axs[j][r]);
        x_rows[ulong(row + j) * HIDDEN + channel + x] += staged[x][j] * scale[j] + lora;
    }
}

//! entry embedding_prefill
//! Decode every prompt token into a row of the residual plane.
[[max_total_threads_per_threadgroup(256)]]
kernel void embedding_prefill(device const uint* all_ids [[buffer(0)]],
                              device const uint* embd_q [[buffer(1)]],
                              device float4* x_rows [[buffer(2)]],
                              device float4* mtp_pe4 [[buffer(3)]],
                              constant uint& request_prompt_offset [[buffer(4)]],
                              constant uint& tokens [[buffer(5)]],
                              constant uint& request_last_prompt_position [[buffer(6)]],
                              device uint* seq_tok [[buffer(7)]],
                              uint lidx [[thread_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    uint row=gid.x;
    if (lidx==0u) seq_tok[request_last_prompt_position+1u-tokens+row]=all_ids[request_prompt_offset+row];
    device const uchar* raw=reinterpret_cast<device const uchar*>(embd_q);
    for (uint w=lidx;w<H4;w+=WG_SIZE) {
        uint e=4u*w,token=all_ids[request_prompt_offset+row];
        float4 value=float4(
            prefill_iq2s_embedding_value(raw,token,e),
            prefill_iq2s_embedding_value(raw,token,e+1u),
            prefill_iq2s_embedding_value(raw,token,e+2u),
            prefill_iq2s_embedding_value(raw,token,e+3u));
        x_rows[row*H4+w]=value;
        mtp_pe4[row*H4+w]=value;
    }
}

//! entry prompt_regions
//! The prompt's decode regions: whether the adapter runs on each row, by the latest tag at or before it, and the region the prompt leaves the next token in.
// The ids are the sequence's.
[[max_total_threads_per_threadgroup(256)]]
kernel void prompt_regions(device const uint* seq_tok [[buffer(0)]],
                           device uint* sample_region [[buffer(1)]],
                           device float* lora_on [[buffer(2)]],
                           constant uint& tokens [[buffer(3)]],
                           constant uint& request_last_prompt_position [[buffer(4)]],
                           constant uint& lora_think [[buffer(5)]],
                           constant uint& lora_answer [[buffer(6)]],
                           constant uint& lora_tool [[buffer(7)]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint tags[WG_SIZE];
    const uint base = request_last_prompt_position + 1u - tokens;
    uint region = SAMPLE_REGION_NONE;
    for (uint end = base; end > 0u && region == SAMPLE_REGION_NONE; end -= min(end, WG_SIZE)) {
        tags[tid] = tid < end ? sample_tag_region(seq_tok[end - 1u - tid]) : SAMPLE_REGION_NONE;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < WG_SIZE && region == SAMPLE_REGION_NONE; ++i) region = tags[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (region == SAMPLE_REGION_NONE) region = SAMPLE_REGION_ANSWER;
    for (uint first = 0u; first < tokens; first += WG_SIZE) {
        const uint row = first + tid;
        tags[tid] = row < tokens ? sample_tag_region(seq_tok[base + row]) : SAMPLE_REGION_NONE;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint own = SAMPLE_REGION_NONE, last = SAMPLE_REGION_NONE;
        for (uint i = tid + 1u; i > 0u && own == SAMPLE_REGION_NONE; --i) own = tags[i - 1u];
        for (uint i = WG_SIZE; i > 0u && last == SAMPLE_REGION_NONE; --i) last = tags[i - 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (own == SAMPLE_REGION_NONE) own = region;
        if (row < tokens) lora_on[row] = float(sample_region_value(own, lora_think, lora_answer, lora_tool));
        if (last != SAMPLE_REGION_NONE) region = last;
    }
    if (tid == 0u) sample_region[0] = region;
}

//! entry seed_last_row
//! Hand the final prompt residual and absolute cursor to decode, and empty the pending GDN rows the layers replayed.
[[max_total_threads_per_threadgroup(256)]]
kernel void seed_last_row(device const float4* x_rows [[buffer(0)]],
                          device float4* x4 [[buffer(1)]],
                          device uint* pos [[buffer(2)]],
                          constant uint& request_last_prompt_position [[buffer(3)]],
                          constant uint& tokens [[buffer(4)]],
                          device uint* mtp_slot [[buffer(5)]],
                          uint lidx [[thread_index_in_threadgroup]]) {
    for (uint w=lidx;w<H4;w+=WG_SIZE) x4[w]=x_rows[(tokens-1u)*H4+w];
    // Every GDN layer's mixer has replayed the pending rows (gdn.metalh): the base alone is live.
    if (lidx==0u) { pos[0]=request_last_prompt_position; mtp_slot[1]=0u; }
}

//! plane dflash_features: 5 * 5120 * 2 bytes per prompt row
//! entry dspine_capture
//! Store the layer input at the five target layers the DSpine file declares (dflash.target_layers 2, 17, 32, 47, 62).
// The capture runs on every layer before the kind match, so attention layer 47 captures as the recurrent ones do.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_capture(device const float4* x_rows [[buffer(0)]],
                           device half4* dflash_features [[buffer(1)]],
                           constant uint& layer_index [[buffer(2)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    uint capture = 5u;
    switch (layer_index) {
        case 2u: capture = 0u; break;
        case 17u: capture = 1u; break;
        case 32u: capture = 2u; break;
        case 47u: capture = 3u; break;
        case 62u: capture = 4u; break;
    }
    if (capture == 5u) return;
    uint row = gid.x;
    device const float4* input = x_rows + row * H4;
    device half4* output = dflash_features + (row * 5u + capture) * H4;
    for (uint word = tid; word < H4; word += WG_SIZE)
        output[word] = half4(input[word]);
}
