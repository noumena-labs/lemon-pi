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
constant uint MTP_ROWS = 16u;  // zha.metalh's decode routing geometry (ZHA_Q)
constant uint H4 = 1280u;
constant uint Q4 = 1536u;
constant uint DSPINE_FEATURES = 5u * HIDDEN;
constant uint HD4 = 64u;

// Each layer's weight formats, as specialization constants.
//! specialize QG_FMT: label graph.layer.{layer}.q, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint QG_FMT [[function_constant(0)]];
//! specialize WQKV_FMT: label graph.layer.{layer}.wqkv, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint WQKV_FMT [[function_constant(1)]];
//! specialize K_FMT: label graph.layer.{layer}.k, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint K_FMT [[function_constant(2)]];
//! specialize Z_FMT: label graph.layer.{layer}.z_gate, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint Z_FMT [[function_constant(3)]];
//! specialize V_FMT: label graph.layer.{layer}.v, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint V_FMT [[function_constant(4)]];
//! specialize O_FMT: label graph.layer.{layer}.attn_out, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint O_FMT [[function_constant(5)]];
//! specialize SSMO_FMT: label graph.layer.{layer}.ssm_out, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint SSMO_FMT [[function_constant(6)]];
//! specialize GATE_FMT: label graph.layer.{layer}.ffn_gate, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint GATE_FMT [[function_constant(7)]];
//! specialize UP_FMT: label graph.layer.{layer}.ffn_up, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint UP_FMT [[function_constant(8)]];
//! specialize DOWN_FMT: label graph.layer.{layer}.ffn_down, absent 255 {iq1m.lw32: 13, iq2s.lw32: 11, iq2xs.lw32: 10, iq2xxs.lw32: 9, iq3s.sb32: 14, iq3xxs.pl32: 15, iq4xs.lw32: 16, q2k.lw32: 8, q4k.u4: 17}
constant uint DOWN_FMT [[function_constant(9)]];
// The draft layer's V format, for its context projection.
//! specialize DSPINE_V_FMT: weight dspine_attn_v {q4k.u4: 17, q6k.c8: 18}
constant uint DSPINE_V_FMT [[function_constant(10)]];

// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/mixed.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/lanes.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/lora.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/attention.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/zha.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/zha_prompt.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/ane_split.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/sample.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/dspine_shape.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/gdn.metalh"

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
inline uint prefill_bf16_at(uint tokens) { return tokens * H4; }
// The mixers' int8 rows and their tokens' scales (half(t 128) a token) behind the rows and their 32-row halo.
constant float ANE_INT8_PEAK = 127.0f;
constant float ANE_INT8_UNIT = 128.0f;
constant float ANE_PEAK_FLOOR = 0x1p-14f;
inline device int8_t* prefill_a8_rows(device uint* quant_cache, uint tokens);
inline device half* prefill_a8_scales(device uint* quant_cache, uint tokens) {
    return reinterpret_cast<device half*>(prefill_a8_rows(quant_cache, tokens) + ulong(tokens + 32u) * HIDDEN);
}
template <uint K> inline void ane_rotate_block(thread float (&value)[K][4], uint lane);

// A narrow prompt, of at most PREFILL_NARROW_ROWS rows, runs the register tile as the verifier runs it.
constant uint PREFILL_NARROW_ROWS = 64u;
inline bool prefill_narrow(uint tokens) { return tokens <= PREFILL_NARROW_ROWS; }
// A narrow prompt's row blocks: the rows a block takes (its row class: all of them to 32), so no row is in two blocks.
inline uint prefill_block_rows(uint tokens) { return tokens <= 32u ? tokens : tokens <= 48u ? 24u : 32u; }
// A narrow prompt's row class.
inline bool prefill_table_sums(uint tokens) { return prefill_narrow(tokens); }
#define PREFILL_NARROW_R(TOKENS, ...) \
    if ((TOKENS) <= 16u) { constexpr ushort R = 16; __VA_ARGS__; } \
    else if ((TOKENS) <= 24u) { constexpr ushort R = 24; __VA_ARGS__; } \
    else { constexpr ushort R = 32; __VA_ARGS__; }
// The ways a narrow prompt's simdgroups split K: simdgroup sg takes part sg of the one row group's.
constant uint PREFILL_NARROW_KS = 4u;

// A row's table words.
template<bool STORE_BF16,bool STORE_A8=false,bool SUMS=false>
inline void prefill_norm_quant_row(device const float4* x_rows,
                                   device const half* norm,
                                   device uint* table,
                                   uint token,uint tokens,uint lidx,threadgroup float* partials,
                                   device uint* features=nullptr,uint slot=0u) {
    device const float4* x=x_rows+token*H4;
    device ushort4* bf16=reinterpret_cast<device ushort4*>(table)+prefill_bf16_at(tokens)+token*H4;
    float rms=mixed_rms(x,lidx,partials);
    float4 kept[H4/WG_SIZE];
    for(uint word=lidx,i=0u;word<H4;word+=WG_SIZE,++i) {
        uint e=4u*word;
        float4 n=float4(norm[e],norm[e+1u],norm[e+2u],norm[e+3u]);
        float4 xw=x[word],v=xw*rms*n;
        if(features) xt_word<false>(features,DSPINE_FEATURES,token,slot*H4+word,xw,tokens);
        xt_word<SUMS>(table,HIDDEN,token,word,v,tokens);
        if(STORE_BF16) {
            uint4 bits=as_type<uint4>(v);
            bits+=uint4(0x7fffu)+(bits>>16u&uint4(1u));
            bf16[word]=ushort4(bits>>16u);
        }
        if(STORE_A8)kept[i]=v;
    }
    if(STORE_A8) {
        const uint lane=lidx&31u,sg=lidx>>5u;
        float peak=0.0f;
        #pragma unroll
        for(uint i=0u;i<H4/WG_SIZE;++i) {
            float value[1][4]={{kept[i].x,kept[i].y,kept[i].z,kept[i].w}};
            ane_rotate_block<1>(value,lane);
            kept[i]=float4(value[0][0],value[0][1],value[0][2],value[0][3]);
            peak=max(peak,max(max(fabs(kept[i].x),fabs(kept[i].y)),max(fabs(kept[i].z),fabs(kept[i].w))));
        }
        peak=simd_max(peak);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every thread has read the RMS partials
        if(lane==0u)partials[sg]=peak;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        peak=0.0f;
        for(uint g=0u;g<NUM_SG;++g)peak=max(peak,partials[g]);
        const float scale=max(peak,ANE_PEAK_FLOOR)/ANE_INT8_PEAK,inverse=1.0f/scale;
        device int8_t* a8=prefill_a8_rows(table,tokens)+ulong(token)*HIDDEN;
        #pragma unroll
        for(uint i=0u;i<H4/WG_SIZE;++i) {
            char4 q;
            #pragma unroll
            for(uint e=0u;e<4u;++e)q[e]=char(clamp(rint(float(half(kept[i][e]*inverse))),-ANE_INT8_PEAK,ANE_INT8_PEAK));
            *reinterpret_cast<device char4*>(a8+4u*(lidx+WG_SIZE*i))=q;
        }
        if(lidx==0u)prefill_a8_scales(table,tokens)[token]=half(scale*ANE_INT8_UNIT);
    }
}

//! entry ffn_norm_quant_prefill
//! Publish the FFN input's activation table (half rows), one prompt row a threadgroup.
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_norm_quant_prefill(device const float4* x_rows [[buffer(0)]],
                                   device const half* ffn_norm [[buffer(1)]],
                                   device uint* quant_cache [[buffer(2)]],
                                   constant uint& tokens [[buffer(3)]],
                                   uint lidx [[thread_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float partials[NUM_SG];
    if(gid.x>=tokens)return;
    // A narrow prompt's table carries the 16-value sums its register tile reads (prefill_table_sums).
    if(prefill_table_sums(tokens))prefill_norm_quant_row<false,false,true>(x_rows,ffn_norm,quant_cache,gid.x,tokens,lidx,partials);
    else prefill_norm_quant_row<false>(x_rows,ffn_norm,quant_cache,gid.x,tokens,lidx,partials);
}

// The five layers the drafter's file declares capture their input (dspine_features slot 0..4); 5 elsewhere.
inline uint prefill_capture_slot(uint layer) {
    switch(layer) { case 2u: return 0u; case 17u: return 1u; case 32u: return 2u; case 47u: return 3u; case 62u: return 4u; }
    return 5u;
}

//! entry attn_norm_quant_prefill
//! Publish the mixer input's activation table, a GDN layer's BF16 gate inputs, and the drafter's captured layer inputs.
// A GDN layer's gates read the row rounded to BF16, behind the table.
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_norm_quant_prefill(device const float4* x_rows [[buffer(0)]],
                                    device const half* attn_norm [[buffer(1)]],
                                    device uint* quant_cache [[buffer(2)]],
                                    constant uint& tokens [[buffer(3)]],
                                    device uint* dspine_features [[buffer(4)]],
                                    constant uint& layer_index [[buffer(5)]],
                                    uint lidx [[thread_index_in_threadgroup]],
                                    uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float partials[NUM_SG];
    uint row=gid.x;
    if(row>=tokens)return;
    uint slot=prefill_capture_slot(layer_index);
    device uint* features=slot<5u?dspine_features:nullptr;
    if(WQKV_FMT!=255u)prefill_norm_quant_row<true>(x_rows,attn_norm,quant_cache,row,tokens,lidx,partials,features,slot);
    else prefill_norm_quant_row<false>(x_rows,attn_norm,quant_cache,row,tokens,lidx,partials,features,slot);
}

//! entry attn_norm_a8_prefill
//! The attention norm's table, BF16 gate inputs and captured features as attn_norm_quant_prefill, and the mixers' int8 rows with the tokens' scales behind them (the split route: the mixers on W8A8).
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_norm_a8_prefill(device const float4* x_rows [[buffer(0)]],
                                 device const half* attn_norm [[buffer(1)]],
                                 device uint* quant_cache [[buffer(2)]],
                                 constant uint& tokens [[buffer(3)]],
                                 device uint* dspine_features [[buffer(4)]],
                                 constant uint& layer_index [[buffer(5)]],
                                 uint lidx [[thread_index_in_threadgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float partials[NUM_SG];
    uint row=gid.x;
    if(row>=tokens)return;
    uint slot=prefill_capture_slot(layer_index);
    device uint* features=slot<5u?dspine_features:nullptr;
    if(WQKV_FMT!=255u)prefill_norm_quant_row<true,true>(x_rows,attn_norm,quant_cache,row,tokens,lidx,partials,features,slot);
    else prefill_norm_quant_row<false,true>(x_rows,attn_norm,quant_cache,row,tokens,lidx,partials,features,slot);
}

template<uint F,uint K,ushort R=32>
inline void prefill_tile_matrix(device const uint* weight,uint out,uint t,device half* x,uint tokens,uint lane,
                                threadgroup const uchar* tab,thread float4* o,uint blocks,uint first_block,
                                device const float* sums) {
    if((L32<F>::KIND == L32_U4 || L32<F>::KIND == L32_MIN16) && sums==nullptr) {
        for(uint i=0u;i<R/4u;++i)o[i]=float4(as_type<float>(0x7fc00000u));
    } else {
        l32_matrix<F,R,half>(typename L32Mat<F>::T(weight,out,K),t,x,K,sums,first_block,blocks,lane,tab,nullptr,o,tokens);
    }
}
template<uint K,ushort R=32>
inline void prefill_tile(uint fmt,device const uint* weight,uint out,uint t,device const uint* table,uint tokens,uint r0,
                         uint lane,threadgroup const uchar* tab,thread float4* o,uint blocks=K/256u,uint first_block=0u,
                         bool sums=false) {
    device half* x=reinterpret_cast<device half*>(const_cast<device uint*>(table))+ulong(r0)*K;
    device const float* s=sums?reinterpret_cast<device const float*>(table)+xt_sums_at(K,tokens)+r0:nullptr;
    for(uint i=0u;i<8u;++i)o[i]=0.0f;
    L32_PROMPT_SWITCH(fmt,prefill_tile_matrix<F,K,R>(weight,out,t,x,tokens,lane,tab,o,blocks,first_block,s))
}

// The (row tile, column tile) a prompt projection's threadgroup takes.
constant uint PREFILL_ROWS_FASTEST = 8u;
inline uint2 prefill_tile_of(uint3 gid, uint tokens) {
    return (tokens + 63u) / 64u >= PREFILL_ROWS_FASTEST ? gid.xy : gid.yx;
}

// Staged weight tiles for the prompt pass, adapted from Splash's gguf_staged_tile.h and gguf_linear.metal
// (https://github.com/incoai/splash). Apache License 2.0, modified for these weight layouts.
constant uint STAGED_STEP = 64u;
inline bool prefill_staged(uint fmt) { return fmt == FMT_Q2K || fmt == FMT_Q4K_AL; }
// The mixers' wide single projections stage IQ3_S too, from IQ3S_STAGED_ROWS prompt rows up.
constant uint IQ3S_STAGED_ROWS = 512u;
inline bool prefill_staged_mixer(uint fmt, uint tokens) { return prefill_staged(fmt) || (fmt == FMT_IQ3S_AL && tokens >= IQ3S_STAGED_ROWS); }
// The fused gate/up kernel stages a pair with a staged format in it, a pair of IQ3_S and IQ4_XS in any mix.
inline bool prefill_pair_stages(uint fmt) { return fmt == FMT_IQ3S_AL || fmt == FMT_IQ4XS_AL; }
inline bool prefill_staged_pair(uint fg, uint fu, uint tokens) {
    return prefill_staged(fg) || prefill_staged(fu) || (prefill_pair_stages(fg) && prefill_pair_stages(fu))
        || tokens >= IQ3S_STAGED_ROWS;
}

// A staged tile's left operand.
template<uint K,int KS>
inline auto prefill_rows(device half* x, uint k0) {
    return tensor(x+k0,dextents<int,2>{KS,32},array<int,2>{1,int(K)}).template slice<KS,32>(0,0);
}

// A staged tile's right operand: KS inputs of N columns, the stage at s laid [column][KS].
template<int KS,int N>
inline auto prefill_stage_cols(threadgroup half* s) {
    tensor<threadgroup half,dextents<int,2>,tensor_inline> t(s,dextents<int,2>{KS,N},array<int,2>{1,KS});
    return t.template slice<KS,N>(0,0);
}

template<uint F>
inline void prefill_stage_block(LwMat<F> M, uint n, uint kk, threadgroup half* dst) {
    float4 v[8];
    if constexpr (!LwStageByLanes<F>::YES) M.block(n, kk, v);
    else for (uint g = 0u; g < 4u; ++g) M.group(n, kk, g, v[2u * g], v[2u * g + 1u]);
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) *reinterpret_cast<threadgroup half4*>(dst + 4u * g) = half4(v[g]);
}
// Tile t's block kk into a stage whose column c lies at `base + c STRIDE`, a simdgroup's lanes each from their own word.
template<uint F,uint STRIDE>
inline void prefill_stage_lanes(LwMat<F> M, uint t, uint kk, uint lane, threadgroup half* base) {
    typename LwStage<F>::Raw r = LwStage<F>::fetch(M, t, kk, lane);
    const uint n0 = l32_n0(lane), g1 = l32_g1(lane), h = lane & 1u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        const uint c = n0 + 8u * (s & 3u), g = g1 + 2u * (s >> 2u);
        *reinterpret_cast<threadgroup half4*>(base + c * STRIDE + 8u * g + 4u * h) = half4(LwStage<F>::quad(r, lane, s));
    }
}

// A staged tile's epilogue.
template<bool ADD,typename CT,typename OT>
inline void prefill_store_tile(thread CT& c,device OT* output,uint out,uint col0,uint row0,uint tokens,LoraB lb=lora_none()) {
    typedef vec<OT,4> V4;
    for(ushort i=0;i<c.get_capacity();i+=4) {
        if(!c.is_valid_element(i))continue;
        auto idx=c.get_multidimensional_index(i),idx3=c.get_multidimensional_index(ushort(i+3));
        const uint n=col0+uint(idx[0]),m=row0+uint(idx[1]);
        const bool run=c.is_valid_element(ushort(i+3))&&uint(idx3[0])==uint(idx[0])+3u&&idx3[1]==idx[1]&&(n&3u)==0u;
        if(run){
            if(m>=tokens)continue;
            float4 f=float4(c[i],c[i+1],c[i+2],c[i+3]);
            if(lb.on())f+=lb.at4(m,n);
            V4 v=V4(f);
            device V4* y=reinterpret_cast<device V4*>(output+ulong(m)*out+n);
            if(ADD)*y+=v;else *y=v;
        }else for(ushort e=0;e<4;++e){
            if(!c.is_valid_element(ushort(i+e)))continue;
            auto ie=c.get_multidimensional_index(ushort(i+e));
            const uint ne=col0+uint(ie[0]),me=row0+uint(ie[1]);
            if(me>=tokens)continue;
            device OT* y=output+ulong(me)*out+ne;
            float f=c[i+e];
            if(lb.on())f+=lb.at(me,ne);
            if(ADD)*y+=OT(f);else *y=OT(f);
        }
    }
}

template<uint K,uint F,bool ADD,typename OT=float>
inline void prefill_staged_tile(uint tokens,device const uint* table,device const uint* weight,device OT* output,
                                uint out,uint tid,uint row_tile,uint col_tile,threadgroup half* stage,uint steps,
                                uint first_row,LoraB lb=lora_none()) {
    const uint sg=tid>>5u,row0=128u*row_tile+32u*sg,col0=64u*col_tile;
    const bool owns=row0<tokens&&row0+32u>first_row;
    LwMat<F> M(weight,out,K);
    device half* x=reinterpret_cast<device half*>(const_cast<device uint*>(table))+ulong(row0)*K;
    constexpr auto desc=matmul2d_descriptor(32,64,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<1>> op;
    auto b=prefill_stage_cols<64,64>(stage);
    auto c=op.template get_destination_cooperative_tensor<decltype(prefill_rows<K,64>(x,0u)),decltype(b),float>();
    for(ushort i=0;i<c.get_capacity();++i)c[i]=0.0f;
    // The stage is [64 columns][64].
    const uint col=tid>>1u,j=tid&1u,lane=tid&31u;
    threadgroup half* base=stage+(sg>>1u)*2048u+(sg&1u)*32u;
    for(uint step=0u;step<steps;++step) {
        if(step)threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(LwStageByLanes<F>::YES)prefill_stage_lanes<F,64u>(M,(col0>>5u)+(sg>>1u),2u*step+(sg&1u),lane,base);
        else prefill_stage_block<F>(M,col0+col,2u*step+j,stage+col*64u+j*32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!owns)continue;
        auto a=prefill_rows<K,64>(x,64u*step);
        op.run(a,b,c);
    }
    if(!owns)return;
    prefill_store_tile<ADD>(c,output,out,col0,row0,tokens,lb);
}

// prefill_project's Q2_K and Q4_K: the staged pair's tile for one matrix.
template<uint K,uint F,bool ADD,typename OT=float>
inline void prefill_staged_half(uint tokens,device const uint* table,device const uint* weight,device OT* output,
                                uint out,uint tid,uint row_block,uint col0,threadgroup half* stage,uint steps,
                                uint first_row,LoraB lb=lora_none(),uint first_step=0u) {
    const uint sg=tid>>5u,row0=128u*row_block+32u*sg;
    const bool owns=row0<tokens&&row0+32u>first_row;
    LwMat<F> M(weight,out,K);
    device half* x=reinterpret_cast<device half*>(const_cast<device uint*>(table))+ulong(row0)*K;
    constexpr auto desc=matmul2d_descriptor(32,32,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<1>> op;
    auto b0=prefill_stage_cols<64,32>(stage),b1=prefill_stage_cols<64,32>(stage+2048u);
    auto c=op.template get_destination_cooperative_tensor<decltype(prefill_rows<K,64>(x,0u)),decltype(b0),float>();
    for(ushort i=0;i<c.get_capacity();++i)c[i]=0.0f;
    // The stage is [64-input half of the step][32 columns][64].
    const uint col=(tid>>1u)&31u,j=((tid>>6u)<<1u)|(tid&1u),lane=tid&31u;
    threadgroup half* dst=stage+(j>>1u)*2048u+col*64u+(j&1u)*32u;
    threadgroup half* base=stage+(sg>>1u)*2048u+(sg&1u)*32u;
    for(uint step=first_step;step<steps;++step) {
        if(step!=first_step)threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(LwStageByLanes<F>::YES)prefill_stage_lanes<F,64u>(M,col0>>5u,4u*step+sg,lane,base);
        else prefill_stage_block<F>(M,col0+col,4u*step+j,dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!owns)continue;
        auto a0=prefill_rows<K,64>(x,128u*step),a1=prefill_rows<K,64>(x,128u*step+64u);
        op.run(a0,b0,c);
        op.run(a1,b1,c);
    }
    if(!owns)return;
    prefill_store_tile<ADD>(c,output,out,col0,row0,tokens,lb);
}

template<uint K,bool ADD,typename OT=float>
inline void prefill_staged_project(uint tokens,device const uint* table,device const uint* weight,uint fmt,
                                   device OT* output,uint out,uint tid,uint3 gid,threadgroup uchar* tab,uint blocks,
                                   uint first_row,LoraB lb=lora_none(),uint first_block=0u) {
    uint2 tile=prefill_tile_of(gid,tokens);
    if(64u*tile.x>=tokens||64u*tile.y>=out)return;
    // A threadgroup whose 128 rows all precede first_row stages nothing.
    if(128u*(tile.x>>1u)+128u<=first_row)return;
    threadgroup half* stage=reinterpret_cast<threadgroup half*>(tab);
    uint steps=blocks*2u,h0=tile.x&1u,h1=h0+(!h0&&64u*(tile.x+1u)>=tokens?2u:1u);
    for(uint h=h0;h<h1;++h) {
        if(h!=h0)threadgroup_barrier(mem_flags::mem_threadgroup);
        uint col0=64u*tile.y+32u*h;
        if(fmt==FMT_Q4K_AL)prefill_staged_half<K,FMT_Q4K_AL,ADD>(tokens,table,weight,output,out,tid,tile.x>>1u,col0,stage,steps,first_row,lb,2u*first_block);
        else if(fmt==FMT_IQ3S_AL)prefill_staged_half<K,FMT_IQ3S_AL,ADD>(tokens,table,weight,output,out,tid,tile.x>>1u,col0,stage,steps,first_row,lb,2u*first_block);
        else prefill_staged_half<K,FMT_Q2K,ADD>(tokens,table,weight,output,out,tid,tile.x>>1u,col0,stage,steps,first_row,lb,2u*first_block);
    }
}

// The wide staged tile: 64 rows x 64 columns a threadgroup of two 32 x 64 simdgroups.
template<uint K,uint F,bool ADD,typename OT=float>
inline void prefill_wide_tile(uint tokens,device const uint* table,device const uint* weight,device OT* output,
                              uint out,uint tid,uint row_tile,uint col_tile,threadgroup half* stage,uint first_row,
                              uint steps=K/64u) {
    const uint sg=tid>>5u,lane=tid&31u,row0=64u*row_tile+32u*sg,col0=64u*col_tile;
    const bool owns=row0<tokens&&row0+32u>first_row;
    LwMat<F> M(weight,out,K);
    device half* x=reinterpret_cast<device half*>(const_cast<device uint*>(table))+ulong(row0)*K;
    constexpr auto desc=matmul2d_descriptor(32,64,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<1>> op;
    auto b=prefill_stage_cols<64,64>(stage);
    auto c=op.template get_destination_cooperative_tensor<decltype(prefill_rows<K,64>(x,0u)),decltype(b),float>();
    for(ushort i=0;i<c.get_capacity();++i)c[i]=0.0f;
    // The stage is [64 columns][64].
    const uint col=tid>>1u,j=tid&1u;
    for(uint step=0u;step<steps;++step) {
        if(step)threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr(LwStageByLanes<F>::YES){
            prefill_stage_lanes<F,64u>(M,(col0>>5u)+sg,2u*step,lane,stage+32u*sg*64u);
            prefill_stage_lanes<F,64u>(M,(col0>>5u)+sg,2u*step+1u,lane,stage+32u*sg*64u+32u);
        }else{
            prefill_stage_block<F>(M,col0+col,2u*step+j,stage+col*64u+j*32u);
            prefill_stage_block<F>(M,col0+col+32u,2u*step+j,stage+(col+32u)*64u+j*32u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!owns)continue;
        auto a=prefill_rows<K,64>(x,64u*step);
        op.run(a,b,c);
    }
    if(!owns)return;
    prefill_store_tile<ADD>(c,output,out,col0,row0,tokens);
}

// The register tile on a threadgroup of two simdgroups.
template<uint K,bool ADD,typename OT=float>
inline void prefill_project_two(uint tokens,device const uint* table,device const uint* weight,uint fmt,device OT* output,
                                uint out,uint tid,uint2 tile,threadgroup uchar* tab,uint first_row) {
    l32_fill(fmt,fmt,tab,tid,64u);
    const uint sg=tid>>5u,lane=tid&31u,r0=64u*tile.x+32u*sg;
    if(r0>=tokens||r0+32u<=first_row)return;
    for(uint h=0u;h<2u;++h) {
        const uint t=2u*tile.y+h;
        if(32u*t>=out)continue;
        float4 o[8];
        prefill_tile<K>(fmt,weight,out,t,table,tokens,r0,lane,tab,o,K/256u);
        const uint c0=l32_c0(lane);
        for(uint g=0u;g<4u;++g) {
            const uint m=r0+l32_r0(lane)+8u*g;
            if(m>=tokens)continue;
            for(uint hh=0u;hh<2u;++hh) {
                device vec<OT,4>* y=reinterpret_cast<device vec<OT,4>*>(output+ulong(m)*out+32u*t+c0+16u*hh);
                if(ADD)*y+=vec<OT,4>(o[2u*g+hh]);
                else *y=vec<OT,4>(o[2u*g+hh]);
            }
        }
    }
}

// A wide entry's projection.
template<uint K,bool ADD,typename OT=float>
inline void prefill_wide_project(uint tokens,device const uint* table,device const uint* weight,uint fmt,device OT* output,
                                 uint out,uint tid,uint3 gid,threadgroup uchar* tab) {
    uint2 tile=prefill_tile_of(gid,tokens);
    if(64u*tile.x>=tokens||64u*tile.y>=out)return;
    if(!prefill_staged_mixer(fmt,tokens)) {
        prefill_project_two<K,ADD>(tokens,table,weight,fmt,output,out,tid,tile,tab,0u);
        return;
    }
    threadgroup half* stage=reinterpret_cast<threadgroup half*>(tab);
    if(fmt==FMT_Q4K_AL)prefill_wide_tile<K,FMT_Q4K_AL,ADD>(tokens,table,weight,output,out,tid,tile.x,tile.y,stage,0u);
    else if(fmt==FMT_IQ3S_AL)prefill_wide_tile<K,FMT_IQ3S_AL,ADD>(tokens,table,weight,output,out,tid,tile.x,tile.y,stage,0u);
    else prefill_wide_tile<K,FMT_Q2K,ADD>(tokens,table,weight,output,out,tid,tile.x,tile.y,stage,0u);
}

// The down projection's staged layers as an entry of their own on the GPU-only route.
inline void prefill_staged_down(uint tokens,device const uint* table,device const uint* weight,uint fmt,
                                device float* output,uint tid,uint3 gid,threadgroup uchar* tab,uint blocks,LoraB lb) {
    uint2 tile=prefill_tile_of(gid,tokens);
    if(64u*tile.y>=HIDDEN||128u*tile.x>=tokens)return;
    threadgroup half* stage=reinterpret_cast<threadgroup half*>(tab);
    uint steps=blocks*(256u/STAGED_STEP);
    if(fmt==FMT_Q4K_AL)
        prefill_staged_tile<INTERMEDIATE,FMT_Q4K_AL,true>(tokens,table,weight,output,HIDDEN,tid,tile.x,tile.y,stage,steps,0u,lb);
    else if(fmt==FMT_Q2K)
        prefill_staged_tile<INTERMEDIATE,FMT_Q2K,true>(tokens,table,weight,output,HIDDEN,tid,tile.x,tile.y,stage,steps,0u,lb);
    else if(tid==0u)
        output[ulong(128u*tile.x)*HIDDEN+64u*tile.y]=as_type<float>(0x7fc00000u);
}

// The fused gate/up kernel's staged pairs (prefill_staged_pair).
inline void prefill_stage_any(uint fmt,device const uint* w,uint n,uint kk,threadgroup half* dst) {
    L32_FORMAT_SWITCH(fmt,prefill_stage_block<F>(LwMat<F>(w,INTERMEDIATE,HIDDEN),n,kk,dst))
}
// One (32-channel tile t, block kk) of gate or up into its stage region (channel c at base + 32 c), by a simdgroup.
inline void prefill_stage_pair_unit(uint fmt,device const uint* w,uint t,uint kk,uint lane,threadgroup half* base) {
    L32_FORMAT_SWITCH(fmt,{
        LwMat<F> M(w,INTERMEDIATE,HIDDEN);
        if constexpr(LwStageByLanes<F>::YES)prefill_stage_lanes<F,32u>(M,t,kk,lane,base);
        else prefill_stage_block<F>(M,32u*t+lane,kk,base+lane*32u);
    })
}

// Rows 128 row_block .. + 128 x channels ch0 .. + 32 of gate and up, their SwiGLU into the table `mid`.
inline void prefill_staged_pair(uint tokens,device const uint* table,device const uint* gw,device const uint* uw,uint fg,
                                uint fu,device uint* mid,uint tid,uint row_block,uint ch0,threadgroup half* stage,LoraB lg,
                                LoraB lu) {
    const uint sg=tid>>5u,lane=tid&31u,row0=128u*row_block+32u*sg;
    const bool owns=row0<tokens;
    device half* x=reinterpret_cast<device half*>(const_cast<device uint*>(table))+ulong(row0)*HIDDEN;
    constexpr auto desc=matmul2d_descriptor(32,32,32,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<1>> op;
    auto b0=prefill_stage_cols<32,32>(stage);
    auto cg=op.template get_destination_cooperative_tensor<decltype(prefill_rows<HIDDEN,32>(x,0u)),decltype(b0),float>();
    auto cu=op.template get_destination_cooperative_tensor<decltype(prefill_rows<HIDDEN,32>(x,0u)),decltype(b0),float>();
    for(ushort i=0;i<cg.get_capacity();++i){cg[i]=0.0f;cu[i]=0.0f;}
    // The stage is [block of the step][gate, up][32 channels][32].
    const uint up=sg&1u,j=sg>>1u;
    threadgroup half* dst=stage+(2u*j+up)*1024u;
    for(uint step=0u;step<HIDDEN/STAGED_STEP;++step) {
        if(step)threadgroup_barrier(mem_flags::mem_threadgroup);
        prefill_stage_pair_unit(up?fu:fg,up?uw:gw,ch0>>5u,2u*step+j,lane,dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!owns)continue;
        for(uint h=0u;h<2u;++h) {
            auto a=prefill_rows<HIDDEN,32>(x,64u*step+32u*h);
            auto bg=prefill_stage_cols<32,32>(stage+2u*h*1024u),bu=prefill_stage_cols<32,32>(stage+(2u*h+1u)*1024u);
            op.run(a,bg,cg);
            op.run(a,bu,cu);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!owns)return;
    // The simdgroup's SwiGLU tile as halves, [32 rows][32 channels] in its quarter of the stage.
    threadgroup half* o=stage+sg*1024u;
    for(ushort i=0;i<cg.get_capacity();++i) {
        if(!cg.is_valid_element(i))continue;
        auto idx=cg.get_multidimensional_index(i);
        float g=cg[i],u=cu[i];
        const uint m=row0+uint(idx[1]),n=ch0+uint(idx[0]);
        if(lg.on()&&m<tokens){g+=lg.at(m,n);u+=lu.at(m,n);}
        o[uint(idx[1])*32u+uint(idx[0])]=half(g/(1.0f+exp(-g))*u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint g=0u;g<4u;++g) {
        uint r=l32_r0(lane)+8u*g,c=l32_c0(lane);
        l32_table_halves<false>(mid,INTERMEDIATE,tokens,ch0/32u,lane,tokens,g,*reinterpret_cast<threadgroup half4*>(o+r*32u+c),
                               *reinterpret_cast<threadgroup half4*>(o+r*32u+c+16u),row0);
    }
}

// The grid's (row tile, 64-channel tile) as 128 rows x the channel half of the row tile's parity.
inline void prefill_staged_gateup(uint tokens,device const uint* table,device const uint* gw,device const uint* uw,uint fg,
                                  uint fu,device uint* mid,uint tid,uint3 gid,threadgroup uchar* tab,LoraB lg,LoraB lu,
                                  uint ch_base=0u) {
    uint2 tile=prefill_tile_of(gid,tokens);
    if(64u*tile.x>=tokens||ch_base+64u*tile.y>=INTERMEDIATE)return;
    threadgroup half* stage=reinterpret_cast<threadgroup half*>(tab);
    uint h0=tile.x&1u,h1=h0+(!h0&&64u*(tile.x+1u)>=tokens?2u:1u);
    for(uint h=h0;h<h1;++h) {
        if(h!=h0)threadgroup_barrier(mem_flags::mem_threadgroup);
        prefill_staged_pair(tokens,table,gw,uw,fg,fu,mid,tid,tile.x>>1u,ch_base+64u*tile.y+32u*h,stage,lg,lu);
    }
}

// One prompt projection
template<uint K,bool ADD,bool MIXER=false,typename OT=float>
inline void prefill_project(uint tokens,device const uint* table,device const uint* weight,uint fmt,device OT* output,
                            uint out,uint tid,uint3 gid,threadgroup uchar* tab,uint blocks=K/256u,uint first_row=0u,
                            LoraB lb=lora_none(),uint first_block=0u,bool sums=false) {
    sums=sums&&prefill_table_sums(tokens);
    if(!sums&&(MIXER?prefill_staged_mixer(fmt,tokens):prefill_staged(fmt))) {
        prefill_staged_project<K,ADD>(tokens,table,weight,fmt,output,out,tid,gid,tab,blocks,first_row,lb,first_block);
        return;
    }
    l32_fill(fmt,fmt,tab,tid,128u);
    uint2 tile=prefill_tile_of(gid,tokens);
    uint sg=tid>>5u,lane=tid&31u,t=2u*tile.y+(sg&1u),r0=64u*tile.x+32u*(sg>>1u),rows=tokens;
    float4 o[8];
    if(prefill_narrow(tokens)) {
        // One tile a threadgroup, its K over the simdgroups; the exit is uniform over the threadgroup.
        constexpr uint ks=PREFILL_NARROW_KS;
        const uint rb=prefill_block_rows(tokens);
        t=tile.y;r0=rb*tile.x;
        if(32u*t>=out||r0>=tokens)return;
        rows=min(r0+rb,tokens);
        const uint span=blocks-first_block;
        PREFILL_NARROW_R(rows-r0,
            prefill_tile<K,R>(fmt,weight,out,t,table,tokens,r0,lane,tab,o,first_block+(sg+1u)*span/ks,first_block+sg*span/ks,
                              sums);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            l32_reduce<R>(sg,lane,reinterpret_cast<threadgroup float4*>(tab),o,0u,ks))
        if(sg!=0u||rows<=first_row)return;
    } else {
        if(r0>=tokens||32u*t>=out||r0+32u<=first_row)return;
        prefill_tile<K>(fmt,weight,out,t,table,tokens,r0,lane,tab,o,blocks,first_block);
    }
    uint c0=l32_c0(lane);
    for(uint g=0u;g<4u;++g) {
        uint m=r0+l32_r0(lane)+8u*g;
        if(m>=rows)continue;
        for(uint h=0u;h<2u;++h) {
            device vec<OT,4>* y=reinterpret_cast<device vec<OT,4>*>(output+ulong(m)*out+32u*t+c0+16u*h);
            float4 f=o[2u*g+h];
            if(lb.on())f+=lb.at4(m,32u*t+c0+16u*h);
            if(ADD) *y+=vec<OT,4>(f);
            else *y=vec<OT,4>(f);
        }
    }
}
#define PREFILL_TABLES threadgroup uint4 tables4[L32_TG_BYTES/16u]; \
    threadgroup uchar* tables=reinterpret_cast<threadgroup uchar*>(tables4);

//! entry attn_q_prefill_mma
//! Tiled attention Q/gate projection into all prompt rows, in half.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_q_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                               device const uint* q_w [[buffer(1)]],
                               device half* q_cur [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               constant uint& layer_index [[buffer(4)]],
                               device const half* lora_qkv_b [[buffer(5)]],
                               device const half* lora_qkv_ax [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    // The Pi adapter (lora.metalh): q's B rows and ranks lead lora_qkv_b and lora_qkv_ax.
    prefill_project<HIDDEN,false,true>(tokens,quant_cache,q_w,QG_FMT,q_cur,2u*Q_WIDTH,tid,gid,tables,HIDDEN/256u,0u,
                                       LoraB{lora_qkv_b,lora_qkv_ax,LORA_QKV_RANKS});
}

//! entry attn_q_wide_prefill
//! Attention Q/gate projection of a staged-layout layer (IQ3_S, Q2_K, Q4_K) on the wide staged tile.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(64)]]
kernel void attn_q_wide_prefill(device const uint* quant_cache [[buffer(0)]],
                                device const uint* q_w [[buffer(1)]],
                                device half* q_cur [[buffer(2)]],
                                constant uint& tokens [[buffer(3)]],
                                constant uint& layer_index [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_wide_project<HIDDEN,false>(tokens,quant_cache,q_w,QG_FMT,q_cur,2u*Q_WIDTH,tid,gid,tables);
}

//! entry attn_k_prefill_mma
//! Tiled attention K projection into all prompt rows.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_k_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                               device const uint* k_w [[buffer(1)]],
                               device half* k_cur [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               constant uint& layer_index [[buffer(4)]],
                               device const half* lora_qkv_b [[buffer(5)]],
                               device const half* lora_qkv_ax [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_project<HIDDEN,false>(tokens,quant_cache,k_w,K_FMT,k_cur,KV_WIDTH,tid,gid,tables,HIDDEN/256u,0u,
                                  LoraB{lora_qkv_b+2u*Q_WIDTH*LORA_RANK,lora_qkv_ax+LORA_RANK,LORA_QKV_RANKS});
}

//! entry attn_v_prefill_mma
//! Tiled attention V projection into all prompt rows.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_v_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                               device const uint* v_w [[buffer(1)]],
                               device half* v [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               constant uint& layer_index [[buffer(4)]],
                               device const half* lora_qkv_b [[buffer(5)]],
                               device const half* lora_qkv_ax [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_project<HIDDEN,false>(tokens,quant_cache,v_w,V_FMT,v,KV_WIDTH,tid,gid,tables,HIDDEN/256u,0u,
                                  LoraB{lora_qkv_b+(2u*Q_WIDTH+KV_WIDTH)*LORA_RANK,lora_qkv_ax+2u*LORA_RANK,LORA_QKV_RANKS});
}

//! entry gdn_qkv_prefill_mma
//! Tiled gated-delta convolution input projection.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_qkv_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                                device const uint* wqkv_w [[buffer(1)]],
                                device half* qkv_cur [[buffer(2)]],
                                constant uint& tokens [[buffer(3)]],
                                constant uint& layer_index [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_project<HIDDEN,false,true>(tokens,quant_cache,wqkv_w,WQKV_FMT,qkv_cur,CONV_DIM,tid,gid,tables);
}

//! entry gdn_qkv_wide_prefill
//! Gated-delta convolution input projection of a staged-layout layer on the wide staged tile.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_qkv_wide_prefill(device const uint* quant_cache [[buffer(0)]],
                                 device const uint* wqkv_w [[buffer(1)]],
                                 device half* qkv_cur [[buffer(2)]],
                                 constant uint& tokens [[buffer(3)]],
                                 constant uint& layer_index [[buffer(4)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_wide_project<HIDDEN,false>(tokens,quant_cache,wqkv_w,WQKV_FMT,qkv_cur,CONV_DIM,tid,gid,tables);
}

//! entry gdn_z_prefill_mma
//! Tiled gated-delta z projection.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_z_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                              device const uint* z_w [[buffer(1)]],
                              device half* z_cur [[buffer(2)]],
                              constant uint& tokens [[buffer(3)]],
                              constant uint& layer_index [[buffer(4)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_project<HIDDEN,false,true>(tokens,quant_cache,z_w,Z_FMT,z_cur,GDN_VDIM,tid,gid,tables);
}

//! entry gdn_z_wide_prefill
//! Gated-delta z projection of a staged-layout layer on the wide staged tile.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_z_wide_prefill(device const uint* quant_cache [[buffer(0)]],
                               device const uint* z_w [[buffer(1)]],
                               device half* z_cur [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               constant uint& layer_index [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_wide_project<HIDDEN,false>(tokens,quant_cache,z_w,Z_FMT,z_cur,GDN_VDIM,tid,gid,tables);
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
kernel void qk_norm_rope_prefill(device const half* q_cur [[buffer(0)]],
                                 device const half* k_cur [[buffer(1)]],
                                 device const half* v [[buffer(2)]],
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
    device const half* q=q_cur+token*2u*Q_WIDTH;
    device const half* k=k_cur+token*KV_WIDTH;
    threadgroup float sg[4],red[HEAD_DIM],kvr[8];
    uint qbase=head*2u*HEAD_DIM;
    float r0=float(is_q?q[qbase+d]:k[head*HEAD_DIM+d]);
    float r1=float(is_q?q[qbase+d+half_d]:k[head*HEAD_DIM+d+half_d]);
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
            float v=(e==0u?o0:o1)*0.0625f;
            ulong i=((ulong(head/GROUP_SIZE)*tokens+token)*GROUP_SIZE+head%GROUP_SIZE)*HEAD_DIM+d+e*half_d;
            mixer_in[i]=half(v);
        }
    }
    else {
        // The int8 cache's rows at `position`: K's, then V's.
        ulong row=ulong(position)*KV_WIDTH+head*HEAD_DIM, blocks=ulong(position)*KV8_BLOCKS+head*KV8_HEAD_BLOCKS;
        kv8_put(o0,o1,kv8_k(kvq8)+row,kv8_ks(kvq8,max_seq)+blocks,d,lane,kvr);
        kv8_put(float(v[token*KV_WIDTH+head*HEAD_DIM+d]),float(v[token*KV_WIDTH+head*HEAD_DIM+d+half_d]),
                kv8_v(kvq8,max_seq)+row,kv8_vs(kvq8,max_seq)+blocks,d,lane,kvr+4);
    }
}

//! entry attention_prefill
//! Causal attention by KV head: eight prompt rows of a KV head's six query heads a threadgroup, on the accelerators.
// Grid (KV head, 8-row tile).
constant uint PATT_RT = 8u;
constant ushort PATT_M = ushort(PATT_RT * GROUP_SIZE);
struct CausalMask {
    uint pos0, rows;  // the tile's first row's position, and its rows
    bool sees(uint f, uint key) const thread { uint i = f / GROUP_SIZE; return i < rows && key <= pos0 + i; }
};
[[max_total_threads_per_threadgroup(256)]]
kernel void attention_prefill(device const half* q_cur [[buffer(0)]],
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
    CausalMask mask{pos0, rows};
    // The accelerator's tensors take unqualified element types.
    device half* q = const_cast<device half*>(mixer_in) + (ulong(kvh) * tokens + r0) * GROUP_SIZE * HEAD_DIM;
    device half* table = reinterpret_cast<device half*>(quant_cache);
    threadgroup float* region = reinterpret_cast<threadgroup float*>(region4);
    auto finish = [&](thread auto& o) {
        for (ushort i = 0; i < o.get_capacity(); ++i) {
            if (!o.is_valid_element(i)) continue;
            auto at = o.get_multidimensional_index(i);
            uint d = at[0], f = at[1], r = f / GROUP_SIZE, qh = kvh * GROUP_SIZE + f % GROUP_SIZE;
            if (r >= rows) continue;
            float gate = float(q_cur[(r0 + r) * 2u * Q_WIDTH + qh * 2u * HEAD_DIM + HEAD_DIM + d]);
            table[xt_half_at(Q_WIDTH, r0 + r, qh * HEAD_DIM + d)] = half(o[i] / row_sum[f] * prefill_sigmoid(gate));
        }
    };
    auto attend = [&](thread const auto& keys) {
        att_tile<PATT_M>(q, const_cast<device uchar*>(kvq8), max_seq, kvh, keys, pos0 + rows, mask, finish, lidx,
                         reinterpret_cast<threadgroup float*>(scores4),
                         reinterpret_cast<threadgroup half*>(region + ZHA_PROBS_AT), row_max, row_sum, row_scale, rescale,
                         reinterpret_cast<threadgroup float*>(step_ks4), reinterpret_cast<threadgroup float*>(step_vs4));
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

// A conv channel's four taps at a prompt row: the three rows before it, then its own; and the convolution of those taps.
inline float4 prefill_conv_taps(uint c,uint token,device const half* qkv_cur,device const float* conv_state) {
    return float4(token>=3u?float(qkv_cur[(token-3u)*CONV_DIM+c]):conv_state[c*3u+token],
                  token>=2u?float(qkv_cur[(token-2u)*CONV_DIM+c]):conv_state[c*3u+token+1u],
                  token>=1u?float(qkv_cur[(token-1u)*CONV_DIM+c]):conv_state[c*3u+2u],
                  float(qkv_cur[token*CONV_DIM+c]));
}
inline float prefill_conv(float4 x,float4 w) { return x.x*w.x+x.y*w.y+x.z*w.z+x.w*w.w; }

// The prompt's gated delta net in five kernels: the gates on the accelerators.

//! entry gdn_gates_prefill
//! The recurrence gates of every prompt row: the beta and alpha dots on the accelerators, then (log decay, beta).
//! halo quant_cache: after 32
// A threadgroup a (32-row tile, 32 of the 96 dots), its four simdgroups each a quarter of the inputs.
constant uint GATES_KS = 4u;
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_gates_prefill(device const uint* quant_cache [[buffer(0)]],
                              device const uint* ba_w [[buffer(1)]],
                              device const float* ssm_dt [[buffer(2)]],
                              device const float* ssm_a [[buffer(3)]],
                              device float* ba_cur [[buffer(4)]],
                              constant uint& tokens [[buffer(5)]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float red[(GATES_KS-1u)*32u*32u];
    uint r0=32u*gid.x,n0=32u*gid.y;
    if(r0>=tokens)return;
    // The accelerator's tensors take unqualified element types.
    device bfloat* x=reinterpret_cast<device bfloat*>(const_cast<device uint*>(quant_cache))+4ul*prefill_bf16_at(tokens)
                     +ulong(r0)*HIDDEN;
    device bfloat* w=reinterpret_cast<device bfloat*>(const_cast<device uint*>(ba_w))+ulong(n0)*HIDDEN;
    constexpr auto desc=matmul2d_descriptor(32,32,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<1>> op;
    auto at=tensor(x,dextents<int,2>{int(HIDDEN),32},array<int,2>{1,int(HIDDEN)});
    auto bt=tensor(w,dextents<int,2>{int(HIDDEN),32},array<int,2>{1,int(HIDDEN)});
    auto a0=at.template slice<64,32>(0,0);
    auto b0=bt.template slice<64,32>(0,0);
    auto c=op.template get_destination_cooperative_tensor<decltype(a0),decltype(b0),float>();
    for(ushort i=0;i<c.get_capacity();++i) if(c.is_valid_element(i)) c[i]=0.0f;
    static_assert((HIDDEN/GATES_KS)%64u==0u,"a simdgroup's quarter of the inputs in 64-input steps");
    const uint ks=prefill_narrow(tokens)?GATES_KS:1u,kq=HIDDEN/ks;
    if(sg<ks)
        for(uint k=sg*kq;k<(sg+1u)*kq;k+=64u) {
            auto ak=at.template slice<64,32>(int(k),0);
            auto bk=bt.template slice<64,32>(int(k),0);
            op.run(ak,bk,c);
        }
    if(sg!=0u&&sg<ks)
        for(ushort i=0;i<c.get_capacity();++i) {
            if(!c.is_valid_element(i)) continue;
            auto idx=c.get_multidimensional_index(i);
            red[(sg-1u)*1024u+uint(idx[1])*32u+uint(idx[0])]=c[i];
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg!=0u)return;
    for(ushort i=0;i<c.get_capacity();++i) {
        if(!c.is_valid_element(i)) continue;
        auto idx=c.get_multidimensional_index(i);
        for(uint q=0u;q+1u<ks;++q) c[i]+=red[q*1024u+uint(idx[1])*32u+uint(idx[0])];
    }
    for(ushort i=0;i<c.get_capacity();++i) {
        if(!c.is_valid_element(i)) continue;
        auto idx=c.get_multidimensional_index(i);
        uint col=n0+uint(idx[0]),token=r0+uint(idx[1]);
        if(token>=tokens) continue;
        if(col<GDN_VHEADS) ba_cur[token*2u*GDN_VHEADS+2u*col+1u]=prefill_sigmoid(c[i]);
        else {
            uint h=col-GDN_VHEADS;
            float alpha=c[i]+ssm_dt[h],sp=alpha>20.0f?alpha:precise::log(1.0f+precise::exp(alpha));
            // The decay's log, a_h softplus(alpha + dt), not exp of it.
            ba_cur[token*2u*GDN_VHEADS+2u*h]=ssm_a[h]*sp;
        }
    }
}

// The chunked delta rule.
constant uint GDN_CHUNK = 64u;

struct GdnChunks {
    device half* k;
    device half* q;
    device half* t;
    device half* p;
    device float* g;
    GdnChunks(device float* chunks, uint nc) {
        k = reinterpret_cast<device half*>(chunks);
        q = k + ulong(GDN_KHEADS) * nc * GDN_CHUNK * GDN_HDIM;
        t = q + ulong(GDN_KHEADS) * nc * GDN_CHUNK * GDN_HDIM;
        p = t + ulong(GDN_VHEADS) * nc * GDN_CHUNK * GDN_CHUNK;
        g = reinterpret_cast<device float*>(p + ulong(GDN_VHEADS) * nc * GDN_CHUNK * GDN_CHUNK);
    }
};
// A chunk's 64 rows of 128 halves as a (128, 64) tensor.
inline auto gdn_chunk_rows(device half* m) {
    return tensor(m, dextents<int, 2>{int(GDN_HDIM), int(GDN_CHUNK)}, array<int, 2>{1, int(GDN_HDIM)});
}

//! entry gdn_prepare_prefill
//! Every prompt row's convolved, normalized q and k in half, in the chunked rule's layout: a key head's once.
// A threadgroup a prompt row, a simdgroup a (key head, q or k) at a time, a lane its channels l + 32 j.
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_prepare_prefill(device const half* qkv_cur [[buffer(0)]],
                                device const float4* conv_w [[buffer(1)]],
                                device const float* conv_state [[buffer(2)]],
                                device float* gdn_chunks [[buffer(3)]],
                                constant uint& tokens [[buffer(4)]],
                                device const uint* mtp_slot [[buffer(5)]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg_id [[simdgroup_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    conv_state += mtp_slot[0] * CONV_DIM * 3u;
    const uint token = gid.x, nc = (tokens + GDN_CHUNK - 1u) / GDN_CHUNK, c = token / GDN_CHUNK, t = token % GDN_CHUNK;
    if (c >= nc) return;
    GdnChunks sc(gdn_chunks, nc);
    for (uint task = sg_id; task < 2u * GDN_KHEADS; task += NUM_SG) {
        const uint kh = task % GDN_KHEADS;
        device half* out = (task < GDN_KHEADS ? sc.q : sc.k) + ((ulong(kh) * nc + c) * GDN_CHUNK + t) * GDN_HDIM;
        if (token >= tokens) {
            for (uint j = 0u; j < 4u; ++j) out[lane + 32u * j] = 0.0h;
            continue;
        }
        const uint c0 = task * GDN_HDIM;
        float d[4], sum = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            const uint ch = c0 + lane + 32u * j;
            d[j] = prefill_silu(prefill_conv(prefill_conv_taps(ch, token, qkv_cur, conv_state), conv_w[ch]));
        }
        for (uint j = 0u; j < 4u; ++j) sum += simd_sum(d[j] * d[j]);
        const float scale = task < GDN_KHEADS ? 1.0f / max(sqrt(sum), EPS) * rsqrt(float(GDN_HDIM)) : 1.0f / max(sqrt(sum), EPS);
        for (uint j = 0u; j < 4u; ++j) out[lane + 32u * j] = half(d[j] * scale);
    }
}

//! entry gdn_chunk_prefill
//! The chunked delta rule's state-free half for every 64-row chunk: its decays, T and P.
// A threadgroup a (chunk, key head), for the key head's three value heads (h = kh + 16 j).
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_chunk_prefill(device const float2* ba_cur [[buffer(0)]],
                              device float* gdn_chunks [[buffer(1)]],
                              constant uint& tokens [[buffer(2)]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint C = GDN_CHUNK;
    threadgroup half A[3 * C * C];
    threadgroup float G[3 * C], B[3 * C];
    const uint c = gid.x, kh = gid.y, t0 = c * C, nc = (tokens + C - 1u) / C;
    GdnChunks sc(gdn_chunks, nc);
    if (tid < 3u * C) {
        const uint j = tid / C, t = tid % C, h = kh + GDN_KHEADS * j;
        const float2 eb = t0 + t < tokens ? ba_cur[(t0 + t) * GDN_VHEADS + h] : float2(0.0f, 0.0f);
        G[tid] = simd_prefix_inclusive_sum(eb.x);
        B[tid] = eb.y;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3u * C && tid % C >= 32u) G[tid] += G[(tid / C) * C + 31u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 3u * C) {
        const uint j = tid / C, t = tid % C, h = kh + GDN_KHEADS * j;
        device float* g = sc.g + (ulong(h) * nc + c) * 256u;
        g[t] = precise::exp(G[j * C + t]);
        g[64u + t] = precise::exp(G[j * C + C - 1u] - G[j * C + t]);
        g[128u + t] = B[j * C + t];
        if (t == 0u) g[192] = precise::exp(G[j * C + C - 1u]);
    }
    auto K = gdn_chunk_rows(sc.k + (ulong(kh) * nc + c) * C * GDN_HDIM);
    auto Q = gdn_chunk_rows(sc.q + (ulong(kh) * nc + c) * C * GDN_HDIM);
    constexpr auto desc = matmul2d_descriptor(C, C, GDN_HDIM, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> op;
    {
        auto kk = op.template get_destination_cooperative_tensor<decltype(K), decltype(K), float>();
        op.run(K, K, kk);
        for (ushort e = 0; e < kk.get_capacity(); ++e) {
            if (!kk.is_valid_element(e)) continue;
            const auto idx = kk.get_multidimensional_index(e);
            const uint i = uint(idx[1]), k = uint(idx[0]);
            for (uint j = 0u; j < 3u; ++j)
                A[(j * C + i) * C + k] = k < i ? half(B[j * C + i] * exp(G[j * C + i] - G[j * C + k]) * kk[e]) : 0.0h;
        }
    }
    {
        auto qk = op.template get_destination_cooperative_tensor<decltype(Q), decltype(K), float>();
        op.run(Q, K, qk);
        for (ushort e = 0; e < qk.get_capacity(); ++e) {
            if (!qk.is_valid_element(e)) continue;
            const auto idx = qk.get_multidimensional_index(e);
            const uint t = uint(idx[1]), i = uint(idx[0]);
            for (uint j = 0u; j < 3u; ++j)
                sc.p[(ulong(kh + GDN_KHEADS * j) * nc + c) * C * C + t * C + i] =
                    i <= t ? half(exp(G[j * C + t] - G[j * C + i]) * qk[e]) : 0.0h;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The 16-row diagonal blocks: x_i = delta_ij - sum_{k < i} A_ik x_k; the strict-upper blocks zero.
    if (tid < 3u * C) {
        const uint j = tid / C, b = (tid % C) / 16u, col = tid % 16u, o = 16u * b;
        threadgroup const half* a = A + j * C * C;
        float x[16];
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            float s = i == col ? 1.0f : 0.0f;
#pragma unroll
            for (uint k = 0u; k < i; ++k) s = fma(-float(a[(o + i) * C + o + k]), x[k], s);
            x[i] = s;
        }
        device half* T = sc.t + (ulong(kh + GDN_KHEADS * j) * nc + c) * C * C;
#pragma unroll
        for (uint i = 0u; i < 16u; ++i) T[(o + i) * C + o + col] = half(x[i]);
    }
    for (uint e = tid; e < 3u * 6u * 256u; e += 256u) {
        const uint j = e / 1536u, q = (e % 1536u) / 256u, i = (e % 256u) / 16u, n = e % 16u;
        const uint br = q < 3u ? 0u : q < 5u ? 1u : 2u, bc = q < 3u ? q + 1u : q < 5u ? q - 1u : 3u;
        sc.t[(ulong(kh + GDN_KHEADS * j) * nc + c) * C * C + (16u * br + i) * C + 16u * bc + n] = 0.0h;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint e = tid; e < 3u * 512u; e += 256u) {
        const uint j = e / 512u, pr = (e % 512u) / 256u, i = (e % 256u) / 16u, n = e % 16u, o0 = 32u * pr, o1 = o0 + 16u;
        device const half* T = sc.t + (ulong(kh + GDN_KHEADS * j) * nc + c) * C * C;
        threadgroup half* a = A + j * C * C;
        float s = 0.0f;
        for (uint k = 0u; k < 16u; ++k) s = fma(float(a[(o1 + i) * C + o0 + k]), float(T[(o0 + k) * C + o0 + n]), s);
        a[(o0 + i) * C + o1 + n] = half(s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < 3u * 512u; e += 256u) {
        const uint j = e / 512u, pr = (e % 512u) / 256u, i = (e % 256u) / 16u, n = e % 16u, o0 = 32u * pr, o1 = o0 + 16u;
        device half* T = sc.t + (ulong(kh + GDN_KHEADS * j) * nc + c) * C * C;
        threadgroup const half* a = A + j * C * C;
        float s = 0.0f;
        for (uint k = 0u; k <= i; ++k) s = fma(float(T[(o1 + i) * C + o1 + k]), float(a[(o0 + k) * C + o1 + n]), s);
        T[(o1 + i) * C + o0 + n] = half(-s);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    // T21 = -T22: a simdgroup a head reads only what it wrote, so no threadgroup barrier between.
    if (tid / 32u < 3u) {
        const uint j = tid / 32u;
        device half* T = sc.t + (ulong(kh + GDN_KHEADS * j) * nc + c) * C * C;
        threadgroup half* a = A + j * C * C;
        constexpr auto d32 = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
        matmul2d<d32, execution_simdgroups<1>> op32;
        auto a21 = tensor(a + 32u * C, dextents<int, 2>{32, 32}, array<int, 2>{1, int(C)});
        auto t11 = tensor(T, dextents<int, 2>{32, 32}, array<int, 2>{1, int(C)});
        auto w = op32.template get_destination_cooperative_tensor<decltype(a21), decltype(t11), float>();
        op32.run(a21, t11, w);
        for (ushort e = 0; e < w.get_capacity(); ++e) {
            if (!w.is_valid_element(e)) continue;
            const auto idx = w.get_multidimensional_index(e);
            a[uint(idx[1]) * C + 32u + uint(idx[0])] = half(w[e]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto t22 = tensor(T + 32u * C + 32u, dextents<int, 2>{32, 32}, array<int, 2>{1, int(C)});
        auto wt = tensor(a + 32u, dextents<int, 2>{32, 32}, array<int, 2>{1, int(C)});
        auto r = op32.template get_destination_cooperative_tensor<decltype(t22), decltype(wt), float>();
        op32.run(t22, wt, r);
        for (ushort e = 0; e < r.get_capacity(); ++e) {
            if (!r.is_valid_element(e)) continue;
            const auto idx = r.get_multidimensional_index(e);
            T[(32u + uint(idx[1])) * C + uint(idx[0])] = half(-r[e]);
        }
    }
}

//! entry gdn_scan_prefill
//! Sixteen state rows of one value head through every 64-row chunk of the prompt (gdn_chunk_prefill's).
// A threadgroup a (16 rows, value head), four simdgroups sharing each product on the accelerators.
constant uint GDN_SCAN_ROWS = 16u;
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_scan_prefill(device const half* qkv_cur [[buffer(0)]],
                             device const float4* conv_w [[buffer(1)]],
                             device const float* conv_state [[buffer(2)]],
                             device float* gdn_chunks [[buffer(3)]],
                             device float* gdn_state [[buffer(4)]],
                             device float* attn_acc4 [[buffer(5)]],
                             constant uint& tokens [[buffer(6)]],
                             device const uint* mtp_slot [[buffer(7)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    conv_state += mtp_slot[0] * CONV_DIM * 3u;
    constexpr uint C = GDN_CHUNK, RB = GDN_SCAN_ROWS;
    static_assert(RB * GDN_GROUP == 128u, "a replay's 8-lane group a state row");
    threadgroup float S32[GDN_HDIM * RB];
    threadgroup half Sh[GDN_HDIM * RB], RU[C * RB], Uw[C * RB];
    const uint rb = gid.x, h = gid.y, kh = h % GDN_KHEADS, nc = (tokens + C - 1u) / C, r0 = rb * RB;
    if (const uint settle = gdn_pending_count(mtp_slot); settle != 0u) {
        const uint2 path = gdn_pending_path(mtp_slot); const uint part = gdn_pending_half(mtp_slot);
        const uint j = r0 + tid / GDN_GROUP, c4 = 4u * (tid % GDN_GROUP);
        device float4* row = reinterpret_cast<device float4*>(gdn_state + (ulong(h) * GDN_HDIM + j) * GDN_HDIM) + c4;
        float4 s[4] = {row[0], row[1], row[2], row[3]};
        for (uint d = 0u; d < settle; ++d) {
            device const float* p = gdn_pending(gdn_state, part, path_row(path, d));
            device const float4* k4 = reinterpret_cast<device const float4*>(p + h * GDN_HDIM) + c4;
            const float4 k[4] = {k4[0], k4[1], k4[2], k4[3]};
            gdn_row_step(s, k, p[GDN_VDIM + h * GDN_HDIM + j], float2(p[2u * GDN_VDIM + 2u * h], p[2u * GDN_VDIM + 2u * h + 1u]));
        }
        for (uint i = 0u; i < 4u; ++i) row[i] = s[i];
        threadgroup_barrier(mem_flags::mem_device);
    }
    GdnChunks sc(gdn_chunks, nc);
    {
        const float decay = sc.g[ulong(h) * nc * 256u + 192u];
        for (uint e = tid; e < GDN_HDIM * RB; e += 128u) {
            const uint k = e / RB, r = e % RB;
            const float v = gdn_state[(ulong(h) * GDN_HDIM + r0 + r) * GDN_HDIM + k];
            S32[e] = v * decay;
            Sh[e] = half(v);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto s32 = tensor(S32, dextents<int, 2>{int(RB), int(GDN_HDIM)}, array<int, 2>{1, int(RB)});
    auto sh = tensor(Sh, dextents<int, 2>{int(RB), int(GDN_HDIM)}, array<int, 2>{1, int(RB)});
    auto ru = tensor(RU, dextents<int, 2>{int(RB), int(C)}, array<int, 2>{1, int(RB)});
    auto uw = tensor(Uw, dextents<int, 2>{int(RB), int(C)}, array<int, 2>{1, int(RB)});
    constexpr auto d_ks = matmul2d_descriptor(C, RB, GDN_HDIM, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_tr = matmul2d_descriptor(C, RB, C, false, false, false, matmul2d_descriptor::mode::multiply);
    constexpr auto d_up = matmul2d_descriptor(GDN_HDIM, RB, C, true, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d_ks, execution_simdgroups<4>> op_ks;
    matmul2d<d_tr, execution_simdgroups<4>> op_tr;
    matmul2d<d_up, execution_simdgroups<4>> op_up;
    const uint vc = 2u * GDN_KDIM + h * GDN_HDIM + r0;
    device half* out = reinterpret_cast<device half*>(attn_acc4);
    for (uint c = 0u; c < nc; ++c) {
        const uint t0 = c * C;
        auto K = gdn_chunk_rows(sc.k + (ulong(kh) * nc + c) * C * GDN_HDIM);
        auto Q = gdn_chunk_rows(sc.q + (ulong(kh) * nc + c) * C * GDN_HDIM);
        auto T = tensor(sc.t + (ulong(h) * nc + c) * C * C, dextents<int, 2>{int(C), int(C)}, array<int, 2>{1, int(C)});
        auto P = tensor(sc.p + (ulong(h) * nc + c) * C * C, dextents<int, 2>{int(C), int(C)}, array<int, 2>{1, int(C)});
        device const float* g = sc.g + (ulong(h) * nc + c) * 256u;
        {  // R = beta (V - exp(G) K S0^T)
            auto x = op_ks.template get_destination_cooperative_tensor<decltype(K), decltype(sh), float>();
            op_ks.run(K, sh, x);
            for (ushort e = 0; e < x.get_capacity(); ++e) {
                if (!x.is_valid_element(e)) continue;
                const auto idx = x.get_multidimensional_index(e);
                const uint t = uint(idx[1]), r = uint(idx[0]);
                const float v = t0 + t < tokens
                    ? prefill_silu(prefill_conv(prefill_conv_taps(vc + r, t0 + t, qkv_cur, conv_state), conv_w[vc + r])) : 0.0f;
                RU[t * RB + r] = half(g[128u + t] * (v - g[t] * x[e]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto u = op_tr.template get_destination_cooperative_tensor<decltype(T), decltype(ru), float>();
        op_tr.run(T, ru, u);
        threadgroup_barrier(mem_flags::mem_threadgroup);  // every simdgroup has read R before U replaces it
        for (ushort e = 0; e < u.get_capacity(); ++e) {
            if (!u.is_valid_element(e)) continue;
            const auto idx = u.get_multidimensional_index(e);
            const uint t = uint(idx[1]), r = uint(idx[0]);
            RU[t * RB + r] = half(u[e]);
            Uw[t * RB + r] = half(g[64u + t] * u[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {  // O = exp(G) Q S0^T + P U, in registers
            auto o = op_ks.template get_destination_cooperative_tensor<decltype(Q), decltype(sh), float>();
            op_ks.run(Q, sh, o);
            auto pu = op_tr.template get_destination_cooperative_tensor<decltype(P), decltype(ru), float>();
            op_tr.run(P, ru, pu);
            for (ushort e = 0; e < o.get_capacity(); ++e) {
                if (!o.is_valid_element(e)) continue;
                const auto idx = o.get_multidimensional_index(e);
                const uint t = uint(idx[1]), r = uint(idx[0]);
                if (t0 + t < tokens) out[ulong(t0 + t) * GDN_VDIM + h * GDN_HDIM + r0 + r] = half(g[t] * o[e] + pu[e]);
            }
        }
        op_up.run(K, uw, s32);  // S^T = exp(G_C) S0^T + K^T diag(exp(G_C - G)) U
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float next = c + 1u < nc ? sc.g[(ulong(h) * nc + c + 1u) * 256u + 192u] : 1.0f;
        for (uint e = tid; e < GDN_HDIM * RB; e += 128u) {
            const float v = S32[e];
            Sh[e] = half(v);
            S32[e] = v * next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint e = tid; e < GDN_HDIM * RB; e += 128u) {
        const uint k = e / RB, r = e % RB;
        gdn_state[(ulong(h) * GDN_HDIM + r0 + r) * GDN_HDIM + k] = S32[e];
    }
}

//! entry gdn_finish_prefill
//! The gated RMS norm of each prompt row's recurrence outputs, as the output projection's table.
// A threadgroup a prompt row, a simdgroup a value head at a time, a lane its channels l + 32 j.
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_finish_prefill(device const float* attn_acc4 [[buffer(0)]],
                               device const half* z_cur [[buffer(1)]],
                               device const float* ssm_norm [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               device uint* quant_cache [[buffer(4)]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    uint token=gid.x;if(token>=tokens)return;
    device half* table=reinterpret_cast<device half*>(quant_cache);
    for(uint h=sg_id;h<GDN_VHEADS;h+=NUM_SG) {
        device const half* o=reinterpret_cast<device const half*>(attn_acc4)+ulong(token)*GDN_VDIM+h*GDN_HDIM;
        device const half* z=z_cur+ulong(token)*GDN_VDIM+h*GDN_HDIM;
        float od[4],osum=0.0f;
        for(uint j=0u;j<4u;++j) od[j]=float(o[lane+32u*j]);
        for(uint j=0u;j<4u;++j) osum+=simd_sum(od[j]*od[j]);
        float norm=rsqrt(osum/float(GDN_HDIM)+EPS);
        for(uint j=0u;j<4u;++j) {
            uint d=lane+32u*j;
            table[xt_half_at(Q_WIDTH,token,h*GDN_HDIM+d)]=half(od[j]*norm*ssm_norm[d]*prefill_silu(float(z[d])));
        }
    }
}

//! entry gdn_conv_commit_prefill
//! Publish the terminal three convolution taps after all prompt rows are consumed.
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_conv_commit_prefill(device const half* qkv_cur [[buffer(0)]],
                                    device float* conv_state [[buffer(1)]],
                                    constant uint& tokens [[buffer(2)]],
                                    device const uint* mtp_slot [[buffer(3)]],
                                    uint lidx [[thread_index_in_threadgroup]],
                                    uint3 gid [[threadgroup_position_in_grid]]) {
    uint c=gid.x*WG_SIZE+lidx;if(c>=CONV_DIM)return;
    conv_state+=mtp_slot[0]*CONV_DIM*3u;
    float a=conv_state[c*3u],b=conv_state[c*3u+1u],d=conv_state[c*3u+2u];
    conv_state[c*3u]=tokens>=3u?float(qkv_cur[(tokens-3u)*CONV_DIM+c]):tokens==2u?d:b;
    conv_state[c*3u+1u]=tokens>=2u?float(qkv_cur[(tokens-2u)*CONV_DIM+c]):d;
    conv_state[c*3u+2u]=float(qkv_cur[(tokens-1u)*CONV_DIM+c]);
    (void)a;
}

//! entry attn_out_prefill_mma
//! Tiled attention output projection and residual.
//! halo quant_cache: after 32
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
    PREFILL_TABLES
    prefill_project<Q_WIDTH,true,true>(tokens,quant_cache,o_w,O_FMT,x_rows,HIDDEN,tid,gid,tables,Q_WIDTH/256u,0u,
                                       LoraB{lora_out_b,lora_out_ax,LORA_RANK});
}

//! entry attn_out_wide_prefill
//! Attention output projection and residual of a staged-layout layer on the wide staged tile.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(64)]]
kernel void attn_out_wide_prefill(device const uint* quant_cache [[buffer(0)]],
                                  device const uint* o_w [[buffer(1)]],
                                  device float* x_rows [[buffer(2)]],
                                  constant uint& tokens [[buffer(3)]],
                                  constant uint& layer_index [[buffer(4)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_wide_project<Q_WIDTH,true>(tokens,quant_cache,o_w,O_FMT,x_rows,HIDDEN,tid,gid,tables);
}

//! entry gdn_out_prefill_mma
//! Tiled gated-delta output projection and residual.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_out_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                                device const uint* o_w [[buffer(1)]],
                                device float* x_rows [[buffer(2)]],
                                constant uint& tokens [[buffer(3)]],
                                constant uint& layer_index [[buffer(4)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_project<Q_WIDTH,true,true>(tokens,quant_cache,o_w,SSMO_FMT,x_rows,HIDDEN,tid,gid,tables);
}

//! entry gdn_out_wide_prefill
//! Gated-delta output projection and residual of a staged-layout layer on the wide staged tile.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(64)]]
kernel void gdn_out_wide_prefill(device const uint* quant_cache [[buffer(0)]],
                                 device const uint* o_w [[buffer(1)]],
                                 device float* x_rows [[buffer(2)]],
                                 constant uint& tokens [[buffer(3)]],
                                 constant uint& layer_index [[buffer(4)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_wide_project<Q_WIDTH,true>(tokens,quant_cache,o_w,SSMO_FMT,x_rows,HIDDEN,tid,gid,tables);
}

// The pair's channels from ch_base (a multiple of 64).
inline void prefill_gateup(uint tokens,device const uint* quant_cache,device const uint* ffn_gate_weight,
                           device const uint* ffn_up_weight,device uint* mid_quant,uint layer_index,LoraB lg,LoraB lu,
                           uint tid,uint3 gid,threadgroup uchar* tables,uint ch_base,uint fg,uint fu) {
    // A narrow prompt stages only the pairs the register tile cannot run.
    if(!prefill_table_sums(tokens)&&prefill_staged_pair(fg,fu,tokens)) {
        prefill_staged_gateup(tokens,quant_cache,ffn_gate_weight,ffn_up_weight,fg,fu,mid_quant,tid,gid,tables,lg,lu,ch_base);
        return;
    }
    l32_fill(fg,fu,tables,tid,128u);
    uint2 tile=prefill_tile_of(gid,tokens);
    uint sg=tid>>5u,lane=tid&31u,t=ch_base/32u+2u*tile.y+(sg&1u),r0=64u*tile.x+32u*(sg>>1u);
    if(prefill_narrow(tokens)) {
        const bool up=sg>=2u;
        const uint h=sg&1u,nb=HIDDEN/256u,rb=prefill_block_rows(tokens);
        t=ch_base/32u+tile.y;r0=rb*tile.x;
        if(32u*t>=INTERMEDIATE||r0>=tokens)return;
        const uint rows=min(r0+rb,tokens);
        float4 o[8];
        uint groups=4u;
        PREFILL_NARROW_R(rows-r0,
            prefill_tile<HIDDEN,R>(up?fu:fg,up?ffn_up_weight:ffn_gate_weight,INTERMEDIATE,t,quant_cache,tokens,r0,lane,
                                   up?l32_tab_second(fg,fu,tables):tables,o,(h+1u)*nb/2u,h*nb/2u,true);
            groups=R/8u)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float4* part=reinterpret_cast<threadgroup float4*>(tables);
        for(uint i=0u;i<groups;++i) {
            if(i!=0u)threadgroup_barrier(mem_flags::mem_threadgroup);
            l32_publish(sg,lane,part,o[2u*i],o[2u*i+1u]);
            if(sg!=0u)continue;
            float4 g0,g1,u0,u1;
            l32_gather(0u,2u,lane,part,g0,g1);
            l32_gather(2u,2u,lane,part,u0,u1);
            const uint m=r0+l32_r0(lane)+8u*i,c=32u*t+l32_c0(lane);
            if(m<rows){g0+=lg.at4(m,c);g1+=lg.at4(m,c+16u);u0+=lu.at4(m,c);u1+=lu.at4(m,c+16u);}
            l32_table_out<true>(mid_quant,INTERMEDIATE,tokens,t,lane,rows,i,g0/(1.0f+exp(-g0))*u0,g1/(1.0f+exp(-g1))*u1,r0);
        }
        return;
    }
    if(r0>=tokens)return;
    float4 g[8],u[8];
    prefill_tile<HIDDEN>(fg,ffn_gate_weight,INTERMEDIATE,t,quant_cache,tokens,r0,lane,tables,g);
    prefill_tile<HIDDEN>(fu,ffn_up_weight,INTERMEDIATE,t,quant_cache,tokens,r0,lane,l32_tab_second(fg,fu,tables),u);
    for(uint i=0u;i<4u;++i) {
        const uint m=r0+l32_r0(lane)+8u*i,c=32u*t+l32_c0(lane);
        if(m>=tokens)continue;
        g[2u*i]+=lg.at4(m,c);g[2u*i+1u]+=lg.at4(m,c+16u);
        u[2u*i]+=lu.at4(m,c);u[2u*i+1u]+=lu.at4(m,c+16u);
    }
    for(uint i=0u;i<4u;++i)
        l32_table_out<false>(mid_quant,INTERMEDIATE,tokens,t,lane,tokens,i,g[2u*i]/(1.0f+exp(-g[2u*i]))*u[2u*i],
                      g[2u*i+1u]/(1.0f+exp(-g[2u*i+1u]))*u[2u*i+1u],r0);
}

//! entry ffn_gateup_prefill_mma
//! Gate and up of the same tiles in one simdgroup; their SwiGLU into the down projection's activation table.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_gateup_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                                   device const uint* ffn_gate_weight [[buffer(1)]],
                                   device const uint* ffn_up_weight [[buffer(2)]],
                                   device uint* mid_quant [[buffer(3)]],
                                   constant uint& tokens [[buffer(4)]],
                                   constant uint& layer_index [[buffer(5)]],
                                   device const half* lora_ffn_b [[buffer(6)]],
                                   device const half* lora_ffn_ax [[buffer(7)]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    // The Pi adapter (lora.metalh): gate's B rows and ranks, then up's.
    LoraB lg{lora_ffn_b,lora_ffn_ax,LORA_FFN_RANKS},lu{lora_ffn_b+INTERMEDIATE*LORA_RANK,lora_ffn_ax+LORA_RANK,LORA_FFN_RANKS};
    prefill_gateup(tokens,quant_cache,ffn_gate_weight,ffn_up_weight,mid_quant,layer_index,lg,lu,tid,gid,tables,0u,GATE_FMT,UP_FMT);
}

//! entry ffn_down_prefill_mma
//! Tiled down projection and residual; each output row is owned by one tile.
//! halo mid_q: after 32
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
    PREFILL_TABLES
    prefill_project<INTERMEDIATE,true>(tokens,mid_q,down_w,DOWN_FMT,x_rows,HIDDEN,tid,gid,tables,INTERMEDIATE/256u,0u,
                                       LoraB{lora_down_b,lora_down_ax,LORA_RANK},0u,true);
}

//! entry ffn_down_staged_prefill
//! The down projection and residual of a Q2_K or Q4_K layer, on the staged tile's own 128-row grid.
//! halo ffn_mid: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_down_staged_prefill(device const uint* ffn_mid [[buffer(0)]],
                                    device const uint* down_w [[buffer(1)]],
                                    device float* x_rows [[buffer(2)]],
                                    constant uint& tokens [[buffer(3)]],
                                    constant uint& layer_index [[buffer(4)]],
                                    device const half* lora_down_b [[buffer(5)]],
                                    device const half* lora_down_ax [[buffer(6)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    // A narrow prompt's table carries its sums: the register tile, on the .forge's register grid at these lengths.
    if(prefill_table_sums(tokens)) {
        prefill_project<INTERMEDIATE,true>(tokens,ffn_mid,down_w,DOWN_FMT,x_rows,HIDDEN,tid,gid,tables,INTERMEDIATE/256u,0u,
                                           LoraB{lora_down_b,lora_down_ax,LORA_RANK},0u,true);
        return;
    }
    prefill_staged_down(tokens,ffn_mid,down_w,DOWN_FMT,x_rows,tid,gid,tables,INTERMEDIATE/256u,
                        LoraB{lora_down_b,lora_down_ax,LORA_RANK});
}

// The Pi adapter's A x over the prompt's rows (lora.metalh).
template<uint K>
inline void lora_prompt_ax(device const uint* table,device const half* a,device const float* on,device half* out,uint ranks,
                           uint tokens,uint tid,uint3 gid,threadgroup float* red) {
    if(16u*gid.y>=tokens)return;
    device const half* x=reinterpret_cast<device const half*>(table);
    if(prefill_narrow(tokens))lora_ax_tile<K,16u,8u>(x,a,8u*gid.x,16u*gid.y,tokens,out,ranks,on,tid,red);
    else lora_ax_tile<K,16u,32u>(x,a,32u*gid.x,16u*gid.y,tokens,out,ranks,on,tid,red);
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
    threadgroup float red[8u*16u*32u];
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
    threadgroup float red[8u*16u*32u];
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
    threadgroup float red[8u*16u*32u];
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
    threadgroup float red[8u*16u*32u];
    lora_prompt_ax<INTERMEDIATE>(ffn_mid,lora_down_a,lora_on,lora_down_ax,LORA_RANK,tokens,tid,gid,red);
}

// The GPU side of the Neural Engine split, adapted from Splash's ane_ffn.metal
// (https://github.com/incoai/splash). Apache License 2.0, modified for these weight layouts.

constant uint ANE_SEGMENT = 2560u;  // the Neural Engine's K segments
// The GPU's lead for a sub-request of `tokens` rows.
inline uint ane_lead_of(uint tokens) { return INTERMEDIATE - (tokens <= ANE_BAND_ROWS ? ANE_CHANNELS_SMALL : ANE_CHANNELS_LARGE); }

inline float ane_sign(uint i) { return ((ANE_SIGN_BITS[i >> 5u] >> (i & 31u)) & 1u) ? -1.0f : 1.0f; }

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
// Every loop unrolled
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
    // The signs of the lane's four values of group k sit in one word of the table (inputs 32 (4 k + lane / 8) ..).
    const float norm = rsqrt(float(K * 128u));
    #pragma unroll
    for (uint k = 0u; k < K; ++k) {
        const uint bits = ANE_SIGN_BITS[4u * k + (lane >> 3u)] >> ((lane & 7u) * 4u);
        #pragma unroll
        for (uint e = 0u; e < 4u; ++e) value[k][e] *= (((bits >> e) & 1u) ? -norm : norm);
    }
}

// The model's row-scale table, written once a load by its preparation.
inline uint ane_scale_row(uint layer, uint ane_scale_lead, uint part) {
    const uint channels = INTERMEDIATE - ane_scale_lead;
    return layer * (2u * channels + 2u * HIDDEN) + (part < 2u ? part * channels : 2u * channels + (part - 2u) * HIDDEN);
}

inline void ane_weight_values(uint fmt, device const uint* w, uint rows, uint K, uint n, uint k, thread float (&v)[4]) {
    float4 a = 0.0f, b = 0.0f;
    L32_FORMAT_SWITCH(fmt, LwMat<F>(w, rows, K).group(n, k / 32u, (k / 8u) & 3u, a, b))
    const float4 h = (k & 4u) ? b : a;
    for (uint e = 0u; e < 4u; ++e) v[e] = h[e];
}

// The weight staging

inline void ane_weight_group(uint fmt, device const uint* w, uint rows, uint K, uint n, uint k, thread float4 (&x)[2]) {
    float4 a = 0.0f, b = 0.0f;
    L32_FORMAT_SWITCH(fmt, LwMat<F>(w, rows, K).group(n, k / 32u, (k / 8u) & 3u, a, b))
    x[0] = a;
    x[1] = b;
}
// The rotation's stages over input bits 0-2, in the lane's registers.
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

inline void ane_down_block_bytes(uint fmt, device const uint* down_w, uint row, uint k0, uint lane, float norm, float inverse,
                                 thread uint2 (&bytes)[2]) {
    const uint input = k0 + lane * 8u;
    float4 value[2][2];
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        ane_weight_group(fmt, down_w, HIDDEN, INTERMEDIATE, row, input + h * 256u, value[h]);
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
        bytes[h] = uint2(ane_weight_bytes(value[h][0], bits, norm, inverse), ane_weight_bytes(value[h][1], bits >> 4u, norm, inverse));
    }
}

// The GPU's FFN share at the integer rate: W8A8.
constant uint W8_ROW_HALVES = HIDDEN / 2u;
inline ulong ffn_w8_layer_halves(uint lead) { return ulong(lead) * (2u * W8_ROW_HALVES + 2u); }
inline device int8_t* ffn_w8_rows(device const half* ffn_w8, uint layer, uint lead, uint up) {
    device const half* base = ffn_w8 + ulong(layer) * ffn_w8_layer_halves(lead) + ulong(up) * lead * W8_ROW_HALVES;
    return reinterpret_cast<device int8_t*>(const_cast<device half*>(base));
}
inline device half* ffn_w8_scales(device const half* ffn_w8, uint layer, uint lead, uint up) {
    device const half* base = ffn_w8 + ulong(layer) * ffn_w8_layer_halves(lead) + 2ul * lead * W8_ROW_HALVES;
    return const_cast<device half*>(base) + up * lead;
}
inline device int8_t* prefill_a8_rows(device uint* quant_cache, uint tokens) {
    return reinterpret_cast<device int8_t*>(quant_cache) + ulong(tokens) * 4u * HIDDEN;
}

inline void w8_stage_row(uint fmt, device const uint* weight, uint N, uint K, uint n, device int8_t* out, device half* scale_out,
                         uint lane) {
    float peak = 0.0f;
    for (uint block = 0u; block < K / 128u; ++block) {
        float value[1][4];
        ane_weight_values(fmt, weight, N, K, n, block * 128u + lane * 4u, value[0]);
        ane_rotate_block<1>(value, lane);
        for (uint e = 0u; e < 4u; ++e) peak = max(peak, fabs(value[0][e]));
    }
    peak = simd_max(peak);
    const half scale = half(max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK * ANE_INT8_UNIT);
    if (lane == 0u) *scale_out = scale;
    const float norm = rsqrt(128.0f), inverse = ANE_INT8_UNIT / float(scale);
    const uint bits = ANE_SIGN_BITS[(lane % 16u) / 4u] >> (lane % 4u * 8u);
    const uint bits_pre = ANE_PRESIGN_BITS[(lane % 16u) / 4u] >> (lane % 4u * 8u);
    for (uint step = 0u; step < K / 512u; ++step) {
        const uint input = step * 512u + lane * 8u;
        float4 value[2][2];
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            ane_weight_group(fmt, weight, N, K, n, input + h * 256u, value[h]);
            ane_presign(value[h][0], bits_pre);
            ane_presign(value[h][1], bits_pre >> 4u);
            ane_rotate_lane(value[h]);
        }
        #pragma unroll
        for (uint mask = 1u; mask < 16u; mask <<= 1u)
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) ane_rotate_across(value[h], lane, mask);
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h)
            *reinterpret_cast<device uint2*>(out + input + h * 256u) =
                uint2(ane_weight_bytes(value[h][0], bits, norm, inverse), ane_weight_bytes(value[h][1], bits >> 4u, norm, inverse));
    }
}

//! entry ffn_w8_prepare
//! The GPU's gate and up rows rotated in 128-value blocks, as int8 under their row scales, once a load (W8A8).
// One simdgroup a row, eight rows a threadgroup; grid y 0 gate, 1 up.
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_w8_prepare(device const uint* ffn_gate_weight [[buffer(0)]],
                           device const uint* ffn_up_weight [[buffer(1)]],
                           device half* ffn_w8 [[buffer(2)]],
                           constant uint& layer_index [[buffer(3)]],
                           constant uint& w8_lead [[buffer(4)]],
                           uint3 gid [[threadgroup_position_in_grid]],
                           uint simd_group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // The array holds the GPU's rows at its largest lead (w8_lead: the small engine share's), which every share reads.
    const uint row = gid.x * NUM_SG + simd_group, up = gid.y;
    if (row >= w8_lead) return;
    w8_stage_row(up ? UP_FMT : GATE_FMT, up ? ffn_up_weight : ffn_gate_weight, INTERMEDIATE, HIDDEN, row,
                 ffn_w8_rows(ffn_w8, layer_index, w8_lead, up) + ulong(row) * HIDDEN, ffn_w8_scales(ffn_w8, layer_index, w8_lead, up) + row, lane);
}

// The int32 destination for a cooperative left operand, its type deduced from the parameter.
template <typename OpT, typename AT, typename BT>
inline auto prefill_w8a8_dest(thread OpT& op, thread AT&, thread BT&) { return op.template get_destination_cooperative_tensor<AT, BT, int>(); }

// The W8A8 pair's epilogue: value = (s / 128) (ane_tx / 128), the channel's scale and the token's once an element.
template <typename CT>
inline void prefill_w8a8_store(thread CT& cg, thread CT& cu, device uint* mid_quant, uint tokens, uint layer_index, uint w8_lead,
                               device const half* ffn_w8, device const half* ane_tx, uint t, uint r0, uint lane, LoraB lg,
                               LoraB lu) {
    device const half* sgate = ffn_w8_scales(ffn_w8, layer_index, w8_lead, 0u) + 32u * t;
    device const half* sup = ffn_w8_scales(ffn_w8, layer_index, w8_lead, 1u) + 32u * t;
    const uint c0 = l32_c0(lane), rr = l32_r0(lane);
    float sg8[8], su8[8];
    #pragma unroll
    for (uint q = 0u; q < 8u; ++q) {
        const uint n = c0 + (q & 3u) + 16u * (q >> 2u);
        sg8[q] = float(sgate[n]) * (1.0f / 16384.0f);
        su8[q] = float(sup[n]) * (1.0f / 16384.0f);
    }
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uint m = r0 + rr + 8u * g;
        const float tx = m < tokens ? float(ane_tx[m]) : 0.0f;
        float4 v[2];
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
            // The Pi adapter's gate and up terms of the channels 32 t + c0 + 16 h .. + 3 (lora.metalh).
            const float4 lgv = m < tokens ? lg.at4(m, 32u * t + c0 + 16u * h) : 0.0f;
            const float4 luv = m < tokens ? lu.at4(m, 32u * t + c0 + 16u * h) : 0.0f;
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) {
                const ushort idx = ushort(l32_elem(g) + e + 8u * h);
                const float gv = float(cg[idx]) * sg8[4u * h + e] * tx + lgv[e], uv = float(cu[idx]) * su8[4u * h + e] * tx + luv[e];
                v[h][e] = gv / (1.0f + exp(-gv)) * uv;
            }
        }
        l32_table_out<false>(mid_quant, INTERMEDIATE, tokens, t, lane, tokens, g, v[0], v[1], r0);
    }
}

// The walk of a W8A8 tile's grid.
template <uint RG, uint CW>
inline bool w8_walk(uint GX, uint3 gid, uint tokens, thread uint& cx, thread uint& ry) {
    cx = gid.x;
    ry = gid.y;
    if (RG == 0u && CW == 0u) return true;
    const uint rows64 = (tokens + 63u) / 64u, linear = gid.y * GX + gid.x;
    if (RG == 0u) {
        const uint group = linear / (CW * rows64), within = linear % (CW * rows64);
        cx = group * CW + within % CW;
        ry = within / CW;
        return cx < GX && ry < rows64;
    }
    const uint band = linear / (RG * GX), bands = (rows64 + RG - 1u) / RG;
    if (band >= bands) return false;
    const uint rg = min(RG, rows64 - band * RG), within = linear - band * RG * GX;
    if (within >= rg * GX) return false;
    const uint cw = CW == 0u ? GX : CW, block = within / (rg * cw), inside = within % (rg * cw);
    ry = band * RG + inside % rg;
    cx = block * cw + inside / rg;
    return cx < GX && ry < rows64;
}

// The W8A8 pair
template <uint KS>
inline void prefill_w8a8_pair(device const uint* quant_cache, device uint* mid_quant, uint tokens, uint layer_index,
                              uint ane_lead, device const half* ffn_w8, device const half* ane_tx, uint tid, uint3 gid,
                              uint w8_lead, LoraB lg, LoraB lu) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    // The column tiles on x (the .forge's prefill_w8_tiles): (row tile, column tile) = (gid.y, gid.x) at every length.
    const uint2 tile = uint2(gid.y, gid.x);
    const uint t = 2u * tile.y + (sg & 1u), r0 = 64u * tile.x + 32u * (sg >> 1u);
    if (r0 >= tokens || 32u * t >= ane_lead) return;
    device int8_t* x = prefill_a8_rows(const_cast<device uint*>(quant_cache), tokens) + ulong(r0) * HIDDEN;
    device int8_t* wg = ffn_w8_rows(ffn_w8, layer_index, w8_lead, 0u) + ulong(32u * t) * HIDDEN;
    device int8_t* wu = ffn_w8_rows(ffn_w8, layer_index, w8_lead, 1u) + ulong(32u * t) * HIDDEN;
    constexpr auto desc = matmul2d_descriptor(32, 32, int(KS), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    // The A block once a step into a cooperative left tensor, run against gate and up.
    auto al = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    tensor<device int8_t, dextents<int, 2>, tensor_inline> b0(wg, dextents<int, 2>{int(KS), 32}, array<int, 2>{1, int(HIDDEN)});
    auto cg = prefill_w8a8_dest(op, al, b0);
    auto cu = prefill_w8a8_dest(op, al, b0);
    for (ushort i = 0; i < cg.get_capacity(); ++i) { cg[i] = 0; cu[i] = 0; }
    for (uint k = 0u; k < HIDDEN; k += KS) {
        auto ak = tensor(x + k, dextents<int, 2>{int(KS), 32}, array<int, 2>{1, int(HIDDEN)});
        al.load(ak);
        tensor<device int8_t, dextents<int, 2>, tensor_inline> bg(wg + k, dextents<int, 2>{int(KS), 32}, array<int, 2>{1, int(HIDDEN)});
        tensor<device int8_t, dextents<int, 2>, tensor_inline> bu(wu + k, dextents<int, 2>{int(KS), 32}, array<int, 2>{1, int(HIDDEN)});
        op.run(al, bg, cg);
        op.run(al, bu, cu);
    }
    prefill_w8a8_store(cg, cu, mid_quant, tokens, layer_index, w8_lead, ffn_w8, ane_tx, t, r0, lane, lg, lu);
}

//! entry ffn_gateup_w8a8_prefill
//! The GPU's FFN gate/up share at the accelerators' integer rate: int8 rows x int8 weights (the engine's W8A8), the scales once in the epilogue, SwiGLU into the mid table.
//! halo quant_cache: after 32
// The gate and up weights are bound as the register pair binds them.
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_gateup_w8a8_prefill(device const uint* quant_cache [[buffer(0)]],
                                    device const uint* ffn_gate_weight [[buffer(1)]],
                                    device const uint* ffn_up_weight [[buffer(2)]],
                                    device uint* mid_quant [[buffer(3)]],
                                    constant uint& tokens [[buffer(4)]],
                                    constant uint& layer_index [[buffer(5)]],
                                    device const half* ffn_w8 [[buffer(6)]],
                                    device const half* ane_tx [[buffer(7)]],
                                    constant uint& w8_lead [[buffer(8)]],
                                    device const half* lora_ffn_b [[buffer(9)]],
                                    device const half* lora_ffn_ax [[buffer(10)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint3 gid [[threadgroup_position_in_grid]]) {
    (void)ffn_gate_weight; (void)ffn_up_weight;
    // The Pi adapter's B rows of gate, then up, and their 32 ranks of each row's A x (lora_ffn_prefill).
    prefill_w8a8_pair<64u>(quant_cache, mid_quant, tokens, layer_index, ane_lead_of(tokens), ffn_w8, ane_tx, tid, gid, w8_lead,
                           LoraB{lora_ffn_b, lora_ffn_ax, LORA_FFN_RANKS},
                           LoraB{lora_ffn_b + INTERMEDIATE * LORA_RANK, lora_ffn_ax + LORA_RANK, LORA_FFN_RANKS});
}

// The down on W8A8.
inline ulong ffn_w8d_layer_halves(uint lead) { return ulong(HIDDEN) * (lead / 2u) + HIDDEN; }
inline device int8_t* ffn_w8d_rows(device const half* ffn_w8d, uint layer, uint lead) {
    return reinterpret_cast<device int8_t*>(const_cast<device half*>(ffn_w8d + ulong(layer) * ffn_w8d_layer_halves(lead)));
}
inline device half* ffn_w8d_scales(device const half* ffn_w8d, uint layer, uint lead) {
    return const_cast<device half*>(ffn_w8d + ulong(layer) * ffn_w8d_layer_halves(lead) + ulong(HIDDEN) * (lead / 2u));
}
// A mid row's lead channels rotated in 512-value blocks and quantized per token.
inline void prefill_mid_a8_row(device const half* src, device half* dst, uint lead, uint simd_group, uint lane,
                               threadgroup float* peaks) {
    // Blocks a simdgroup
    constexpr uint MAXB = 4u;
    const uint blocks = lead / 512u;
    if (blocks > MAXB * NUM_SG) {
        if (simd_group == 0u && lane == 0u) dst[INTERMEDIATE - 1u] = half(as_type<float>(0x7fc00000u));
        return;
    }
    float value[MAXB][4][4];
    float peak = 0.0f;
    #pragma unroll
    for (uint b = 0u; b < MAXB; ++b) {
        const uint block = simd_group + b * NUM_SG;
        if (block >= blocks) continue;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const half4 x = *reinterpret_cast<device const half4*>(src + block * 512u + k * 128u + lane * 4u);
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) value[b][k][e] = float(x[e]);
        }
        ane_rotate_block<4>(value[b], lane);
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k)
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e) peak = max(peak, fabs(value[b][k][e]));
    }
    peak = simd_max(peak);
    if (lane == 0u) peaks[simd_group] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = 0.0f;
    for (uint group = 0u; group < NUM_SG; ++group) peak = max(peak, peaks[group]);
    const float scale = max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK, inverse = 1.0f / scale;
    device char* a8 = reinterpret_cast<device char*>(dst);
    #pragma unroll
    for (uint b = 0u; b < MAXB; ++b) {
        const uint block = simd_group + b * NUM_SG;
        if (block >= blocks) continue;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            char4 q;
            #pragma unroll
            for (uint e = 0u; e < 4u; ++e)
                q[e] = char(clamp(rint(float(half(value[b][k][e] * inverse))), -ANE_INT8_PEAK, ANE_INT8_PEAK));
            *reinterpret_cast<device char4*>(a8 + block * 512u + k * 128u + lane * 4u) = q;
        }
    }
    if (simd_group == 0u && lane == 0u) dst[INTERMEDIATE - 1u] = half(scale * ANE_INT8_UNIT);
}

//! entry ffn_mid_a8_prefill
//! The GPU's SwiGLU rows rotated in 512-value blocks and quantized per token to int8, in place over their halves, each token's scale in its row's last half (W8A8 down).
// One threadgroup a prompt row (prefill_mid_a8_row); the lead is the sub-request's (ane_lead_of).
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_mid_a8_prefill(device uint* ffn_mid [[buffer(0)]],
                               constant uint& tokens [[buffer(1)]],
                               uint3 gid [[threadgroup_position_in_grid]],
                               uint simd_group [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[NUM_SG];
    const uint row = gid.x;
    if (row >= tokens) return;
    device half* table = reinterpret_cast<device half*>(ffn_mid) + ulong(row) * INTERMEDIATE;
    prefill_mid_a8_row(table, table, ane_lead_of(tokens), simd_group, lane, peaks);
}

//! entry ffn_w8d_prepare
//! The GPU's down rows over its lead inputs rotated in 512-value blocks, as int8 under their row scales, once a load (W8A8 down).
// A simdgroup a row, eight rows a threadgroup.
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_w8d_prepare(device const uint* ffn_down_weight [[buffer(0)]],
                            device half* ffn_w8d [[buffer(1)]],
                            constant uint& layer_index [[buffer(2)]],
                            constant uint& w8_lead [[buffer(3)]],
                            uint3 gid [[threadgroup_position_in_grid]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x * NUM_SG + simd_group;
    if (row >= HIDDEN) return;
    float peak = 0.0f;
    for (uint block = 0u; block < w8_lead; block += 512u) {
        float value[4][4];
        for (uint k = 0u; k < 4u; ++k)
            ane_weight_values(DOWN_FMT, ffn_down_weight, HIDDEN, INTERMEDIATE, row, block + k * 128u + lane * 4u, value[k]);
        ane_rotate_block<4>(value, lane);
        for (uint k = 0u; k < 4u; ++k)
            for (uint e = 0u; e < 4u; ++e) peak = max(peak, fabs(value[k][e]));
    }
    peak = simd_max(peak);
    const half scale = half(max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK * ANE_INT8_UNIT);
    if (lane == 0u) ffn_w8d_scales(ffn_w8d, layer_index, w8_lead)[row] = scale;
    device int8_t* out = ffn_w8d_rows(ffn_w8d, layer_index, w8_lead) + ulong(row) * w8_lead;
    const float norm = rsqrt(512.0f), inverse = ANE_INT8_UNIT / float(scale);
    for (uint block = 0u; block < w8_lead; block += 512u) {
        uint2 bytes[2];
        ane_down_block_bytes(DOWN_FMT, ffn_down_weight, row, block, lane, norm, inverse, bytes);
        #pragma unroll
        for (uint h = 0u; h < 2u; ++h) *reinterpret_cast<device uint2*>(out + block + h * 256u + lane * 8u) = bytes[h];
    }
}

// The pair's reuse for the down.
template <uint TPS, uint SG, uint RG = 0u, uint CW = 0u>
inline void w8d_multi_tile(device const uint* ffn_mid, device float* x_rows, uint tokens, uint layer_index,
                           device const half* ffn_w8d, uint w8_lead, uint tid, uint3 gid) {
    constexpr uint CG = SG / 2u, TPG = CG * TPS, GX = HIDDEN / (32u * TPG);
    const uint lead = ane_lead_of(tokens), sg = tid >> 5u, lane = tid & 31u;
    uint cx, ry;
    if (!w8_walk<RG, CW>(GX, gid, tokens, cx, ry)) return;
    const uint r0 = 64u * ry + 32u * (sg & 1u), t0 = TPG * cx + TPS * (sg >> 1u);
    if (r0 >= tokens || 32u * t0 >= HIDDEN) return;
    const uint astride = 2u * INTERMEDIATE;
    device int8_t* a = reinterpret_cast<device int8_t*>(const_cast<device uint*>(ffn_mid)) + ulong(r0) * astride;
    device int8_t* w0 = ffn_w8d_rows(ffn_w8d, layer_index, w8_lead) + ulong(32u * t0) * w8_lead;
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto al = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    tensor<device int8_t, dextents<int, 2>, tensor_inline> b0(w0, dextents<int, 2>{64, 32}, array<int, 2>{1, int(w8_lead)});
    auto c0 = prefill_w8a8_dest(op, al, b0);
    auto c1 = prefill_w8a8_dest(op, al, b0);
    auto c2 = prefill_w8a8_dest(op, al, b0);
    auto c3 = prefill_w8a8_dest(op, al, b0);
    for (ushort i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0; c1[i] = 0; c2[i] = 0; c3[i] = 0; }
    for (uint k = 0u; k < lead; k += 64u) {
        auto ak = tensor(a + k, dextents<int, 2>{64, 32}, array<int, 2>{1, int(astride)});
        al.load(ak);
        tensor<device int8_t, dextents<int, 2>, tensor_inline> bk0(w0 + k, dextents<int, 2>{64, 32}, array<int, 2>{1, int(w8_lead)});
        op.run(al, bk0, c0);
        tensor<device int8_t, dextents<int, 2>, tensor_inline> bk1(w0 + 32u * w8_lead + k, dextents<int, 2>{64, 32}, array<int, 2>{1, int(w8_lead)});
        op.run(al, bk1, c1);
        if constexpr (TPS > 2u) {
            tensor<device int8_t, dextents<int, 2>, tensor_inline> bk2(w0 + 64u * w8_lead + k, dextents<int, 2>{64, 32}, array<int, 2>{1, int(w8_lead)});
            op.run(al, bk2, c2);
            tensor<device int8_t, dextents<int, 2>, tensor_inline> bk3(w0 + 96u * w8_lead + k, dextents<int, 2>{64, 32}, array<int, 2>{1, int(w8_lead)});
            op.run(al, bk3, c3);
        }
    }
    device const half* table = reinterpret_cast<device const half*>(ffn_mid);
    const uint c0l = l32_c0(lane), rr = l32_r0(lane);
    auto store = [&](thread auto& c, uint t) {
        device const half* sd = ffn_w8d_scales(ffn_w8d, layer_index, w8_lead) + 32u * t;
        float s8[8];
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) s8[q] = float(sd[c0l + (q & 3u) + 16u * (q >> 2u)]) * (1.0f / 16384.0f);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint m = r0 + rr + 8u * g;
            if (m >= tokens) continue;
            const float tx = float(table[ulong(m) * INTERMEDIATE + INTERMEDIATE - 1u]);
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h)
                #pragma unroll
                for (uint e = 0u; e < 4u; ++e) {
                    const ushort idx = ushort(l32_elem(g) + e + 8u * h);
                    x_rows[ulong(m) * HIDDEN + 32u * t + c0l + e + 16u * h] += float(c[idx]) * s8[4u * h + e] * tx;
                }
        }
    };
    store(c0, t0);
    store(c1, t0 + 1u);
    if constexpr (TPS > 2u) { store(c2, t0 + 2u); store(c3, t0 + 3u); }
}

//! entry ffn_down_w8a8_prefill
//! The GPU's share of the split down projection at the accelerators' integer rate: the mid's int8 rows x the W8 down rows, the two scales once in the epilogue, added into the residual.
//! halo ffn_mid: after 32
// A threadgroup 64 prompt rows x 128 output channels, the column tiles fastest.
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_down_w8a8_prefill(device const uint* ffn_mid [[buffer(0)]],
                                  device const uint* down_w [[buffer(1)]],
                                  device float* x_rows [[buffer(2)]],
                                  constant uint& tokens [[buffer(3)]],
                                  constant uint& layer_index [[buffer(4)]],
                                  device const half* ffn_w8d [[buffer(5)]],
                                  constant uint& w8_lead [[buffer(6)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint3 gid [[threadgroup_position_in_grid]]) {
    (void)down_w;
    // A full 2,048-row chunk walks its row tiles in bands of eight.
    if (tokens >= 2048u)
        w8d_multi_tile<2u, 4u, 8u>(ffn_mid, x_rows, tokens, layer_index, ffn_w8d, w8_lead, tid, gid);
    else
        w8d_multi_tile<2u, 4u>(ffn_mid, x_rows, tokens, layer_index, ffn_w8d, w8_lead, tid, gid);
}

// The hybrid route: the integer tiles without the Neural Engine.

//! entry ffn_norm_a8_prefill
//! The FFN input's activation table (half rows) and its int8 rows, rotated in 128-value blocks, with the tokens' scales behind them (the hybrid route's W8A8 pair).
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_norm_a8_prefill(device const float4* x_rows [[buffer(0)]],
                                device const half* ffn_norm [[buffer(1)]],
                                device uint* quant_cache [[buffer(2)]],
                                constant uint& tokens [[buffer(3)]],
                                uint lidx [[thread_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float partials[NUM_SG];
    if(gid.x<tokens)prefill_norm_quant_row<false,true>(x_rows,ffn_norm,quant_cache,gid.x,tokens,lidx,partials);
}

//! entry ffn_gateup_a8_prefill
//! The hybrid route's FFN gate/up over the lead channels at the integer rate: ffn_gateup_w8a8_prefill on the FFN norm's int8 rows and token scales.
//! halo quant_cache: after 32
// It writes the prompt pass's mid plane (ffn_mid) and publishes no result.
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_gateup_a8_prefill(device const uint* quant_cache [[buffer(0)]],
                                  device const uint* ffn_gate_weight [[buffer(1)]],
                                  device const uint* ffn_up_weight [[buffer(2)]],
                                  device uint* ffn_mid [[buffer(3)]],
                                  constant uint& tokens [[buffer(4)]],
                                  constant uint& layer_index [[buffer(5)]],
                                  device const half* ffn_w8 [[buffer(6)]],
                                  constant uint& w8_lead [[buffer(7)]],
                                  device const half* lora_ffn_b [[buffer(8)]],
                                  device const half* lora_ffn_ax [[buffer(9)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint3 gid [[threadgroup_position_in_grid]]) {
    (void)ffn_gate_weight; (void)ffn_up_weight;
    device uint* table = const_cast<device uint*>(quant_cache);
    prefill_w8a8_pair<64u>(quant_cache, ffn_mid, tokens, layer_index, ane_lead_of(tokens), ffn_w8,
                           prefill_a8_scales(table, tokens), tid, gid, w8_lead,
                           LoraB{lora_ffn_b, lora_ffn_ax, LORA_FFN_RANKS},
                           LoraB{lora_ffn_b + INTERMEDIATE * LORA_RANK, lora_ffn_ax + LORA_RANK, LORA_FFN_RANKS});
}

//! entry ffn_gateup_tail_prefill
//! The hybrid route's FFN gate/up over the engine's channels (from ane_lead_of) on the half tiles; their SwiGLU into the mid table beside the lead's.
//! halo quant_cache: after 32
// In place on ffn_gateup_a8_prefill's mid plane: the whole table is its result.
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_gateup_tail_prefill(device const uint* quant_cache [[buffer(0)]],
                                    device const uint* ffn_gate_weight [[buffer(1)]],
                                    device const uint* ffn_up_weight [[buffer(2)]],
                                    device uint* ffn_mid [[buffer(3)]],
                                    constant uint& tokens [[buffer(4)]],
                                    constant uint& layer_index [[buffer(5)]],
                                    device const half* lora_ffn_b [[buffer(6)]],
                                    device const half* lora_ffn_ax [[buffer(7)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    LoraB lg{lora_ffn_b,lora_ffn_ax,LORA_FFN_RANKS},lu{lora_ffn_b+INTERMEDIATE*LORA_RANK,lora_ffn_ax+LORA_RANK,LORA_FFN_RANKS};
    prefill_gateup(tokens,quant_cache,ffn_gate_weight,ffn_up_weight,ffn_mid,layer_index,lg,lu,tid,gid,tables,
                   ane_lead_of(tokens),GATE_FMT,UP_FMT);
}

//! entry ffn_down_tail_prefill
//! The hybrid route's down over the engine's channels on the half tiles, with the Pi adapter's down over every channel, added into the residual.
//! halo ffn_mid: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void ffn_down_tail_prefill(device const uint* ffn_mid [[buffer(0)]],
                                  device const uint* down_w [[buffer(1)]],
                                  device float* x_rows [[buffer(2)]],
                                  constant uint& tokens [[buffer(3)]],
                                  constant uint& layer_index [[buffer(4)]],
                                  device const half* lora_down_b [[buffer(5)]],
                                  device const half* lora_down_ax [[buffer(6)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_project<INTERMEDIATE,true>(tokens,ffn_mid,down_w,DOWN_FMT,x_rows,HIDDEN,tid,gid,tables,INTERMEDIATE/256u,0u,
                                       LoraB{lora_down_b,lora_down_ax,LORA_RANK},ane_lead_of(tokens)/256u);
}

// The mixers on W8A8.
constant ulong MIXER_W8_ROW_BYTES = ulong(HIDDEN) * (CONV_DIM + 2u * GDN_VDIM);
constant uint MIXER_W8_SCALES = CONV_DIM + GDN_VDIM + HIDDEN;
constant ulong MIXER_W8_SLOT_HALVES = MIXER_W8_ROW_BYTES / 2u + MIXER_W8_SCALES;
constant ulong MIXER_ATT_Q = 0ul, MIXER_ATT_O = ulong(2u * Q_WIDTH) * HIDDEN;
constant uint MIXER_ATT_SQ = 0u, MIXER_ATT_SO = 2u * Q_WIDTH;
constant ulong MIXER_GDN_QKV = 0ul, MIXER_GDN_Z = ulong(CONV_DIM) * HIDDEN, MIXER_GDN_O = MIXER_GDN_Z + ulong(GDN_VDIM) * HIDDEN;
constant uint MIXER_GDN_SQKV = 0u, MIXER_GDN_SZ = CONV_DIM, MIXER_GDN_SO = CONV_DIM + GDN_VDIM;
inline device int8_t* mixer_w8_rows(device const half* mixer_w8, uint layer, ulong offset) {
    return reinterpret_cast<device int8_t*>(const_cast<device half*>(mixer_w8 + ulong(layer) * MIXER_W8_SLOT_HALVES)) + offset;
}
inline device half* mixer_w8_scales(device const half* mixer_w8, uint layer, uint offset) {
    return const_cast<device half*>(mixer_w8 + ulong(layer) * MIXER_W8_SLOT_HALVES + MIXER_W8_ROW_BYTES / 2u) + offset;
}
// The mixer output's int8 rows and scales.
inline device int8_t* prefill_out_a8_rows(device uint* quant_cache, uint tokens) {
    return reinterpret_cast<device int8_t*>(quant_cache) + ulong(tokens) * 2u * Q_WIDTH;
}
inline device half* prefill_out_a8_scales(device uint* quant_cache, uint tokens) {
    return reinterpret_cast<device half*>(prefill_out_a8_rows(quant_cache, tokens) + ulong(tokens + 32u) * Q_WIDTH);
}

template <uint K>
inline void prefill_a8_quant_row(device const half* table, device int8_t* a8, device half* tx, uint row, uint simd_group, uint lane,
                                 threadgroup float* peaks) {
    constexpr uint blocks = K / 128u / NUM_SG;
    float value[blocks][1][4];
    float peak = 0.0f;
    #pragma unroll
    for (uint block = 0u; block < blocks; ++block) {
        const uint k = (simd_group * blocks + block) * 128u + lane * 4u;
        const half4 x = *reinterpret_cast<device const half4*>(table + ulong(row) * K + k);
        for (uint e = 0u; e < 4u; ++e) value[block][0][e] = float(x[e]);
        ane_rotate_block<1>(value[block], lane);
        for (uint e = 0u; e < 4u; ++e) peak = max(peak, fabs(value[block][0][e]));
    }
    peak = simd_max(peak);
    if (lane == 0u) peaks[simd_group] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = 0.0f;
    for (uint group = 0u; group < NUM_SG; ++group) peak = max(peak, peaks[group]);
    const float scale = max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK, inverse = 1.0f / scale;
    device int8_t* out = a8 + ulong(row) * K;
    #pragma unroll
    for (uint block = 0u; block < blocks; ++block) {
        const uint k = (simd_group * blocks + block) * 128u + lane * 4u;
        char4 q;
        for (uint e = 0u; e < 4u; ++e)
            q[e] = char(clamp(rint(float(half(value[block][0][e] * inverse))), -ANE_INT8_PEAK, ANE_INT8_PEAK));
        *reinterpret_cast<device char4*>(out + k) = q;
    }
    if (simd_group == 0u && lane == 0u) tx[row] = half(scale * ANE_INT8_UNIT);
}

//! entry mixer_out_a8_prefill
//! The mixer output's rows rotated in 128-value blocks and quantized per token to int8 behind the output table, with the tokens' scales: the out projections' int8 operand (the mixers on W8A8).
// One threadgroup a row, a simdgroup six of its 48 blocks.
[[max_total_threads_per_threadgroup(256)]]
kernel void mixer_out_a8_prefill(device uint* quant_cache [[buffer(0)]],
                                 constant uint& tokens [[buffer(1)]],
                                 uint3 gid [[threadgroup_position_in_grid]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[NUM_SG];
    if (gid.x >= tokens) return;
    prefill_a8_quant_row<Q_WIDTH>(reinterpret_cast<device const half*>(quant_cache), prefill_out_a8_rows(quant_cache, tokens),
                                  prefill_out_a8_scales(quant_cache, tokens), gid.x, simd_group, lane, peaks);
}

//! entry attn_w8_prepare
//! An attention layer's q/gate and out rows rotated in 128-value blocks, as int8 under their row scales, once a load (the mixers on W8A8).
// One simdgroup a row, eight rows a threadgroup.
[[max_total_threads_per_threadgroup(256)]]
kernel void attn_w8_prepare(device const uint* q_w [[buffer(0)]],
                            device const uint* o_w [[buffer(1)]],
                            device half* mixer_w8 [[buffer(2)]],
                            constant uint& layer_index [[buffer(3)]],
                            uint3 gid [[threadgroup_position_in_grid]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x * NUM_SG + simd_group, m = gid.y;
    const uint N = m == 0u ? 2u * Q_WIDTH : HIDDEN, K = m == 0u ? HIDDEN : Q_WIDTH;
    if (row >= N) return;
    w8_stage_row(m == 0u ? QG_FMT : O_FMT, m == 0u ? q_w : o_w, N, K, row,
                 mixer_w8_rows(mixer_w8, layer_index, m == 0u ? MIXER_ATT_Q : MIXER_ATT_O) + ulong(row) * K,
                 mixer_w8_scales(mixer_w8, layer_index, m == 0u ? MIXER_ATT_SQ : MIXER_ATT_SO) + row, lane);
}

//! entry gdn_w8_prepare
//! A GDN layer's wqkv, z and out rows rotated in 128-value blocks, as int8 under their row scales, once a load (the mixers on W8A8).
// One simdgroup a row, eight rows a threadgroup.
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_w8_prepare(device const uint* wqkv_w [[buffer(0)]],
                           device const uint* z_w [[buffer(1)]],
                           device const uint* o_w [[buffer(2)]],
                           device half* mixer_w8 [[buffer(3)]],
                           constant uint& layer_index [[buffer(4)]],
                           uint3 gid [[threadgroup_position_in_grid]],
                           uint simd_group [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x * NUM_SG + simd_group, m = gid.y;
    const uint N = m == 0u ? CONV_DIM : m == 1u ? GDN_VDIM : HIDDEN, K = m == 2u ? GDN_VDIM : HIDDEN;
    if (row >= N) return;
    const uint fmt = m == 0u ? WQKV_FMT : m == 1u ? Z_FMT : SSMO_FMT;
    device const uint* weight = m == 0u ? wqkv_w : m == 1u ? z_w : o_w;
    const ulong rows = m == 0u ? MIXER_GDN_QKV : m == 1u ? MIXER_GDN_Z : MIXER_GDN_O;
    const uint scales = m == 0u ? MIXER_GDN_SQKV : m == 1u ? MIXER_GDN_SZ : MIXER_GDN_SO;
    w8_stage_row(fmt, weight, N, K, row, mixer_w8_rows(mixer_w8, layer_index, rows) + ulong(row) * K,
                 mixer_w8_scales(mixer_w8, layer_index, scales) + row, lane);
}

// The W8A8 projection tile (the down's two-tile form).
template <uint K, uint N, bool ADD, typename OT>
inline void prefill_w8m_tile(device int8_t* a8, device const half* tx, device int8_t* w, device const half* s, device OT* out,
                             uint tokens, uint tid, uint3 gid, uint a_rows = ~0u, uint w_tiles = ~0u, LoraB lb = lora_none()) {
    const uint sg = tid >> 5u, lane = tid & 31u;
    const uint r0 = 64u * gid.y + 32u * (sg & 1u), t0 = 4u * gid.x + 2u * (sg >> 1u);
    if (r0 >= tokens || 32u * t0 >= N) return;
    device int8_t* a = a8 + ulong(r0 & a_rows) * K;
    device int8_t* w0 = w + ulong(32u * (t0 & w_tiles)) * K;
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto al = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int>();
    tensor<device int8_t, dextents<int, 2>, tensor_inline> b0(w0, dextents<int, 2>{64, 32}, array<int, 2>{1, int(K)});
    auto c0 = prefill_w8a8_dest(op, al, b0);
    auto c1 = prefill_w8a8_dest(op, al, b0);
    for (ushort i = 0; i < c0.get_capacity(); ++i) { c0[i] = 0; c1[i] = 0; }
    for (uint k = 0u; k < K; k += 64u) {
        auto ak = tensor(a + k, dextents<int, 2>{64, 32}, array<int, 2>{1, int(K)});
        al.load(ak);
        tensor<device int8_t, dextents<int, 2>, tensor_inline> bk0(w0 + k, dextents<int, 2>{64, 32}, array<int, 2>{1, int(K)});
        tensor<device int8_t, dextents<int, 2>, tensor_inline> bk1(w0 + ulong(32u) * K + k, dextents<int, 2>{64, 32}, array<int, 2>{1, int(K)});
        op.run(al, bk0, c0);
        op.run(al, bk1, c1);
    }
    const uint c0l = l32_c0(lane), rr = l32_r0(lane);
    auto store = [&](thread auto& c, uint t) {
        float s8[8];
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) s8[q] = float(s[32u * t + c0l + (q & 3u) + 16u * (q >> 2u)]) * (1.0f / 16384.0f);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint m = r0 + rr + 8u * g;
            if (m >= tokens) continue;
            const float txm = float(tx[m]);
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                float4 v;
                #pragma unroll
                for (uint e = 0u; e < 4u; ++e) v[e] = float(c[ushort(l32_elem(g) + e + 8u * h)]) * s8[4u * h + e] * txm;
                if (lb.on()) v += lb.at4(m, 32u * t + c0l + 16u * h);
                device vec<OT, 4>* y = reinterpret_cast<device vec<OT, 4>*>(out + ulong(m) * N + 32u * t + c0l + 16u * h);
                if (ADD) *y += vec<OT, 4>(v); else *y = vec<OT, 4>(v);
            }
        }
    };
    store(c0, t0);
    store(c1, t0 + 1u);
}

// The five projections (k and v stay on the half tile).
//! entry attn_q_w8a8_prefill
//! The attention Q/gate projection at the accelerators' integer rate: the norm's int8 rows x the W8 q/gate rows, the two scales once in the epilogue, halves out (the mixers on W8A8).
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_q_w8a8_prefill(device const uint* quant_cache [[buffer(0)]],
                                device const uint* q_w [[buffer(1)]],
                                device half* q_cur [[buffer(2)]],
                                constant uint& tokens [[buffer(3)]],
                                constant uint& layer_index [[buffer(4)]],
                                device const half* mixer_w8 [[buffer(5)]],
                                device const half* lora_qkv_b [[buffer(6)]],
                                device const half* lora_qkv_ax [[buffer(7)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint3 gid [[threadgroup_position_in_grid]]) {
    (void)q_w;
    device uint* qc = const_cast<device uint*>(quant_cache);
    prefill_w8m_tile<HIDDEN, 2u * Q_WIDTH, false, half>(prefill_a8_rows(qc, tokens), prefill_a8_scales(qc, tokens),
        mixer_w8_rows(mixer_w8, layer_index, MIXER_ATT_Q), mixer_w8_scales(mixer_w8, layer_index, MIXER_ATT_SQ), q_cur, tokens, tid, gid,
        ~0u, ~0u, LoraB{lora_qkv_b, lora_qkv_ax, LORA_QKV_RANKS});
}

//! entry attn_out_w8a8_prefill
//! The attention output projection and residual at the accelerators' integer rate: the output's int8 rows x the W8 out rows, added into the residual (the mixers on W8A8).
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void attn_out_w8a8_prefill(device const uint* quant_cache [[buffer(0)]],
                                  device const uint* o_w [[buffer(1)]],
                                  device float* x_rows [[buffer(2)]],
                                  constant uint& tokens [[buffer(3)]],
                                  constant uint& layer_index [[buffer(4)]],
                                  device const half* mixer_w8 [[buffer(5)]],
                                  device const half* lora_out_b [[buffer(6)]],
                                  device const half* lora_out_ax [[buffer(7)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint3 gid [[threadgroup_position_in_grid]]) {
    (void)o_w;
    device uint* qc = const_cast<device uint*>(quant_cache);
    prefill_w8m_tile<Q_WIDTH, HIDDEN, true, float>(prefill_out_a8_rows(qc, tokens), prefill_out_a8_scales(qc, tokens),
        mixer_w8_rows(mixer_w8, layer_index, MIXER_ATT_O), mixer_w8_scales(mixer_w8, layer_index, MIXER_ATT_SO), x_rows, tokens, tid, gid,
        ~0u, ~0u, LoraB{lora_out_b, lora_out_ax, LORA_RANK});
}

//! entry gdn_qkv_w8a8_prefill
//! The gated-delta convolution input projection at the accelerators' integer rate (the mixers on W8A8).
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_qkv_w8a8_prefill(device const uint* quant_cache [[buffer(0)]],
                                 device const uint* wqkv_w [[buffer(1)]],
                                 device half* qkv_cur [[buffer(2)]],
                                 constant uint& tokens [[buffer(3)]],
                                 constant uint& layer_index [[buffer(4)]],
                                 device const half* mixer_w8 [[buffer(5)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]]) {
    (void)wqkv_w;
    device uint* qc = const_cast<device uint*>(quant_cache);
    prefill_w8m_tile<HIDDEN, CONV_DIM, false, half>(prefill_a8_rows(qc, tokens), prefill_a8_scales(qc, tokens),
        mixer_w8_rows(mixer_w8, layer_index, MIXER_GDN_QKV), mixer_w8_scales(mixer_w8, layer_index, MIXER_GDN_SQKV), qkv_cur, tokens, tid, gid);
}

//! entry gdn_z_w8a8_prefill
//! The gated-delta z projection at the accelerators' integer rate (the mixers on W8A8).
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_z_w8a8_prefill(device const uint* quant_cache [[buffer(0)]],
                               device const uint* z_w [[buffer(1)]],
                               device half* z_cur [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               constant uint& layer_index [[buffer(4)]],
                               device const half* mixer_w8 [[buffer(5)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    (void)z_w;
    device uint* qc = const_cast<device uint*>(quant_cache);
    prefill_w8m_tile<HIDDEN, GDN_VDIM, false, half>(prefill_a8_rows(qc, tokens), prefill_a8_scales(qc, tokens),
        mixer_w8_rows(mixer_w8, layer_index, MIXER_GDN_Z), mixer_w8_scales(mixer_w8, layer_index, MIXER_GDN_SZ), z_cur, tokens, tid, gid);
}

//! entry gdn_out_w8a8_prefill
//! The gated-delta output projection and residual at the accelerators' integer rate (the mixers on W8A8).
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_out_w8a8_prefill(device const uint* quant_cache [[buffer(0)]],
                                 device const uint* o_w [[buffer(1)]],
                                 device float* x_rows [[buffer(2)]],
                                 constant uint& tokens [[buffer(3)]],
                                 constant uint& layer_index [[buffer(4)]],
                                 device const half* mixer_w8 [[buffer(5)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint3 gid [[threadgroup_position_in_grid]]) {
    (void)o_w;
    device uint* qc = const_cast<device uint*>(quant_cache);
    prefill_w8m_tile<GDN_VDIM, HIDDEN, true, float>(prefill_out_a8_rows(qc, tokens), prefill_out_a8_scales(qc, tokens),
        mixer_w8_rows(mixer_w8, layer_index, MIXER_GDN_O), mixer_w8_scales(mixer_w8, layer_index, MIXER_GDN_SO), x_rows, tokens, tid, gid);
}

// One prompt row rotated in 128-value blocks and scaled to int8's peak into ane_rotated.
static inline half ane_rotate_row(device const uint* quant_cache, device half* ane_rotated, uint row,
                                  threadgroup float* peaks, uint simd_group, uint lane) {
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
    peak = simd_max(peak);
    if (lane == 0u) peaks[simd_group] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    peak = 0.0f;
    for (uint group = 0u; group < NUM_SG; ++group) peak = max(peak, peaks[group]);
    const float scale = max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK, inverse = 1.0f / scale;
    for (uint block = 0u; block < blocks; ++block) {
        const uint k = (simd_group * blocks + block) * 128u + lane * 4u;
        for (uint e = 0u; e < 4u; ++e) ane_rotated[ulong(row) * HIDDEN + k + e] = half(value[block][0][e] * inverse);
    }
    return half(scale * ANE_INT8_UNIT);
}

//! entry ane_rotate_prefill
//! The FFN input rows rotated in 128-value blocks and scaled to int8's peak, token-major, with each token's scale.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_rotate_prefill(device const uint* quant_cache [[buffer(0)]],
                               device half* ane_rotated [[buffer(1)]],
                               device half* ane_tx [[buffer(2)]],
                               constant uint& tokens [[buffer(3)]],
                               uint3 gid [[threadgroup_position_in_grid]],
                               uint simd_group [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[NUM_SG];
    const uint row = gid.x;
    if (row >= tokens) return;
    const half scale = ane_rotate_row(quant_cache, ane_rotated, row, peaks, simd_group, lane);
    if (simd_group == 0u && lane == 0u) ane_tx[row] = scale;
}

//! entry ane_rotate_halves_prefill
//! ane_rotate_prefill for a 2,048-row sub-request's two engine evaluations: the token scales from ANE_HALF_ROWS on the twin module's tx line too.
// Every row's scale stays on ane_tx, which the GPU's W8A8 pair and the join read.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_rotate_halves_prefill(device const uint* quant_cache [[buffer(0)]],
                                      device half* ane_rotated [[buffer(1)]],
                                      device half* ane_tx [[buffer(2)]],
                                      device half* ane_hi_tx [[buffer(3)]],
                                      constant uint& tokens [[buffer(4)]],
                                      uint3 gid [[threadgroup_position_in_grid]],
                                      uint simd_group [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float peaks[NUM_SG];
    const uint row = gid.x;
    if (row >= tokens) return;
    const half scale = ane_rotate_row(quant_cache, ane_rotated, row, peaks, simd_group, lane);
    if (simd_group == 0u && lane == 0u) {
        ane_tx[row] = scale;
        if (row >= ANE_HALF_ROWS) ane_hi_tx[row - ANE_HALF_ROWS] = scale;
    }
}

static inline void ane_pack_tile(device const half* ane_rotated, device char* ane_x0, device char* ane_x1,
                                 device uint* quant_cache, uint tokens, uint pitch, uint row, uint column, uint channel,
                                 uint x, uint y, threadgroup half (*staged)[33]) {
    for (uint j = y; j < 32u; j += 8u)
        staged[j][x] = row + j < tokens ? ane_rotated[ulong(row + j) * HIDDEN + channel + x] : half(0.0h);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device char* packed = channel < ANE_SEGMENT ? ane_x0 : ane_x1;
    const uint local = channel % ANE_SEGMENT;
    for (uint j = y; j < 32u; j += 8u)
        packed[ulong(local + j) * pitch + column + x] =
            char(clamp(rint(float(staged[x][j])), -ANE_INT8_PEAK, ANE_INT8_PEAK));
    device int8_t* a8 = prefill_a8_rows(quant_cache, tokens);
    for (uint j = y; j < 32u; j += 8u)
        if (row + j < tokens)
            a8[ulong(row + j) * HIDDEN + channel + x] = char(clamp(rint(float(staged[j][x])), -ANE_INT8_PEAK, ANE_INT8_PEAK));
}

//! entry ane_pack_prefill
//! The rotated rows as the Neural Engine's channel-major int8 inputs, in 32 x 32 tiles of rows by channels, and as the GPU pair's row-major int8 rows (W8A8).
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_pack_prefill(device const half* ane_rotated [[buffer(0)]],
                             device char* ane_x0 [[buffer(1)]],
                             device char* ane_x1 [[buffer(2)]],
                             constant uint& tokens [[buffer(3)]],
                             constant uint& ane_x_pitch [[buffer(4)]],
                             device uint* quant_cache [[buffer(5)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint3 tile [[threadgroup_position_in_grid]]) {
    threadgroup half staged[32][33];
    const uint row = tile.x * 32u;
    ane_pack_tile(ane_rotated, ane_x0, ane_x1, quant_cache, tokens, ane_x_pitch, row, row, tile.y * 32u, tid & 31u,
                  tid >> 5u, staged);
}

//! entry ane_pack_halves_prefill
//! ane_pack_prefill for a 2,048-row sub-request's two engine evaluations: rows from ANE_HALF_ROWS on the twin module's x lines.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_pack_halves_prefill(device const half* ane_rotated [[buffer(0)]],
                                    device char* ane_x0 [[buffer(1)]],
                                    device char* ane_x1 [[buffer(2)]],
                                    device char* ane_hi_x0 [[buffer(3)]],
                                    device char* ane_hi_x1 [[buffer(4)]],
                                    constant uint& tokens [[buffer(5)]],
                                    constant uint& ane_x_pitch [[buffer(6)]],
                                    constant uint& ane_hi_x_pitch [[buffer(7)]],
                                    device uint* quant_cache [[buffer(8)]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint3 tile [[threadgroup_position_in_grid]]) {
    threadgroup half staged[32][33];
    const uint row = tile.x * 32u;  // ANE_HALF_ROWS is a multiple of the tile's 32 rows
    if (row < ANE_HALF_ROWS)
        ane_pack_tile(ane_rotated, ane_x0, ane_x1, quant_cache, tokens, ane_x_pitch, row, row, tile.y * 32u,
                      tid & 31u, tid >> 5u, staged);
    else
        ane_pack_tile(ane_rotated, ane_hi_x0, ane_hi_x1, quant_cache, tokens, ane_hi_x_pitch, row, row - ANE_HALF_ROWS,
                      tile.y * 32u, tid & 31u, tid >> 5u, staged);
}

//! entry ane_gateup_scale_prepare
//! Gate's and up's Neural Engine rows: each row's peak over its rotated 128-value blocks, as its int8 scale.
// One simdgroup a row, eight rows a threadgroup; grid y 0 gate, 1 up.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_gateup_scale_prepare(device const uint* ffn_gate_weight [[buffer(0)]],
                                     device const uint* ffn_up_weight [[buffer(1)]],
                                     device half* ane_row_scales [[buffer(2)]],
                                     constant uint& layer_index [[buffer(3)]],
                                     constant uint& ane_scale_lead [[buffer(4)]],
                                     uint3 gid [[threadgroup_position_in_grid]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x * NUM_SG + simd_group, up = gid.y;
    if (ane_scale_lead + row >= INTERMEDIATE) return;
    const uint fmt = up ? UP_FMT : GATE_FMT;
    device const uint* weight = up ? ffn_up_weight : ffn_gate_weight;
    float peak = 0.0f;
    for (uint block = 0u; block < HIDDEN / 128u; ++block) {
        float value[1][4];
        ane_weight_values(fmt, weight, INTERMEDIATE, HIDDEN, ane_scale_lead + row, block * 128u + lane * 4u, value[0]);
        ane_rotate_block<1>(value, lane);
        for (uint e = 0u; e < 4u; ++e) peak = max(peak, fabs(value[0][e]));
    }
    peak = simd_max(peak);
    if (lane == 0u)
        ane_row_scales[ane_scale_row(layer_index, ane_scale_lead, up) + row] =
            half(max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK * ANE_INT8_UNIT);
}

//! entry ane_gateup_weights_prefill
//! Gate's and up's Neural Engine rows rotated in 128-value blocks, as int8 under their row scales, in 2,560-input segments.
//! alternate by layer: ane_wg0, ane_wg1, ane_wu0, ane_wu1, ane_sg, ane_su
// A simdgroup takes a row's 512-input step, a lane its inputs 8 lane + e and 256 + 8 lane + e.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_gateup_weights_prefill(device const uint* ffn_gate_weight [[buffer(0)]],
                                       device const uint* ffn_up_weight [[buffer(1)]],
                                       device const half* ane_row_scales [[buffer(2)]],
                                       device half* ane_sg [[buffer(3)]],
                                       device half* ane_su [[buffer(4)]],
                                       device char* ane_wg0 [[buffer(5)]],
                                       device char* ane_wg1 [[buffer(6)]],
                                       device char* ane_wu0 [[buffer(7)]],
                                       device char* ane_wu1 [[buffer(8)]],
                                       constant uint& layer_index [[buffer(9)]],
                                       constant uint& tokens [[buffer(10)]],
                                       constant uint& ane_w_pitch [[buffer(11)]],
                                       constant uint& ane_scale_pitch [[buffer(12)]],
                                       constant uint& ane_scale_lead [[buffer(13)]],
                                       uint3 gid [[threadgroup_position_in_grid]],
                                       uint simd_group [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    const uint ane_lead = ane_lead_of(tokens);
    const uint row = gid.x * NUM_SG + simd_group, input = gid.y * 512u + lane * 8u, up = gid.z;
    if (ane_lead + row >= INTERMEDIATE) return;  // the grid covers the largest share's rows
    const uint fmt = up ? UP_FMT : GATE_FMT;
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
    const half scale = ane_row_scales[ane_scale_row(layer_index, ane_scale_lead, up) + (ane_lead - ane_scale_lead) + row];
    if (gid.y == 0u && lane == 0u) (up ? ane_su : ane_sg)[row * (ane_scale_pitch / 2u)] = scale;
    const float norm = rsqrt(128.0f), inverse = ANE_INT8_UNIT / float(scale);
    const uint bits = ANE_SIGN_BITS[(lane % 16u) / 4u] >> (lane % 4u * 8u);
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        const uint k = input + h * 256u;
        device char* output = up ? (k < ANE_SEGMENT ? ane_wu0 : ane_wu1) : (k < ANE_SEGMENT ? ane_wg0 : ane_wg1);
        *reinterpret_cast<device uint2*>(output + ulong(row) * ane_w_pitch + k % ANE_SEGMENT) =
            uint2(ane_weight_bytes(value[h][0], bits, norm, inverse), ane_weight_bytes(value[h][1], bits >> 4u, norm, inverse));
    }
}

//! entry ane_down_scale_prepare
//! Down's rows over the Neural Engine's inputs: each row's peak over its rotated 512-value blocks, as its int8 scale, for the large share and the small.
// Run once a load by the model's preparation, into the layer's rows of the scale table.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_down_scale_prepare(device const uint* down_w [[buffer(0)]],
                                   device half* ane_row_scales [[buffer(1)]],
                                   constant uint& layer_index [[buffer(2)]],
                                   constant uint& ane_scale_lead [[buffer(3)]],
                                   constant uint& ane_small_lead [[buffer(4)]],
                                   uint3 gid [[threadgroup_position_in_grid]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
    const uint row = gid.x * NUM_SG + simd_group, fmt = DOWN_FMT;
    float peak = 0.0f, peak_small = 0.0f;
    for (uint block = ane_scale_lead; block < INTERMEDIATE; block += 512u) {
        float value[4][4];
        for (uint k = 0u; k < 4u; ++k)
            ane_weight_values(fmt, down_w, HIDDEN, INTERMEDIATE, row, block + k * 128u + lane * 4u, value[k]);
        ane_rotate_block<4>(value, lane);
        for (uint k = 0u; k < 4u; ++k)
            for (uint e = 0u; e < 4u; ++e) {
                peak = max(peak, fabs(value[k][e]));
                if (block >= ane_small_lead) peak_small = max(peak_small, fabs(value[k][e]));
            }
    }
    peak = simd_max(peak);
    peak_small = simd_max(peak_small);
    if (lane == 0u) {
        ane_row_scales[ane_scale_row(layer_index, ane_scale_lead, 2u) + row] =
            half(max(peak, ANE_PEAK_FLOOR) / ANE_INT8_PEAK * ANE_INT8_UNIT);
        ane_row_scales[ane_scale_row(layer_index, ane_scale_lead, 3u) + row] =
            half(max(peak_small, ANE_PEAK_FLOOR) / ANE_INT8_PEAK * ANE_INT8_UNIT);
    }
}

//! entry ane_down_weights_prefill
//! Down's rows over the Neural Engine's inputs rotated in 512-value blocks, as int8 under their row scales, in segments of the lines' width.
//! alternate by layer: ane_wd0, ane_wd1, ane_wd2, ane_sd
// A simdgroup takes a row's 512-value block, a lane its values 8 lane + e and 256 + 8 lane + e.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_down_weights_prefill(device const uint* down_w [[buffer(0)]],
                                     device const half* ane_row_scales [[buffer(1)]],
                                     device half* ane_sd [[buffer(2)]],
                                     device char* ane_wd0 [[buffer(3)]],
                                     device char* ane_wd1 [[buffer(4)]],
                                     device char* ane_wd2 [[buffer(5)]],
                                     constant uint& layer_index [[buffer(6)]],
                                     constant uint& tokens [[buffer(7)]],
                                     constant uint& ane_wd0_pitch [[buffer(8)]],
                                     constant uint& ane_wd1_pitch [[buffer(9)]],
                                     constant uint& ane_wd2_pitch [[buffer(10)]],
                                     constant uint& ane_scale_pitch [[buffer(11)]],
                                     constant uint& ane_scale_lead [[buffer(12)]],
                                     uint3 gid [[threadgroup_position_in_grid]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint ane_lead = ane_lead_of(tokens);
    const uint row = gid.x * NUM_SG + simd_group, input = gid.y * 512u + lane * 8u;
    if (ane_lead + input >= INTERMEDIATE) return;  // the grid covers the largest share's inputs
    // The share's down scale: part 2 at the large share (the table's first lead), part 3 at the small.
    const uint part = ane_lead == ane_scale_lead ? 2u : 3u;
    const half scale = ane_row_scales[ane_scale_row(layer_index, ane_scale_lead, part) + row];
    if (gid.y == 0u && lane == 0u) ane_sd[row * (ane_scale_pitch / 2u)] = scale;
    const float norm = rsqrt(512.0f), inverse = ANE_INT8_UNIT / float(scale);
    uint2 bytes[2];
    ane_down_block_bytes(DOWN_FMT, down_w, row, ane_lead + gid.y * 512u, lane, norm, inverse, bytes);
    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
        // The down's segments take the large share's width each: the lines' pitch.
        const uint k = input + h * 256u, segment = min(k / ane_wd0_pitch, 2u), local = k - segment * ane_wd0_pitch;
        device char* output = segment == 0u ? ane_wd0 : segment == 1u ? ane_wd1 : ane_wd2;
        const uint pitch = segment == 0u ? ane_wd0_pitch : segment == 1u ? ane_wd1_pitch : ane_wd2_pitch;
        *reinterpret_cast<device uint2*>(output + ulong(row) * pitch + local) = bytes[h];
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
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]],
                                   uint3 tiles [[threadgroups_per_grid]]) {
    threadgroup float red[8u * 16u * 32u];
    for (uint i = gid.y * 256u + tid; i < HIDDEN * LORA_RANK / 4u; i += tiles.y * 256u)
        reinterpret_cast<device half4*>(lora_down_held)[i] = reinterpret_cast<device const half4*>(lora_down_b)[i];
    const uint row0 = 16u * gid.y;
    if (row0 >= tokens) return;
    lora_ax_sums<INTERMEDIATE, 16u, 32u>(reinterpret_cast<device const half*>(ffn_mid), lora_down_a, 0u, row0, 0u,
                                         ane_lead_of(tokens) / 8u, tid, red);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = tid; o < 16u * 32u; o += 256u) {
        float sum = red[o];
        for (uint g = 1u; g < 8u; ++g) sum += red[g * 16u * 32u + o];
        if (row0 + o / 32u < tokens) lora_down_part[(row0 + o / 32u) * LORA_RANK + o % 32u] = sum;
    }
}

//! entry ane_lora_weights_prefill
//! The Pi adapter's lines of the Neural Engine's channels: B's rows of gate and up, and down's A columns.
//! alternate by layer: ane_lb
// The engine's channels are the last of the layer's (from the sub-request's lead).
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_lora_weights_prefill(device const half* lora_ffn_b [[buffer(0)]],
                                     device const half* lora_down_a [[buffer(1)]],
                                     device half* ane_lb [[buffer(2)]],
                                     constant uint& layer_index [[buffer(3)]],
                                     constant uint& tokens [[buffer(4)]],
                                     constant uint& ane_lb_pitch [[buffer(5)]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint3 gid [[threadgroup_position_in_grid]]) {
    const uint lead = ane_lead_of(tokens), channel = 8u * gid.x + tid / 32u, r = tid % 32u;
    if (lead + channel >= INTERMEDIATE) return;
    const uint pitch = ane_lb_pitch / 2u;
    ane_lb[channel * pitch + r] = lora_ffn_b[(lead + channel) * LORA_RANK + r];
    ane_lb[(ANE_CHANNELS_LARGE + channel) * pitch + r] = lora_ffn_b[(INTERMEDIATE + lead + channel) * LORA_RANK + r];
    ane_lb[(2u * ANE_CHANNELS_LARGE + channel) * pitch + r] = lora_down_a[r * INTERMEDIATE + lead + channel];
}

// The engine's A x rows of 32 tokens from `row` (the line's column `column`).
static inline void ane_ax_tile(device const half* lora_ffn_ax, device half* ane_ax, uint tokens, uint pitch, uint row,
                               uint column, uint tid, threadgroup half (*staged)[65]) {
    const uint x = tid % 32u, y = tid / 32u;
    for (uint j = y; j < 32u; j += 8u) {
        staged[j][x] = row + j < tokens ? lora_ffn_ax[(row + j) * LORA_FFN_RANKS + x] : half(0.0f);
        staged[j][x + 32u] = row + j < tokens ? lora_ffn_ax[(row + j) * LORA_FFN_RANKS + 32u + x] : half(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = y; k < 64u; k += 8u) ane_ax[ulong(k) * (pitch / 2u) + column + x] = staged[x][k];
}

//! entry ane_lora_ax_prefill
//! The Pi adapter's A x of the FFN input, gate's and up's, as the Neural Engine's rank-major rows.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_lora_ax_prefill(device const half* lora_ffn_ax [[buffer(0)]],
                                device half* ane_ax [[buffer(1)]],
                                constant uint& tokens [[buffer(2)]],
                                constant uint& ane_ax_pitch [[buffer(3)]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint3 tile [[threadgroup_position_in_grid]]) {
    threadgroup half staged[32][65];
    ane_ax_tile(lora_ffn_ax, ane_ax, tokens, ane_ax_pitch, 32u * tile.x, 32u * tile.x, tid, staged);
}

//! entry ane_lora_ax_halves_prefill
//! ane_lora_ax_prefill for a 2,048-row sub-request's two engine evaluations: rows from ANE_HALF_ROWS on the twin module's line.
[[max_total_threads_per_threadgroup(256)]]
kernel void ane_lora_ax_halves_prefill(device const half* lora_ffn_ax [[buffer(0)]],
                                       device half* ane_ax [[buffer(1)]],
                                       device half* ane_hi_ax [[buffer(2)]],
                                       constant uint& tokens [[buffer(3)]],
                                       constant uint& ane_ax_pitch [[buffer(4)]],
                                       constant uint& ane_hi_ax_pitch [[buffer(5)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint3 tile [[threadgroup_position_in_grid]]) {
    threadgroup half staged[32][65];
    const uint row = 32u * tile.x;  // ANE_HALF_ROWS is a multiple of the tile's 32 rows
    if (row < ANE_HALF_ROWS) ane_ax_tile(lora_ffn_ax, ane_ax, tokens, ane_ax_pitch, row, row, tid, staged);
    else ane_ax_tile(lora_ffn_ax, ane_hi_ax, tokens, ane_hi_ax_pitch, row, row - ANE_HALF_ROWS, tid, staged);
}

static inline void ane_join_tile(device float* x_rows, device const half* ane_partial, device const half* ane_tx,
                                 uint tokens, uint pitch, uint row, uint column, uint channel, uint x, uint y,
                                 threadgroup float (*staged)[33], threadgroup float* scale,
                                 device const float* lora_down_part, device const half* lora_down_held, device const float* lora_on,
                                 threadgroup half (*axs)[33], threadgroup half (*bs)[33]) {
    const uint token = column + x;
    const uint stride = pitch / 2u;
    for (uint j = y; j < 32u; j += 8u) staged[j][x] = float(ane_partial[ulong(channel + j) * stride + token]);
    if (y == 0u) scale[x] = float(ane_partial[ulong(HIDDEN) * stride + token]) * float(ane_tx[token]);
    for (uint j = y; j < 32u; j += 8u) {
        const float engine = float(ane_tx[column + j]) * float(ane_partial[ulong(HIDDEN + 1u + x) * stride + column + j]);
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

//! entry ffn_down_ane_join_prefill
//! The Neural Engine's partial down projection under its tokens' scales, and the Pi adapter's down, added into the residual.
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_down_ane_join_prefill(device float* x_rows [[buffer(0)]],
                                      device const half* ane_partial [[buffer(1)]],
                                      device const half* ane_tx [[buffer(2)]],
                                      constant uint& tokens [[buffer(3)]],
                                      constant uint& ane_partial_pitch [[buffer(4)]],
                                      device const float* lora_down_part [[buffer(5)]],
                                      device const half* lora_down_held [[buffer(6)]],
                                      device const float* lora_on [[buffer(7)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint3 tile [[threadgroup_position_in_grid]]) {
    threadgroup float staged[32][33];
    threadgroup float scale[32];
    threadgroup half axs[32][33], bs[32][33];
    const uint row = tile.x * 32u;
    ane_join_tile(x_rows, ane_partial, ane_tx, tokens, ane_partial_pitch, row, row, tile.y * 32u, tid & 31u, tid >> 5u,
                  staged, scale, lora_down_part, lora_down_held, lora_on, axs, bs);
}

//! entry ffn_down_ane_join_halves_prefill
//! ffn_down_ane_join_prefill for a 2,048-row sub-request's two engine evaluations: rows from ANE_HALF_ROWS from the twin module's partial.
[[max_total_threads_per_threadgroup(256)]]
kernel void ffn_down_ane_join_halves_prefill(device float* x_rows [[buffer(0)]],
                                             device const half* ane_partial [[buffer(1)]],
                                             device const half* ane_tx [[buffer(2)]],
                                             device const half* ane_hi_partial [[buffer(3)]],
                                             constant uint& tokens [[buffer(4)]],
                                             constant uint& ane_partial_pitch [[buffer(5)]],
                                             constant uint& ane_hi_partial_pitch [[buffer(6)]],
                                             device const float* lora_down_part [[buffer(7)]],
                                             device const half* lora_down_held [[buffer(8)]],
                                             device const float* lora_on [[buffer(9)]],
                                             uint tid [[thread_index_in_threadgroup]],
                                             uint3 tile [[threadgroup_position_in_grid]]) {
    threadgroup float staged[32][33];
    threadgroup float scale[32];
    threadgroup half axs[32][33], bs[32][33];
    const uint row = tile.x * 32u;
    if (row < ANE_HALF_ROWS)
        ane_join_tile(x_rows, ane_partial, ane_tx, tokens, ane_partial_pitch, row, row, tile.y * 32u, tid & 31u,
                      tid >> 5u, staged, scale, lora_down_part, lora_down_held, lora_on, axs, bs);
    else
        ane_join_tile(x_rows, ane_hi_partial, ane_tx + ANE_HALF_ROWS, tokens, ane_hi_partial_pitch, row, row - ANE_HALF_ROWS,
                      tile.y * 32u, tid & 31u, tid >> 5u, staged, scale, lora_down_part, lora_down_held, lora_on, axs, bs);
}

//! entry embedding_prefill
//! Decode every prompt token into a row of the residual plane.
[[max_total_threads_per_threadgroup(256)]]
kernel void embedding_prefill(device const uint* all_ids [[buffer(0)]],
                              device const uint* embd_q [[buffer(1)]],
                              device float4* x_rows [[buffer(2)]],
                              constant uint& request_prompt_offset [[buffer(3)]],
                              constant uint& tokens [[buffer(4)]],
                              constant uint& request_last_prompt_position [[buffer(5)]],
                              device uint* seq_tok [[buffer(6)]],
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
    // Every GDN layer's scan has replayed the pending rows (gdn.metalh): the base alone is live.
    if (lidx==0u) { pos[0]=request_last_prompt_position; mtp_slot[1]=0u; }
}

// The prompt's draft context on the accelerator tile.

//! entry dspine_fc_prefill_mma
//! Project each prompt row's five captured target features into the draft hidden width.
//! halo dspine_features: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void dspine_fc_prefill_mma(device const uint* dspine_features [[buffer(0)]],
                                  device const uint* dspine_fc [[buffer(1)]],
                                  device float* dspine_context_hidden [[buffer(2)]],
                                  constant uint& tokens [[buffer(3)]],
                                  constant uint& request_last_prompt_position [[buffer(4)]],
                                  constant uint& request_run_last_prompt_position [[buffer(5)]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_project<DSPINE_FEATURES,false>(tokens,dspine_features,dspine_fc,FMT_Q4K_AL,dspine_context_hidden,HIDDEN,tid,gid,
        tables,DSPINE_FEATURES/256u,dspine_prompt_first(tokens,request_last_prompt_position,request_run_last_prompt_position));
}

//! entry dspine_context_norm_prefill
//! Apply the drafter's encoder norm to each prompt row's context, into the context projections' activation table.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_context_norm_prefill(device const float4* dspine_context_hidden [[buffer(0)]],
                                        device const float* dspine_enc_output_norm [[buffer(1)]],
                                        device uint* quant_cache [[buffer(2)]],
                                        constant uint& tokens [[buffer(3)]],
                                        constant uint& request_last_prompt_position [[buffer(4)]],
                                        constant uint& request_run_last_prompt_position [[buffer(5)]],
                                        uint lidx [[thread_index_in_threadgroup]],
                                        uint3 gid [[threadgroup_position_in_grid]]) {
    uint row=gid.x;
    if(row>=tokens||row<dspine_prompt_first(tokens,request_last_prompt_position,request_run_last_prompt_position))return;
    device const float4* x=dspine_context_hidden+row*H4;
    device const float4* norm=reinterpret_cast<device const float4*>(dspine_enc_output_norm);
    threadgroup float partials[NUM_SG];
    float rms=mixed_rms(x,lidx,partials);
    for(uint word=lidx;word<H4;word+=WG_SIZE) xt_word<false>(quant_cache,HIDDEN,row,word,x[word]*rms*norm[word],tokens);
}

//! entry dspine_context_k_prefill_mma
//! Project one draft layer's context keys for the prompt rows.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void dspine_context_k_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                                         device const uint* dspine_attn_k [[buffer(1)]],
                                         device float* dspine_context_k [[buffer(2)]],
                                         constant uint& tokens [[buffer(3)]],
                                         constant uint& request_last_prompt_position [[buffer(4)]],
                                         constant uint& request_run_last_prompt_position [[buffer(5)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    prefill_project<HIDDEN,false>(tokens,quant_cache,dspine_attn_k,FMT_Q4K_AL,dspine_context_k,KV_WIDTH,tid,gid,tables,
        HIDDEN/256u,dspine_prompt_first(tokens,request_last_prompt_position,request_run_last_prompt_position));
}

//! entry dspine_context_v_prefill_mma
//! Project one draft layer's context values for the prompt rows.
//! halo quant_cache: after 32
[[max_total_threads_per_threadgroup(128)]]
kernel void dspine_context_v_prefill_mma(device const uint* quant_cache [[buffer(0)]],
                                         device const uint* dspine_attn_v [[buffer(1)]],
                                         device float* dspine_context_v [[buffer(2)]],
                                         constant uint& tokens [[buffer(3)]],
                                         constant uint& request_last_prompt_position [[buffer(4)]],
                                         constant uint& request_run_last_prompt_position [[buffer(5)]],
                                         uint tid [[thread_index_in_threadgroup]],
                                         uint3 gid [[threadgroup_position_in_grid]]) {
    PREFILL_TABLES
    const uint first=dspine_prompt_first(tokens,request_last_prompt_position,request_run_last_prompt_position);
    if(DSPINE_V_FMT!=FMT_Q6K) {
        prefill_project<HIDDEN,false>(tokens,quant_cache,dspine_attn_v,FMT_Q4K_AL,dspine_context_v,KV_WIDTH,tid,gid,tables,HIDDEN/256u,first);
        return;
    }
    // Q6_K on the register tile, prefill_project's grid and rows: 64 columns x 64 prompt rows a threadgroup.
    uint2 tile=prefill_tile_of(gid,tokens);
    uint sg=tid>>5u,lane=tid&31u,t=2u*tile.y+(sg&1u),r0=64u*tile.x+32u*(sg>>1u);
    if(r0>=tokens||32u*t>=KV_WIDTH||r0+32u<=first)return;
    float4 o[8];
    device half* x=reinterpret_cast<device half*>(const_cast<device uint*>(quant_cache))+ulong(r0)*HIDDEN;
    l32_q6k_matrix<32>(LwMat<FMT_Q6K>(dspine_attn_v,KV_WIDTH,HIDDEN),t,x,HIDDEN,0u,HIDDEN/256u,lane,o);
    uint c0=l32_c0(lane);
    for(uint g=0u;g<4u;++g) {
        uint m=r0+l32_r0(lane)+8u*g;
        if(m>=tokens)continue;
        for(uint h=0u;h<2u;++h)*reinterpret_cast<device float4*>(dspine_context_v+ulong(m)*KV_WIDTH+32u*t+c0+16u*h)=o[2u*g+h];
    }
}
