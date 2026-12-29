#pragma once

// Qwen3.8 GSQ/RCO mixed-format prefill.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "Qwen3.8 mixed prefill MMQ requires compute_80 or newer"
#endif

#define Q38Q_I 128
#define Q38Q_NE_K 32  // ints (4 values each) per half iteration
#define Q38Q_Y_K 36  // activation ints per (block, token)
#define Q38Q_S 100  // SRAM ints per weight row
#define Q38Q_F0 64  // factor slots start
#define Q38Q_C0 80  // correction slots start
#define Q38Q_PAD(x, n) (((x) + (n) - 1) / (n) * (n))
#define Q38Q_GRID_INTS 512
#define Q38Q_SHARED_INTS_ROWS(J, I) (Q38Q_PAD((J) * Q38Q_Y_K, 256) + (I) * Q38Q_S + Q38Q_GRID_INTS)

// Block-major Q8 activation writer for one token.
__device__ __forceinline__ void q38q_quant_word(float4 v,u32 word,u32 tokens,u32 token,int* y,bool live=true){
    float a=fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
    a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,1));a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,2));a=fmaxf(a,__shfl_xor_sync(FULL_MASK,a,4));
    if(!live)return;
    const float dinv=a>0.0f?127.0f/a:0.0f;
    const u32 p=q8_pack(v,dinv);
    const u32 b=word>>5u,k=word&31u;
    int* e=y+((size_t)b*tokens+token)*Q38Q_Y_K;
    e[4u+k]=(int)p;
    if((k&7u)==0u)((float*)e)[k>>3u]=a>0.0f?1.0f/dinv:a;
}
// The same block written by one thread holding all 32 values.
__device__ __forceinline__ void q38q_quant_block32(const float4* v,int* e,u32 k0){
    float a=fmaxf(fmaxf(fabsf(v[0].x),fabsf(v[0].y)),fmaxf(fabsf(v[0].z),fabsf(v[0].w)));
    #pragma unroll
    for(u32 i=1u;i<8u;i++)a=fmaxf(a,fmaxf(fmaxf(fabsf(v[i].x),fabsf(v[i].y)),fmaxf(fabsf(v[i].z),fabsf(v[i].w))));
    const float dinv=a>0.0f?127.0f/a:0.0f;
    #pragma unroll
    for(u32 i=0u;i<8u;i++)e[4u+k0+i]=(int)q8_pack(v[i],dinv);
    ((float*)e)[k0>>3u]=a>0.0f?1.0f/dinv:a;
}
template<u32 K>
__device__ __forceinline__ signed char* q38_q_payload(u32* cache){return (signed char*)cache;}
template<u32 K>
__device__ __forceinline__ const signed char* q38_q_payload(const u32* cache){return (const signed char*)cache;}
template<u32 K>
__device__ __forceinline__ i32* q38_q_sums8(u32* cache,u32 tokens){return (i32*)(cache+(size_t)tokens*(K/4u));}
template<u32 K>
__device__ __forceinline__ const i32* q38_q_sums8(const u32* cache,u32 tokens){return (const i32*)(cache+(size_t)tokens*(K/4u));}
template<u32 K>
__device__ __forceinline__ float* q38_q_scales(u32* cache,u32 tokens){return (float*)(cache+(size_t)tokens*(K/4u+K/8u));}
template<u32 K>
__device__ __forceinline__ const float* q38_q_scales(const u32* cache,u32 tokens){return (const float*)(cache+(size_t)tokens*(K/4u+K/8u));}

template<u32 K>
__device__ __forceinline__ void q38_write_norm_quant(const float4* x4,const float4* norm,u32* cache,u32 tokens,u32 token,float* scratch){
    float rms=rms_scale(x4,threadIdx.x,scratch);__syncthreads();
    for(u32 word=threadIdx.x;word<K/4u;word+=blockDim.x){float4 x=x4[word],n=norm[word];float4 v=make_float4(x.x*rms*n.x,x.y*rms*n.y,x.z*rms*n.z,x.w*rms*n.w);q38q_quant_word(v,word,tokens,token,(int*)cache);}
}

template<u32 K>
__device__ __forceinline__ void q38_write_plain_quant(const float* x,u32* cache,u32 tokens,u32 token,float* scratch){
    for(u32 word=threadIdx.x;word<K/4u;word+=blockDim.x){float4 v=((const float4*)x)[word];q38q_quant_word(v,word,tokens,token,(int*)cache);}(void)scratch;
}

__device__ __forceinline__ u32 q38_u4cg(const uint4* p,u32 i){uint4 v=__ldcg(p+(i>>2u));return (i&3u)==0u?v.x:(i&3u)==1u?v.y:(i&3u)==2u?v.z:v.w;}
__device__ __forceinline__ u32 q38_raw_u16(const unsigned char* p){return (u32)__ldcg((const unsigned short*)p);}
__device__ __forceinline__ u32 q38_nibble(u32 x,bool hi){return hi?((x>>4)&0x0f0f0f0fu):(x&0x0f0f0f0fu);}

__device__ __forceinline__ u32 q38_weight_word(const uint4* w,u32 fmt,u32 rows,u32 K,u32 row,u32 block,u32 word,u32 segment){
    // The lane-major IQ3_S, IQ3_XXS, IQ4_XS and Q4_K load a quad lane a thread (`q38q_lane_row`), not here.
    u32 spr=K/256u,sbi=sb_index(row,block>>3u,spr),j=block&7u,g=word>>1u;bool hi=word&1u;
    if(fmt==FMT_Q2K){if((word>>2u)!=segment)return 0u;u32 p=q38_u4cg(w,16u*sbi+2u*j+(word>>2u));return q2_quad(p,word&3u);}
    if(fmt==FMT_Q6K){u32 e=rows*K,h=word>>2u,i=word&3u;uint4 nw=__ldcg(w+(size_t)sbi*8u+j);u32 q=q38_nibble(c4(nw,2u*h+(i>>1u)),(i&1u)!=0u);u32 qh=q38_u4cg(w,e/8u+16u*sbi+2u*j+h);q|=((qh>>(2u*i))&0x03030303u)<<4u;(void)segment;return __vsub4(q,0x20202020u);}
    const unsigned char* raw=(const unsigned char*)w;
    // The IQ2 formats lane-major (qwen38_ud_common.cuh `iq2_lane_group`): group g's fields from lane G(g)'s.
    if(fmt==FMT_IQ2XXS){u32 aux=iq2xxs_lm_aux(raw,sbi,j),idx=iq2xxs_lm_index(raw,sbi,j,g),signs=ksigns_iq2xs[(aux>>(7u*g))&127u];uint64_t grid=iq2xxs_grid[idx];return apply_signs(hi?(u32)(grid>>32):(u32)grid,hi?signs>>4u:signs&15u);}
    if(fmt==FMT_IQ2XS){if((word>>2u)!=segment)return 0u;u32 q=iq2xs_lm_field(raw,sbi,j,g),signs=ksigns_iq2xs[q>>9];uint64_t grid=iq2xs_grid[q&511u];return apply_signs(hi?(u32)(grid>>32):(u32)grid,hi?signs>>4u:signs&15u);}
    if(fmt==FMT_IQ2S){if((word>>2u)!=segment)return 0u;u32 f=iq2s_lm_field(raw,sbi,j,g),idx=iq2s_lm_index(raw,sbi,j,g,f),signs=f>>8u;uint64_t grid=iq2s_grid[idx];return apply_signs(hi?(u32)(grid>>32):(u32)grid,hi?signs>>4u:signs&15u);}
    if(fmt==FMT_IQ1M){if(g!=segment)return 0u;const unsigned char* b=raw+56u*sbi;u32 qhl=(__ldcg(b+32u+2u*j+(g>>1u))>>(4u*(g&1u)))&15u,grid=iq1s_grid_gpu[__ldcg(b+4u*j+g)|((qhl&7u)<<8)];return hi?((grid>>4)&0x0f0f0f0fu):(grid&0x0f0f0f0fu);}
    return 0u;
}

__device__ __forceinline__ void q38_weight_factor(const uint4* w,u32 fmt,u32 rows,u32 K,u32 row,u32 block,u32 segment,float& factor,float& correction){
    u32 spr=K/256u,e=rows*K,sbi=sb_index(row,block>>3u,spr),j=block&7u;factor=0.0f;correction=0.0f;
    if(fmt==FMT_Q2K){u32 z=e/16u+5u*sbi,k=2u*j+segment,sc=(q38_u4cg(w,z+1u+(k>>2u))>>(8u*(k&3u)))&255u,d=q38_u4cg(w,z);factor=hlow(d)*(float)(sc&15u);correction=-hhalf(d,1u)*(float)(sc>>4u);return;}
    if(fmt==FMT_Q6K){u32 z=e/8u+e/16u+5u*sbi,k=2u*j+segment;i32 sc=(signed char)((q38_u4cg(w,z+(k>>2u))>>(8u*(k&3u)))&255u);factor=hlow(q38_u4cg(w,z+4u))*(float)sc;return;}
    const unsigned char* raw=(const unsigned char*)w;
    const size_t n=(size_t)rows*spr;
    if(fmt==FMT_IQ2XXS){u32 aux=iq2xxs_lm_aux(raw,sbi,j),ls=(aux>>27u)|1u;factor=iq2_lm_d(raw,64u*n,sbi)*(float)ls*0.125f;return;}
    if(fmt==FMT_IQ2XS){u32 sc=iq2xs_lm_scale(raw,n,sbi,j),ls=segment?(sc>>4u):(sc&15u);factor=iq2_lm_d(raw,72u*n,sbi)*(0.5f+(float)ls)*0.25f;return;}
    if(fmt==FMT_IQ2S){u32 sc=iq2s_lm_scale(raw,sbi,j),ls=segment?(sc>>4u):(sc&15u);factor=iq2_lm_d(raw,80u*n,sbi)*(0.5f+(float)ls)*0.25f;return;}
    if(fmt==FMT_IQ1M){const unsigned char* b=raw+56u*sbi;u32 bits=(q38_raw_u16(b+48u)>>12u)|((q38_raw_u16(b+50u)>>8u)&0x00f0u)|((q38_raw_u16(b+52u)>>4u)&0x0f00u)|(q38_raw_u16(b+54u)&0xf000u),sc16=q38_raw_u16(b+48u+2u*(j>>1u)),tmp=sc16>>(6u*(j&1u)),scale=segment<2u?2u*(tmp&7u)+1u:2u*((tmp>>3u)&7u)+1u,qhl=(__ldcg(b+32u+2u*j+(segment>>1u))>>(4u*(segment&1u)))&15u;float delta=-1.0f+IQ1M_DELTA-(qhl&8u)*(2.0f*IQ1M_DELTA/8.0f);factor=hlow(bits)*(float)scale;correction=factor*delta;return;}
}

template<u32 F> __device__ __host__ constexpr u32 q38s_segments(){return F==FMT_IQ1M?4u:((F==FMT_Q2K||F==FMT_IQ2XS||F==FMT_IQ2S||F==FMT_Q6K)?2u:1u);}
// Prefill projections on the tensor cores, ported from llama.cpp's `mul_mat_q` (ggml-cuda, mmq.cuh)
// to these weight formats. MIT License, see LICENSE-ggml.

struct q38q_t16x8 { int x[4]; };  // tile<16,8,int>
struct q38q_t16x4 { int x[2]; };  // tile<16,4,int>
struct q38q_t8x8 { int x[2]; };  // tile<8,8,int>
struct q38q_t8x4 { int x[1]; };  // tile<8,4,int>

__device__ __host__ constexpr bool q38q_affine(u32 f){return f==FMT_Q4K_AL||f==FMT_Q2K;}
__device__ __host__ constexpr bool q38q_per16(u32 f){return f==FMT_Q4K_AL||f==FMT_Q2K||f==FMT_IQ2XS||f==FMT_IQ2S||f==FMT_IQ1M||f==FMT_Q6K;}

// tile<16,8,int> / tile<8,8,int> / tile<8,4,int> indices (mma.cuh, non-AMD branch).
__device__ __forceinline__ int q38q_c_i(const int l){return ((l/2)*8)+((int)(threadIdx.x&31u)/4);}
__device__ __forceinline__ int q38q_c_j(const int l){return (((int)(threadIdx.x&31u)%4)*2)+(l%2);}
__device__ __forceinline__ int q38q_warp(){return (int)(threadIdx.x>>5u);}
__device__ __forceinline__ int q38q_lane(){return (int)(threadIdx.x&31u);}

__device__ __forceinline__ void q38q_ldmatrix(q38q_t16x8& t,const int* xs0,const int stride){
    int* xi=t.x;
    const int* xs=xs0+(q38q_lane()%16)*stride+(q38q_lane()/16)*(8/2);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
        :"=r"(xi[0]),"=r"(xi[1]),"=r"(xi[2]),"=r"(xi[3])
        :"l"(xs));
}
__device__ __forceinline__ void q38q_load_b8(q38q_t8x8& t,const int* xs0,const int stride){
    #pragma unroll
    for(int l=0;l<2;++l)t.x[l]=xs0[(q38q_lane()/4)*stride+(l*4)+(q38q_lane()%4)];
}
__device__ __forceinline__ void q38q_load_b4(q38q_t8x4& t,const int* xs0,const int stride){
    t.x[0]=xs0[(q38q_lane()/4)*stride+(q38q_lane()%4)];
}
__device__ __forceinline__ void q38q_mma32(q38q_t16x8& D,const q38q_t16x8& A,const q38q_t8x8& B){
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        :"+r"(D.x[0]),"+r"(D.x[1]),"+r"(D.x[2]),"+r"(D.x[3])
        :"r"(A.x[0]),"r"(A.x[1]),"r"(A.x[2]),"r"(A.x[3]),"r"(B.x[0]),"r"(B.x[1]));
}
__device__ __forceinline__ void q38q_mma16(q38q_t16x8& D,const q38q_t16x4& A,const q38q_t8x4& B){
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        :"+r"(D.x[0]),"+r"(D.x[1]),"+r"(D.x[2]),"+r"(D.x[3])
        :"r"(A.x[0]),"r"(A.x[1]),"r"(B.x[0]));
}

// IQ1_M values are d*scale*(q + delta) with q in {0,1,2} and delta in {-0.875, -1.125} per 8 values.
__device__ __forceinline__ void q38q_iq1m_row(const uint4* w,u32 rows,u32 K,u32 row,u32 block,int* q,float* f16){
    #pragma unroll
    for(u32 word=0;word<8u;word++){
        u32 nib=q38_weight_word(w,FMT_IQ1M,rows,K,row,block,word,word>>1u);
        float f,c;q38_weight_factor(w,FMT_IQ1M,rows,K,row,block,word>>1u,f,c);
        u32 d8=(c<-1.0f*f)?0x09090909u:0x07070707u;
        q[word]=(int)__vsub4((nib&0x0f0f0f0fu)<<3u,d8);
        (void)rows;
    }
    #pragma unroll
    for(u32 h=0;h<2u;h++){float f,c;q38_weight_factor(w,FMT_IQ1M,rows,K,row,block,2u*h,f,c);f16[h]=f*0.125f;}
}

// The lane-major formats -- IQ3_S, IQ3_XXS, IQ4_XS, Q4_K -- read as the tensor-core verification reads them.
template<u32 F> __device__ __host__ constexpr bool q38q_lane_major(){return F==FMT_IQ3S_AL||F==FMT_IQ3XXS_AL||F==FMT_IQ4XS_AL||F==FMT_Q4K_AL||F==FMT_GPTQ_AL;}
// A lane's words of one super-block row, as loaded.
struct q38q_lane_raw { uint4 r[4]; };
template<u32 F>
__device__ __forceinline__ q38q_lane_raw q38q_lane_fetch(const uint4* w,u32 K,u32 row,u32 sb,u32 t){
    const u32 sbi=sb_index(row,sb,K/256u);
    q38q_lane_raw raw;
    if constexpr(F==FMT_GPTQ_AL){
        const uint4* rec=gptq_record(w,sbi);
        raw.r[0]=make_uint4(__ldcg(reinterpret_cast<const u32*>(rec+128u)+(sbi&15u)),0u,0u,0u);
        raw.r[1]=__ldcg(rec+8u*(sbi&15u)+2u*t);
        raw.r[2]=__ldcg(rec+8u*(sbi&15u)+2u*t+1u);
    }else if constexpr(F==FMT_IQ4XS_AL||F==FMT_Q4K_AL){
        const uint4* v=w+(size_t)sbi*9u;
        raw.r[0]=__ldcg(v);raw.r[1]=__ldcg(v+1u+2u*t);raw.r[2]=__ldcg(v+2u+2u*t);
    }else if constexpr(F==FMT_IQ3S_AL){
        const uint4* v=w+(size_t)sbi*7u;
        raw.r[0]=__ldcg(v);raw.r[1]=__ldcg(v+1u+t);
        const uint2 sg=__ldcg(reinterpret_cast<const uint2*>(v+5u)+t);
        raw.r[2]=make_uint4(sg.x,sg.y,0u,0u);
    }else{
        const u32* sw=(const u32*)w+(size_t)sbi*26u;
        const uint2* v=reinterpret_cast<const uint2*>(sw);
        const uint2 ix0=__ldcg(v+2u*t),ix1=__ldcg(v+2u*t+1u);
        uint2 a[4];
        #pragma unroll
        for(u32 i=0;i<4u;i++)a[i]=__ldcg(v+8u+i);
        raw.r[0]=make_uint4(ix0.x,ix0.y,ix1.x,ix1.y);
        raw.r[1]=make_uint4(a[0].x,a[0].y,a[1].x,a[1].y);
        raw.r[2]=make_uint4(a[2].x,a[2].y,a[3].x,a[3].y);
        raw.r[3]=make_uint4(__ldcg(sw+24u),0u,0u,0u);
    }
    return raw;
}
// IQ3_S and IQ3_XXS store only the even factor slot: their per-32 dot reads nothing else.
static_assert(!q38q_per16(FMT_IQ3S_AL)&&!q38q_per16(FMT_IQ3XXS_AL),"IQ3 lane decode writes per-32 factors only");
template<u32 F>
__device__ __forceinline__ void q38q_lane_decode(const q38q_lane_raw& raw,int* xrow,u32 t,const u32* grid){
    float* df=(float*)xrow;
    if constexpr(F==FMT_GPTQ_AL){
        // GPTQ's source product (n - 8) * group scale, with the same fetch-ahead pipeline as the base.
        const uint4 n0=raw.r[1],n1=raw.r[2];
        const u32 sc=raw.r[0].x;
        #pragma unroll
        for(u32 j=0;j<8u;j++){
            const u32 u=c4(j<4u?n0:n1,j&3u);
            xrow[8u*j+t]=(int)__vsub4(u&0x0f0f0f0fu,0x08080808u);
            xrow[8u*j+t+4u]=(int)__vsub4((u>>4u)&0x0f0f0f0fu,0x08080808u);
        }
        #pragma unroll
        for(u32 b=0;b<2u;b++){
            const u32 j=2u*t+b;
            const float f=hhalf(sc,j>>2u);
            df[Q38Q_F0+2u*j]=f;df[Q38Q_F0+2u*j+1u]=f;
            df[Q38Q_C0+2u*j]=0.0f;df[Q38Q_C0+2u*j+1u]=0.0f;
        }
    }else if constexpr(F==FMT_IQ4XS_AL||F==FMT_Q4K_AL){
        const uint4 h=raw.r[0],n0=raw.r[1],n1=raw.r[2];
        #pragma unroll
        for(u32 j=0;j<8u;j++){
            const u32 u=c4(j<4u?n0:n1,j&3u);
            if constexpr(F==FMT_IQ4XS_AL){
                const int2 q=iq4_quads(u);
                xrow[8u*j+t]=q.x;xrow[8u*j+t+4u]=q.y;
            }else{
                xrow[8u*j+t]=(int)(u&0x0f0f0f0fu);xrow[8u*j+t+4u]=(int)((u>>4u)&0x0f0f0f0fu);
            }
        }
        #pragma unroll
        for(u32 b=0;b<2u;b++){
            const u32 j=2u*t+b;
            float f,c=0.0f;
            if constexpr(F==FMT_IQ4XS_AL){
                const u32 ls=((j<4u?h.x:h.y)>>(8u*(j&3u)))&255u;
                f=hlow(h.z)*(float)((i32)ls-32);
            }else{
                const u32 k8=8u*(j&3u),yb=(h.y>>k8)&255u,zb=(h.z>>k8)&255u,wb=(h.w>>k8)&255u;
                // The source header unpacked with get_scale_min_k4's rule.
                const u32 sc=j<4u?(yb&63u):((wb&15u)|((yb>>6u)<<4u)),mi=j<4u?(zb&63u):((wb>>4u)|((zb>>6u)<<4u));
                f=hlow(h.x)*(float)sc;c=-hhalf(h.x,1u)*(float)mi;
            }
            // Q4_K's per-16 dot reads every factor and correction slot; IQ4_XS's per-32 dot reads the even factor only.
            df[Q38Q_F0+2u*j]=f;
            if constexpr(q38q_per16(F)){df[Q38Q_F0+2u*j+1u]=f;df[Q38Q_C0+2u*j]=c;df[Q38Q_C0+2u*j+1u]=c;}
            else (void)c;
        }
    }else if constexpr(F==FMT_IQ3S_AL){
        const uint4 hd=raw.r[0],ix=raw.r[1];
        const uint2 sg=make_uint2(raw.r[2].x,raw.r[2].y);
        #pragma unroll
        for(u32 j=0;j<8u;j++){
            const u32 iw=c4(ix,j>>1u),sh=16u*(j&1u),qb=(c4(hd,t>>1u)>>(16u*(t&1u)+2u*j))&3u;
            const u32 lo=((iw>>sh)&255u)|((qb&1u)<<8u),hi=((iw>>(sh+8u))&255u)|((qb&2u)<<7u);
            const u32 signs=((j<4u?sg.x:sg.y)>>(8u*(j&3u)))&255u;
            xrow[8u*j+t]=(int)iq3s_signed_lo(grid[lo],signs);
            xrow[8u*j+t+4u]=(int)iq3s_signed_lo(grid[hi],signs>>4u);
        }
        #pragma unroll
        for(u32 b=0;b<2u;b++){
            const u32 j=2u*t+b,sc=(hd.z>>(8u*(j>>1u)))&255u;
            const float f=hlow(hd.w)*(float)(1u+2u*((sc>>(4u*(j&1u)))&15u));
            df[Q38Q_F0+2u*j]=f;
        }
    }else{
        const uint2 ix0=make_uint2(raw.r[0].x,raw.r[0].y),ix1=make_uint2(raw.r[0].z,raw.r[0].w);
        const uint2 a[4]={make_uint2(raw.r[1].x,raw.r[1].y),make_uint2(raw.r[1].z,raw.r[1].w),
                          make_uint2(raw.r[2].x,raw.r[2].y),make_uint2(raw.r[2].z,raw.r[2].w)};
        const u32 d=raw.r[3].x;
        #pragma unroll
        for(u32 j=0;j<8u;j++){
            const u32 k=j>>1u,iw=(k&1u)?(k>>1u?ix1.y:ix0.y):(k>>1u?ix1.x:ix0.x),sh=16u*(j&1u);
            const u32 aux=(j&1u)?a[j>>1u].y:a[j>>1u].x;
            const u32 s0=ksigns7((aux>>(7u*(t>>1u)))&127u),s1=ksigns7((aux>>(7u*(2u+(t>>1u))))&127u);
            xrow[8u*j+t]=(int)apply_signs(grid[(iw>>sh)&255u],(t&1u)?s0>>4u:s0&15u);
            xrow[8u*j+t+4u]=(int)apply_signs(grid[(iw>>(sh+8u))&255u],(t&1u)?s1>>4u:s1&15u);
        }
        #pragma unroll
        for(u32 b=0;b<2u;b++){
            const u32 j=2u*t+b,aux=(j&1u)?a[j>>1u].y:a[j>>1u].x;
            const float f=hlow(d)*(0.5f+(float)(aux>>28u))*0.5f;
            df[Q38Q_F0+2u*j]=f;
        }
    }
}

template<u32 F,int NR>
__device__ __forceinline__ void q38q_load_rows(const uint4* w,u32 rows,u32 K,int* x_tile,int x_row0,u32 row0,u32 sb,const u32* grid){
    constexpr int threads_per_row=8,nrows=32/threads_per_row;
    const int kq=q38q_lane()%threads_per_row;
    float* x_df=(float*)x_tile;
    if constexpr(q38q_lane_major<F>()){
        constexpr int lanes=4,rows_per_warp=32/lanes;
        #pragma unroll
        for(int i0=0;i0<NR;i0+=8*rows_per_warp){
            const int r=i0+q38q_warp()*rows_per_warp+q38q_lane()/lanes;
            const u32 t=(u32)(q38q_lane()%lanes);
            q38q_lane_decode<F>(q38q_lane_fetch<F>(w,K,row0+(u32)r,sb,t),x_tile+(x_row0+r)*Q38Q_S,t,grid);
        }
        return;
    }
    #pragma unroll
    for(int i0=0;i0<NR;i0+=8*nrows){
        const int r=i0+q38q_warp()*nrows+q38q_lane()/threads_per_row,i=x_row0+r;
        const u32 row=row0+(u32)r,block=sb*8u+(u32)kq;
        int* q=x_tile+i*Q38Q_S+8*kq;
        if constexpr(F==FMT_IQ1M){
            float f16[2];q38q_iq1m_row(w,rows,K,row,block,q,f16);
            #pragma unroll
            for(int h=0;h<2;h++){x_df[i*Q38Q_S+Q38Q_F0+2*kq+h]=f16[h];x_df[i*Q38Q_S+Q38Q_C0+2*kq+h]=0.0f;}
        }else{
            #pragma unroll
            for(u32 word=0;word<8u;word++){
                constexpr u32 SEGS=q38s_segments<F>();
                q[word]=(int)q38_weight_word(w,F,rows,K,row,block,word,SEGS==2u?(word>>2u):0u);
            }
            #pragma unroll
            for(int h=0;h<2;h++){
                float f,c;q38_weight_factor(w,F,rows,K,row,block,q38s_segments<F>()==2u?(u32)h:0u,f,c);
                x_df[i*Q38Q_S+Q38Q_F0+2*kq+h]=f;x_df[i*Q38Q_S+Q38Q_C0+2*kq+h]=c;
            }
        }
    }
}
template<u32 F,int I=Q38Q_I>
__device__ __forceinline__ void q38q_load_tiles(const uint4* w,u32 rows,u32 K,int* x_tile,u32 row0,u32 sb,const u32* grid){
    q38q_load_rows<F,I>(w,rows,K,x_tile,0,row0,sb,grid);
}

// Half iteration k00 in {0, 32}: blocks k00/8 .. k00/8+3 of the loaded SRAM against the staged activation slab.
template<u32 F,int J,int I=Q38Q_I>
__device__ __forceinline__ void q38q_vec_dot(const int* x,const int* y,float* sum,const int k00){
    constexpr int ntx=2,nr=I/64;
    y+=(q38q_warp()%ntx)*(8*Q38Q_Y_K);
    const int* x_qs=x;const float* x_df=(const float*)x;
    const int* y_qs=y+4;const float* y_df=(const float*)y;
    const int i0=(q38q_warp()/ntx)*(16*nr);
    if constexpr(!q38q_per16(F)){
        q38q_t16x8 A[nr][4];float dA[nr][2][4];
        #pragma unroll
        for(int n=0;n<nr;++n){
            #pragma unroll
            for(int k01=0;k01<Q38Q_NE_K;k01+=8){
                const int k0=k00+k01;
                q38q_ldmatrix(A[n][k01/8],x_qs+(i0+n*16)*Q38Q_S+k0,Q38Q_S);
            }
            #pragma unroll
            for(int l=0;l<2;++l){
                const int i=i0+n*16+q38q_c_i(2*l);
                #pragma unroll
                for(int k01=0;k01<Q38Q_NE_K;k01+=8)dA[n][l][k01/8]=x_df[i*Q38Q_S+Q38Q_F0+2*((k00+k01)/8)];
            }
        }
        #pragma unroll
        for(int j0=0;j0<J;j0+=ntx*8){
            #pragma unroll
            for(int k01=0;k01<Q38Q_NE_K;k01+=8){
                q38q_t8x8 B;float dB[2];
                q38q_load_b8(B,y_qs+j0*Q38Q_Y_K+k01,Q38Q_Y_K);
                #pragma unroll
                for(int l=0;l<2;++l){const int j=j0+q38q_c_j(l);dB[l]=y_df[j*Q38Q_Y_K+k01/8];}
                #pragma unroll
                for(int n=0;n<nr;++n){
                    q38q_t16x8 C={};q38q_mma32(C,A[n][k01/8],B);
                    #pragma unroll
                    for(int l=0;l<4;++l)sum[((j0/16)*nr+n)*4+l]+=C.x[l]*dA[n][l/2][k01/8]*dB[l%2];
                }
            }
        }
    }else{
        constexpr bool AFF=q38q_affine(F);
        q38q_t16x4 A[nr][8];float dA[nr][2][8];float cA[nr][2][8];(void)cA;
        #pragma unroll
        for(int n=0;n<nr;++n){
            #pragma unroll
            for(int k01=0;k01<Q38Q_NE_K;k01+=8){
                const int k0=k00+k01;
                q38q_ldmatrix(((q38q_t16x8*)A[n])[k01/8],x_qs+(i0+n*16)*Q38Q_S+k0,Q38Q_S);
            }
            #pragma unroll
            for(int l=0;l<2;++l){
                const int i=i0+n*16+q38q_c_i(2*l);
                #pragma unroll
                for(int k01=0;k01<Q38Q_NE_K;k01+=4){
                    const int k0=k00+k01;
                    dA[n][l][k01/4]=x_df[i*Q38Q_S+Q38Q_F0+k0/4];
                    cA[n][l][k01/4]=x_df[i*Q38Q_S+Q38Q_C0+k0/4];
                }
            }
        }
        #pragma unroll
        for(int j0=0;j0<J;j0+=ntx*8){
            #pragma unroll
            for(int k01=0;k01<Q38Q_NE_K;k01+=8){
                q38q_t8x4 B[2];float dB[2];
                q38q_load_b4(B[0],y_qs+j0*Q38Q_Y_K+(k01+0),Q38Q_Y_K);
                q38q_load_b4(B[1],y_qs+j0*Q38Q_Y_K+(k01+4),Q38Q_Y_K);
                #pragma unroll
                for(int l=0;l<2;++l){const int j=j0+q38q_c_j(l);dB[l]=y_df[j*Q38Q_Y_K+k01/8];}
                q38q_t16x8 S[2]={};
                if constexpr(AFF){
                    q38q_t16x4 ones;ones.x[0]=0x01010101;ones.x[1]=0x01010101;
                    q38q_mma16(S[0],ones,B[0]);q38q_mma16(S[1],ones,B[1]);
                }
                #pragma unroll
                for(int n=0;n<nr;++n){
                    q38q_t16x8 C[2]={};
                    q38q_mma16(C[0],A[n][k01/4+0],B[0]);
                    q38q_mma16(C[1],A[n][k01/4+1],B[1]);
                    #pragma unroll
                    for(int l=0;l<4;++l){
                        float acc=C[0].x[l]*dA[n][l/2][k01/4+0]+C[1].x[l]*dA[n][l/2][k01/4+1];
                        if constexpr(AFF)acc+=S[0].x[l]*cA[n][l/2][k01/4+0]+S[1].x[l]*cA[n][l/2][k01/4+1];
                        else (void)S;
                        sum[((j0/16)*nr+n)*4+l]+=dB[l%2]*acc;
                    }
                }
            }
        }
    }
}

// Output kinds.
#define Q38Q_LINEAR 0u  // float plane [token*width + row]
#define Q38Q_RESIDUAL 1u  // float plane +
#define Q38Q_HALF 2u  // half plane [token*width + row]

template<u32 KIND,int J,int I=Q38Q_I>
__device__ __forceinline__ void q38q_write_back(const float* sum,void* dst,u32 width,u32 row0,u32 tokens,u32 token0){
    constexpr int ntx=2,nr=I/64;
    const int i0=(q38q_warp()/ntx)*(nr*16);
    #pragma unroll
    for(int j0=0;j0<J;j0+=ntx*8){
        #pragma unroll
        for(int n=0;n<nr;++n){
            #pragma unroll
            for(int l=0;l<4;++l){
                const u32 t=token0+(u32)(j0+(q38q_warp()%ntx)*8+q38q_c_j(l));
                if(t>=tokens)continue;
                const u32 r=row0+(u32)(i0+n*16+q38q_c_i(l));
                const size_t o=(size_t)t*width+r;
                const float v=sum[((j0/16)*nr+n)*4+l];
                if constexpr(KIND==Q38Q_LINEAR)((float*)dst)[o]=v;
                else if constexpr(KIND==Q38Q_RESIDUAL)((float*)dst)[o]+=v;
                else ((__half*)dst)[o]=__float2half_rn(v);
            }
        }
    }
}

// Tile scheduling.

template<u32 F,int J,int I=Q38Q_I>
__device__ __forceinline__ void q38q_accumulate(const uint4* w,u32 rows,u32 K,const int* y,u32 row0,u32 tokens,
    u32 token0,float* sum){
    extern __shared__ int q38q_shared[];
    int* tile_y=q38q_shared;
    int* tile_x=q38q_shared+Q38Q_PAD(J*Q38Q_Y_K,256);
    // IQ3_S and IQ3_XXS look a grid word up per four weights.
    u32* grid=(u32*)(tile_x+I*Q38Q_S);
    if constexpr(F==FMT_IQ3S_AL){for(u32 i=threadIdx.x;i<512u;i+=256u)grid[i]=iq3s_grid[i];}
    else if constexpr(F==FMT_IQ3XXS_AL){for(u32 i=threadIdx.x;i<256u;i+=256u)grid[i]=iq3xxs_grid[i];}
    if constexpr(F==FMT_IQ3S_AL||F==FMT_IQ3XXS_AL)__syncthreads();
    const int* yb=y+(size_t)token0*Q38Q_Y_K;
    // Lane-major formats fetch super-block sb + 1's words before sb's MMA and decode them after it.
    constexpr bool PF=q38q_lane_major<F>()&&J<=128;
    constexpr int LR=PF?I/64:1;
    const int lr=q38q_warp()*8+q38q_lane()/4;
    const u32 lt=(u32)(q38q_lane()%4);
    q38q_lane_raw next[LR];
    if constexpr(PF){
        #pragma unroll
        for(int i=0;i<LR;i++)next[i]=q38q_lane_fetch<F>(w,K,row0+(u32)(64*i+lr),0u,lt);
    }
    for(u32 sb=0u;sb<K/256u;sb++){
        if constexpr(PF){
            #pragma unroll
            for(int i=0;i<LR;i++)q38q_lane_decode<F>(next[i],tile_x+(64*i+lr)*Q38Q_S,lt,grid);
            if(sb+1u<K/256u){
                #pragma unroll
                for(int i=0;i<LR;i++)next[i]=q38q_lane_fetch<F>(w,K,row0+(u32)(64*i+lr),sb+1u,lt);
            }
        }else q38q_load_tiles<F,I>(w,rows,K,tile_x,row0,sb,grid);
        {
            const int* by0=yb+(size_t)tokens*(sb*2u)*Q38Q_Y_K;
            #pragma unroll
            for(int l0=0;l0<J*Q38Q_Y_K;l0+=256){int l=l0+(int)threadIdx.x;tile_y[l]=by0[l];}
        }
        __syncthreads();
        q38q_vec_dot<F,J,I>(tile_x,tile_y,sum,0);
        __syncthreads();
        {
            const int* by0=yb+(size_t)tokens*(sb*2u+1u)*Q38Q_Y_K;
            #pragma unroll
            for(int l0=0;l0<J*Q38Q_Y_K;l0+=256){int l=l0+(int)threadIdx.x;tile_y[l]=by0[l];}
        }
        __syncthreads();
        q38q_vec_dot<F,J,I>(tile_x,tile_y,sum,Q38Q_NE_K);
        __syncthreads();
    }
}

template<int J,int I=Q38Q_I>
__device__ __forceinline__ void q38q_lora(const LoraOut& lora,float* sum,u32 row0,u32 token0){
    if(lora.b==nullptr)return;
    constexpr int ntx=2,nr=I/64;
    const u32 i0=(u32)(q38q_warp()/ntx)*(u32)(nr*16),w8=(u32)(q38q_warp()%ntx)*8u;
    #pragma unroll
    for(int n=0;n<nr;++n){
        const LoraOut::Rows w=lora.load(row0+i0+(u32)n*16u);
        #pragma unroll
        for(int j0=0;j0<J;j0+=ntx*8)lora.add(*reinterpret_cast<float(*)[4]>(sum+((j0/16)*nr+n)*4),w,token0+(u32)j0+w8);
    }
}

// One output tile
template<u32 F,int J,u32 KIND,int I=Q38Q_I>
__device__ __noinline__ void q38q_tile(const uint4* w,u32 rows,u32 K,const int* y,void* dst,u32 width,
    u32 dst_row0,u32 row0,u32 tokens,u32 token0,LoraOut lora={nullptr,nullptr,0u}){
    float sum[J*I/256]={0.0f};
    q38q_lora<J,I>(lora,sum,row0,token0);
    q38q_accumulate<F,J,I>(w,rows,K,y,row0,tokens,token0,sum);
    q38q_write_back<KIND,J,I>(sum,dst,width,dst_row0,tokens,token0);
}

// An unlisted format publishes NaN over its CTA's outputs so verification fails loudly.
template<u32 KIND,int J,int I=Q38Q_I>
__device__ __noinline__ void q38q_poison(void* dst,u32 width,u32 row0,u32 tokens,u32 token0){
    float sum[J*I/256];
    #pragma unroll
    for(int i=0;i<J*I/256;i++)sum[i]=__uint_as_float(0x7fc00000u);
    q38q_write_back<KIND,J,I>(sum,dst,width,row0,tokens,token0);
}

// FFN gate/up and the SwiGLU mid.

// A complete up tile's epilogue.
template<int J,int I=Q38Q_I>
__device__ __forceinline__ void q38q_mid_epilogue(const float* sum,const float* gate,int* mid,u32 row0,u32 tokens,u32 token0){
    extern __shared__ int q38q_shared[];
    constexpr int ntx=2,nr=I/64,S=68;
    float* m=(float*)q38q_shared;
    const int i0=(q38q_warp()/ntx)*(nr*16);
    #pragma unroll 1
    for(int h=0;h<I/64;h++){
        __syncthreads();
        if(i0/64==h){
            #pragma unroll
            for(int j0=0;j0<J;j0+=ntx*8){
                #pragma unroll
                for(int n=0;n<nr;++n){
                    #pragma unroll
                    for(int l=0;l<4;++l)m[(j0+(q38q_warp()%ntx)*8+q38q_c_j(l))*S+i0-64*h+n*16+q38q_c_i(l)]=sum[((j0/16)*nr+n)*4+l];
                }
            }
        }
        __syncthreads();
        const u32 c=row0+64u*(u32)h;
        #pragma unroll
        for(int l0=0;l0<J*16;l0+=256){
            const int l=l0+(int)threadIdx.x,t=l>>4,wd=l&15;
            const u32 token=token0+(u32)t;
            const bool live=token<tokens;
            const float4 g=live?*(const float4*)(gate+(size_t)token*INTERMEDIATE+c+4u*(u32)wd):make_float4(0.0f,0.0f,0.0f,0.0f);
            const float4 u=*(const float4*)(m+t*S+4*wd);
            q38q_quant_word(make_float4(silu(g.x)*u.x,silu(g.y)*u.y,silu(g.z)*u.z,silu(g.w)*u.w),c/4u+(u32)wd,tokens,token,mid,live);
        }
    }
    __syncthreads();
}

// One I-channel up tile and its mid.
template<u32 F,int J,int I=Q38Q_I>
__device__ __noinline__ void q38q_up_mid_tile(const uint4* w,const int* y,const float* gate,int* mid,
    u32 row0,u32 tokens,u32 token0,LoraOut lora){
    float sum[J*I/256]={0.0f};
    q38q_lora<J,I>(lora,sum,row0,token0);
    q38q_accumulate<F,J,I>(w,INTERMEDIATE,HIDDEN,y,row0,tokens,token0,sum);
    q38q_mid_epilogue<J,I>(sum,gate,mid,row0,tokens,token0);
}

// An unlisted up format publishes NaN mid scales so verification fails loudly.
template<int J,int I=Q38Q_I>
__device__ __noinline__ void q38q_up_mid_poison(const float* gate,int* mid,u32 row0,u32 tokens,u32 token0){
    float sum[J*I/256];
    #pragma unroll
    for(int i=0;i<J*I/256;i++)sum[i]=__uint_as_float(0x7fc00000u);
    q38q_mid_epilogue<J,I>(sum,gate,mid,row0,tokens,token0);
}

// The 128-row tiles' last wave.
struct q38q_wide_at { u32 row0,token0; bool half; };
template<u32 J>
__device__ __forceinline__ q38q_wide_at q38q_wide_tile(u32 row_tiles,u32 tokens){
    const u32 ntx=(tokens+J-1u)/J,tiles=row_tiles*ntx,whole=2u*tiles-gridDim.x,at=blockIdx.x;
    const bool half=at>=whole;
    const u32 tile=half?whole+(at-whole)/2u:at;
    return {(tile/ntx)*(u32)Q38Q_I+(half&&((at-whole)&1u)?64u:0u),(tile%ntx)*J,half};
}

//! entry attn_out_prefill_mmq64_j48
//! MMQ attention output projection added to the residual rows: one CTA a 64-row x 48-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void attn_out_prefill_mmq64_j48(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const u32 ntx=(tokens+47u)/48u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*48u;
    u32 fmt=O_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,48,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry attn_out_prefill_mmq64_j80
//! MMQ attention output projection added to the residual rows: one CTA a 64-row x 80-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void attn_out_prefill_mmq64_j80(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const u32 ntx=(tokens+79u)/80u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*80u;
    u32 fmt=O_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,80,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry attn_out_prefill_mmq64_j64
//! MMQ attention output projection added to the residual rows: one CTA a 64-row x 64-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void attn_out_prefill_mmq64_j64(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const u32 ntx=(tokens+63u)/64u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*64u;
    u32 fmt=O_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,64,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry attn_out_prefill_mmq64_j96
//! MMQ attention output projection added to the residual rows: one CTA a 64-row x 96-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void attn_out_prefill_mmq64_j96(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const u32 ntx=(tokens+95u)/96u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*96u;
    u32 fmt=O_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,96,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry attn_out_prefill_mmq64_j112
//! MMQ attention output projection added to the residual rows: one CTA a 64-row x 112-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void attn_out_prefill_mmq64_j112(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const u32 ntx=(tokens+111u)/112u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*112u;
    u32 fmt=O_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,112,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry attn_out_prefill_mmq64_j128
//! MMQ attention output projection added to the residual rows: one CTA a 64-row x 128-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void attn_out_prefill_mmq64_j128(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const u32 ntx=(tokens+127u)/128u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*128u;
    u32 fmt=O_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,128,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry attn_out_prefill_mmq64_j192
//! MMQ attention output projection added to the residual rows: one CTA a 64-row x 192-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ void attn_out_prefill_mmq64_j192(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const u32 ntx=(tokens+191u)/192u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*192u;
    u32 fmt=O_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,192,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry proj_out_prefill_mmq64_j48
//! MMQ gated-delta-net output projection added to the residual rows: one CTA a 64-row x 48-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void proj_out_prefill_mmq64_j48(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+47u)/48u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*48u;
    u32 fmt=SSMO_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else q38q_poison<Q38Q_RESIDUAL,48,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry proj_out_prefill_mmq64_j80
//! MMQ gated-delta-net output projection added to the residual rows: one CTA a 64-row x 80-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void proj_out_prefill_mmq64_j80(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+79u)/80u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*80u;
    u32 fmt=SSMO_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else q38q_poison<Q38Q_RESIDUAL,80,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry proj_out_prefill_mmq64_j64
//! MMQ gated-delta-net output projection added to the residual rows: one CTA a 64-row x 64-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void proj_out_prefill_mmq64_j64(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+63u)/64u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*64u;
    u32 fmt=SSMO_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else q38q_poison<Q38Q_RESIDUAL,64,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry proj_out_prefill_mmq64_j96
//! MMQ gated-delta-net output projection added to the residual rows: one CTA a 64-row x 96-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void proj_out_prefill_mmq64_j96(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+95u)/96u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*96u;
    u32 fmt=SSMO_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else q38q_poison<Q38Q_RESIDUAL,96,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry proj_out_prefill_mmq64_j112
//! MMQ gated-delta-net output projection added to the residual rows: one CTA a 64-row x 112-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void proj_out_prefill_mmq64_j112(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+111u)/112u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*112u;
    u32 fmt=SSMO_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else q38q_poison<Q38Q_RESIDUAL,112,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry proj_out_prefill_mmq64_j128
//! MMQ gated-delta-net output projection added to the residual rows: one CTA a 64-row x 128-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ __launch_bounds__(256,2) void proj_out_prefill_mmq64_j128(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+127u)/128u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*128u;
    u32 fmt=SSMO_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else q38q_poison<Q38Q_RESIDUAL,128,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry proj_out_prefill_mmq64_j192
//! MMQ gated-delta-net output projection added to the residual rows: one CTA a 64-row x 192-token tile over the whole K.
//! halo quant_cache: after 256
extern "C" __global__ void proj_out_prefill_mmq64_j192(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+191u)/192u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*192u;
    u32 fmt=SSMO_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
    else q38q_poison<Q38Q_RESIDUAL,192,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry ffn_down_prefill_mmq64_j48
//! MMQ FFN down projection of the Q8 mid added to the residual rows: one CTA a 64-row x 48-token tile over the whole K.
//! halo ffn_mid: after 1
extern "C" __global__ __launch_bounds__(256,2) void ffn_down_prefill_mmq64_j48(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const u32 ntx=(tokens+47u)/48u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*48u;
    u32 fmt=DOWN_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,48,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,48,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,48,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,48,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry ffn_down_prefill_mmq64_j80
//! MMQ FFN down projection of the Q8 mid added to the residual rows: one CTA a 64-row x 80-token tile over the whole K.
//! halo ffn_mid: after 1
extern "C" __global__ __launch_bounds__(256,2) void ffn_down_prefill_mmq64_j80(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const u32 ntx=(tokens+79u)/80u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*80u;
    u32 fmt=DOWN_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,80,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,80,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,80,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,80,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry ffn_down_prefill_mmq64_j64
//! MMQ FFN down projection of the Q8 mid added to the residual rows: one CTA a 64-row x 64-token tile over the whole K.
//! halo ffn_mid: after 1
extern "C" __global__ __launch_bounds__(256,2) void ffn_down_prefill_mmq64_j64(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const u32 ntx=(tokens+63u)/64u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*64u;
    u32 fmt=DOWN_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,64,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,64,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,64,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,64,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry ffn_down_prefill_mmq64_j96
//! MMQ FFN down projection of the Q8 mid added to the residual rows: one CTA a 64-row x 96-token tile over the whole K.
//! halo ffn_mid: after 1
extern "C" __global__ __launch_bounds__(256,2) void ffn_down_prefill_mmq64_j96(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const u32 ntx=(tokens+95u)/96u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*96u;
    u32 fmt=DOWN_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,96,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,96,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,96,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,96,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry ffn_down_prefill_mmq64_j112
//! MMQ FFN down projection of the Q8 mid added to the residual rows: one CTA a 64-row x 112-token tile over the whole K.
//! halo ffn_mid: after 1
extern "C" __global__ __launch_bounds__(256,2) void ffn_down_prefill_mmq64_j112(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const u32 ntx=(tokens+111u)/112u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*112u;
    u32 fmt=DOWN_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,112,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,112,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,112,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,112,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry ffn_down_prefill_mmq64_j128
//! MMQ FFN down projection of the Q8 mid added to the residual rows: one CTA a 64-row x 128-token tile over the whole K.
//! halo ffn_mid: after 1
extern "C" __global__ __launch_bounds__(256,2) void ffn_down_prefill_mmq64_j128(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const u32 ntx=(tokens+127u)/128u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*128u;
    u32 fmt=DOWN_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,128,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,128,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,128,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,128,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}

//! entry ffn_down_prefill_mmq64_j192
//! MMQ FFN down projection of the Q8 mid added to the residual rows: one CTA a 64-row x 192-token tile over the whole K.
//! halo ffn_mid: after 1
extern "C" __global__ void ffn_down_prefill_mmq64_j192(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const u32 ntx=(tokens+191u)/192u,tile=blockIdx.x;
    const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*192u;
    u32 fmt=DOWN_FMT[layer_index];
    if(false){}
    else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
    else q38q_poison<Q38Q_RESIDUAL,192,64>((float*)x_rows,HIDDEN,global,tokens,token0);
}
//! entry attn_norm_quant_mma
//! Mixed-format M32 tensor-core prefill stage.
//! produces: quant_cache, ba_x
// The BF16 row feeds only the gated-delta-net layers' beta/alpha slabs (WQKV_FMT 255 marks an attention layer).
extern "C" __global__ void attn_norm_quant_mma(const float4* x_rows,const float4* attn_norm,u32* quant_cache,__nv_bfloat162* ba_x,u32 tokens,float* norm_result,u32 layer_index){
    __shared__ float scratch[NUM_SG];u32 token=blockIdx.x;const float4* x4=x_rows+(size_t)token*H4;
    float rms=rms_scale(x4,threadIdx.x,scratch);__syncthreads();
    __nv_bfloat162* bx=ba_x+(size_t)token*(HIDDEN/2u);const bool gdn=WQKV_FMT[layer_index]!=255u;
    for(u32 word=threadIdx.x;word<HIDDEN/4u;word+=blockDim.x){
        float4 x=x4[word],n=attn_norm[word];float4 v=make_float4(x.x*rms*n.x,x.y*rms*n.y,x.z*rms*n.z,x.w*rms*n.w);
        q38q_quant_word(v,word,tokens,token,(int*)quant_cache);
        if(gdn){bx[2u*word]=__float22bfloat162_rn(make_float2(v.x,v.y));bx[2u*word+1u]=__float22bfloat162_rn(make_float2(v.z,v.w));}
    }
    (void)norm_result;
}
//! entry ffn_norm_quant_mma
//! Mixed-format M32 tensor-core prefill stage.
//! produces: quant_cache
extern "C" __global__ void ffn_norm_quant_mma(const float4* x_rows,const float4* ffn_norm,u32* quant_cache,u32 tokens,float* norm_result){__shared__ float scratch[NUM_SG];u32 token=blockIdx.x;q38_write_norm_quant<HIDDEN>(x_rows+(size_t)token*H4,ffn_norm,quant_cache,tokens,token,scratch);(void)norm_result;}
//! entry gdn_out_quant_mma
//! Gated RMSNorm of the row-parallel delta-rule output plus its Q8 publication.
//! produces: quant_cache
// Gated RMSNorm of the delta-rule output fused with its Q8 publication.
extern "C" __global__ void gdn_out_quant_mma(const float4* attn4_f32,const float* z_cur,const float* ssm_norm,u32* quant_cache,u32 tokens,float* quant_result){
    __shared__ float scratch[NUM_SG];__shared__ float sg_val[NUM_SG*GDN_VHEADS/2u];__shared__ float staged[Q_WIDTH];
    u32 token=blockIdx.x,lidx=threadIdx.x,sg_lane=lidx&31u,sg_id=lidx>>5u,d=lidx&127u;
    const float* raw=(const float*)attn4_f32+(size_t)token*Q_WIDTH;const float* z=z_cur+(size_t)token*GDN_VDIM;
    #pragma unroll
    for(u32 hp=0u;hp<GDN_VHEADS/2u;hp++){
        const u32 h=2u*hp+(lidx>>7u);
        const float od=raw[h*GDN_HDIM+d];
        const float so=warp_sum(od*od);
        if(sg_lane==0u)sg_val[hp*NUM_SG+sg_id]=so;
    }
    __syncthreads();
    #pragma unroll
    for(u32 hp=0u;hp<GDN_VHEADS/2u;hp++){
        const u32 h=2u*hp+(lidx>>7u);
        float osum=0.0f;
        if(sg_lane==0u){u32 j0=(sg_id>>2u)<<2u;for(u32 j=0u;j<4u;j++)osum+=sg_val[hp*NUM_SG+j0+j];}
        osum=bcast0(osum);
        const float orms=rsqrtf(osum/(float)GDN_HDIM+EPS);
        staged[h*GDN_HDIM+d]=raw[h*GDN_HDIM+d]*orms*ssm_norm[d]*silu(z[h*GDN_HDIM+d]);
    }
    __syncthreads();
    q38_write_plain_quant<Q_WIDTH>(staged,quant_cache,tokens,token,scratch);(void)quant_result;
}
//! entry gdn_ba_slab
//! Beta/alpha projection slab: 256 input dims of both BF16 weights against a 64-token tile.
//! granule: 64
//! produces: ba_parts
// Ggml integrates a BF16 weight against the activation converted to BF16 (vec_dot_type).
__device__ __forceinline__ void gba_mma(q38q_t16x8& D,const q38q_t16x8& A,const q38q_t8x8& B){
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        :"+r"(D.x[0]),"+r"(D.x[1]),"+r"(D.x[2]),"+r"(D.x[3])
        :"r"(A.x[0]),"r"(A.x[1]),"r"(A.x[2]),"r"(A.x[3]),"r"(B.x[0]),"r"(B.x[1]));
}
#define GBA_TILE 64u
#define GBA_SLABS 20u
#define GBA_ROWS (2u*GDN_VHEADS)
extern "C" __global__ void gdn_ba_slab(const __nv_bfloat162* ba_x,const uint4* v_weight,float* ba_parts,u32 tokens){
    extern __shared__ int gba_shared[];
    const u32 tile=blockIdx.x,slab=blockIdx.y,token0=tile*GBA_TILE;
    int* tw=gba_shared;int* tx=gba_shared+GBA_ROWS*128u;
    const int* ws=(const int*)v_weight;const int* xs=(const int*)ba_x;
    #pragma unroll
    for(u32 l0=0u;l0<GBA_ROWS*128u;l0+=256u){u32 l=l0+threadIdx.x;tw[l]=ws[(l/128u)*(HIDDEN/2u)+slab*128u+l%128u];}
    #pragma unroll
    for(u32 l0=0u;l0<GBA_TILE*128u;l0+=256u){u32 l=l0+threadIdx.x;u32 t=token0+l/128u;tx[l]=t<tokens?xs[(size_t)t*(HIDDEN/2u)+slab*128u+l%128u]:0;}
    __syncthreads();
    const u32 g=(u32)q38q_warp();
    q38q_t16x8 D[GBA_ROWS/16u];
    #pragma unroll
    for(u32 rb=0u;rb<GBA_ROWS/16u;rb++){
        D[rb].x[0]=0;D[rb].x[1]=0;D[rb].x[2]=0;D[rb].x[3]=0;
        #pragma unroll
        for(u32 k=0u;k<16u;k++){
            q38q_t16x8 A;q38q_t8x8 B;
            q38q_ldmatrix(A,tw+rb*16u*128u+8u*k,128);
            q38q_load_b8(B,tx+g*8u*128u+8u*k,128);
            gba_mma(D[rb],A,B);
        }
    }
    float* out=ba_parts+(size_t)(tile*GBA_SLABS+slab)*GBA_TILE*GBA_ROWS;
    #pragma unroll
    for(u32 rb=0u;rb<GBA_ROWS/16u;rb++){
        #pragma unroll
        for(int l=0;l<4;l++){
            const u32 i=(u32)q38q_c_i(l),j=(u32)q38q_c_j(l);
            out[(g*8u+j)*GBA_ROWS+rb*16u+i]=__uint_as_float((u32)D[rb].x[l]);
        }
    }
}
//! entry gdn_ba_prefill
//! Per-token gated-delta-net prologue: beta/alpha dots, causal conv + SiLU, q/k L2 norms, decay.
//! produces: q_cur, k_cur
// Everything the recurrence consumes per token that does not depend on the recurrent state is token-parallel.
extern "C" __global__ void gdn_ba_prefill(const float* ba_parts,u32 tokens,
    const float* qkv_cur,const float* conv_w,const float* ssm_dt,const float* ssm_a,float* q_cur,float* k_cur,
    const float* conv_state){
    u32 token=blockIdx.x,column=blockIdx.y,lidx=threadIdx.x,lane=lidx&31u,warp=lidx>>5u;
    const float* cs=conv_state;
    __shared__ float sg[2u*NUM_SG];
    float* conv_out=q_cur+(size_t)token*2u*Q_WIDTH;
    if(column<GDN_KHEADS/2u){
        // Column c owns key heads 2c and 2c+1: lanes of warps 0-3 their q dims, warps 4-7 their k dims.
        const bool is_k=lidx>=GDN_HDIM;const u32 d=is_k?lidx-GDN_HDIM:lidx;
        float v[2];
        #pragma unroll
        for(u32 i=0u;i<2u;i++){
            const u32 c=(is_k?GDN_KDIM:0u)+(column*2u+i)*GDN_HDIM+d;
            v[i]=silu(conv_prompt_channel(c,token,conv_w,qkv_cur,cs));
            const float s=warp_sum(v[i]*v[i]);
            if(lane==0u)sg[i*NUM_SG+warp]=s;
        }
        __syncthreads();
        #pragma unroll
        for(u32 i=0u;i<2u;i++){
            float sum=0.0f;
            if(lane==0u){u32 w0=is_k?4u:0u;for(u32 j=0u;j<GDN_HDIM/32u;j+=1u)sum+=sg[i*NUM_SG+w0+j];}
            sum=bcast0(sum);
            const float scale=is_k?1.0f/fmaxf(sqrtf(sum),EPS):1.0f/fmaxf(sqrtf(sum),EPS)*rsqrtf((float)GDN_HDIM);
            conv_out[(is_k?GDN_KDIM:0u)+(column*2u+i)*GDN_HDIM+d]=v[i]*scale;
        }
        return;
    }
    // Two beta/alpha columns
    u32 half=column-GDN_KHEADS/2u;
    u32 task=warp+NUM_SG*half;
    if(task<(GDN_VHEADS+3u)/4u){
        const u32 tt=token/GBA_TILE;const size_t cell=(size_t)(token-tt*GBA_TILE)*GBA_ROWS+4u*task;
        float4 b=make_float4(0,0,0,0),a=make_float4(0,0,0,0);
        #pragma unroll
        for(u32 sl=0u;sl<GBA_SLABS;sl++){
            const float* pp=ba_parts+(size_t)(tt*GBA_SLABS+sl)*GBA_TILE*GBA_ROWS+cell;
            b=make_float4(b.x+pp[0],b.y+pp[1],b.z+pp[2],b.w+pp[3]);
            a=make_float4(a.x+pp[GDN_VHEADS],a.y+pp[GDN_VHEADS+1u],a.z+pp[GDN_VHEADS+2u],a.w+pp[GDN_VHEADS+3u]);
        }
        u32 r=4u*task;
        // Per-head decay scalars in double.
        float4 bb=b,ab=a;
        if(lane<4u){
            u32 h=r+lane;const float* bv=&bb.x;const float* av=&ab.x;float* dec=k_cur+(size_t)token*KV_WIDTH;
            double alpha=(double)av[lane]+(double)ssm_dt[h];
            double sp=alpha>20.0?alpha:log(1.0+exp(alpha));  // ggml softplus
            double g_h=(double)ssm_a[h]*sp;
            dec[h]=(float)exp(g_h);
            dec[GDN_VHEADS+h]=(float)(1.0/(1.0+exp(-(double)bv[lane])));
        }
    }
    if(lidx<GDN_HDIM){
        for(u32 h=half*(GDN_VHEADS/2u);h<(half+1u)*(GDN_VHEADS/2u);h++)
            conv_out[2u*GDN_KDIM+h*GDN_HDIM+lidx]=silu(conv_prompt_channel(2u*GDN_KDIM+h*GDN_HDIM+lidx,token,conv_w,qkv_cur,cs));
    }
}
//! entry qkv_prefill_mmq64_j48
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (half, into the cache), token tile 48.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j48(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,__half* kvq,u32 max_seq,u32 tokens,u32 request_last_prompt_position,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+47u)/48u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*48u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,48,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,48,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;__half* v_out=kvq+(size_t)(max_seq+prompt_base(request_last_prompt_position,tokens))*KV_WIDTH;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_HALF,48,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry qkv_prefill_mmq64_j48_q8
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (f32 rows into v_cur, for the q8_0 cache), token tile 48.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur, v_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j48_q8(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,float* v_cur,u32 tokens,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+47u)/48u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*48u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,48,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,48,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;float* v_out=v_cur;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_LINEAR,48,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry gdn_proj_mmq64_j48
//! MMQ gated-delta-net input projections: conv Q/K/V row tiles, then Z, token tile 48.
//! halo quant_cache: after 256
//! produces: qkv_cur, z_cur
extern "C" __global__ __launch_bounds__(256,2) void gdn_proj_mmq64_j48(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,float* qkv_cur,float* z_cur,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+47u)/48u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*48u;
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,48,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,48,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,48,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,48,64>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,48,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,48,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,48,64>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }
}
//! entry ffn_gateup_gate_mmq64_j48
//! MMQ FFN gate projection into the f32 gate plane, token tile 48.
//! halo quant_cache: after 256
//! produces: gate_f32
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_gate_mmq64_j48(const u32* quant_cache,const uint4* ffn_gate_weight,float* gate_f32,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+47u)/48u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*48u;
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,48,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,48,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,48,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,48,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,48,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,48,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,48,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,48,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,48,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,48,64>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }
}
//! entry ffn_gateup_up_mid_mmq64_j48
//! MMQ FFN up projection publishing the SwiGLU mid's Q8 words against the gate plane, token tile 48.
//! halo quant_cache: after 256
//! produces: ffn_mid
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_up_mid_mmq64_j48(const u32* quant_cache,const uint4* ffn_up_weight,const float* gate_f32,u32* ffn_mid,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+47u)/48u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*48u;
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,48,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,48,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,48,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,48,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,48,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,48,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,48,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<48,64>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }
}
//! entry qkv_prefill_mmq64_j80
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (half, into the cache), token tile 80.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j80(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,__half* kvq,u32 max_seq,u32 tokens,u32 request_last_prompt_position,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+79u)/80u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*80u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,80,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,80,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;__half* v_out=kvq+(size_t)(max_seq+prompt_base(request_last_prompt_position,tokens))*KV_WIDTH;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_HALF,80,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}

//! entry qkv_prefill_mmq64_j64
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (half, into the cache), token tile 64.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j64(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,__half* kvq,u32 max_seq,u32 tokens,u32 request_last_prompt_position,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+63u)/64u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*64u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,64,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,64,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;__half* v_out=kvq+(size_t)(max_seq+prompt_base(request_last_prompt_position,tokens))*KV_WIDTH;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_HALF,64,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}

//! entry qkv_prefill_mmq64_j96
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (half, into the cache), token tile 96.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j96(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,__half* kvq,u32 max_seq,u32 tokens,u32 request_last_prompt_position,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+95u)/96u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*96u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,96,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,96,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;__half* v_out=kvq+(size_t)(max_seq+prompt_base(request_last_prompt_position,tokens))*KV_WIDTH;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_HALF,96,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}

//! entry qkv_prefill_mmq64_j112
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (half, into the cache), token tile 112.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j112(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,__half* kvq,u32 max_seq,u32 tokens,u32 request_last_prompt_position,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+111u)/112u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*112u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,112,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,112,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;__half* v_out=kvq+(size_t)(max_seq+prompt_base(request_last_prompt_position,tokens))*KV_WIDTH;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_HALF,112,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry qkv_prefill_mmq64_j80_q8
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (f32 rows into v_cur, for the q8_0 cache), token tile 80.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur, v_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j80_q8(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,float* v_cur,u32 tokens,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+79u)/80u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*80u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,80,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,80,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;float* v_out=v_cur;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_LINEAR,80,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}

//! entry qkv_prefill_mmq64_j64_q8
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (f32 rows into v_cur, for the q8_0 cache), token tile 64.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur, v_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j64_q8(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,float* v_cur,u32 tokens,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+63u)/64u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*64u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,64,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,64,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;float* v_out=v_cur;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_LINEAR,64,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}

//! entry qkv_prefill_mmq64_j96_q8
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (f32 rows into v_cur, for the q8_0 cache), token tile 96.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur, v_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j96_q8(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,float* v_cur,u32 tokens,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+95u)/96u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*96u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,96,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,96,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;float* v_out=v_cur;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_LINEAR,96,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}

//! entry qkv_prefill_mmq64_j112_q8
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (f32 rows into v_cur, for the q8_0 cache), token tile 112.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur, v_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j112_q8(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,float* v_cur,u32 tokens,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+111u)/112u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*112u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,112,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,112,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;float* v_out=v_cur;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_LINEAR,112,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry gdn_proj_mmq64_j80
//! MMQ gated-delta-net input projections: conv Q/K/V row tiles, then Z, token tile 80.
//! halo quant_cache: after 256
//! produces: qkv_cur, z_cur
extern "C" __global__ __launch_bounds__(256,2) void gdn_proj_mmq64_j80(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,float* qkv_cur,float* z_cur,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+79u)/80u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*80u;
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,80,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,80,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,80,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,80,64>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,80,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,80,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,80,64>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }
}

//! entry gdn_proj_mmq64_j64
//! MMQ gated-delta-net input projections: conv Q/K/V row tiles, then Z, token tile 64.
//! halo quant_cache: after 256
//! produces: qkv_cur, z_cur
extern "C" __global__ __launch_bounds__(256,2) void gdn_proj_mmq64_j64(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,float* qkv_cur,float* z_cur,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+63u)/64u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*64u;
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,64,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,64,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,64,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,64,64>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,64,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,64,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,64,64>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }
}

//! entry gdn_proj_mmq64_j96
//! MMQ gated-delta-net input projections: conv Q/K/V row tiles, then Z, token tile 96.
//! halo quant_cache: after 256
//! produces: qkv_cur, z_cur
extern "C" __global__ __launch_bounds__(256,2) void gdn_proj_mmq64_j96(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,float* qkv_cur,float* z_cur,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+95u)/96u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*96u;
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,96,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,96,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,96,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,96,64>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,96,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,96,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,96,64>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }
}

//! entry gdn_proj_mmq64_j112
//! MMQ gated-delta-net input projections: conv Q/K/V row tiles, then Z, token tile 112.
//! halo quant_cache: after 256
//! produces: qkv_cur, z_cur
extern "C" __global__ __launch_bounds__(256,2) void gdn_proj_mmq64_j112(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,float* qkv_cur,float* z_cur,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+111u)/112u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*112u;
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,112,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,112,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,112,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,112,64>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,112,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,112,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,112,64>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }
}
//! entry ffn_gateup_gate_mmq64_j80
//! MMQ FFN gate projection into the f32 gate plane, token tile 80.
//! halo quant_cache: after 256
//! produces: gate_f32
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_gate_mmq64_j80(const u32* quant_cache,const uint4* ffn_gate_weight,float* gate_f32,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+79u)/80u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*80u;
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,80,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,80,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,80,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,80,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,80,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,80,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,80,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,80,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,80,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,80,64>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }
}

//! entry ffn_gateup_gate_mmq64_j64
//! MMQ FFN gate projection into the f32 gate plane, token tile 64.
//! halo quant_cache: after 256
//! produces: gate_f32
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_gate_mmq64_j64(const u32* quant_cache,const uint4* ffn_gate_weight,float* gate_f32,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+63u)/64u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*64u;
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,64,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,64,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,64,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,64,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,64,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,64,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,64,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,64,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,64,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,64,64>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }
}

//! entry ffn_gateup_gate_mmq64_j96
//! MMQ FFN gate projection into the f32 gate plane, token tile 96.
//! halo quant_cache: after 256
//! produces: gate_f32
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_gate_mmq64_j96(const u32* quant_cache,const uint4* ffn_gate_weight,float* gate_f32,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+95u)/96u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*96u;
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,96,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,96,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,96,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,96,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,96,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,96,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,96,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,96,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,96,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,96,64>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }
}

//! entry ffn_gateup_gate_mmq64_j112
//! MMQ FFN gate projection into the f32 gate plane, token tile 112.
//! halo quant_cache: after 256
//! produces: gate_f32
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_gate_mmq64_j112(const u32* quant_cache,const uint4* ffn_gate_weight,float* gate_f32,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+111u)/112u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*112u;
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,112,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,112,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,112,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,112,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,112,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,112,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,112,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,112,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,112,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,112,64>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }
}
//! entry ffn_gateup_up_mid_mmq64_j80
//! MMQ FFN up projection publishing the SwiGLU mid's Q8 words against the gate plane, token tile 80.
//! halo quant_cache: after 256
//! produces: ffn_mid
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_up_mid_mmq64_j80(const u32* quant_cache,const uint4* ffn_up_weight,const float* gate_f32,u32* ffn_mid,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+79u)/80u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*80u;
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,80,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,80,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,80,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,80,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,80,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,80,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,80,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<80,64>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }
}

//! entry ffn_gateup_up_mid_mmq64_j64
//! MMQ FFN up projection publishing the SwiGLU mid's Q8 words against the gate plane, token tile 64.
//! halo quant_cache: after 256
//! produces: ffn_mid
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_up_mid_mmq64_j64(const u32* quant_cache,const uint4* ffn_up_weight,const float* gate_f32,u32* ffn_mid,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+63u)/64u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*64u;
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,64,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,64,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,64,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,64,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,64,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,64,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,64,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<64,64>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }
}

//! entry ffn_gateup_up_mid_mmq64_j96
//! MMQ FFN up projection publishing the SwiGLU mid's Q8 words against the gate plane, token tile 96.
//! halo quant_cache: after 256
//! produces: ffn_mid
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_up_mid_mmq64_j96(const u32* quant_cache,const uint4* ffn_up_weight,const float* gate_f32,u32* ffn_mid,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+95u)/96u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*96u;
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,96,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,96,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,96,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,96,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,96,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,96,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,96,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<96,64>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }
}

//! entry ffn_gateup_up_mid_mmq64_j112
//! MMQ FFN up projection publishing the SwiGLU mid's Q8 words against the gate plane, token tile 112.
//! halo quant_cache: after 256
//! produces: ffn_mid
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_up_mid_mmq64_j112(const u32* quant_cache,const uint4* ffn_up_weight,const float* gate_f32,u32* ffn_mid,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+111u)/112u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*112u;
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,112,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,112,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,112,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,112,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,112,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,112,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,112,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<112,64>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }
}
//! entry qkv_prefill_mmq64_j128
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (half, into the cache), token tile 128.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j128(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,__half* kvq,u32 max_seq,u32 tokens,u32 request_last_prompt_position,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+127u)/128u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*128u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,128,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,128,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;__half* v_out=kvq+(size_t)(max_seq+prompt_base(request_last_prompt_position,tokens))*KV_WIDTH;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_HALF,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_HALF,128,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry qkv_prefill_mmq64_j128_q8
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (f32 rows into v_cur, for the q8_0 cache), token tile 128.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur, v_cur
extern "C" __global__ __launch_bounds__(256,2) void qkv_prefill_mmq64_j128_q8(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,float* v_cur,u32 tokens,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+127u)/128u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*128u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_LINEAR,64>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,128,64>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_LINEAR,64>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,128,64>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;float* v_out=v_cur;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_LINEAR,64>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_LINEAR,128,64>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry gdn_proj_mmq64_j128
//! MMQ gated-delta-net input projections: conv Q/K/V row tiles, then Z, token tile 128.
//! halo quant_cache: after 256
//! produces: qkv_cur, z_cur
extern "C" __global__ __launch_bounds__(256,2) void gdn_proj_mmq64_j128(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,float* qkv_cur,float* z_cur,u32 tokens,u32 layer_index){
    const u32 ntx=(tokens+127u)/128u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*128u;
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,128,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,128,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,128,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,128,64>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,128,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,128,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,128,64>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }
}
//! entry ffn_gateup_gate_mmq64_j128
//! MMQ FFN gate projection into the f32 gate plane, token tile 128.
//! halo quant_cache: after 256
//! produces: gate_f32
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_gate_mmq64_j128(const u32* quant_cache,const uint4* ffn_gate_weight,float* gate_f32,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+127u)/128u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*128u;
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,128,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,128,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,128,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,128,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,128,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,128,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,128,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,128,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,128,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,128,64>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }
}
//! entry ffn_gateup_up_mid_mmq64_j128
//! MMQ FFN up projection publishing the SwiGLU mid's Q8 words against the gate plane, token tile 128.
//! halo quant_cache: after 256
//! produces: ffn_mid
extern "C" __global__ __launch_bounds__(256,2) void ffn_gateup_up_mid_mmq64_j128(const u32* quant_cache,const uint4* ffn_up_weight,const float* gate_f32,u32* ffn_mid,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const u32 ntx=(tokens+127u)/128u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*64u,token0=(tile%ntx)*128u;
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,128,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,128,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,128,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,128,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,128,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,128,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,128,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<128,64>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }
}
//! entry qkv_prefill_mmq_j192
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (half, into the cache), token tile 192.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur
extern "C" __global__ void qkv_prefill_mmq_j192(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,__half* kvq,u32 max_seq,u32 tokens,u32 request_last_prompt_position,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+191u)/192u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*(u32)Q38Q_I,token0=(tile%ntx)*192u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,192>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,192>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;__half* v_out=kvq+(size_t)(max_seq+prompt_base(request_last_prompt_position,tokens))*KV_WIDTH;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_HALF,192>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry qkv_prefill_mmq_j224
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (half, into the cache), token tile 224.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur
extern "C" __global__ void qkv_prefill_mmq_j224(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,__half* kvq,u32 max_seq,u32 tokens,u32 request_last_prompt_position,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+223u)/224u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*(u32)Q38Q_I,token0=(tile%ntx)*224u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,224>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,224>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;__half* v_out=kvq+(size_t)(max_seq+prompt_base(request_last_prompt_position,tokens))*KV_WIDTH;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_HALF,224>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}

//! entry qkv_prefill_mmq_j160
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (half, into the cache), token tile 160.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur
extern "C" __global__ void qkv_prefill_mmq_j160(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,__half* kvq,u32 max_seq,u32 tokens,u32 request_last_prompt_position,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+159u)/160u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*(u32)Q38Q_I,token0=(tile%ntx)*160u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,160>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,160>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;__half* v_out=kvq+(size_t)(max_seq+prompt_base(request_last_prompt_position,tokens))*KV_WIDTH;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_HALF>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_HALF,160>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry qkv_prefill_mmq_j192_q8
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (f32 rows into v_cur, for the q8_0 cache), token tile 192.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur, v_cur
extern "C" __global__ void qkv_prefill_mmq_j192_q8(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,float* v_cur,u32 tokens,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+191u)/192u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*(u32)Q38Q_I,token0=(tile%ntx)*192u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,192>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,192>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;float* v_out=v_cur;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_LINEAR,192>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry qkv_prefill_mmq_j224_q8
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (f32 rows into v_cur, for the q8_0 cache), token tile 224.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur, v_cur
extern "C" __global__ void qkv_prefill_mmq_j224_q8(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,float* v_cur,u32 tokens,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+223u)/224u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*(u32)Q38Q_I,token0=(tile%ntx)*224u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,224>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,224>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;float* v_out=v_cur;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_LINEAR,224>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}

//! entry qkv_prefill_mmq_j160_q8
//! MMQ Q/K/V projection: row tiles cover Q+gate, then K, then V (f32 rows into v_cur, for the q8_0 cache), token tile 160.
//! halo quant_cache: after 256
//! produces: q_cur, k_cur, v_cur
extern "C" __global__ void qkv_prefill_mmq_j160_q8(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,const uint4* v_weight,float* q_cur,float* k_cur,float* v_cur,u32 tokens,u32 layer_index,const __half* lora_qkv_b,const u32* lora_prompt){
    const LoraOut lora{lora_qkv_b,lora_prompt,tokens};
    const u32 ntx=(tokens+159u)/160u;
    const u32 tile=blockIdx.x;
    {
        const u32 global=(tile/ntx)*(u32)Q38Q_I,token0=(tile%ntx)*160u;
        if(global<2u*Q_WIDTH){
            u32 fmt=QG_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR>(q_weight,2u*Q_WIDTH,HIDDEN,(const int*)quant_cache,q_cur,2u*Q_WIDTH,global,global,tokens,token0,lora);
            else q38q_poison<Q38Q_LINEAR,160>(q_cur,2u*Q_WIDTH,global,tokens,token0);
        }else if(global<2u*Q_WIDTH+KV_WIDTH){
            u32 row=global-2u*Q_WIDTH;
            u32 fmt=K_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR>(k_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,k_cur,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH,1u));
            else q38q_poison<Q38Q_LINEAR,160>(k_cur,KV_WIDTH,row,tokens,token0);
        }else{
            u32 row=global-2u*Q_WIDTH-KV_WIDTH;float* v_out=v_cur;
            u32 fmt=V_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR>(v_weight,KV_WIDTH,HIDDEN,(const int*)quant_cache,v_out,KV_WIDTH,row,row,tokens,token0,lora.at(2u*Q_WIDTH+KV_WIDTH,2u));
            else q38q_poison<Q38Q_LINEAR,160>(v_out,KV_WIDTH,row,tokens,token0);
        }
    }
}
//! entry gdn_proj_mmq_j192
//! MMQ gated-delta-net input projections: conv Q/K/V row tiles, then Z, token tile 192.
//! halo quant_cache: after 256
//! produces: qkv_cur, z_cur
extern "C" __global__ void gdn_proj_mmq_j192(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,float* qkv_cur,float* z_cur,u32 tokens,u32 layer_index){
    const q38q_wide_at at=q38q_wide_tile<192>((CONV_DIM+GDN_VDIM)/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,192,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,192,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,192>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,192,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,192>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }else{
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,192,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,192,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,192,64>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,192,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,192,64>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }
}
//! entry gdn_proj_mmq_j224
//! MMQ gated-delta-net input projections: conv Q/K/V row tiles, then Z, token tile 224.
//! halo quant_cache: after 256
//! produces: qkv_cur, z_cur
extern "C" __global__ void gdn_proj_mmq_j224(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,float* qkv_cur,float* z_cur,u32 tokens,u32 layer_index){
    const q38q_wide_at at=q38q_wide_tile<224>((CONV_DIM+GDN_VDIM)/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,224,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,224,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,224>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,224,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,224>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }else{
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,224,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,224,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,224,64>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,224,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,224,64>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }
}

//! entry gdn_proj_mmq_j160
//! MMQ gated-delta-net input projections: conv Q/K/V row tiles, then Z, token tile 160.
//! halo quant_cache: after 256
//! produces: qkv_cur, z_cur
extern "C" __global__ void gdn_proj_mmq_j160(const u32* quant_cache,const uint4* q_weight,const uint4* k_weight,float* qkv_cur,float* z_cur,u32 tokens,u32 layer_index){
    const q38q_wide_at at=q38q_wide_tile<160>((CONV_DIM+GDN_VDIM)/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,160,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,160,Q38Q_LINEAR>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,160>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,160,Q38Q_LINEAR>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,160>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }else{
        if(global<CONV_DIM){
            u32 fmt=WQKV_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,160,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,160,Q38Q_LINEAR,64>(q_weight,CONV_DIM,HIDDEN,(const int*)quant_cache,qkv_cur,CONV_DIM,global,global,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,160,64>(qkv_cur,CONV_DIM,global,tokens,token0);
        }else{
            u32 row=global-CONV_DIM;
            u32 fmt=Z_FMT[layer_index];
            if(false){}
            else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,160,Q38Q_LINEAR,64>(k_weight,GDN_VDIM,HIDDEN,(const int*)quant_cache,z_cur,GDN_VDIM,row,row,tokens,token0);
            else q38q_poison<Q38Q_LINEAR,160,64>(z_cur,GDN_VDIM,row,tokens,token0);
        }
    }
}
//! entry attn_out_prefill_mmq_j192
//! MMQ attention output projection added to the residual rows, token tile 192.
//! halo quant_cache: after 256
extern "C" __global__ void attn_out_prefill_mmq_j192(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<192>(HIDDEN/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=O_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,192>((float*)x_rows,HIDDEN,global,tokens,token0);
    }else{
        u32 fmt=O_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,192,64>((float*)x_rows,HIDDEN,global,tokens,token0);
    }
}
//! entry attn_out_prefill_mmq_j224
//! MMQ attention output projection added to the residual rows, token tile 224.
//! halo quant_cache: after 256
extern "C" __global__ void attn_out_prefill_mmq_j224(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<224>(HIDDEN/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=O_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,224>((float*)x_rows,HIDDEN,global,tokens,token0);
    }else{
        u32 fmt=O_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,224,64>((float*)x_rows,HIDDEN,global,tokens,token0);
    }
}

//! entry attn_out_prefill_mmq_j160
//! MMQ attention output projection added to the residual rows, token tile 160.
//! halo quant_cache: after 256
extern "C" __global__ void attn_out_prefill_mmq_j160(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_out_b,const u32* lora_prompt){
    const LoraOut lora{lora_out_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<160>(HIDDEN/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=O_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,160>((float*)x_rows,HIDDEN,global,tokens,token0);
    }else{
        u32 fmt=O_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,160,64>((float*)x_rows,HIDDEN,global,tokens,token0);
    }
}
//! entry proj_out_prefill_mmq_j192
//! MMQ gated-delta-net output projection added to the residual rows, token tile 192.
//! halo quant_cache: after 256
extern "C" __global__ void proj_out_prefill_mmq_j192(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const q38q_wide_at at=q38q_wide_tile<192>(HIDDEN/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=SSMO_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else q38q_poison<Q38Q_RESIDUAL,192>((float*)x_rows,HIDDEN,global,tokens,token0);
    }else{
        u32 fmt=SSMO_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else q38q_poison<Q38Q_RESIDUAL,192,64>((float*)x_rows,HIDDEN,global,tokens,token0);
    }
}
//! entry proj_out_prefill_mmq_j224
//! MMQ gated-delta-net output projection added to the residual rows, token tile 224.
//! halo quant_cache: after 256
extern "C" __global__ void proj_out_prefill_mmq_j224(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const q38q_wide_at at=q38q_wide_tile<224>(HIDDEN/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=SSMO_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else q38q_poison<Q38Q_RESIDUAL,224>((float*)x_rows,HIDDEN,global,tokens,token0);
    }else{
        u32 fmt=SSMO_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else q38q_poison<Q38Q_RESIDUAL,224,64>((float*)x_rows,HIDDEN,global,tokens,token0);
    }
}

//! entry proj_out_prefill_mmq_j160
//! MMQ gated-delta-net output projection added to the residual rows, token tile 160.
//! halo quant_cache: after 256
extern "C" __global__ void proj_out_prefill_mmq_j160(const u32* quant_cache,const uint4* o_w,float4* x_rows,u32 tokens,u32 layer_index){
    const q38q_wide_at at=q38q_wide_tile<160>(HIDDEN/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=SSMO_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_RESIDUAL>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else q38q_poison<Q38Q_RESIDUAL,160>((float*)x_rows,HIDDEN,global,tokens,token0);
    }else{
        u32 fmt=SSMO_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_RESIDUAL,64>(o_w,HIDDEN,Q_WIDTH,(const int*)quant_cache,(float*)x_rows,HIDDEN,global,global,tokens,token0);
        else q38q_poison<Q38Q_RESIDUAL,160,64>((float*)x_rows,HIDDEN,global,tokens,token0);
    }
}
//! entry ffn_gateup_gate_mmq_j192
//! MMQ FFN gate projection into the f32 gate plane, token tile 192.
//! halo quant_cache: after 256
//! produces: gate_f32
extern "C" __global__ void ffn_gateup_gate_mmq_j192(const u32* quant_cache,const uint4* ffn_gate_weight,float* gate_f32,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<192>(INTERMEDIATE/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,192,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,192,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,192,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,192,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,192>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }else{
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,192,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,192,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,192,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,192,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,192,64>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }
}
//! entry ffn_gateup_gate_mmq_j224
//! MMQ FFN gate projection into the f32 gate plane, token tile 224.
//! halo quant_cache: after 256
//! produces: gate_f32
extern "C" __global__ void ffn_gateup_gate_mmq_j224(const u32* quant_cache,const uint4* ffn_gate_weight,float* gate_f32,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<224>(INTERMEDIATE/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,224,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,224,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,224,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,224,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,224>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }else{
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,224,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,224,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,224,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,224,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,224,64>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }
}

//! entry ffn_gateup_gate_mmq_j160
//! MMQ FFN gate projection into the f32 gate plane, token tile 160.
//! halo quant_cache: after 256
//! produces: gate_f32
extern "C" __global__ void ffn_gateup_gate_mmq_j160(const u32* quant_cache,const uint4* ffn_gate_weight,float* gate_f32,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<160>(INTERMEDIATE/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,160,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,160,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,160,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,160,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_LINEAR>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,160>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }else{
        u32 fmt=GATE_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,160,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,160,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ1M)q38q_tile<FMT_IQ1M,160,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XXS)q38q_tile<FMT_IQ2XXS,160,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_LINEAR,64>(ffn_gate_weight,INTERMEDIATE,HIDDEN,(const int*)quant_cache,gate_f32,INTERMEDIATE,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_LINEAR,160,64>(gate_f32,INTERMEDIATE,global,tokens,token0);
    }
}
//! entry ffn_gateup_up_mid_mmq_j192
//! MMQ FFN up projection publishing the SwiGLU mid's Q8 words against the gate plane, token tile 192.
//! halo quant_cache: after 256
//! produces: ffn_mid
extern "C" __global__ void ffn_gateup_up_mid_mmq_j192(const u32* quant_cache,const uint4* ffn_up_weight,const float* gate_f32,u32* ffn_mid,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<192>(INTERMEDIATE/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,192>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,192>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,192>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,192>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,192>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,192>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,192>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<192>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }else{
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,192,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,192,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,192,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,192,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,192,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,192,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,192,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<192,64>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }
}
//! entry ffn_gateup_up_mid_mmq_j224
//! MMQ FFN up projection publishing the SwiGLU mid's Q8 words against the gate plane, token tile 224.
//! halo quant_cache: after 256
//! produces: ffn_mid
extern "C" __global__ void ffn_gateup_up_mid_mmq_j224(const u32* quant_cache,const uint4* ffn_up_weight,const float* gate_f32,u32* ffn_mid,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<224>(INTERMEDIATE/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,224>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,224>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,224>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,224>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,224>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,224>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,224>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<224>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }else{
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,224,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,224,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,224,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,224,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,224,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,224,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,224,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<224,64>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }
}

//! entry ffn_gateup_up_mid_mmq_j160
//! MMQ FFN up projection publishing the SwiGLU mid's Q8 words against the gate plane, token tile 160.
//! halo quant_cache: after 256
//! produces: ffn_mid
extern "C" __global__ void ffn_gateup_up_mid_mmq_j160(const u32* quant_cache,const uint4* ffn_up_weight,const float* gate_f32,u32* ffn_mid,u32 tokens,u32 layer_index,const __half* lora_ffn_b,const u32* lora_prompt){
    const LoraOut lora{lora_ffn_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<160>(INTERMEDIATE/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,160>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,160>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,160>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,160>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,160>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,160>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,160>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<160>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }else{
        u32 fmt=UP_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_up_mid_tile<FMT_IQ3S_AL,160,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ3XXS_AL)q38q_up_mid_tile<FMT_IQ3XXS_AL,160,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ4XS_AL)q38q_up_mid_tile<FMT_IQ4XS_AL,160,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2S)q38q_up_mid_tile<FMT_IQ2S,160,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_Q4K_AL)q38q_up_mid_tile<FMT_Q4K_AL,160,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XXS)q38q_up_mid_tile<FMT_IQ2XXS,160,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else if(fmt==FMT_IQ2XS)q38q_up_mid_tile<FMT_IQ2XS,160,64>(ffn_up_weight,(const int*)quant_cache,gate_f32,(int*)ffn_mid,global,tokens,token0,lora.at(INTERMEDIATE,1u));
        else q38q_up_mid_poison<160,64>(gate_f32,(int*)ffn_mid,global,tokens,token0);
    }
}
//! entry ffn_down_prefill_mmq_j192
//! MMQ FFN down projection of the Q8 mid added to the residual rows, token tile 192.
//! halo ffn_mid: after 1
extern "C" __global__ void ffn_down_prefill_mmq_j192(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<192>(HIDDEN/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=DOWN_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,192,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,192,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,192>((float*)x_rows,HIDDEN,global,tokens,token0);
    }else{
        u32 fmt=DOWN_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,192,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,192,64>((float*)x_rows,HIDDEN,global,tokens,token0);
    }
}
//! entry ffn_down_prefill_mmq_j224
//! MMQ FFN down projection of the Q8 mid added to the residual rows, token tile 224.
//! halo ffn_mid: after 1
extern "C" __global__ void ffn_down_prefill_mmq_j224(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<224>(HIDDEN/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=DOWN_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,224,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,224,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,224>((float*)x_rows,HIDDEN,global,tokens,token0);
    }else{
        u32 fmt=DOWN_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,224,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,224,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,224,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,224,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,224,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,224,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,224,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,224,64>((float*)x_rows,HIDDEN,global,tokens,token0);
    }
}

//! entry ffn_down_prefill_mmq_j160
//! MMQ FFN down projection of the Q8 mid added to the residual rows, token tile 160.
//! halo ffn_mid: after 1
extern "C" __global__ void ffn_down_prefill_mmq_j160(const u32* ffn_mid,const uint4* ffn_down_weight,float4* x_rows,u32 tokens,u32 layer_index,const __half* lora_down_b,const u32* lora_prompt){
    const LoraOut lora{lora_down_b,lora_prompt,tokens};
    const q38q_wide_at at=q38q_wide_tile<160>(HIDDEN/128u,tokens);
    const u32 global=at.row0,token0=at.token0;
    if(!at.half){
        u32 fmt=DOWN_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,160,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,160,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_RESIDUAL>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,160>((float*)x_rows,HIDDEN,global,tokens,token0);
    }else{
        u32 fmt=DOWN_FMT[layer_index];
        if(false){}
        else if(fmt==FMT_IQ3S_AL)q38q_tile<FMT_IQ3S_AL,160,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ4XS_AL)q38q_tile<FMT_IQ4XS_AL,160,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ3XXS_AL)q38q_tile<FMT_IQ3XXS_AL,160,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q4K_AL)q38q_tile<FMT_Q4K_AL,160,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2S)q38q_tile<FMT_IQ2S,160,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_IQ2XS)q38q_tile<FMT_IQ2XS,160,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else if(fmt==FMT_Q2K)q38q_tile<FMT_Q2K,160,Q38Q_RESIDUAL,64>(ffn_down_weight,HIDDEN,INTERMEDIATE,(const int*)ffn_mid,(float*)x_rows,HIDDEN,global,global,tokens,token0,lora);
        else q38q_poison<Q38Q_RESIDUAL,160,64>((float*)x_rows,HIDDEN,global,tokens,token0);
    }
}
