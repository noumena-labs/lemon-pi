#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Qwen3.8-27B GSQ/RCO mixed-format Metal decode with DSpine draft-tree verification of up to MTP_ROWS target rows.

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
// The M4 build verifies eight rows.
constant uint MTP_ROWS = 8u;
constant uint MTP_SLOTS = MTP_ROWS + 1u;
// The verifier tile's row groups (lanes.metalh): rows 8 g .. 8 g + 7, the MMA's N dimension.
constant uint MTP_RG = MTP_ROWS / 8u;
inline uint mtp_rgs(uint verify_rows) { return (min(verify_rows, MTP_ROWS) + 7u) / 8u; }

//! plane mtp_rtree: 16 * 4 * 4 bytes
//! plane mtp_depth: 2 * 4 bytes
// The decode region of the next token (sample.metalh): set by the prompt pass, advanced over committed tokens.
//! plane sample_region: 4 bytes
// The sequence's ids by position: the prompt rows' decode regions are read from it (prefill.metal prompt_regions).
//! plane seq_tok: 4 bytes per 1 positions after 32
constant uint CONV_SLOT_WORDS = CONV_DIM * 3u;
constant uint NUM_VOCAB_WGS = 960u;
constant float EPS = 1e-6f;
constant float NEG_INF = -3.4e38f;
constant uint BPR_H = 160u;
constant uint H4 = 1280u;
constant uint Q4 = 1536u;
constant uint BPR_QW = 192u;
constant uint BPR_I = 544u;
constant uint HD4 = 64u;

// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/mixed.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/lanes.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/lora.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/gdn.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/attention.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/zha.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m4-metal/metal/sample.metalh"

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

inline float silu(float v) { return v / (1.0f + exp(-v)); }
inline float sigmoid_f(float v) { return 1.0f / (1.0f + exp(-v)); }
inline bool better_value(float v, uint i, float cv, uint ci) {
    return v > cv || (v == cv && i < ci);
}
inline float4 load_h4(device const half* h, uint i) {
    return float4(h[4u*i], h[4u*i+1u], h[4u*i+2u], h[4u*i+3u]);
}
inline float iq2s_embedding_value(device const uchar* raw, uint token, uint element) {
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
inline void decode_embedding(uint token, uint lidx, device const uint* embd_q, device float4* x4) {
    device const uchar* raw=reinterpret_cast<device const uchar*>(embd_q);
    for (uint w=lidx;w<H4;w+=WG_SIZE) {
        uint e=4u*w;
        x4[w]=float4(iq2s_embedding_value(raw,token,e),iq2s_embedding_value(raw,token,e+1u),
                     iq2s_embedding_value(raw,token,e+2u),iq2s_embedding_value(raw,token,e+3u));
    }
}
inline float bf16_to_float(ushort v) { return as_type<float>(uint(v)<<16u); }
inline float round_bf16(float v) {
    uint u=as_type<uint>(v); u += 0x7fffu+((u>>16u)&1u); return as_type<float>(u&0xffff0000u);
}
inline float conv_channel(uint c, device const float* state, device const float* w,
                          device const float* cur) {
    return state[c*3u]*w[c*4u]+state[c*3u+1u]*w[c*4u+1u]
         + state[c*3u+2u]*w[c*4u+2u]+cur[c]*w[c*4u+3u];
}
inline uint mtp_row_slot(uint committed,uint row) { return (committed+1u+row)%MTP_SLOTS; }
// The verification rows are a draft tree: mtp_rtree holds, in four words a row, its token.
constant uint TREE_WORDS = 4u;
inline uint tree_token(device const uint* tree,uint row) { return tree[TREE_WORDS*row]; }
inline uint tree_depth(device const uint* tree,uint row) { return tree[TREE_WORDS*row+1u]&255u; }
inline uint tree_parent(device const uint* tree,uint row) { return (tree[TREE_WORDS*row+1u]>>8u)&255u; }
inline uint2 tree_path(device const uint* tree,uint row) { return uint2(tree[TREE_WORDS*row+2u],tree[TREE_WORDS*row+3u]); }
// The region a row selects in (sample.metalh's decode regions).
inline uint tree_region(device const uint* tree,uint row,uint region) {
    uint2 path=tree_path(tree,row);
    for(uint d=0u;d<=tree_depth(tree,row);++d) region=sample_region_after(region,tree_token(tree,path_row(path,d)));
    return region;
}

//! entry hidden_quant
//! Normalize and Q8_1-quantize the final hidden state.
[[max_total_threads_per_threadgroup(256)]]
kernel void hidden_quant(device const float4* x4 [[buffer(0)]],
                         device const half* hq_norm [[buffer(1)]],
                         device uint* hidden_quantized [[buffer(2)]],
                         uint lidx [[thread_index_in_threadgroup]]) {
    threadgroup float sg[NUM_SG];float scale=mixed_rms(x4,lidx,sg);
    for(uint w=lidx;w<H4;w+=WG_SIZE)
        mixed_q8_word_global(w,x4[w]*scale*load_h4(hq_norm,w),BPR_H,hidden_quantized);
}

// The last verification row a step commits.
inline uint mtp_last_committed(device const uint* pos,device const uint* generation_end,uint max_seq,
                               device const uint* mtp_accept,device const uint* mtp_rtok,
                               device const uint* stop_ids,uint stop_count) {
    uint base=pos[0];
    uint end=min(generation_end[0],max_seq-1u);
    if(base>=end) return 0xffffffffu;
    uint accepted=min(mtp_accept[0],end-base-1u);
    for(uint a=0u;a<=accepted;++a)
        for(uint s=0u;s<stop_count;++s) if(mtp_rtok[a]==stop_ids[s]) return a;
    return accepted;
}

//! entry mtp_v_kv_path
//! Move the committed path's K/V into consecutive cache slots.
//! rows-max: 8
// The rows wrote K/V at their own slots, base + row.
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_kv_path(device uchar* kvq8 [[buffer(0)]],
                          device const uint* pos [[buffer(1)]],
                          device const uint* generation_end [[buffer(2)]],
                          device const uint* mtp_accept [[buffer(3)]],
                          device const uint* mtp_rtok [[buffer(4)]],
                          device const uint* stop_ids [[buffer(5)]],
                          constant uint& stop_count [[buffer(6)]],
                          constant uint& max_seq [[buffer(7)]],
                          device const uint* mtp_depth [[buffer(8)]],
                          uint lidx [[thread_index_in_threadgroup]]) {
    uint last=mtp_last_committed(pos,generation_end,max_seq,mtp_accept,mtp_rtok,stop_ids,stop_count);
    if(last==0xffffffffu) return;
    uint base=pos[0]; uint2 path=uint2(mtp_depth[0],mtp_depth[1]);
    for(uint i=1u;i<=last;++i) {
        uint from=base+path_row(path,i),to=base+i;
        if(from==to) continue;
        device int8_t* k=kv8_k(kvq8); device int8_t* v=kv8_v(kvq8,max_seq);
        device half* ks=kv8_ks(kvq8,max_seq); device half* vs=kv8_vs(kvq8,max_seq);
        for(uint e=lidx;e<KV_WIDTH;e+=WG_SIZE) {
            k[ulong(to)*KV_WIDTH+e]=k[ulong(from)*KV_WIDTH+e];
            v[ulong(to)*KV_WIDTH+e]=v[ulong(from)*KV_WIDTH+e];
        }
        if(lidx<KV8_BLOCKS) {
            ks[ulong(to)*KV8_BLOCKS+lidx]=ks[ulong(from)*KV8_BLOCKS+lidx];
            vs[ulong(to)*KV8_BLOCKS+lidx]=vs[ulong(from)*KV8_BLOCKS+lidx];
        }
    }
}

//! entry mtp_commit
//! Commit accepted verifier ids, bound by budget and stop ids, then select the convolution slot.
//! stream: at-next-position
//! cursor-index: 0
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_commit(device uint* all_ids [[buffer(0)]],
                       device uint* pos [[buffer(1)]],
                       device uint* mtp_slot [[buffer(2)]],
                       device const uint* mtp_rtok [[buffer(3)]],
                       device const uint* mtp_accept [[buffer(4)]],
                       device uint* generation_end [[buffer(5)]],
                       device const uint* stop_ids [[buffer(6)]],
                       constant uint& stop_count [[buffer(7)]],
                       constant uint& max_seq [[buffer(8)]],
                       device const uint* mtp_depth [[buffer(9)]],
                       device uint* sample_region [[buffer(10)]],
                       device uint* seq_tok [[buffer(11)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint3 gid [[threadgroup_position_in_grid]]) {
    if(tid!=0u||gid.x!=0u) return;
    uint last=mtp_last_committed(pos,generation_end,max_seq,mtp_accept,mtp_rtok,stop_ids,stop_count);
    // The committed rows stay pending in the half this step's mixers wrote, which replayed the last step's.
    uint written=gdn_pending_half(mtp_slot)^1u;
    if(last==0xffffffffu) { mtp_slot[1]=written<<8u; return; }
    // The committed tokens advance the decode region (sample.metalh): the steps after a tag select under its region.
    uint region=sample_region[0];
    for(uint a=0u;a<=last;++a) region=sample_region_after(region,mtp_rtok[a]);
    sample_region[0]=region;
    mtp_slot[1]=(last+1u)|(written<<8u);
    mtp_slot[2]=mtp_depth[0]; mtp_slot[3]=mtp_depth[1];
    uint base=pos[0];
    bool stopped=false;
    for(uint s=0u;s<stop_count;++s) stopped=stopped||(mtp_rtok[last]==stop_ids[s]);
    for(uint a=0u;a<=last;++a) all_ids[base+1u+a]=seq_tok[base+1u+a]=mtp_rtok[a];
    uint cursor=base+1u+last;
    if(stopped) generation_end[0]=cursor;
    pos[0]=cursor;
    all_ids[0]=cursor;
    mtp_slot[0]=mtp_row_slot(mtp_slot[0],path_row(uint2(mtp_depth[0],mtp_depth[1]),last));
}

// The verifier attention's queries (attention.metalh), KV-head-major.
inline uint att_q_index(uint head, uint row, uint d) {
    return ((head / GROUP_SIZE * MTP_ROWS + row) * GROUP_SIZE + head % GROUP_SIZE) * HEAD_DIM + d;
}

// A row's Q head (normalized, rotated) into the attention's query planes, or its K head into the int8 cache at `slot`.
inline void qk_norm_rope_core(uint position, uint slot, uint row, device const float* q_cur, device const float* k_cur,
                              device const half* q_norm, device const half* k_norm,
                              device const float* rope_cos, device const float* rope_sin,
                              device uchar* kvq8, uint max_seq, device half* mtp_rqa, uint lidx, uint lane, uint3 gid,
                              threadgroup float* sg, threadgroup float* red) {
    uint head_flat=gid.x; bool is_q=head_flat<Q_HEADS;
    uint head=is_q?head_flat:head_flat-Q_HEADS, half_d=HEAD_DIM/2u, d=lidx;
    uint qbase=head*2u*HEAD_DIM;
    float r0=is_q?q_cur[qbase+d]:k_cur[head*HEAD_DIM+d];
    float r1=is_q?q_cur[qbase+d+half_d]:k_cur[head*HEAD_DIM+d+half_d];
    float ss=simd_sum(r0*r0+r1*r1);
    if (lane==0u) sg[lidx>>5u]=ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=0.0f; for (uint j=0u;j<4u;++j) total+=sg[j];
    float rms=rsqrt(total/float(HEAD_DIM)+EPS);
    red[d]=r0*rms*float(is_q?q_norm[d]:k_norm[d]);
    red[d+half_d]=r1*rms*float(is_q?q_norm[d+half_d]:k_norm[d+half_d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rot_half=ROT_DIMS/2u; float o0=red[d];
    if (d<ROT_DIMS) {
        uint j=d%rot_half, ri=position*rot_half+j; float c=rope_cos[ri], sn=rope_sin[ri];
        o0=d<rot_half ? red[j]*c-red[j+rot_half]*sn : red[j]*sn+red[j+rot_half]*c;
    }
    float o1=red[d+half_d];
    if (is_q) {
        mtp_rqa[att_q_index(head,row,d)]=half(o0*0.0625f);
        mtp_rqa[att_q_index(head,row,d+half_d)]=half(o1*0.0625f);
    } else {
        kv8_put(o0,o1,kv8_k(kvq8)+ulong(slot)*KV_WIDTH+head*HEAD_DIM,kv8_ks(kvq8,max_seq)+ulong(slot)*KV8_BLOCKS+head*KV8_HEAD_BLOCKS,
                d,lane,sg);
    }
}

// The state rows this thread holds in the mixer.
inline void gdn_state_step(thread float4* resident,float4 k4,threadgroup const float* gv,float2 eb,uint sg_id) {
    for (uint i=0u;i<GDN_HDIM/(2u*NUM_SG);++i) {
        uint ra=sg_id+2u*NUM_SG*i, rb=ra+NUM_SG;
        resident[2u*i]=gdn_row_step(resident[2u*i],k4,gv[ra],eb);
        resident[2u*i+1u]=gdn_row_step(resident[2u*i+1u],k4,gv[rb],eb);
    }
}

inline void gdn_mix_core(device const float4* x4,device const half* attn_norm,
                         device const uint* ba_w,device const float* qkv_cur,
                         device const float* z_cur,device const float* ba_cur,
                         device const float* conv_w,device const float* conv_state,
                         device float* pending,
                         device const float* ssm_dt,device const float* ssm_a,
                         device const float* ssm_norm,device uint* xt,uint row,
                         uint lidx,uint lane,uint sg_id,uint3 gid,
                         threadgroup float* sg0,threadgroup float* sg1,
                         threadgroup float* sgb,threadgroup float* sga,
                         threadgroup float* gq,threadgroup float* gk,
                         threadgroup float* gv,threadgroup float* go,
                         threadgroup float2* eb,thread float4* resident) {
    uint h=gid.x, kh=h%GDN_KHEADS, d=lidx;
    float qd=0.0f,kd=0.0f,vd=0.0f;
    if (d<GDN_HDIM) {
        qd=silu(conv_channel(kh*GDN_HDIM+d,conv_state,conv_w,qkv_cur));
        kd=silu(conv_channel(GDN_KDIM+kh*GDN_HDIM+d,conv_state,conv_w,qkv_cur));
        vd=silu(conv_channel(2u*GDN_KDIM+h*GDN_HDIM+d,conv_state,conv_w,qkv_cur));
    }
    device const ushort* bw=reinterpret_cast<device const ushort*>(ba_w);
    float scale=ba_cur[0], bdot=0.0f, adot=0.0f;
    for (uint w=lidx;w<H4;w+=WG_SIZE) {
        float4 xf=x4[w]*scale*load_h4(attn_norm,w);
        xf=float4(round_bf16(xf.x),round_bf16(xf.y),round_bf16(xf.z),round_bf16(xf.w));
        uint bi=4u*(h*H4+w), ai=4u*((GDN_VHEADS+h)*H4+w);
        bdot += xf.x*bf16_to_float(bw[bi])+xf.y*bf16_to_float(bw[bi+1u])
               +xf.z*bf16_to_float(bw[bi+2u])+xf.w*bf16_to_float(bw[bi+3u]);
        adot += xf.x*bf16_to_float(bw[ai])+xf.y*bf16_to_float(bw[ai+1u])
               +xf.z*bf16_to_float(bw[ai+2u])+xf.w*bf16_to_float(bw[ai+3u]);
    }
    float4 p=float4(simd_sum(qd*qd),simd_sum(kd*kd),simd_sum(bdot),simd_sum(adot));
    if (lane==0u) { sg0[sg_id]=p.x;sg1[sg_id]=p.y;sgb[sg_id]=p.z;sga[sg_id]=p.w; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float qsum=0.0f,ksum=0.0f; for (uint j=0u;j<4u;++j) { qsum+=sg0[j];ksum+=sg1[j]; }
    float qs=1.0f/max(sqrt(qsum),EPS)*rsqrt(float(GDN_HDIM)), ks=1.0f/max(sqrt(ksum),EPS);
    if (d<GDN_HDIM) { gq[d]=qd*qs;gk[d]=kd*ks;gv[d]=vd; }
    if (lidx==0u) {
        float br=0.0f,ar=0.0f; for (uint j=0u;j<NUM_SG;++j) {br+=sgb[j];ar+=sga[j];}
        float alpha=ar+ssm_dt[h], sp=alpha>20.0f?alpha:log(1.0f+exp(alpha));
        *eb=float2(exp(ssm_a[h]*sp),sigmoid_f(br));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cols4=GDN_HDIM/4u, i0=4u*lane;
    float4 k4=float4(gk[i0],gk[i0+1u],gk[i0+2u],gk[i0+3u]);
    float4 q4v=float4(gq[i0],gq[i0+1u],gq[i0+2u],gq[i0+3u]);
    // The row's recurrence inputs, for the next step (or prompt) to replay onto the base if the step commits it.
    if (d<GDN_HDIM) { pending[h*GDN_HDIM+d]=gk[d]; pending[GDN_VDIM+h*GDN_HDIM+d]=gv[d]; }
    if (lidx==0u) { pending[2u*GDN_VDIM+2u*h]=eb->x; pending[2u*GDN_VDIM+2u*h+1u]=eb->y; }
    gdn_state_step(resident,k4,gv,*eb,sg_id);
    for (uint i=0u;i<GDN_HDIM/(2u*NUM_SG);++i) {
        uint ra=sg_id+2u*NUM_SG*i, rb=ra+NUM_SG;
        float oa=simd_sum(dot(resident[2u*i],q4v)), ob=simd_sum(dot(resident[2u*i+1u],q4v));
        if (lane==0u) { go[ra]=oa;go[rb]=ob; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float od=d<GDN_HDIM?go[d]:0.0f, so=simd_sum(od*od);
    if (lane==0u) sg0[sg_id]=so; threadgroup_barrier(mem_flags::mem_threadgroup);
    float osum=0.0f; for (uint j=0u;j<4u;++j) osum+=sg0[j];
    if (d<GDN_HDIM) go[d]=od*rsqrt(osum/float(GDN_HDIM)+EPS)*ssm_norm[d]*silu(z_cur[h*GDN_HDIM+d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The GDN output projection reads the rows as exact halves (scale 1) from the activation table.
    if (lidx<cols4) { uint j=4u*lidx; xt_word(xt,GDN_VDIM,row,(h*GDN_HDIM)/4u+lidx,float4(go[j],go[j+1u],go[j+2u],go[j+3u])); }
}

//! entry mtp_v_conv_stage
//! Publish the verifier rows' convolution windows, each from its tree parent's, into noncommitted slots.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_conv_stage(device const float* mtp_rconv [[buffer(0)]],
                             device float* conv_state [[buffer(1)]],
                             device const uint* mtp_slot [[buffer(2)]],
                             constant uint& verify_rows [[buffer(3)]],
                             device const uint* mtp_rtree [[buffer(4)]],
                             uint lidx [[thread_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]],
                             uint3 nwg [[threadgroups_per_grid]]) {
    // Row r's window is its parent's last two taps and its own input (row 0's parent: the committed window).
    uint committed=mtp_slot[0];
    device const float* source=conv_state+committed*CONV_SLOT_WORDS;
    for(uint c=gid.x*WG_SIZE+lidx;c<CONV_DIM;c+=nwg.x*WG_SIZE) {
        float window[MTP_ROWS][3];
        for(uint row=0u;row<verify_rows;++row) {
            uint parent=tree_parent(mtp_rtree,row);
            float t1=row==0u?source[c*3u+1u]:window[parent][1];
            float t2=row==0u?source[c*3u+2u]:window[parent][2];
            window[row][0]=t1; window[row][1]=t2; window[row][2]=mtp_rconv[row*CONV_DIM+c];
            device float* dst=conv_state+mtp_row_slot(committed,row)*CONV_SLOT_WORDS+c*3u;
            dst[0]=window[row][0];dst[1]=window[row][1];dst[2]=window[row][2];
        }
    }
}

//! entry mtp_v_gdn_mix
//! Replay the last step's committed rows, then run the ordered verifier-row GDN recurrences from the base, keeping each row's inputs.
//! rows-max: 8
static_assert(GDN_PEND_ROWS == MTP_ROWS, "a pending half holds one step's verification rows");
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_gdn_mix(device const float4* mtp_rx4 [[buffer(0)]],
                          device const half* attn_norm [[buffer(1)]],
                          device const uint* ba_w [[buffer(2)]],
                          device const float* mtp_rconv [[buffer(3)]],
                          device const float* mtp_rz [[buffer(4)]],
                          device const float* mtp_rscale [[buffer(5)]],
                          device const float* conv_w [[buffer(6)]],
                          device const float* conv_state [[buffer(7)]],
                          device float4* gdn_state [[buffer(8)]],
                          device const uint* mtp_slot [[buffer(9)]],
                          device const float* ssm_dt [[buffer(10)]],
                          device const float* ssm_a [[buffer(11)]],
                          device const float* ssm_norm [[buffer(12)]],
                          device uint* mtp_rxo [[buffer(13)]],
                          constant uint& verify_rows [[buffer(14)]],
                          device const uint* mtp_rtree [[buffer(15)]],
                          uint lidx [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg_id [[simdgroup_index_in_threadgroup]],
                          uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float sg0[NUM_SG],sg1[NUM_SG],sgb[NUM_SG],sga[NUM_SG];
    threadgroup float gq[GDN_HDIM],gk[GDN_HDIM],gv[GDN_HDIM],go[GDN_HDIM];
    threadgroup float2 eb;
    uint committed=mtp_slot[0];
    // Rows run in the tree's order.
    float4 resident[GDN_HELD];
    uint h=gid.x, cols4=GDN_HDIM/4u, base=h*GDN_HDIM*cols4, i0=4u*lane;
    for(uint m=0u;m<GDN_HELD;++m) resident[m]=gdn_state[base+(sg_id+NUM_SG*m)*cols4+lane];
    // The last step's committed rows, pending in half `prior`; this step's go in the other.
    device float* words=reinterpret_cast<device float*>(gdn_state);
    uint prior=gdn_pending_half(mtp_slot);
    if(gdn_pending_count(mtp_slot)!=0u) {
        gdn_replay_pending(resident,words,mtp_slot,h,lane,sg_id);
        for(uint m=0u;m<GDN_HELD;++m) gdn_state[base+(sg_id+NUM_SG*m)*cols4+lane]=resident[m];
    }
    for(uint row=0u;row<verify_rows;++row) {
        uint parent=tree_parent(mtp_rtree,row);
        if(row>0u&&parent!=row-1u) {
            for (uint i=0u;i<GDN_HDIM/(2u*NUM_SG);++i) {
                uint ra=sg_id+2u*NUM_SG*i;
                resident[2u*i]=gdn_state[base+ra*cols4+lane];
                resident[2u*i+1u]=gdn_state[base+(ra+NUM_SG)*cols4+lane];
            }
            uint2 path=tree_path(mtp_rtree,parent);
            for(uint i=0u;i<=tree_depth(mtp_rtree,parent);++i) {
                device const float* pending=gdn_pending(words,prior^1u,path_row(path,i));
                if(lidx<GDN_HDIM) { gk[lidx]=pending[h*GDN_HDIM+lidx]; gv[lidx]=pending[GDN_VDIM+h*GDN_HDIM+lidx]; }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float2 e=float2(pending[2u*GDN_VDIM+2u*h],pending[2u*GDN_VDIM+2u*h+1u]);
                gdn_state_step(resident,float4(gk[i0],gk[i0+1u],gk[i0+2u],gk[i0+3u]),gv,e,sg_id);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        uint src=row==0u?committed:mtp_row_slot(committed,parent);
        gdn_mix_core(mtp_rx4+row*H4,attn_norm,ba_w,
                     mtp_rconv+row*CONV_DIM,mtp_rz+row*GDN_VDIM,mtp_rscale+row,
                     conv_w,conv_state+src*CONV_SLOT_WORDS,
                     gdn_pending(words,prior^1u,row),
                     ssm_dt,ssm_a,ssm_norm,mtp_rxo,row,
                     lidx,lane,sg_id,gid,sg0,sg1,sgb,sga,gq,gk,gv,go,&eb,resident);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline uint vocab_reduce_core(device const uint2* candidates,uint lidx,uint lane,uint sg_id,
                              threadgroup float* sv,threadgroup uint* si,
                              threadgroup uint* selected) {
    float bv=NEG_INF;uint bi=0xffffffffu;
    for (uint c=lidx;c<NUM_VOCAB_WGS;c+=WG_SIZE) {
        uint2 v=candidates[c];float score=as_type<float>(v.x);if(better_value(score,v.y,bv,bi)){bv=score;bi=v.y;}
    }
    for(uint off=16u;off>0u;off>>=1u){float ov=simd_shuffle_down(bv,off);uint oi=simd_shuffle_down(bi,off);if(lane+off<32u&&better_value(ov,oi,bv,bi)){bv=ov;bi=oi;}}
    if(lane==0u){sv[sg_id]=bv;si[sg_id]=bi;}threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lidx==0u){float v=NEG_INF;uint i=0xffffffffu;for(uint j=0u;j<NUM_SG;++j)if(better_value(sv[j],si[j],v,i)){v=sv[j];i=si[j];}*selected=i;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return *selected;
}

//! entry vocab_select
//! Reduce vocab candidates, append the selected token, and seed the next residual.
//! stream: at-next-position
//! cursor-index: 0
[[max_total_threads_per_threadgroup(256)]]
kernel void vocab_select(device uint* all_ids [[buffer(0)]],
                         device uint* pos [[buffer(1)]],
                         device const uint2* candidates [[buffer(2)]],
                         device const uint* embd_q [[buffer(3)]],
                         device float4* x4 [[buffer(4)]],
                         device uint* sample_region [[buffer(5)]],
                         device uint* seq_tok [[buffer(6)]],
                         uint lidx [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg_id [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sv[NUM_SG];threadgroup uint si[NUM_SG],selected;
    uint token=vocab_reduce_core(candidates,lidx,lane,sg_id,sv,si,&selected);
    // The first token advances the region the prompt pass set (sample.metalh).
    if(lidx==0u){uint p=pos[0];all_ids[p+1u]=token;seq_tok[p+1u]=token;pos[0]=p+1u;all_ids[0]=p+1u;sample_region[0]=sample_region_after(sample_region[0],token);}
    decode_embedding(token,lidx,embd_q,x4);
}

//! entry dspine_block_embed
//! Embed the committed anchor and fifteen DSpine mask tokens into one draft block.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_block_embed(device const uint* all_ids [[buffer(0)]],
                               device const uint* pos [[buffer(1)]],
                               device const uint* embd_q [[buffer(2)]],
                               device uint* dspine_block_ids [[buffer(3)]],
                               device float4* dspine_hidden [[buffer(4)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    // A threadgroup a block row; the drafter's mask id (dspine_shape.metalh DSPINE_MASK).
    uint row = gid.y, token = row == 0u ? all_ids[pos[0]] : 248070u;
    if (tid == 0u) dspine_block_ids[row] = token;
    decode_embedding(token, tid, embd_q, dspine_hidden + row * H4);
}

//! entry mtp_v_embed
//! Embed the committed token and the draft tree's tokens into the verifier rows, and set whether the adapter runs on each.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_embed(device const uint* all_ids [[buffer(0)]],
                        device const uint* pos [[buffer(1)]],
                        device const uint* mtp_rtree [[buffer(2)]],
                        device const uint* embd_q [[buffer(3)]],
                        device float4* mtp_rx4 [[buffer(4)]],
                        constant uint& verify_rows [[buffer(5)]],
                        device const uint* sample_region [[buffer(6)]],
                        device float* lora_on [[buffer(7)]],
                        constant uint& lora_think [[buffer(8)]],
                        constant uint& lora_answer [[buffer(9)]],
                        constant uint& lora_tool [[buffer(10)]],
                        uint lidx [[thread_index_in_threadgroup]],
                        uint3 gid [[threadgroup_position_in_grid]]) {
    // A threadgroup a verifier row.
    uint a=gid.y;
    if(a>=verify_rows) return;
    if(lidx==0u) lora_on[a]=float(sample_region_value(tree_region(mtp_rtree,a,sample_region[0]),lora_think,lora_answer,lora_tool));
    decode_embedding(a==0u?all_ids[pos[0]]:tree_token(mtp_rtree,a),lidx,embd_q,mtp_rx4+a*H4);
}

//! entry mtp_v_qk_norm_rope
//! Apply Q/K normalization and RoPE at each verifier row's tree depth, and publish its K and V into the int8 cache.
//! rows-max: 8
[[max_total_threads_per_threadgroup(128)]]
kernel void mtp_v_qk_norm_rope(device const uint* pos [[buffer(0)]],
                               device const float* mtp_rq [[buffer(1)]],
                               device const float* mtp_rk [[buffer(2)]],
                               device const half* q_norm [[buffer(3)]],
                               device const half* k_norm [[buffer(4)]],
                               device const float* rope_cos [[buffer(5)]],
                               device const float* rope_sin [[buffer(6)]],
                               device uchar* kvq8 [[buffer(7)]],
                               constant uint& max_seq [[buffer(8)]],
                               constant uint& verify_rows [[buffer(9)]],
                               device const uint* mtp_rtree [[buffer(10)]],
                               device half* mtp_rqa [[buffer(11)]],
                               device const float* mtp_rv [[buffer(12)]],
                               uint lidx [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    // A row rotates at its tree depth and caches its K at its own row's slot.
    uint row=gid.y,slot=pos[0]+row;
    if(row>=verify_rows||slot>=max_seq) return;
    threadgroup float sg[4];threadgroup float red[HEAD_DIM];
    if(gid.x>=Q_HEADS+KV_HEADS) {
        uint head=gid.x-Q_HEADS-KV_HEADS;
        device const float* v=mtp_rv+row*KV_WIDTH+head*HEAD_DIM;
        kv8_put(v[lidx],v[lidx+HEAD_DIM/2u],kv8_v(kvq8,max_seq)+ulong(slot)*KV_WIDTH+head*HEAD_DIM,
                kv8_vs(kvq8,max_seq)+ulong(slot)*KV8_BLOCKS+head*KV8_HEAD_BLOCKS,lidx,lane,sg);
        return;
    }
    qk_norm_rope_core(pos[0]+tree_depth(mtp_rtree,row),slot,row,mtp_rq+row*2u*Q_WIDTH,mtp_rk+row*KV_WIDTH,
                      q_norm,k_norm,rope_cos,rope_sin,kvq8,max_seq,mtp_rqa,lidx,lane,gid,sg,red);
}

//! entry mtp_v_attention
//! Split causal attention by KV head: eight listed 64-key chunks of a KV head's six query heads for four verifier rows.
//! rows-max: 8
// Grid: attention.metalh's tile over M = 24 fused rows, reading the chunks' K/V once for all of them.
constant uint ATT_SPLIT = 512u;
constant uint ATT_RT = 4u;
constant uint ATT_M = ATT_RT * GROUP_SIZE;
struct TreeMask {
    uint base, steps, r0;
    threadgroup const uint* anc;  // a bit a step row
    bool sees(uint f, uint key) const thread {
        uint i = f / GROUP_SIZE;
        return r0 + i < steps && (key < base || ((anc[i] >> (key - base)) & 1u) != 0u);
    }
};
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_attention(device const uint* pos [[buffer(0)]],
                            device const half* mtp_rqa [[buffer(1)]],
                            device const uchar* kvq8 [[buffer(2)]],
                            device float* mtp_rstat [[buffer(3)]],
                            device float* mtp_rpart [[buffer(4)]],
                            constant uint& max_seq [[buffer(5)]],
                            constant uint& verify_rows [[buffer(6)]],
                            device const uint* mtp_rtree [[buffer(7)]],
                            device const uint* zha_sel [[buffer(8)]],
                            uint lidx [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg_id [[simdgroup_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    uint base = pos[0], kvh = gid.x, split = gid.y, r0 = ATT_RT * gid.z;
    uint steps = min(verify_rows, max_seq - min(base, max_seq)), visible = base + steps;
    device const uint* sel = zha_sel + ulong(kvh) * zha_sel_stride(max_seq);
    uint count = sel[ZHA_H_COUNT], e0 = (ATT_SPLIT / ATT_N) * split;
    if (r0 >= steps || e0 >= count) return;
    threadgroup float4 scores4[ATT_M * ATT_N / 4u];  // the softmax reads float4 (attention.metalh)
    threadgroup half4 probs4[ATT_M * ATT_N / 4u];  // and writes the probabilities as half4, apart from the scores
    threadgroup float row_max[ATT_M], row_sum[ATT_M], row_scale[ATT_M];
    threadgroup uint anc[ATT_RT];
    threadgroup atomic_uint rescale[2];
    threadgroup float4 step_ks4[ATT_N / 4u], step_vs4[ATT_N / 4u];
    if (lidx < ATT_RT) {
        uint r = r0 + lidx, a = 0u;
        if (r < steps) {
            uint2 path = tree_path(mtp_rtree, r);
            for (uint i = 0u; i <= tree_depth(mtp_rtree, r); ++i) a |= 1u << path_row(path, i);
        }
        anc[lidx] = a;
    }
    TreeMask mask{base, steps, r0, anc};
    device const half* q = mtp_rqa + (kvh * MTP_ROWS + r0) * GROUP_SIZE * HEAD_DIM;
    ulong slot = (ulong(gid.z) * KV_HEADS + kvh) * ((max_seq + ATT_SPLIT - 1u) / ATT_SPLIT) + split;
    // The span's unnormalized O ([24][256]), then each row's (maximum, sum), for the reduce.
    auto emit = [&](uint f, uint d, float v) { mtp_rpart[(slot * ATT_M + f) * HEAD_DIM + d] = v; };
    AttList keys{sel + zha_list_at(max_seq) + e0, min(ATT_SPLIT / ATT_N, count - e0)};
    att_tile<ATT_M>(q, kvq8, max_seq, kvh, keys, visible, mask, emit, lidx, lane, sg_id,
                    reinterpret_cast<threadgroup float*>(scores4), reinterpret_cast<threadgroup half*>(probs4),
                    row_max, row_sum, row_scale, rescale, reinterpret_cast<threadgroup float*>(step_ks4),
                    reinterpret_cast<threadgroup float*>(step_vs4));
    if (lidx < ATT_M) {
        mtp_rstat[(slot * ATT_M + lidx) * 2u] = row_max[lidx];
        mtp_rstat[(slot * ATT_M + lidx) * 2u + 1u] = row_sum[lidx];
    }
}

//! entry mtp_v_attention_reduce
//! Combine each verifier row's attention spans (the indexer's list, eight chunks a span) and apply the output gate.
//! rows-max: 8
// A threadgroup a (query head, row), a lane a head-dim quad: the spans in order, each scaled by exp(m_span - m).
[[max_total_threads_per_threadgroup(64)]]
kernel void mtp_v_attention_reduce(device const uint* pos [[buffer(0)]],
                                   device const float* mtp_rq [[buffer(1)]],
                                   device const float* mtp_rstat [[buffer(2)]],
                                   device const float* mtp_rpart [[buffer(3)]],
                                   device uint* mtp_rxo [[buffer(4)]],
                                   constant uint& max_seq [[buffer(5)]],
                                   constant uint& verify_rows [[buffer(6)]],
                                   device const uint* zha_sel [[buffer(7)]],
                                   uint lidx [[thread_index_in_threadgroup]],
                                   uint3 gid [[threadgroup_position_in_grid]]) {
    uint base = pos[0], qh = gid.x, r = gid.y;
    uint steps = min(verify_rows, max_seq - min(base, max_seq));
    if (r >= steps) return;
    uint kvh = qh / GROUP_SIZE, f = (r % ATT_RT) * GROUP_SIZE + qh % GROUP_SIZE;
    // The spans mtp_v_attention filled: the list's chunks, eight a span.
    uint per = ATT_SPLIT / ATT_N;
    uint used = (zha_sel[ulong(kvh) * zha_sel_stride(max_seq) + ZHA_H_COUNT] + per - 1u) / per;
    ulong slot0 = (ulong(r / ATT_RT) * KV_HEADS + kvh) * ((max_seq + ATT_SPLIT - 1u) / ATT_SPLIT);
    float m = NEG_INF;
    for (uint s = 0u; s < used; ++s) m = max(m, mtp_rstat[((slot0 + s) * ATT_M + f) * 2u]);
    float4 acc = 0.0f; float denom = 0.0f;
    for (uint s = 0u; s < used; ++s) {
        float sm = mtp_rstat[((slot0 + s) * ATT_M + f) * 2u];
        float scale = sm == NEG_INF ? 0.0f : exp(sm - m);
        denom += scale * mtp_rstat[((slot0 + s) * ATT_M + f) * 2u + 1u];
        acc += scale * reinterpret_cast<device const float4*>(mtp_rpart + ((slot0 + s) * ATT_M + f) * HEAD_DIM)[lidx];
    }
    uint gate = r * 2u * Q_WIDTH + qh * 2u * HEAD_DIM + HEAD_DIM + 4u * lidx;
    // The attention output projection reads the gated rows as exact halves from the activation table.
    xt_word(mtp_rxo, Q_WIDTH, r, qh * HD4 + lidx, (acc / denom) * float4(sigmoid_f(mtp_rq[gate]), sigmoid_f(mtp_rq[gate + 1u]),
                                                  sigmoid_f(mtp_rq[gate + 2u]), sigmoid_f(mtp_rq[gate + 3u])));
}

// Every source format of this checkpoint's projections; FMT carries the layer's format.
#define FORMAT_DISPATCH(FMT, CALL) switch(FMT) { \
    case FMT_Q2K: CALL<FMT_Q2K>ARGS; break; \
    case FMT_IQ2XXS: CALL<FMT_IQ2XXS>ARGS; break; \
    case FMT_IQ2XS: CALL<FMT_IQ2XS>ARGS; break; \
    case FMT_IQ2S: CALL<FMT_IQ2S>ARGS; break; \
    case FMT_IQ1M: CALL<FMT_IQ1M>ARGS; break; \
    case FMT_IQ3S_AL: CALL<FMT_IQ3S_AL>ARGS; break; \
    case FMT_IQ3XXS_AL: CALL<FMT_IQ3XXS_AL>ARGS; break; \
    case FMT_IQ4XS_AL: CALL<FMT_IQ4XS_AL>ARGS; break; \
    case FMT_Q4K_AL: CALL<FMT_Q4K_AL>ARGS; break; \
    default: break; }
// The (GATE_FMT|UP_FMT) format pairs of this checkpoint's layers.
#define FFN_PAIR_DISPATCH(CALL) switch((GATE_FMT[layer_index]<<8u)|UP_FMT[layer_index]) { \
    case ((FMT_Q2K<<8u)|FMT_IQ3S_AL): CALL<FMT_Q2K,FMT_IQ3S_AL>ARGS; break; \
    case ((FMT_IQ2XXS<<8u)|FMT_IQ2S): CALL<FMT_IQ2XXS,FMT_IQ2S>ARGS; break; \
    case ((FMT_IQ2XS<<8u)|FMT_IQ2XXS): CALL<FMT_IQ2XS,FMT_IQ2XXS>ARGS; break; \
    case ((FMT_IQ2XS<<8u)|FMT_IQ3XXS_AL): CALL<FMT_IQ2XS,FMT_IQ3XXS_AL>ARGS; break; \
    case ((FMT_IQ2S<<8u)|FMT_IQ2XS): CALL<FMT_IQ2S,FMT_IQ2XS>ARGS; break; \
    case ((FMT_IQ2S<<8u)|FMT_IQ3S_AL): CALL<FMT_IQ2S,FMT_IQ3S_AL>ARGS; break; \
    case ((FMT_IQ2S<<8u)|FMT_IQ3XXS_AL): CALL<FMT_IQ2S,FMT_IQ3XXS_AL>ARGS; break; \
    case ((FMT_IQ1M<<8u)|FMT_IQ2S): CALL<FMT_IQ1M,FMT_IQ2S>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_IQ2S): CALL<FMT_IQ3S_AL,FMT_IQ2S>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_IQ3S_AL): CALL<FMT_IQ3S_AL,FMT_IQ3S_AL>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_IQ3XXS_AL): CALL<FMT_IQ3S_AL,FMT_IQ3XXS_AL>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_IQ4XS_AL): CALL<FMT_IQ3S_AL,FMT_IQ4XS_AL>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_Q4K_AL): CALL<FMT_IQ3S_AL,FMT_Q4K_AL>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_IQ2S): CALL<FMT_IQ3XXS_AL,FMT_IQ2S>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_IQ3S_AL): CALL<FMT_IQ3XXS_AL,FMT_IQ3S_AL>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_IQ3XXS_AL): CALL<FMT_IQ3XXS_AL,FMT_IQ3XXS_AL>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_IQ4XS_AL): CALL<FMT_IQ3XXS_AL,FMT_IQ4XS_AL>ARGS; break; \
    case ((FMT_IQ4XS_AL<<8u)|FMT_IQ3S_AL): CALL<FMT_IQ4XS_AL,FMT_IQ3S_AL>ARGS; break; \
    case ((FMT_IQ4XS_AL<<8u)|FMT_IQ4XS_AL): CALL<FMT_IQ4XS_AL,FMT_IQ4XS_AL>ARGS; break; \
    case ((FMT_IQ4XS_AL<<8u)|FMT_Q4K_AL): CALL<FMT_IQ4XS_AL,FMT_Q4K_AL>ARGS; break; \
    case ((FMT_Q4K_AL<<8u)|FMT_IQ3S_AL): CALL<FMT_Q4K_AL,FMT_IQ3S_AL>ARGS; break; \
    case ((FMT_Q4K_AL<<8u)|FMT_IQ4XS_AL): CALL<FMT_Q4K_AL,FMT_IQ4XS_AL>ARGS; break; \
    default: break; }
// The (WQKV_FMT|Z_FMT) format pairs of this checkpoint's layers.
#define GDN_PAIR_DISPATCH(CALL) switch((WQKV_FMT[layer_index]<<8u)|Z_FMT[layer_index]) { \
    case ((FMT_Q2K<<8u)|FMT_IQ3XXS_AL): CALL<FMT_Q2K,FMT_IQ3XXS_AL>ARGS; break; \
    case ((FMT_IQ2XXS<<8u)|FMT_IQ4XS_AL): CALL<FMT_IQ2XXS,FMT_IQ4XS_AL>ARGS; break; \
    case ((FMT_IQ2XS<<8u)|FMT_IQ3XXS_AL): CALL<FMT_IQ2XS,FMT_IQ3XXS_AL>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_Q2K): CALL<FMT_IQ3S_AL,FMT_Q2K>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_IQ2S): CALL<FMT_IQ3S_AL,FMT_IQ2S>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_IQ3S_AL): CALL<FMT_IQ3S_AL,FMT_IQ3S_AL>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_IQ3XXS_AL): CALL<FMT_IQ3S_AL,FMT_IQ3XXS_AL>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_IQ4XS_AL): CALL<FMT_IQ3S_AL,FMT_IQ4XS_AL>ARGS; break; \
    case ((FMT_IQ3S_AL<<8u)|FMT_Q4K_AL): CALL<FMT_IQ3S_AL,FMT_Q4K_AL>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_Q2K): CALL<FMT_IQ3XXS_AL,FMT_Q2K>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_IQ2S): CALL<FMT_IQ3XXS_AL,FMT_IQ2S>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_IQ3S_AL): CALL<FMT_IQ3XXS_AL,FMT_IQ3S_AL>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_IQ3XXS_AL): CALL<FMT_IQ3XXS_AL,FMT_IQ3XXS_AL>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_IQ4XS_AL): CALL<FMT_IQ3XXS_AL,FMT_IQ4XS_AL>ARGS; break; \
    case ((FMT_IQ3XXS_AL<<8u)|FMT_Q4K_AL): CALL<FMT_IQ3XXS_AL,FMT_Q4K_AL>ARGS; break; \
    case ((FMT_IQ4XS_AL<<8u)|FMT_IQ3S_AL): CALL<FMT_IQ4XS_AL,FMT_IQ3S_AL>ARGS; break; \
    case ((FMT_IQ4XS_AL<<8u)|FMT_IQ3XXS_AL): CALL<FMT_IQ4XS_AL,FMT_IQ3XXS_AL>ARGS; break; \
    case ((FMT_IQ4XS_AL<<8u)|FMT_IQ4XS_AL): CALL<FMT_IQ4XS_AL,FMT_IQ4XS_AL>ARGS; break; \
    case ((FMT_Q4K_AL<<8u)|FMT_IQ3S_AL): CALL<FMT_Q4K_AL,FMT_IQ3S_AL>ARGS; break; \
    default: break; }

// The residual projections (FFN down, attention and GDN output).
template <uint F>
inline void lw_residual(device const uint* w, uint K, device const uint* xt, device float4* mtp_rx4, uint verify_rows,
                        uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float2* part,
                        LoraB lb = lora_none()) {
    lw_tables<F, F>(tables, tid, WG_SIZE);
    device float* x = reinterpret_cast<device float*>(mtp_rx4);
    lw_project<F, F, false, 2u, 8u, MTP_RG>(LwMat<F>(w, HIDDEN, K), LwMat<F>(w, HIDDEN, K), K, xt, gid.x, sg, lane, tables, part,
        [&](uint tile, uint fm, uint fn, float2 a, float2) {
            uint n = 8u * tile + fm;
            for (uint e = 0u; e < 2u; ++e)
                if (fn + e < verify_rows) x[(fn + e) * HIDDEN + n] += lb.on() ? a[e] + lb.at(fn + e, n) : a[e];
        }, mtp_rgs(verify_rows));
}

//! entry mtp_v_gdn_input
//! Normalize each verifier row's mixer input into the activation table, and capture the drafter's features.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_gdn_input(device const float4* mtp_rx4 [[buffer(0)]],
                            device const half* attn_norm [[buffer(1)]],
                            device uint* mtp_rxh [[buffer(2)]],
                            device float* mtp_rscale [[buffer(3)]],
                            constant uint& layer_index [[buffer(4)]],
                            constant uint& verify_rows [[buffer(5)]],
                            device uint* mtp_rxf [[buffer(6)]],
                            uint lidx [[thread_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.y;
    if (row >= verify_rows) return;
    threadgroup float sg[NUM_SG];
    float scale = mixed_rms(mtp_rx4 + row * H4, lidx, sg);
    if (lidx == 0u) mtp_rscale[row] = scale;
    // The drafter's captured layer inputs, every verifier row's.
    uint capture = layer_index == 2u ? 0u : layer_index == 17u ? 1u : layer_index == 32u ? 2u
                 : layer_index == 47u ? 3u : layer_index == 62u ? 4u : 5u;
    for (uint w = lidx; w < H4; w += WG_SIZE) {
        float4 x = mtp_rx4[row * H4 + w];
        xt_word(mtp_rxh, HIDDEN, row, w, x * scale * load_h4(attn_norm, w));
        if (capture < 5u) xt_word(mtp_rxf, 5u * HIDDEN, row, capture * H4 + w, x);
    }
}

template <uint Q, uint Z>
inline void mtp_v_gdn_proj_lw(device const uint* wqkv_w, device const uint* z_w, device float* mtp_rconv, device float* mtp_rz,
                              device const uint* xt, uint verify_rows, uint tid, uint sg, uint lane, uint3 gid,
                              threadgroup uchar* tables, threadgroup float2* part) {
    lw_tables<Q, Z>(tables, tid, WG_SIZE);
    auto emit = [&](uint tile, uint fm, uint fn, float2 a, float2 b) {
        uint n = 8u * tile + fm;
        for (uint e = 0u; e < 2u; ++e) {
            if (fn + e >= verify_rows) continue;
            mtp_rconv[(fn + e) * CONV_DIM + n] = a[e];
            if (n < GDN_VDIM) mtp_rz[(fn + e) * GDN_VDIM + n] = b[e];
        }
    };
    LwMat<Q> A(wqkv_w, CONV_DIM, HIDDEN);
    LwMat<Z> B(z_w, GDN_VDIM, HIDDEN);
    // The first GDN_VDIM / 64 threadgroups hold both matrices' rows; the rest WQKV's alone.
    if (gid.x < GDN_VDIM / 64u) lw_project<Q, Z, true, 1u, 1u, MTP_RG>(A, B, HIDDEN, xt, gid.x * 8u, sg, lane, tables, part, emit, mtp_rgs(verify_rows));
    else lw_project<Q, Z, false, 1u, 1u, MTP_RG>(A, B, HIDDEN, xt, gid.x * 8u, sg, lane, tables, part, emit, mtp_rgs(verify_rows));
}

//! entry mtp_v_gdn_proj
//! Project the verifier rows through each main-stack GDN input matrix (WQKV and Z).
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_gdn_proj(device const uint* q_weight [[buffer(0)]],
                           device const uint* k_weight [[buffer(1)]],
                           device float* mtp_rconv [[buffer(2)]],
                           device float* mtp_rz [[buffer(3)]],
                           constant uint& layer_index [[buffer(4)]],
                           device const uint* mtp_rxh [[buffer(5)]],
                           constant uint& verify_rows [[buffer(6)]],
                           uint lidx [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup uint4 tables4[LW_TG_BYTES / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float2 part[1];
#define ARGS (q_weight, k_weight, mtp_rconv, mtp_rz, mtp_rxh, verify_rows, lidx, sg_id, lane, gid, tables, part)
    GDN_PAIR_DISPATCH(mtp_v_gdn_proj_lw)
#undef ARGS
}

template <uint F>
inline void mtp_v_gdn_out_lw(device const uint* w, device const uint* xt, device float4* mtp_rx4, uint verify_rows,
                             uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float2* part) {
    lw_residual<F>(w, GDN_VDIM, xt, mtp_rx4, verify_rows, tid, sg, lane, gid, tables, part);
}

//! entry mtp_v_gdn_out
//! Add each verifier row's GDN output projection to its residual.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_gdn_out(device const uint* oproj_weight [[buffer(0)]],
                          device const uint* mtp_rxo [[buffer(1)]],
                          device float4* mtp_rx4 [[buffer(2)]],
                          constant uint& layer_index [[buffer(3)]],
                          constant uint& verify_rows [[buffer(4)]],
                          uint lidx [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg_id [[simdgroup_index_in_threadgroup]],
                          uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup uint4 tables4[(LW_SIGN_BYTES + LW_TABLE_BYTES) / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float2 part[8u * 2u * 32u];
#define ARGS (oproj_weight, mtp_rxo, mtp_rx4, verify_rows, lidx, sg_id, lane, gid, tables, part)
    FORMAT_DISPATCH(SSMO_FMT[layer_index], mtp_v_gdn_out_lw)
#undef ARGS
}

// Q/K/V of an attention layer.
template <uint F>
inline void mtp_v_qkv_lw(device const uint* w, uint kind, uint rows, uint tile_base, device const uint* xt,
                         device float* mtp_rq, device float* mtp_rk, device float* mtp_rv, uint base, uint max_seq,
                         uint verify_rows, uint tid, uint sg, uint lane, uint3 gid,
                         threadgroup uchar* tables, threadgroup float2* part, LoraB lb) {
    lw_tables<F, F>(tables, tid, WG_SIZE);
    lw_project<F, F, false, 1u, 1u, MTP_RG>(LwMat<F>(w, rows, HIDDEN), LwMat<F>(w, rows, HIDDEN), HIDDEN, xt, gid.x * 8u - tile_base,
        sg, lane, tables, part, [&](uint tile, uint fm, uint fn, float2 a, float2) {
            uint n = 8u * tile + fm;
            for (uint e = 0u; e < 2u; ++e) {
                uint r = fn + e;
                if (r >= verify_rows || base + r >= max_seq) continue;
                float v = lb.on() ? a[e] + lb.at(r, n) : a[e];
                if (kind == 0u) mtp_rq[r * 2u * Q_WIDTH + n] = v;
                else if (kind == 1u) mtp_rk[r * KV_WIDTH + n] = v;
                else mtp_rv[r * KV_WIDTH + n] = v;
            }
        }, mtp_rgs(verify_rows));
}

//! entry mtp_v_qkv
//! Project the verifier rows through main-stack Q/K/V: Q and K for their norms, V's rows for the int8 cache.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_qkv(device const uint* pos [[buffer(0)]],
                      device const uint* q_weight [[buffer(1)]],
                      device const uint* k_weight [[buffer(2)]],
                      device const uint* v_weight [[buffer(3)]],
                      device float* mtp_rq [[buffer(4)]],
                      device float* mtp_rk [[buffer(5)]],
                      device float* mtp_rv [[buffer(6)]],
                      constant uint& max_seq [[buffer(7)]],
                      constant uint& layer_index [[buffer(8)]],
                      constant uint& verify_rows [[buffer(9)]],
                      device const uint* mtp_rxh [[buffer(10)]],
                      device const half* lora_qkv_b [[buffer(11)]],
                      device const half* lora_qkv_ax [[buffer(12)]],
                      device const float* lora_on [[buffer(13)]],
                      uint lidx [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg_id [[simdgroup_index_in_threadgroup]],
                      uint3 gid [[threadgroup_position_in_grid]]) {
    uint base = pos[0];
    if (base >= max_seq) return;
    threadgroup uint4 tables4[(LW_SIGN_BYTES + LW_TABLE_BYTES) / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float2 part[1];
    constexpr uint qtiles = 2u * Q_WIDTH / 8u, ktiles = KV_WIDTH / 8u;
    uint t = gid.x * 8u, kind = t < qtiles ? 0u : t < qtiles + ktiles ? 1u : 2u;
    uint fmt = kind == 0u ? QG_FMT[layer_index] : kind == 1u ? K_FMT[layer_index] : V_FMT[layer_index];
    device const uint* w = kind == 0u ? q_weight : kind == 1u ? k_weight : v_weight;
    uint rows = kind == 0u ? 2u * Q_WIDTH : KV_WIDTH, tile_base = kind == 0u ? 0u : kind == 1u ? qtiles : qtiles + ktiles;
    // The Pi adapter's B rows of q, then k, then v, and their 32 ranks of each row's A x (mtp_v_lora_qkv).
    uint b_row = kind == 0u ? 0u : kind == 1u ? 2u * Q_WIDTH : 2u * Q_WIDTH + KV_WIDTH;
    LoraB lb = lora_rows(lora_qkv_b + b_row * LORA_RANK, lora_qkv_ax + kind * LORA_RANK, LORA_QKV_RANKS, lora_on, verify_rows);
#define ARGS (w, kind, rows, tile_base, mtp_rxh, mtp_rq, mtp_rk, mtp_rv, base, max_seq, verify_rows, lidx, sg_id, lane, gid, tables, part, lb)
    FORMAT_DISPATCH(fmt, mtp_v_qkv_lw)
#undef ARGS
}

template <uint F>
inline void mtp_v_attn_out_lw(device const uint* w, device const uint* xt, device float4* mtp_rx4, uint verify_rows,
                              uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float2* part, LoraB lb) {
    lw_residual<F>(w, Q_WIDTH, xt, mtp_rx4, verify_rows, tid, sg, lane, gid, tables, part, lb);
}

//! entry mtp_v_attn_out
//! Add each verifier row's main-stack attention output to its residual.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_attn_out(device const uint* pos [[buffer(0)]],
                           device const uint* o_w [[buffer(1)]],
                           device const uint* mtp_rxo [[buffer(2)]],
                           device float4* mtp_rx4 [[buffer(3)]],
                           constant uint& max_seq [[buffer(4)]],
                           constant uint& layer_index [[buffer(5)]],
                           constant uint& verify_rows [[buffer(6)]],
                           device const half* lora_out_b [[buffer(7)]],
                           device const half* lora_out_ax [[buffer(8)]],
                           device const float* lora_on [[buffer(9)]],
                           uint lidx [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    if (pos[0] >= max_seq) return;
    LoraB lb = lora_rows(lora_out_b, lora_out_ax, LORA_RANK, lora_on, verify_rows);
    threadgroup uint4 tables4[(LW_SIGN_BYTES + LW_TABLE_BYTES) / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float2 part[8u * 2u * 32u];
#define ARGS (o_w, mtp_rxo, mtp_rx4, verify_rows, lidx, sg_id, lane, gid, tables, part, lb)
    FORMAT_DISPATCH(O_FMT[layer_index], mtp_v_attn_out_lw)
#undef ARGS
}

//! entry mtp_v_ffn_input
//! Normalize each verifier row's FFN input into the activation table.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_ffn_input(device const float4* mtp_rx4 [[buffer(0)]],
                            device const half* ffn_norm [[buffer(1)]],
                            device uint* mtp_rxh [[buffer(2)]],
                            constant uint& layer_index [[buffer(3)]],
                            constant uint& verify_rows [[buffer(4)]],
                            uint lidx [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg_id [[simdgroup_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.y;
    if (row >= verify_rows) return;
    threadgroup float sg[NUM_SG];
    float scale = mixed_rms(mtp_rx4 + row * H4, lidx, sg);
    for (uint w = lidx; w < H4; w += WG_SIZE)
        xt_word(mtp_rxh, HIDDEN, row, w, mtp_rx4[row * H4 + w] * scale * load_h4(ffn_norm, w));
}

template <uint G, uint U>
inline void mtp_v_ffn_lw(device const uint* gate_w, device const uint* up_w, device half* mtp_rmid, device const uint* xt,
                         uint verify_rows, uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables,
                         threadgroup float2* part, LoraB lg, LoraB lu) {
    lw_tables<G, U>(tables, tid, WG_SIZE);
    lw_project<G, U, true, 1u, 1u, MTP_RG>(LwMat<G>(gate_w, INTERMEDIATE, HIDDEN), LwMat<U>(up_w, INTERMEDIATE, HIDDEN), HIDDEN, xt,
        gid.x * 8u, sg, lane, tables, part, [&](uint tile, uint fm, uint fn, float2 g, float2 u) {
            uint n = 8u * tile + fm;
            for (uint e = 0u; e < 2u; ++e) {
                uint r = fn + e;
                if (r >= verify_rows) continue;
                float gate = g[e], up = u[e];
                if (lg.on()) { gate += lg.at(r, n); up += lu.at(r, n); }
                mtp_rmid[r * INTERMEDIATE + n] = half(silu(gate) * up);
            }
        }, mtp_rgs(verify_rows));
}

//! entry mtp_v_ffn
//! Apply each verifier row's main-stack FFN gate/up projection.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_ffn(device const uint* ffn_gate_weight [[buffer(0)]],
                      device const uint* ffn_up_weight [[buffer(1)]],
                      device half* mtp_rmid [[buffer(2)]],
                      constant uint& layer_index [[buffer(3)]],
                      device const uint* mtp_rxh [[buffer(4)]],
                      constant uint& verify_rows [[buffer(5)]],
                      device const half* lora_ffn_b [[buffer(6)]],
                      device const half* lora_ffn_ax [[buffer(7)]],
                      device const float* lora_on [[buffer(8)]],
                      uint lidx [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg_id [[simdgroup_index_in_threadgroup]],
                      uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup uint4 tables4[LW_TG_BYTES / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float2 part[1];
    // The Pi adapter's B rows of gate, then up, and their 32 ranks of each row's A x (mtp_v_lora_ffn).
    const bool live = lora_live(lora_on, verify_rows);
    LoraB lg = live ? LoraB{lora_ffn_b, lora_ffn_ax, LORA_FFN_RANKS} : lora_none();
    LoraB lu = live ? LoraB{lora_ffn_b + INTERMEDIATE * LORA_RANK, lora_ffn_ax + LORA_RANK, LORA_FFN_RANKS} : lora_none();
#define ARGS (ffn_gate_weight, ffn_up_weight, mtp_rmid, mtp_rxh, verify_rows, lidx, sg_id, lane, gid, tables, part, lg, lu)
    FFN_PAIR_DISPATCH(mtp_v_ffn_lw)
#undef ARGS
}

//! entry mtp_v_ffn_quant
//! Publish each verifier row's f16 FFN intermediate into the activation table.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_ffn_quant(device const half* mtp_rmid [[buffer(0)]],
                            device uint* mtp_rxi [[buffer(1)]],
                            constant uint& verify_rows [[buffer(2)]],
                            uint lidx [[thread_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.y, w = gid.x * WG_SIZE + lidx;
    if (row >= verify_rows || w >= INTERMEDIATE / 4u) return;
    xt_word(mtp_rxi, INTERMEDIATE, row, w, float4(load_h4(mtp_rmid + row * INTERMEDIATE, w)));
}

template <uint F>
inline void mtp_v_ffn_down_lw(device const uint* w, device const uint* xt, device float4* mtp_rx4, uint verify_rows,
                              uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float2* part, LoraB lb) {
    lw_residual<F>(w, INTERMEDIATE, xt, mtp_rx4, verify_rows, tid, sg, lane, gid, tables, part, lb);
}

//! entry mtp_v_ffn_down
//! Add each verifier row's main-stack FFN down projection to its residual.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_ffn_down(device const uint* ffn_down_weight [[buffer(0)]],
                           device const uint* mtp_rxi [[buffer(1)]],
                           device float4* mtp_rx4 [[buffer(2)]],
                           constant uint& layer_index [[buffer(3)]],
                           constant uint& verify_rows [[buffer(4)]],
                           device const half* lora_down_b [[buffer(5)]],
                           device const half* lora_down_ax [[buffer(6)]],
                           device const float* lora_on [[buffer(7)]],
                           uint lidx [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    LoraB lb = lora_rows(lora_down_b, lora_down_ax, LORA_RANK, lora_on, verify_rows);
    threadgroup uint4 tables4[(LW_SIGN_BYTES + LW_TABLE_BYTES) / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float2 part[8u * 2u * 32u];
#define ARGS (ffn_down_weight, mtp_rxi, mtp_rx4, verify_rows, lidx, sg_id, lane, gid, tables, part, lb)
    FORMAT_DISPATCH(DOWN_FMT[layer_index], mtp_v_ffn_down_lw)
#undef ARGS
}

// The Pi adapter's A x (lora.metalh).
//! plane lora_qkv_ax: 2048 * 96 * 2 bytes
//! plane lora_out_ax: 2048 * 32 * 2 bytes
//! plane lora_ffn_ax: 2048 * 64 * 2 bytes
//! plane lora_down_ax: 2048 * 32 * 2 bytes
//! plane lora_part: 17 * 8 * 32 * 4 bytes
//! plane lora_count: 64 * 4 bytes
// Whether the adapter runs on each row (lora.metalh): mtp_v_embed's verifier rows, prompt_regions' prompt rows.
//! plane lora_on: 2048 * 4 bytes
constant uint LORA_KS_HIDDEN = HIDDEN / 1024u;
constant uint LORA_KS_Q = Q_WIDTH / 1024u;
constant uint LORA_KS_INTER = INTERMEDIATE / 1024u;
static_assert(LORA_ROWS == MTP_ROWS, "lora.metalh reads the verifier's rows");

//! entry mtp_v_lora_qkv
//! The Pi adapter's (alpha / rank) A x of each verifier row's attention input, for q, k and v.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_lora_qkv(device const uint* mtp_rxh [[buffer(0)]],
                           device const half* lora_qkv_a [[buffer(1)]],
                           device half* lora_qkv_ax [[buffer(2)]],
                           constant uint& verify_rows [[buffer(3)]],
                           constant uint& layer_index [[buffer(4)]],
                           coherent(device) device float* lora_part [[buffer(5)]],
                           device atomic_uint* lora_count [[buffer(6)]],
                           device const float* lora_on [[buffer(7)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    if (!lora_live(lora_on, verify_rows)) return;
    threadgroup float red[8u * MTP_ROWS * 8u];
    threadgroup uint flag[1];
    device atomic_uint* count = lora_count + gid.x;
    if (lora_ax_part<HIDDEN, LORA_KS_HIDDEN>(mtp_rxh, lora_qkv_a, 8u * gid.x, gid.y, lora_part, LORA_QKV_RANKS, count, tid, sg_id, lane, red, flag))
        lora_ax_fold<LORA_KS_HIDDEN>(lora_part, LORA_QKV_RANKS, 8u * gid.x, verify_rows, count, lora_qkv_ax, lora_on, tid);
}

//! entry mtp_v_lora_out
//! The Pi adapter's (alpha / rank) A x of each verifier row's gated attention output.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_lora_out(device const uint* mtp_rxo [[buffer(0)]],
                           device const half* lora_out_a [[buffer(1)]],
                           device half* lora_out_ax [[buffer(2)]],
                           constant uint& verify_rows [[buffer(3)]],
                           constant uint& layer_index [[buffer(4)]],
                           coherent(device) device float* lora_part [[buffer(5)]],
                           device atomic_uint* lora_count [[buffer(6)]],
                           device const float* lora_on [[buffer(7)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    if (!lora_live(lora_on, verify_rows)) return;
    threadgroup float red[8u * MTP_ROWS * 8u];
    threadgroup uint flag[1];
    device atomic_uint* count = lora_count + 16u + gid.x;
    if (lora_ax_part<Q_WIDTH, LORA_KS_Q>(mtp_rxo, lora_out_a, 8u * gid.x, gid.y, lora_part, LORA_RANK, count, tid, sg_id, lane, red, flag))
        lora_ax_fold<LORA_KS_Q>(lora_part, LORA_RANK, 8u * gid.x, verify_rows, count, lora_out_ax, lora_on, tid);
}

//! entry mtp_v_lora_ffn
//! The Pi adapter's (alpha / rank) A x of each verifier row's FFN input, for gate and up.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_lora_ffn(device const uint* mtp_rxh [[buffer(0)]],
                           device const half* lora_ffn_a [[buffer(1)]],
                           device half* lora_ffn_ax [[buffer(2)]],
                           constant uint& verify_rows [[buffer(3)]],
                           constant uint& layer_index [[buffer(4)]],
                           coherent(device) device float* lora_part [[buffer(5)]],
                           device atomic_uint* lora_count [[buffer(6)]],
                           device const float* lora_on [[buffer(7)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    if (!lora_live(lora_on, verify_rows)) return;
    threadgroup float red[8u * MTP_ROWS * 8u];
    threadgroup uint flag[1];
    device atomic_uint* count = lora_count + 32u + gid.x;
    if (lora_ax_part<HIDDEN, LORA_KS_HIDDEN>(mtp_rxh, lora_ffn_a, 8u * gid.x, gid.y, lora_part, LORA_FFN_RANKS, count, tid, sg_id, lane, red, flag))
        lora_ax_fold<LORA_KS_HIDDEN>(lora_part, LORA_FFN_RANKS, 8u * gid.x, verify_rows, count, lora_ffn_ax, lora_on, tid);
}

//! entry mtp_v_lora_down
//! The Pi adapter's (alpha / rank) A x of each verifier row's SwiGLU, for down.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_lora_down(device const uint* mtp_rxi [[buffer(0)]],
                            device const half* lora_down_a [[buffer(1)]],
                            device half* lora_down_ax [[buffer(2)]],
                            constant uint& verify_rows [[buffer(3)]],
                            constant uint& layer_index [[buffer(4)]],
                            coherent(device) device float* lora_part [[buffer(5)]],
                            device atomic_uint* lora_count [[buffer(6)]],
                            device const float* lora_on [[buffer(7)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg_id [[simdgroup_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    if (!lora_live(lora_on, verify_rows)) return;
    threadgroup float red[8u * MTP_ROWS * 8u];
    threadgroup uint flag[1];
    device atomic_uint* count = lora_count + 48u + gid.x;
    if (lora_ax_part<INTERMEDIATE, LORA_KS_INTER>(mtp_rxi, lora_down_a, 8u * gid.x, gid.y, lora_part, LORA_RANK, count, tid, sg_id, lane, red, flag))
        lora_ax_fold<LORA_KS_INTER>(lora_part, LORA_RANK, 8u * gid.x, verify_rows, count, lora_down_ax, lora_on, tid);
}

//! entry mtp_v_hidden_quant
//! Normalize the verified residuals for the shared output head, into the activation table.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_hidden_quant(device const float4* mtp_rx4 [[buffer(0)]],
                               device const half* hq_norm [[buffer(1)]],
                               device uint* mtp_rxh [[buffer(2)]],
                               device float4* mtp_rh [[buffer(3)]],
                               constant uint& verify_rows [[buffer(4)]],
                               uint lidx [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg_id [[simdgroup_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.y;
    if (row >= verify_rows) return;
    threadgroup float partials[NUM_SG];
    float scale = mixed_rms(mtp_rx4 + row * H4, lidx, partials);
    for (uint word = lidx; word < H4; word += WG_SIZE) {
        float4 value = mtp_rx4[row * H4 + word] * scale * load_h4(hq_norm, word);
        mtp_rh[row * H4 + word] = value;
        xt_word(mtp_rxh, HIDDEN, row, word, value);
    }
}

template <uint RG>
inline void lw_vocab_candidates(thread float2 (&bv)[RG], thread uint2 (&bi)[RG], uint rows, uint lidx, uint lane, uint sg,
                                uint col, threadgroup float* sv, threadgroup uint* si, device uint2* out, uint stride) {
    uint fm = lw_row(lane), fn = lw_col(lane);
    for (uint r = 0u; r < RG; ++r) {
        for (uint mask = 2u; mask <= 16u; mask <<= 1u) {
            if (mask == 8u) continue;
            for (uint e = 0u; e < 2u; ++e) {
                float ov = simd_shuffle_xor(bv[r][e], mask); uint oi = simd_shuffle_xor(bi[r][e], mask);
                if (better_value(ov, oi, bv[r][e], bi[r][e])) { bv[r][e] = ov; bi[r][e] = oi; }
            }
        }
        if (fm == 0u) for (uint e = 0u; e < 2u; ++e) { sv[sg * MTP_ROWS + 8u * r + fn + e] = bv[r][e]; si[sg * MTP_ROWS + 8u * r + fn + e] = bi[r][e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lidx < rows) {
        float v = NEG_INF; uint i = 0xffffffffu;
        for (uint g = 0u; g < NUM_SG; ++g)
            if (better_value(sv[g * MTP_ROWS + lidx], si[g * MTP_ROWS + lidx], v, i)) { v = sv[g * MTP_ROWS + lidx]; i = si[g * MTP_ROWS + lidx]; }
        out[lidx * stride + col] = uint2(as_type<uint>(v), i);
    }
}

//! entry mtp_v_vocab
//! Project the verified hidden rows through the shared output vocabulary.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_vocab(device const uint* output_weight [[buffer(0)]],
                        device const uint* mtp_rxh [[buffer(1)]],
                        device uint2* mtp_rcand [[buffer(2)]],
                        constant uint& verify_rows [[buffer(3)]],
                        device const uint* pos [[buffer(4)]],
                        device const uint* mtp_rtree [[buffer(5)]],
                        constant uint& sample_temp_think [[buffer(6)]],
                        constant uint& sample_seed [[buffer(7)]],
                        constant uint& sample_cap [[buffer(8)]],
                        device const uint* sample_region [[buffer(9)]],
                        constant uint& sample_temp_answer [[buffer(10)]],
                        constant uint& sample_temp_tool [[buffer(11)]],
                        uint lidx [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg_id [[simdgroup_index_in_threadgroup]],
                        uint3 gid [[threadgroup_position_in_grid]],
                        uint3 nwg [[threadgroups_per_grid]]) {
    threadgroup uint4 tables4[(LW_SIGN_BYTES + LW_TABLE_BYTES) / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float sv[NUM_SG * MTP_ROWS]; threadgroup uint si[NUM_SG * MTP_ROWS];
    lw_tables<FMT_Q4K_AL, FMT_Q4K_AL>(tables, lidx, WG_SIZE);
    LwMat<FMT_Q4K_AL> W(output_weight, VOCAB, HIDDEN);
    uint fm = lw_row(lane), fn = lw_col(lane), rgs = mtp_rgs(verify_rows);
    float2 bv[MTP_RG]; uint2 bi[MTP_RG];
    for (uint r = 0u; r < MTP_RG; ++r) { bv[r] = float2(NEG_INF); bi[r] = uint2(0xffffffffu); }
    // Uniform over the launch: greedy in every region, the noise is not computed.
    bool sampled = (sample_temp_think | sample_temp_answer | sample_temp_tool) != 0u;
    float cap = sample_cap_of(sample_cap);
    float2 temp[MTP_RG]; uint2 key[MTP_RG];
    for (uint r = 0u; r < MTP_RG; ++r)
        for (uint e = 0u; e < 2u; ++e) {
            uint row = 8u * r + fn + e;
            temp[r][e] = sample_region_temp(tree_region(mtp_rtree, row, sample_region[0]),
                                            sample_temp_think, sample_temp_answer, sample_temp_tool);
            key[r][e] = sample_key(sample_seed, 0u, pos[0] + 1u + tree_depth(mtp_rtree, row));
        }
    for (uint tile = gid.x * NUM_SG + sg_id; tile < VOCAB / 8u; tile += nwg.x * NUM_SG) {
        uint id = 8u * tile + fm;
        // Every row group verified: one tile decodes the weights once for all of them (lanes.metalh lw_tiles_rg).
        if (MTP_RG > 1u && rgs == MTP_RG) {
            float2 acc[MTP_RG][2][1];
            lw_tiles_rg<FMT_Q4K_AL, FMT_Q4K_AL, false, 1u, MTP_RG>(W, W, tile, HIDDEN, mtp_rxh, 0u, HIDDEN / 256u, lane,
                tables + LW_SIGN_BYTES, tables + LW_SIGN_BYTES, reinterpret_cast<threadgroup const uint4*>(tables), acc);
            for (uint r = 0u; r < MTP_RG; ++r)
                for (uint e = 0u; e < 2u; ++e) {
                    float v = acc[r][0][0][e];
                    if (sampled) v += temp[r][e] * sample_gumbel(key[r][e], id, cap);
                    if (better_value(v, id, bv[r][e], bi[r][e])) { bv[r][e] = v; bi[r][e] = id; }
                }
        } else {
            for (uint r = 0u; r < MTP_RG; ++r) {
                if (r >= rgs) break;
                float2 acc[2][1];
                lw_tiles<FMT_Q4K_AL, FMT_Q4K_AL, false, 1u>(W, W, tile, HIDDEN, xt_group(mtp_rxh, HIDDEN, r), 0u, HIDDEN / 256u, lane,
                    tables + LW_SIGN_BYTES, tables + LW_SIGN_BYTES, reinterpret_cast<threadgroup const uint4*>(tables), acc);
                for (uint e = 0u; e < 2u; ++e) {
                    float v = acc[0][0][e];
                    if (sampled) v += temp[r][e] * sample_gumbel(key[r][e], id, cap);
                    if (better_value(v, id, bv[r][e], bi[r][e])) { bv[r][e] = v; bi[r][e] = id; }
                }
            }
        }
    }
    lw_vocab_candidates<MTP_RG>(bv, bi, verify_rows, lidx, lane, sg_id, gid.x, sv, si, mtp_rcand, NUM_VOCAB_WGS);
}

//! entry vocab_project
//! The prompt's last row through the shared output vocabulary, one candidate a threadgroup.
[[max_total_threads_per_threadgroup(256)]]
kernel void vocab_project(device const uint* out_w [[buffer(0)]],
                          device const uint* hidden_quantized [[buffer(1)]],
                          device uint2* candidates [[buffer(2)]],
                          device const uint* pos [[buffer(3)]],
                          constant uint& sample_temp_think [[buffer(4)]],
                          constant uint& sample_seed [[buffer(5)]],
                          constant uint& sample_cap [[buffer(6)]],
                          device const uint* sample_region [[buffer(7)]],
                          constant uint& sample_temp_answer [[buffer(8)]],
                          constant uint& sample_temp_tool [[buffer(9)]],
                          uint lidx [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg_id [[simdgroup_index_in_threadgroup]],
                          uint3 gid [[threadgroup_position_in_grid]],
                          uint3 nwg [[threadgroups_per_grid]]) {
    // hidden_quant's one Q8 row (mixed_q8_word_global's planes) as verifier row 0 of the tile.
    threadgroup uint4 tables4[(LW_SIGN_BYTES + LW_TABLE_BYTES) / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float sv[NUM_SG * MTP_ROWS]; threadgroup uint si[NUM_SG * MTP_ROWS];
    lw_tables<FMT_Q4K_AL, FMT_Q4K_AL>(tables, lidx, WG_SIZE);
    LwMat<FMT_Q4K_AL> W(out_w, VOCAB, HIDDEN);
    uint fm = lw_row(lane), fn = lw_col(lane), g = fn >> 1u, slot = 4u * fm + g;
    device const float* scales = reinterpret_cast<device const float*>(hidden_quantized + 9u * BPR_H);
    device const int* sums = reinterpret_cast<device const int*>(hidden_quantized + 8u * BPR_H);
    float2 bv[1] = {float2(NEG_INF)}; uint2 bi[1] = {uint2(0xffffffffu)};
    float temp = sample_region_temp(sample_region[0], sample_temp_think, sample_temp_answer, sample_temp_tool);
    bool sampled = temp != 0.0f;
    float cap = sample_cap_of(sample_cap);
    uint key = sample_key(sample_seed, 0u, pos[0] + 1u);
    for (uint tile = gid.x * NUM_SG + sg_id; tile < VOCAB / 8u; tile += nwg.x * NUM_SG) {
        float2 acc = 0.0f;
        for (uint sb = 0u; sb < HIDDEN / 256u; ++sb) {
            Lw<FMT_Q4K_AL>::Head h = W.head(tile, sb, fm);
            for (uint j = 0u; j < 8u; ++j) {
                uint kk = 8u * sb + j;
                half4 a0 = fn == 0u ? half4(as_type<char4>(hidden_quantized[fm * BPR_H + kk])) : half4(0.0h);
                float2 xs = float2(scales[kk], 0.0f), s = float2(float(sums[kk]), 0.0f);
                uint p = W.pay(tile, kk, slot);
                half4 w0, w1;
                Lw<FMT_Q4K_AL>::ops(p, h, j, g, tables + LW_SIGN_BYTES, reinterpret_cast<threadgroup const uint4*>(tables), w0, w1);
                float4 c = Lw<FMT_Q4K_AL>::coef(p, h, j, g);
                float2 dot = 0.0f;
                for (uint q = 0u; q < 4u; ++q) lw_mma(dot, half2(w0[q], w1[q]), half2(a0[q], 0.0h));
                acc = fma(dot, c.x * xs, acc) - xs * (c.y * s);
            }
        }
        uint id = 8u * tile + fm;
        // Only the lanes of column 0 hold the row (lw_vocab_candidates keeps them); the others' noise is never read.
        if (sampled) acc.x += temp * sample_gumbel(key, id, cap);
        if (better_value(acc.x, id, bv[0].x, bi[0].x)) { bv[0].x = acc.x; bi[0].x = id; }
    }
    lw_vocab_candidates<1u>(bv, bi, 1u, lidx, lane, sg_id, gid.x, sv, si, candidates, 0u);
}

//! entry mtp_v_select
//! Select the verified greedy ids and the longest accepted path of the draft tree.
//! rows-max: 8
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_select(device const uint2* mtp_rcand [[buffer(0)]],
                         device const uint* mtp_rtree [[buffer(1)]],
                         device uint* mtp_rtok [[buffer(2)]],
                         device uint* mtp_accept [[buffer(3)]],
                         device uint* mtp_depth [[buffer(4)]],
                         constant uint& verify_rows [[buffer(5)]],
                         device uint* mtp_dwide [[buffer(6)]],
                         uint lidx [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint sg_id [[simdgroup_index_in_threadgroup]]) {
    // A row's greedy id a simdgroup.
    threadgroup uint ids[MTP_ROWS];
    for(uint row=sg_id;row<verify_rows;row+=NUM_SG) {
        device const uint2* candidates=mtp_rcand+row*NUM_VOCAB_WGS;
        float bv=NEG_INF;uint bi=0xffffffffu;
        for(uint c=lane;c<NUM_VOCAB_WGS;c+=32u){uint2 v=candidates[c];float score=as_type<float>(v.x);if(better_value(score,v.y,bv,bi)){bv=score;bi=v.y;}}
        for(uint off=16u;off>0u;off>>=1u){float ov=simd_shuffle_down(bv,off);uint oi=simd_shuffle_down(bi,off);if(lane+off<32u&&better_value(ov,oi,bv,bi)){bv=ov;bi=oi;}}
        if(lane==0u) ids[row]=bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(lidx!=0u) return;
    // From the anchor, follow the child whose draft token is the row's greedy id.
    uint row=0u,accepted=0u; uint2 path=uint2(0u);
    while(true) {
        uint next=0xffffffffu;
        for(uint child=row+1u;child<verify_rows;++child)
            if(tree_parent(mtp_rtree,child)==row&&tree_depth(mtp_rtree,child)==accepted+1u&&tree_token(mtp_rtree,child)==ids[row])
                next=child;
        mtp_rtok[accepted]=ids[row];
        if(next==0xffffffffu) break;
        row=next; ++accepted; path=path_with(path,accepted,row);
    }
    mtp_accept[0]=accepted;
    // The accepted path, the row at depth i in nibble i of two words.
    mtp_depth[0]=path.x; mtp_depth[1]=path.y;
    bool rare=false;
    for(uint a=0u;a<=accepted;++a) rare=rare||(mtp_rtok[a]>=98304u&&mtp_rtok[a]<248044u);
    mtp_dwide[0]=rare?64u:(mtp_dwide[0]>0u?mtp_dwide[0]-1u:0u);
}

//! entry mtp_v_features
//! Gather the accepted path's captured features, in depth order, into the draft block's context table.
//! rows-max: 8
// mtp_v_gdn_input captures every verification row's five features (mtp_rxf, MTP_ROWS rows).
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_features(device const uint* mtp_rxf [[buffer(0)]],
                           device uint* dspine_xf [[buffer(1)]],
                           device const uint* mtp_accept [[buffer(2)]],
                           device const uint* mtp_depth [[buffer(3)]],
                           uint lidx [[thread_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    constexpr uint K = 5u * HIDDEN;
    uint depth = gid.x;
    if (depth > mtp_accept[0]) return;
    uint row = path_row(uint2(mtp_depth[0], mtp_depth[1]), depth);
    device const uint* from = xt_group(mtp_rxf, K, row >> 3u);
    device uint* to = xt_group(dspine_xf, K, depth >> 3u);
    uint rs = row & 7u, rd = depth & 7u;
    device const half* fh = reinterpret_cast<device const half*>(from);
    device half* th = reinterpret_cast<device half*>(to);
    for (uint w = lidx; w < K / 4u; w += WG_SIZE) {
        uint kk = w >> 3u, plane = w & 7u;
        *reinterpret_cast<device half4*>(th + xt_half_at(kk, rd, plane)) = *reinterpret_cast<device const half4*>(fh + xt_half_at(kk, rs, plane));
    }
    device const float* fs = reinterpret_cast<device const float*>(from);
    device float* ts = reinterpret_cast<device float*>(to);
    for (uint i = lidx; i < K / 16u; i += WG_SIZE) {
        uint kk = i >> 1u, h = i & 1u;
        ts[xt_sum_at(K, kk, h, rd)] = fs[xt_sum_at(K, kk, h, rs)];
    }
}
