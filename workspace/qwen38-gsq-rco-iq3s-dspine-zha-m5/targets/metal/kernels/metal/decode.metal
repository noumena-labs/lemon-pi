#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Qwen3.8-27B GSQ/RCO mixed-format Metal decode with verification of a DSpine draft chain of up to MTP_ROWS target rows.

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
constant uint MTP_ROWS = 16u;
constant uint MTP_SLOTS = MTP_ROWS + 1u;
// The longest path a step commits: the anchor and the draft block's fifteen proposals (the tree's depth bound).
constant uint MTP_PATH = 16u;
// The row groups of the verifier's accelerator tile (lanes.metalh): rows 8 g .. 8 g + 7.
constant uint MTP_RG = MTP_ROWS / 8u;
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

// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/mixed.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/lanes.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/lora.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/attention.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/zha.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/gdn.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/dspine_shape.metalh"
// #include "qwen38-gsq-rco-iq3s-dspine-zha-m5-metal/metal/sample.metalh"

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
// The verification rows are a draft tree (dspine_block.metal dspine_tree).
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
//! rows-max: 16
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
//! Commit accepted verifier ids, bound by budget and stop ids, then select the convolution slot and record the pending rows.
//! stream: at-next-position
//! cursor-index: 0
//! rows-max: 16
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

//! entry mtp_v_gdn_mix
//! Settle the last step's committed GDN rows onto the state, then run the ordered verifier-row recurrences from it, keeping each row's inputs.
//! rows-max: 16
constant uint MIX_SG = NUM_SG;
static_assert(GDN_PEND_ROWS == MTP_ROWS, "a pending half holds one step's verification rows");
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_gdn_mix(device const float* mtp_rconv [[buffer(0)]],
                          device const float* mtp_rz [[buffer(1)]],
                          device const float* conv_w [[buffer(2)]],
                          device float* conv_state [[buffer(3)]],
                          device float4* gdn_state [[buffer(4)]],
                          device const uint* mtp_slot [[buffer(5)]],
                          device const float* ssm_norm [[buffer(6)]],
                          device uint* mtp_rxo [[buffer(7)]],
                          constant uint& verify_rows [[buffer(8)]],
                          device const uint* mtp_rtree [[buffer(9)]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg_id [[simdgroup_index_in_threadgroup]],
                          uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float gq[MTP_ROWS*GDN_HDIM],gk[MTP_ROWS*GDN_HDIM],gvo[MTP_ROWS*GDN_HDIM];
    // The first SK_ROWS pending rows' keys are staged in threadgroup memory.
    constexpr uint SK_ROWS=8u;
    threadgroup float4 sk[SK_ROWS*GDN_HDIM/4u];
    threadgroup float2 geb[MTP_ROWS],seb[MTP_PATH];
    threadgroup uint tpar[MTP_ROWS];
    uint h=gid.x, kh=h%GDN_KHEADS, rows=min(verify_rows,MTP_ROWS), committed=mtp_slot[0], cols4=GDN_HDIM/4u;
    // The last step's committed rows, pending in half `prior` in depth order along `ppath`; this step's go in the other.
    device float* words=reinterpret_cast<device float*>(gdn_state);
    uint settle=gdn_pending_count(mtp_slot), prior=gdn_pending_half(mtp_slot); uint2 ppath=gdn_pending_path(mtp_slot);
    uint tid=32u*sg_id+lane;
    for (uint e=tid;e<min(settle,SK_ROWS)*cols4;e+=WG_SIZE)
        sk[e]=reinterpret_cast<device const float4*>(gdn_pending(words,prior,path_row(ppath,e/cols4))+h*GDN_HDIM)[e%cols4];
    if (tid<settle) {
        device const float* p=gdn_pending(words,prior,path_row(ppath,tid));
        seb[tid]=float2(p[2u*GDN_VDIM+2u*h],p[2u*GDN_VDIM+2u*h+1u]);
    }
    // The tree's parents, for the scan: staged here, off its steps' dependency chains.
    if (sg_id==0u && lane<rows) tpar[lane]=tree_parent(mtp_rtree,lane);

    for (uint t=sg_id;t<rows;t+=MIX_SG) {
        uint depth=tree_depth(mtp_rtree,t); uint2 path=tree_path(mtp_rtree,t);
        device const float* window=conv_state+committed*CONV_SLOT_WORDS;
        device const float* cur=mtp_rconv+t*CONV_DIM;
        device float* slot=conv_state+mtp_row_slot(committed,t)*CONV_SLOT_WORDS;
        // Tap i of row t's window: the input 3 - i places before it on its root path, or the committed window's.
        auto tap=[&](uint c,uint i) {
            uint back=3u-i;
            return back>depth ? window[c*3u+(i+depth)] : mtp_rconv[path_row(path,depth-back)*CONV_DIM+c];
        };
        auto channel=[&](uint c,bool publish) {
            float t0=tap(c,0u),t1=tap(c,1u),t2=tap(c,2u),x=cur[c];
            if (publish) { slot[c*3u]=t1; slot[c*3u+1u]=t2; slot[c*3u+2u]=x; }
            return silu(t0*conv_w[c*4u]+t1*conv_w[c*4u+1u]+t2*conv_w[c*4u+2u]+x*conv_w[c*4u+3u]);
        };
        // Q and k belong to key head kh, which value heads kh, kh + 16 and kh + 32 share: the first publishes.
        float qd[4],kd[4],vd[4];
        for (uint s4=0u;s4<4u;++s4) {
            uint d=lane+32u*s4;
            qd[s4]=channel(kh*GDN_HDIM+d,h<GDN_KHEADS);
            kd[s4]=channel(GDN_KDIM+kh*GDN_HDIM+d,h<GDN_KHEADS);
            vd[s4]=channel(2u*GDN_KDIM+h*GDN_HDIM+d,true);
        }
        float qsum=0.0f,ksum=0.0f;
        for (uint s4=0u;s4<4u;++s4) { qsum+=simd_sum(qd[s4]*qd[s4]); ksum+=simd_sum(kd[s4]*kd[s4]); }
        float qs=1.0f/max(sqrt(qsum),EPS)*rsqrt(float(GDN_HDIM)), ks=1.0f/max(sqrt(ksum),EPS);
        // The row's recurrence inputs, for the next step (or prompt) to replay onto the base if the step commits it.
        device float* pending=gdn_pending(words,prior^1u,t);
        for (uint s4=0u;s4<4u;++s4) {
            uint d=lane+32u*s4;
            gq[t*GDN_HDIM+d]=qd[s4]*qs; gk[t*GDN_HDIM+d]=kd[s4]*ks; gvo[t*GDN_HDIM+d]=vd[s4];
            pending[h*GDN_HDIM+d]=kd[s4]*ks; pending[GDN_VDIM+h*GDN_HDIM+d]=vd[s4];
        }
        if (lane==0u) geb[t]=float2(pending[2u*GDN_VDIM+2u*h],pending[2u*GDN_VDIM+2u*h+1u]);
    }
    // Device too: a rebuilt parent reads its v back from the pending half.
    threadgroup_barrier(mem_flags::mem_threadgroup|mem_flags::mem_device);

    uint keep=0u;
    for (uint t=2u;t<rows;++t) { uint p=tpar[t]; if (p+1u!=t) keep|=1u<<p; }
    uint base=h*GDN_HDIM*cols4, grp=lane/GDN_GROUP, sub=lane%GDN_GROUP, c4=4u*sub;
    // An 8-lane group steps two state rows at once, j and j + 4: two independent chains a step share its k and q.
    for (uint b=0u;b<GDN_HDIM/(MIX_SG*8u);++b) {
        uint j[2]={(GDN_HDIM/MIX_SG)*sg_id+8u*b+grp,(GDN_HDIM/MIX_SG)*sg_id+8u*b+4u+grp};
        float4 cur[2][4], saved[2][4]; uint saved_row=0xffffffffu;
        // The first SK_ROWS committed rows' v at this pair's state rows, loaded ahead of the chain (unrolled: registers).
        float sv[2][SK_ROWS];
        for (uint d=0u;d<SK_ROWS;++d) if (d<settle) {
            device const float* v=gdn_pending(words,prior,path_row(ppath,d))+GDN_VDIM+h*GDN_HDIM;
            for (uint r=0u;r<2u;++r) sv[r][d]=v[j[r]];
        }
        for (uint r=0u;r<2u;++r) for (uint i=0u;i<4u;++i) cur[r][i]=gdn_state[base+j[r]*cols4+c4+i];
        if (settle!=0u) {
            for (uint d=0u;d<SK_ROWS;++d) if (d<settle) {
                threadgroup const float4* kd=sk+d*cols4+c4;
                float4 k[4]={kd[0],kd[1],kd[2],kd[3]};
                for (uint r=0u;r<2u;++r) gdn_row_step(cur[r],k,sv[r][d],seb[d]);
            }
            // A path past SK_ROWS.
            for (uint d=SK_ROWS;d<settle;++d) {
                device const float* p=gdn_pending(words,prior,path_row(ppath,d));
                device const float4* kd=reinterpret_cast<device const float4*>(p+h*GDN_HDIM)+c4;
                float4 k[4]={kd[0],kd[1],kd[2],kd[3]};
                for (uint r=0u;r<2u;++r) gdn_row_step(cur[r],k,p[GDN_VDIM+h*GDN_HDIM+j[r]],seb[d]);
            }
            for (uint r=0u;r<2u;++r) for (uint i=0u;i<4u;++i) gdn_state[base+j[r]*cols4+c4+i]=cur[r][i];
        }
        for (uint t=0u;t<rows;++t) {
            uint parent=tpar[t];
            if (t!=0u && parent+1u!=t) {
                if (parent==saved_row) { for (uint r=0u;r<2u;++r) for (uint i=0u;i<4u;++i) cur[r][i]=saved[r][i]; }
                else {
                    uint2 rpath=tree_path(mtp_rtree,parent);
                    for (uint r=0u;r<2u;++r) for (uint i=0u;i<4u;++i) cur[r][i]=gdn_state[base+j[r]*cols4+c4+i];
                    for (uint d=0u;d<=tree_depth(mtp_rtree,parent);++d) {
                        uint u=path_row(rpath,d);
                        threadgroup const float4* ku=reinterpret_cast<threadgroup const float4*>(gk+u*GDN_HDIM)+c4;
                        float4 k[4]={ku[0],ku[1],ku[2],ku[3]};
                        device const float* pending=gdn_pending(words,prior^1u,u)+GDN_VDIM+h*GDN_HDIM;
                        for (uint r=0u;r<2u;++r) gdn_row_step(cur[r],k,pending[j[r]],geb[u]);
                    }
                }
            }
            threadgroup const float4* kt=reinterpret_cast<threadgroup const float4*>(gk+t*GDN_HDIM)+c4;
            threadgroup const float4* qt=reinterpret_cast<threadgroup const float4*>(gq+t*GDN_HDIM)+c4;
            float4 k[4]={kt[0],kt[1],kt[2],kt[3]}, q[4]={qt[0],qt[1],qt[2],qt[3]};
            float2 eb=geb[t];
            for (uint r=0u;r<2u;++r) gdn_row_step(cur[r],k,gvo[t*GDN_HDIM+j[r]],eb);
            float o[2];
            for (uint r=0u;r<2u;++r) o[r]=gdn_row_out(cur[r],q);
            if (sub==0u) for (uint r=0u;r<2u;++r) gvo[t*GDN_HDIM+j[r]]=o[r];
            if ((keep>>t)&1u) { for (uint r=0u;r<2u;++r) for (uint i=0u;i<4u;++i) saved[r][i]=cur[r][i]; saved_row=t; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Epilogue: the gated RMS norm of row t, then its activation-table words (four values a lane).
    for (uint t=sg_id;t<rows;t+=MIX_SG) {
        device const float* z=mtp_rz+t*GDN_VDIM+h*GDN_HDIM;
        float od[4], osum=0.0f;
        for (uint s4=0u;s4<4u;++s4) od[s4]=gvo[t*GDN_HDIM+lane+32u*s4];
        for (uint s4=0u;s4<4u;++s4) osum+=simd_sum(od[s4]*od[s4]);
        float norm=rsqrt(osum/float(GDN_HDIM)+EPS);
        for (uint s4=0u;s4<4u;++s4) { uint d=lane+32u*s4; gvo[t*GDN_HDIM+d]=od[s4]*norm*ssm_norm[d]*silu(z[d]); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float* o=gvo+t*GDN_HDIM+4u*lane;
        // The GDN output projection reads the rows as exact halves (scale 1) from the activation table.
        xt_word(mtp_rxo,GDN_VDIM,t,(h*GDN_HDIM)/4u+lane,float4(o[0],o[1],o[2],o[3]),MTP_ROWS);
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
//! Embed the committed anchor and fifteen mask tokens into one proposal block, and find the text's last tokens earlier in it.
// A threadgroup a block row.
[[max_total_threads_per_threadgroup(256)]]
kernel void dspine_block_embed(device const uint* all_ids [[buffer(0)]],
                               device const uint* pos [[buffer(1)]],
                               device const uint* embd_q [[buffer(2)]],
                               device uint* dspine_block_ids [[buffer(3)]],
                               device float4* dspine_hidden [[buffer(4)]],
                               device const uint* seq_tok [[buffer(5)]],
                               device atomic_ulong* dspine_copy_key [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.y, p = pos[0], token = row == 0u ? all_ids[p] : DSPINE_MASK;
    if (tid == 0u) dspine_block_ids[row] = token;
    decode_embedding(token, tid, embd_q, dspine_hidden + row * H4);
    const uint last = seq_tok[p];
    ulong key = 0ul;
    for (uint e = row * WG_SIZE + tid; e < p; e += DSPINE_ROWS * WG_SIZE) {
        if (seq_tok[e] != last) continue;
        uint matched = 1u;
        while (matched < DSPINE_COPY_MAX && matched <= e && seq_tok[e - matched] == seq_tok[p - matched]) ++matched;
        key = max(key, dspine_copy_word(matched, p - e));
    }
    for (uint x = 16u; x != 0u; x >>= 1u) key = max(key, as_type<ulong>(simd_shuffle_xor(as_type<uint2>(key), x)));
    if ((tid & 31u) == 0u && key != 0ul) atomic_max_explicit(dspine_copy_key, key, memory_order_relaxed);
}

//! entry mtp_v_embed
//! Embed the committed token and the draft tree's tokens into the verifier rows, and set whether the adapter runs on each.
//! rows-max: 16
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
//! rows-max: 16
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
//! Split causal attention by KV head: eight listed 64-key chunks of a KV head's six query heads for eight verifier rows.
//! rows-max: 16
// Grid: attention.metalh's tile over M = 48 fused rows, reading the chunks' K/V once for all of them.
constant uint ATT_SPLIT = 512u;
constant uint ATT_RT = 8u;
constant ushort ATT_M = ushort(ATT_RT * GROUP_SIZE);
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
    // The accelerator's tensors take unqualified element types.
    device half* q = const_cast<device half*>(mtp_rqa) + (kvh * MTP_ROWS + r0) * GROUP_SIZE * HEAD_DIM;
    ulong slot = (ulong(gid.z) * KV_HEADS + kvh) * ((max_seq + ATT_SPLIT - 1u) / ATT_SPLIT) + split;
    // The span's unnormalized O ([48][256]) and each row's (maximum, sum), for the reduce.
    auto finish = [&](thread auto& o) {
        o.store(tensor(mtp_rpart + slot * ATT_M * HEAD_DIM, dextents<int, 2>{int(HEAD_DIM), int(ATT_M)},
                       array<int, 2>{1, int(HEAD_DIM)}).template slice<HEAD_DIM, ATT_M>(0, 0));
        if (lidx < ATT_M) {
            mtp_rstat[(slot * ATT_M + lidx) * 2u] = row_max[lidx];
            mtp_rstat[(slot * ATT_M + lidx) * 2u + 1u] = row_sum[lidx];
        }
    };
    AttList keys{sel + zha_list_at(max_seq) + e0, min(ATT_SPLIT / ATT_N, count - e0)};
    att_tile<ATT_M>(q, const_cast<device uchar*>(kvq8), max_seq, kvh, keys, visible, mask, finish,
                    lidx, reinterpret_cast<threadgroup float*>(scores4), reinterpret_cast<threadgroup half*>(probs4),
                    row_max, row_sum, row_scale, rescale, reinterpret_cast<threadgroup float*>(step_ks4),
                    reinterpret_cast<threadgroup float*>(step_vs4));
}

//! entry mtp_v_attention_reduce
//! Combine each verifier row's attention spans (the indexer's list, eight chunks a span) and apply the output gate.
//! rows-max: 16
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
                                                  sigmoid_f(mtp_rq[gate + 2u]), sigmoid_f(mtp_rq[gate + 3u])), MTP_ROWS);
}

// The residual projections (FFN down, attention and GDN output).
template <bool FFN = false>
inline void lw_residual(device const uint* w, uint fmt, uint K, device const uint* xt, device float4* mtp_rx4, uint verify_rows,
                        uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float4* part,
                        device const half* ffn_norm = nullptr, device uint* ffn_xt = nullptr,
                        device float* mtp_racc = nullptr, LoraB lb = lora_none()) {
    l32_fill(fmt, fmt, tables, tid, WG_SIZE);
    float4 o[2u * MTP_RG];
    l32_part<MTP_ROWS>(fmt, w, HIDDEN, K, xt, gid.x, sg, NUM_SG, lane, tables, o);
    l32_reduce<MTP_ROWS>(sg, lane, part, o, 0u, NUM_SG);
    if (sg != 0u) return;
    for (uint g = 0u; g < MTP_RG; ++g) {
        uint r = l32_r0(lane) + 8u * g, c = 32u * gid.x + l32_c0(lane);
        device float* y = reinterpret_cast<device float*>(mtp_rx4) + r * HIDDEN + c;
        float4 x0 = 0.0f, x1 = 0.0f;
        if (r < verify_rows) {
            float4 p0 = o[2u * g], p1 = o[2u * g + 1u];
            if (lb.on()) { p0 += lb.at4(r, c); p1 += lb.at4(r, c + 16u); }
            x0 = *reinterpret_cast<device float4*>(y) + p0;
            x1 = *reinterpret_cast<device float4*>(y + 16u) + p1;
            *reinterpret_cast<device float4*>(y) = x0;
            *reinterpret_cast<device float4*>(y + 16u) = x1;
        }
        if constexpr (FFN) {
            // A row's four lanes (l, l ^ 1, l ^ 8, l ^ 9) hold its 32 columns: all of them take part in the sums.
            float ss = dot(x0, x0) + dot(x1, x1);
            ss += simd_shuffle_xor(ss, 1u); ss += simd_shuffle_xor(ss, 8u);
            if ((lane & 9u) == 0u) mtp_racc[r * (HIDDEN / 32u) + gid.x] = ss;
            l32_table_out(ffn_xt, HIDDEN, MTP_ROWS, gid.x, lane, verify_rows, g, x0 * load_h4(ffn_norm, c / 4u),
                          x1 * load_h4(ffn_norm, c / 4u + 4u));
        }
    }
}

// The drafter's captured layer inputs.
inline uint mtp_capture_slot(uint layer) {
    return layer == 2u ? 0u : layer == 17u ? 1u : layer == 32u ? 2u : layer == 47u ? 3u : layer == 62u ? 4u : 5u;
}
// A verifier row's mixer input: its norm into the activation table and, at a capture layer, the input itself.
inline void mtp_v_input_row(device const float4* mtp_rx4, device const half* attn_norm, device uint* mtp_rxh,
                            device uint* mtp_rxf, uint layer, uint row, uint lidx, threadgroup float* sg) {
    float scale = mixed_rms(mtp_rx4 + row * H4, lidx, sg);
    uint capture = mtp_capture_slot(layer);
    for (uint w = lidx; w < H4; w += WG_SIZE) {
        float4 x = mtp_rx4[row * H4 + w];
        xt_word(mtp_rxh, HIDDEN, row, w, x * scale * load_h4(attn_norm, w), MTP_ROWS);
        if (capture < 5u) xt_word(mtp_rxf, 5u * HIDDEN, row, capture * H4 + w, x, MTP_ROWS);
    }
}

//! entry mtp_v_attn_input
//! Normalize each verifier row's attention input into the activation table and capture its features.
//! rows-max: 16
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_attn_input(device const float4* mtp_rx4 [[buffer(0)]],
                             device const half* attn_norm [[buffer(1)]],
                             device uint* mtp_rxh [[buffer(2)]],
                             constant uint& verify_rows [[buffer(3)]],
                             constant uint& layer_index [[buffer(4)]],
                             device uint* mtp_rxf [[buffer(5)]],
                             uint lidx [[thread_index_in_threadgroup]],
                             uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.y;
    if (row >= verify_rows) return;
    threadgroup float sg[NUM_SG];
    mtp_v_input_row(mtp_rx4, attn_norm, mtp_rxh, mtp_rxf, layer_index, row, lidx, sg);
}

//! entry mtp_v_gdn_input
//! Normalize each verifier row's mixer input into the activation table and capture its features.
//! rows-max: 16
// A threadgroup a row.
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_gdn_input(device const float4* mtp_rx4 [[buffer(0)]],
                            device const half* attn_norm [[buffer(1)]],
                            device uint* mtp_rxh [[buffer(2)]],
                            constant uint& layer_index [[buffer(3)]],
                            constant uint& verify_rows [[buffer(4)]],
                            device uint* mtp_rxf [[buffer(5)]],
                            uint lidx [[thread_index_in_threadgroup]],
                            uint3 gid [[threadgroup_position_in_grid]]) {
    uint row = gid.y;
    if (row >= verify_rows) return;
    threadgroup float sg[NUM_SG];
    mtp_v_input_row(mtp_rx4, attn_norm, mtp_rxh, mtp_rxf, layer_index, row, lidx, sg);
}

// The rows' recurrence gates.
constant uint GATE_HEADS = 8u;
constant uint GATE_BLOCKS = GDN_VHEADS / GATE_HEADS;
constant uint GATE_GROUPS = GATE_BLOCKS * MTP_ROWS;
inline void mtp_v_gdn_gates(device const float4* mtp_rx4, device const half* attn_norm, device const uint* ba_w,
                            device const float* ssm_dt, device const float* ssm_a, device float* gdn_state,
                            uint written, uint verify_rows, uint tid, uint sg, uint lane, uint g,
                            threadgroup float* part) {
    uint row = g / GATE_BLOCKS, h0 = GATE_HEADS * (g % GATE_BLOCKS);
    if (row >= verify_rows) return;
    constexpr uint HALF = WG_SIZE / 2u;
    device const float4* x = mtp_rx4 + row * H4;
    float s[2] = {0.0f, 0.0f};
    for (uint v = 0u; v < 2u; ++v)
        for (uint w = tid + HALF * v; w < H4; w += WG_SIZE) s[v] += dot(x[w], x[w]);
    for (uint v = 0u; v < 2u; ++v) {
        s[v] = simd_sum(s[v]);
        if (lane == 0u) part[sg + 4u * v] = s[v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0u; i < NUM_SG; ++i) total += part[i];
    float scale = rsqrt(total / float(HIDDEN) + EPS);
    // The gates read the row rounded to bf16, as the source's bf16 projection does.
    constexpr uint STEPS = H4 / WG_SIZE;
    float4 xf[2][STEPS];
    for (uint v = 0u; v < 2u; ++v)
        for (uint i = 0u; i < STEPS; ++i) {
            uint w = tid + HALF * v + WG_SIZE * i;
            float4 xs = x[w] * scale * load_h4(attn_norm, w);
            xf[v][i] = float4(round_bf16(xs.x), round_bf16(xs.y), round_bf16(xs.z), round_bf16(xs.w));
        }
    device const ushort4* bw = reinterpret_cast<device const ushort4*>(ba_w);
    threadgroup float* gate = part + NUM_SG;
    for (uint q = 0u; q < 2u * GATE_HEADS; ++q) {
        uint wrow = q < GATE_HEADS ? h0 + q : GDN_VHEADS + h0 + q - GATE_HEADS;
        for (uint v = 0u; v < 2u; ++v) {
            float d = 0.0f;
            for (uint i = 0u; i < STEPS; ++i) {
                ushort4 b = bw[wrow * H4 + tid + HALF * v + WG_SIZE * i];
                d += xf[v][i].x*bf16_to_float(b.x)+xf[v][i].y*bf16_to_float(b.y)+xf[v][i].z*bf16_to_float(b.z)+xf[v][i].w*bf16_to_float(b.w);
            }
            d = simd_sum(d);
            if (lane == 0u) gate[(sg + 4u * v) * 2u * GATE_HEADS + q] = d;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < GATE_HEADS) {
        uint h = h0 + tid;
        float br = 0.0f, ar = 0.0f;
        for (uint j = 0u; j < NUM_SG; ++j) { br += gate[j * 2u * GATE_HEADS + tid]; ar += gate[j * 2u * GATE_HEADS + GATE_HEADS + tid]; }
        // The decay multiplies the carried state every token, so it is computed precisely.
        float alpha = ar + ssm_dt[h], sp = alpha > 20.0f ? alpha : precise::log(1.0f + precise::exp(alpha));
        device float* pending = gdn_pending(gdn_state, written, row);
        pending[2u * GDN_VDIM + 2u * h] = precise::exp(ssm_a[h] * sp);
        pending[2u * GDN_VDIM + 2u * h + 1u] = sigmoid_f(br);
    }
}

// The GDN input projections.
inline void mtp_v_gdn_proj_lw(uint fq, uint fz, device const uint* wqkv_w, device const uint* z_w, device float* mtp_rconv,
                              device float* mtp_rz, device const uint* xt, uint verify_rows, uint tid, uint sg, uint lane,
                              uint tile, threadgroup uchar* tables, threadgroup float4* part) {
    bool z = tile >= CONV_DIM / 32u;
    uint fmt = z ? fz : fq, t = z ? tile - CONV_DIM / 32u : tile, rows = z ? GDN_VDIM : CONV_DIM;
    l32_fill(fmt, fmt, tables, tid, L32_SPLIT_THREADS);
    float4 o[2u * MTP_RG];
    l32_part<MTP_ROWS>(fmt, z ? z_w : wqkv_w, rows, HIDDEN, xt, t, sg, L32_SPLIT_KS, lane, tables, o);
    l32_reduce<MTP_ROWS>(sg, lane, part, o, 0u, L32_SPLIT_KS);
    if (sg != 0u) return;
    for (uint g = 0u; g < MTP_RG; ++g) {
        uint r = l32_r0(lane) + 8u * g;
        if (r >= verify_rows) continue;
        device float* y = (z ? mtp_rz : mtp_rconv) + r * rows + 32u * t + l32_c0(lane);
        *reinterpret_cast<device float4*>(y) = o[2u * g];
        *reinterpret_cast<device float4*>(y + 16u) = o[2u * g + 1u];
    }
}

//! entry mtp_v_gdn_proj
//! Project the verifier rows through each main-stack GDN input matrix (WQKV and Z), beside their recurrence gates.
//! rows-max: 16
// The tiles, then the gates' GATE_GROUPS threadgroups, which fill the tiles' last, partial wave.
[[max_total_threads_per_threadgroup(128)]]
kernel void mtp_v_gdn_proj(device const uint* q_weight [[buffer(0)]],
                           device const uint* k_weight [[buffer(1)]],
                           device float* mtp_rconv [[buffer(2)]],
                           device float* mtp_rz [[buffer(3)]],
                           device const uint* mtp_rxh [[buffer(4)]],
                           constant uint& verify_rows [[buffer(5)]],
                           device const float4* mtp_rx4 [[buffer(6)]],
                           device const half* attn_norm [[buffer(7)]],
                           device const uint* ba_w [[buffer(8)]],
                           device const float* ssm_dt [[buffer(9)]],
                           device const float* ssm_a [[buffer(10)]],
                           device float* gdn_state [[buffer(11)]],
                           device const uint* mtp_slot [[buffer(12)]],
                           uint lidx [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup uint4 tables4[L32_TG_BYTES / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float4 part[L32_SPLIT_KS * 32u * 2u];
    constexpr uint TILES = (CONV_DIM + GDN_VDIM) / 32u;
    if (gid.x >= TILES) {
        mtp_v_gdn_gates(mtp_rx4, attn_norm, ba_w, ssm_dt, ssm_a, gdn_state, gdn_pending_half(mtp_slot) ^ 1u, verify_rows,
                        lidx, sg_id, lane, gid.x - TILES, reinterpret_cast<threadgroup float*>(part));
        return;
    }
    mtp_v_gdn_proj_lw(WQKV_FMT, Z_FMT, q_weight, k_weight, mtp_rconv, mtp_rz, mtp_rxh, verify_rows,
                      lidx, sg_id, lane, gid.x, tables, part);
}

inline void mtp_v_gdn_out_lw(uint fmt, device const uint* w, device const uint* xt, device float4* mtp_rx4, uint verify_rows,
                             uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float4* part,
                             device const half* ffn_norm, device uint* ffn_xt, device float* mtp_racc) {
    lw_residual<true>(w, fmt, GDN_VDIM, xt, mtp_rx4, verify_rows, tid, sg, lane, gid, tables, part, ffn_norm, ffn_xt, mtp_racc);
}

//! entry mtp_v_gdn_out
//! Add each verifier row's GDN output projection to its residual, and publish the FFN's unnormalized input.
//! rows-max: 16
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_gdn_out(device const uint* oproj_weight [[buffer(0)]],
                          device const uint* mtp_rxo [[buffer(1)]],
                          device float4* mtp_rx4 [[buffer(2)]],
                          constant uint& layer_index [[buffer(3)]],
                          constant uint& verify_rows [[buffer(4)]],
                          device const half* ffn_norm [[buffer(5)]],
                          device uint* mtp_rxh [[buffer(6)]],
                          device float* mtp_racc [[buffer(7)]],
                          uint lidx [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg_id [[simdgroup_index_in_threadgroup]],
                          uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup uint4 tables4[L32_TG_BYTES / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float4 part[L32_PART];
    mtp_v_gdn_out_lw(SSMO_FMT, oproj_weight, mtp_rxo, mtp_rx4, verify_rows, lidx, sg_id, lane, gid, tables, part, ffn_norm,
                     mtp_rxh, mtp_racc);
}

// Q/K/V of an attention layer.
inline void mtp_v_qkv_lw(uint fmt, device const uint* w, uint kind, uint rows, uint tile_base, device const uint* xt,
                         device float* mtp_rq, device float* mtp_rk, device float* mtp_rv, uint base, uint max_seq,
                         uint verify_rows, uint tid, uint sg, uint lane, uint3 gid,
                         threadgroup uchar* tables, threadgroup float4* part, LoraB lb) {
    l32_fill(fmt, fmt, tables, tid, L32_SPLIT_THREADS);
    uint t = gid.x - tile_base;
    float4 o[2u * MTP_RG];
    l32_part<MTP_ROWS>(fmt, w, rows, HIDDEN, xt, t, sg, L32_SPLIT_KS, lane, tables, o);
    l32_reduce<MTP_ROWS>(sg, lane, part, o, 0u, L32_SPLIT_KS);
    if (sg != 0u) return;
    for (uint g = 0u; g < MTP_RG; ++g) {
        uint r = l32_r0(lane) + 8u * g, n = 32u * t + l32_c0(lane);
        float4 a0 = o[2u * g], a1 = o[2u * g + 1u];
        if (r >= verify_rows || base + r >= max_seq) continue;
        a0 += lb.at4(r, n); a1 += lb.at4(r, n + 16u);
        if (kind == 0u) {
            *reinterpret_cast<device float4*>(mtp_rq + r * 2u * Q_WIDTH + n) = a0;
            *reinterpret_cast<device float4*>(mtp_rq + r * 2u * Q_WIDTH + n + 16u) = a1;
        } else if (kind == 1u) {
            *reinterpret_cast<device float4*>(mtp_rk + r * KV_WIDTH + n) = a0;
            *reinterpret_cast<device float4*>(mtp_rk + r * KV_WIDTH + n + 16u) = a1;
        } else {
            // V's rows in fp32: mtp_v_qk_norm_rope makes each head's int8 row (its 256 values lie in eight tiles).
            *reinterpret_cast<device float4*>(mtp_rv + r * KV_WIDTH + n) = a0;
            *reinterpret_cast<device float4*>(mtp_rv + r * KV_WIDTH + n + 16u) = a1;
        }
    }
}

//! entry mtp_v_qkv
//! Project the verifier rows through main-stack Q/K/V: Q and K for their norms, V's rows for the int8 cache.
//! rows-max: 16
[[max_total_threads_per_threadgroup(128)]]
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
                      uint lidx [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg_id [[simdgroup_index_in_threadgroup]],
                      uint3 gid [[threadgroup_position_in_grid]]) {
    uint base = pos[0];
    if (base >= max_seq) return;
    threadgroup uint4 tables4[L32_TG_BYTES / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float4 part[L32_SPLIT_KS * 32u * 2u];
    constexpr uint qtiles = 2u * Q_WIDTH / 32u, ktiles = KV_WIDTH / 32u;
    uint t = gid.x, kind = t < qtiles ? 0u : t < qtiles + ktiles ? 1u : 2u;
    uint fmt = kind == 0u ? QG_FMT : kind == 1u ? K_FMT : V_FMT;
    device const uint* w = kind == 0u ? q_weight : kind == 1u ? k_weight : v_weight;
    uint rows = kind == 0u ? 2u * Q_WIDTH : KV_WIDTH, tile_base = kind == 0u ? 0u : kind == 1u ? qtiles : qtiles + ktiles;
    // The Pi adapter's B rows of q, then k, then v, and their 32 ranks of each row's A x (mtp_v_lora_qkv).
    uint b_row = kind == 0u ? 0u : kind == 1u ? 2u * Q_WIDTH : 2u * Q_WIDTH + KV_WIDTH;
    LoraB lb{lora_qkv_b + b_row * LORA_RANK, lora_qkv_ax + kind * LORA_RANK, LORA_QKV_RANKS};
    mtp_v_qkv_lw(fmt, w, kind, rows, tile_base, mtp_rxh, mtp_rq, mtp_rk, mtp_rv, base, max_seq, verify_rows, lidx, sg_id, lane, gid, tables,
                 part, lb);
}

inline void mtp_v_attn_out_lw(uint fmt, device const uint* w, device const uint* xt, device float4* mtp_rx4, uint verify_rows,
                              uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float4* part,
                              device const half* ffn_norm, device uint* ffn_xt, device float* mtp_racc, LoraB lb) {
    lw_residual<true>(w, fmt, Q_WIDTH, xt, mtp_rx4, verify_rows, tid, sg, lane, gid, tables, part, ffn_norm, ffn_xt, mtp_racc, lb);
}

//! entry mtp_v_attn_out
//! Add each verifier row's main-stack attention output to its residual, and publish the FFN's unnormalized input.
//! rows-max: 16
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_attn_out(device const uint* pos [[buffer(0)]],
                           device const uint* o_w [[buffer(1)]],
                           device const uint* mtp_rxo [[buffer(2)]],
                           device float4* mtp_rx4 [[buffer(3)]],
                           constant uint& max_seq [[buffer(4)]],
                           constant uint& layer_index [[buffer(5)]],
                           constant uint& verify_rows [[buffer(6)]],
                           device const half* ffn_norm [[buffer(7)]],
                           device uint* mtp_rxh [[buffer(8)]],
                           device float* mtp_racc [[buffer(9)]],
                           device const half* lora_out_b [[buffer(10)]],
                           device const half* lora_out_ax [[buffer(11)]],
                           uint lidx [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    if (pos[0] >= max_seq) return;
    threadgroup uint4 tables4[L32_TG_BYTES / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float4 part[L32_PART];
    mtp_v_attn_out_lw(O_FMT, o_w, mtp_rxo, mtp_rx4, verify_rows, lidx, sg_id, lane, gid, tables, part, ffn_norm, mtp_rxh,
                      mtp_racc, LoraB{lora_out_b, lora_out_ax, LORA_RANK});
}

// The FFN norm's row scales from the residual projection's sums of squares.
constant uint RS_TILES = HIDDEN / 32u;
constant uint RS_CHUNKS = L32_PAIR_THREADS / MTP_ROWS;
inline void ffn_row_partials(device const float* mtp_racc, uint tid, threadgroup float* rs) {
    uint row = tid / RS_CHUNKS, chunk = tid % RS_CHUNKS;
    device const float4* p = reinterpret_cast<device const float4*>(mtp_racc + row * RS_TILES + chunk * (RS_TILES / RS_CHUNKS));
    float s = 0.0f;
    for (uint q = 0u; q < RS_TILES / RS_CHUNKS / 4u; ++q) { float4 v = p[q]; s += v.x; s += v.y; s += v.z; s += v.w; }
    rs[tid] = s;
}
inline float ffn_row_scale(threadgroup const float* rs, uint row) {
    float total = 0.0f;
    for (uint chunk = 0u; chunk < RS_CHUNKS; ++chunk) total += rs[row * RS_CHUNKS + chunk];
    return rsqrt(total / float(HIDDEN) + EPS);
}

// FFN gate/up: 544 32-row tiles, one a threadgroup of four simdgroups, the first two gate's K halves, the last two up's.
inline void mtp_v_ffn_lw(uint fg, uint fu, device const uint* gate_w, device const uint* up_w, device uint* mtp_rxi,
                         device const uint* xt, uint verify_rows, uint tid, uint sg, uint lane, uint3 gid,
                         threadgroup uchar* tables, threadgroup float4* part, threadgroup const float* rs,
                         LoraB lg, LoraB lu) {
    l32_fill(fg, fu, tables, tid, L32_PAIR_THREADS);
    bool up = sg >= 2u;
    float4 o[2u * MTP_RG];
    l32_part<MTP_ROWS>(up ? fu : fg, up ? up_w : gate_w, INTERMEDIATE, HIDDEN, xt, gid.x, sg & 1u, 2u, lane,
                       up ? l32_tab_second(fg, fu, tables) : tables, o);
    // A row group at a time through `part`: simdgroup 2 gathers gate's (0, 1) and up's (2, 3) partials.
    float4 gu[4u * MTP_RG];
    for (uint g = 0u; g < MTP_RG; ++g) {
        if (g != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        l32_publish(sg, lane, part, o[2u * g], o[2u * g + 1u]);
        if (sg == 2u) {
            l32_gather(0u, 2u, lane, part, gu[4u * g], gu[4u * g + 1u]);
            l32_gather(2u, 2u, lane, part, gu[4u * g + 2u], gu[4u * g + 3u]);
        }
    }
    if (sg != 2u) return;
    for (uint g = 0u; g < MTP_RG; ++g) {
        uint r = l32_r0(lane) + 8u * g, c = 32u * gid.x + l32_c0(lane);
        float scale = ffn_row_scale(rs, r);
        float4 g0 = gu[4u * g] * scale, g1 = gu[4u * g + 1u] * scale, u0 = gu[4u * g + 2u] * scale, u1 = gu[4u * g + 3u] * scale;
        if (r < verify_rows && lg.on()) {
            g0 += lg.at4(r, c); g1 += lg.at4(r, c + 16u); u0 += lu.at4(r, c); u1 += lu.at4(r, c + 16u);
        }
        l32_table_out(mtp_rxi, INTERMEDIATE, MTP_ROWS, gid.x, lane, verify_rows, g, g0 / (1.0f + exp(-g0)) * u0,
                      g1 / (1.0f + exp(-g1)) * u1);
    }
}

//! entry mtp_v_ffn
//! Apply each verifier row's main-stack FFN gate/up projection into the down projection's activation table.
//! rows-max: 16
[[max_total_threads_per_threadgroup(128)]]
kernel void mtp_v_ffn(device const uint* ffn_gate_weight [[buffer(0)]],
                      device const uint* ffn_up_weight [[buffer(1)]],
                      device uint* mtp_rxi [[buffer(2)]],
                      constant uint& layer_index [[buffer(3)]],
                      device const uint* mtp_rxh [[buffer(4)]],
                      constant uint& verify_rows [[buffer(5)]],
                      device const float* mtp_racc [[buffer(6)]],
                      device const half* lora_ffn_b [[buffer(7)]],
                      device const half* lora_ffn_ax [[buffer(8)]],
                      uint lidx [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg_id [[simdgroup_index_in_threadgroup]],
                      uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup uint4 tables4[L32_TG_BYTES / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float4 part[4u * 32u * 2u];
    // Ordered before the epilogue's reads by l32_publish's barrier.
    threadgroup float rs[L32_PAIR_THREADS];
    ffn_row_partials(mtp_racc, lidx, rs);
    // The Pi adapter's B rows of gate, then up, and their 32 ranks of each row's A x (mtp_v_lora_ffn).
    mtp_v_ffn_lw(GATE_FMT, UP_FMT, ffn_gate_weight, ffn_up_weight, mtp_rxi, mtp_rxh, verify_rows, lidx, sg_id, lane, gid, tables,
                 part, rs, LoraB{lora_ffn_b, lora_ffn_ax, LORA_FFN_RANKS},
                 LoraB{lora_ffn_b ? lora_ffn_b + INTERMEDIATE * LORA_RANK : nullptr, lora_ffn_ax + LORA_RANK, LORA_FFN_RANKS});
}

inline void mtp_v_ffn_down_lw(uint fmt, device const uint* w, device const uint* xt, device float4* mtp_rx4, uint verify_rows,
                              uint tid, uint sg, uint lane, uint3 gid, threadgroup uchar* tables, threadgroup float4* part,
                              LoraB lb) {
    lw_residual(w, fmt, INTERMEDIATE, xt, mtp_rx4, verify_rows, tid, sg, lane, gid, tables, part, nullptr, nullptr, nullptr, lb);
}

//! entry mtp_v_ffn_down
//! Add each verifier row's main-stack FFN down projection to its residual.
//! rows-max: 16
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_ffn_down(device const uint* ffn_down_weight [[buffer(0)]],
                           device const uint* mtp_rxi [[buffer(1)]],
                           device float4* mtp_rx4 [[buffer(2)]],
                           constant uint& layer_index [[buffer(3)]],
                           constant uint& verify_rows [[buffer(4)]],
                           device const half* lora_down_b [[buffer(5)]],
                           device const half* lora_down_ax [[buffer(6)]],
                           uint lidx [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg_id [[simdgroup_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup uint4 tables4[L32_TG_BYTES / 16u]; threadgroup uchar* tables = reinterpret_cast<threadgroup uchar*>(tables4);
    threadgroup float4 part[L32_PART];
    mtp_v_ffn_down_lw(DOWN_FMT, ffn_down_weight, mtp_rxi, mtp_rx4, verify_rows, lidx, sg_id, lane, gid, tables, part,
                      LoraB{lora_down_b, lora_down_ax, LORA_RANK});
}

// The Pi adapter's A x (lora.metalh).
//! plane lora_qkv_ax: 2048 * 96 * 2 bytes
//! plane lora_out_ax: 2048 * 32 * 2 bytes
//! plane lora_ffn_ax: 2048 * 64 * 2 bytes
//! plane lora_down_ax: 2048 * 32 * 2 bytes
//! plane lora_part: 17 * 16 * 32 * 4 bytes
//! plane lora_count: 64 * 4 bytes
// Whether the adapter runs on each row (lora.metalh): mtp_v_embed's verifier rows, prompt_regions' prompt rows.
//! plane lora_on: 2048 * 4 bytes
constant uint LORA_KS_HIDDEN = HIDDEN / 1024u;
constant uint LORA_KS_Q = Q_WIDTH / 1024u;
constant uint LORA_KS_INTER = INTERMEDIATE / 1024u;

//! entry mtp_v_lora_qkv
//! The Pi adapter's (alpha / rank) A x of each verifier row's attention input, for q, k and v.
//! rows-max: 16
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
                           uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8u * MTP_ROWS * 8u];
    threadgroup uint flag[1];
    device atomic_uint* count = lora_count + gid.x;
    if (lora_ax_part<HIDDEN, LORA_KS_HIDDEN>(reinterpret_cast<device const half*>(mtp_rxh), lora_qkv_a, 8u * gid.x, gid.y,
                                             lora_part, LORA_QKV_RANKS, count, tid, red, flag))
        lora_ax_fold<LORA_KS_HIDDEN>(lora_part, LORA_QKV_RANKS, 8u * gid.x, verify_rows, count, lora_qkv_ax, lora_on, nullptr,
                                     tid);
}

//! entry mtp_v_lora_out
//! The Pi adapter's (alpha / rank) A x of each verifier row's gated attention output.
//! rows-max: 16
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
                           uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8u * MTP_ROWS * 8u];
    threadgroup uint flag[1];
    device atomic_uint* count = lora_count + 16u + gid.x;
    if (lora_ax_part<Q_WIDTH, LORA_KS_Q>(reinterpret_cast<device const half*>(mtp_rxo), lora_out_a, 8u * gid.x, gid.y,
                                         lora_part, LORA_RANK, count, tid, red, flag))
        lora_ax_fold<LORA_KS_Q>(lora_part, LORA_RANK, 8u * gid.x, verify_rows, count, lora_out_ax, lora_on, nullptr, tid);
}

//! entry mtp_v_lora_ffn
//! The Pi adapter's (alpha / rank) A x of each verifier row's FFN input, for gate and up, at the row's RMS scale.
//! rows-max: 16
// The table holds x·γ before the row's scale (lw_residual<true>).
[[max_total_threads_per_threadgroup(256)]]
kernel void mtp_v_lora_ffn(device const uint* mtp_rxh [[buffer(0)]],
                           device const half* lora_ffn_a [[buffer(1)]],
                           device half* lora_ffn_ax [[buffer(2)]],
                           constant uint& verify_rows [[buffer(3)]],
                           constant uint& layer_index [[buffer(4)]],
                           device const float* mtp_racc [[buffer(5)]],
                           coherent(device) device float* lora_part [[buffer(6)]],
                           device atomic_uint* lora_count [[buffer(7)]],
                           device const float* lora_on [[buffer(8)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8u * MTP_ROWS * 8u];
    threadgroup uint flag[1];
    threadgroup float rs[L32_PAIR_THREADS];
    threadgroup float scale[MTP_ROWS];
    device atomic_uint* count = lora_count + 32u + gid.x;
    if (!lora_ax_part<HIDDEN, LORA_KS_HIDDEN>(reinterpret_cast<device const half*>(mtp_rxh), lora_ffn_a, 8u * gid.x, gid.y,
                                              lora_part, LORA_FFN_RANKS, count, tid, red, flag))
        return;
    if (tid < L32_PAIR_THREADS) ffn_row_partials(mtp_racc, tid, rs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < MTP_ROWS) scale[tid] = ffn_row_scale(rs, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    lora_ax_fold<LORA_KS_HIDDEN>(lora_part, LORA_FFN_RANKS, 8u * gid.x, verify_rows, count, lora_ffn_ax, lora_on, scale, tid);
}

//! entry mtp_v_lora_down
//! The Pi adapter's (alpha / rank) A x of each verifier row's SwiGLU, for down.
//! rows-max: 16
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
                            uint3 gid [[threadgroup_position_in_grid]]) {
    threadgroup float red[8u * MTP_ROWS * 8u];
    threadgroup uint flag[1];
    device atomic_uint* count = lora_count + 48u + gid.x;
    if (lora_ax_part<INTERMEDIATE, LORA_KS_INTER>(reinterpret_cast<device const half*>(mtp_rxi), lora_down_a, 8u * gid.x,
                                                  gid.y, lora_part, LORA_RANK, count, tid, red, flag))
        lora_ax_fold<LORA_KS_INTER>(lora_part, LORA_RANK, 8u * gid.x, verify_rows, count, lora_down_ax, lora_on, nullptr, tid);
}

//! entry mtp_v_hidden_quant
//! Normalize the verified residuals for the shared output head, into the activation table.
//! rows-max: 16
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
        xt_word(mtp_rxh, HIDDEN, row, word, value, MTP_ROWS);
    }
}

inline void lw_vocab_candidates(float2 bv, uint2 bi, uint rows, uint lidx, uint lane, uint sg, uint col,
                                threadgroup float* sv, threadgroup uint* si, device uint2* out, uint stride) {
    uint fm = lw_row(lane), fn = lw_col(lane);
    for (uint mask = 2u; mask <= 16u; mask <<= 1u) {
        if (mask == 8u) continue;
        for (uint e = 0u; e < 2u; ++e) {
            float ov = simd_shuffle_xor(bv[e], mask); uint oi = simd_shuffle_xor(bi[e], mask);
            if (better_value(ov, oi, bv[e], bi[e])) { bv[e] = ov; bi[e] = oi; }
        }
    }
    if (fm == 0u) for (uint e = 0u; e < 2u; ++e) { sv[sg * MTP_ROWS + fn + e] = bv[e]; si[sg * MTP_ROWS + fn + e] = bi[e]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lidx < rows) {
        float v = NEG_INF; uint i = 0xffffffffu;
        for (uint g = 0u; g < NUM_SG; ++g)
            if (better_value(sv[g * MTP_ROWS + lidx], si[g * MTP_ROWS + lidx], v, i)) { v = sv[g * MTP_ROWS + lidx]; i = si[g * MTP_ROWS + lidx]; }
        out[lidx * stride + col] = uint2(as_type<uint>(v), i);
    }
}

inline void l32_vocab_candidates(thread float* bv, thread uint* bi, uint rows, uint lidx, uint lane, uint sg, uint col,
                                 threadgroup float* sv, threadgroup uint* si, device uint2* out, uint stride) {
    for (uint g = 0u; g < MTP_RG; ++g) {
        for (uint mask = 1u; mask <= 8u; mask <<= 3u) {
            float ov = simd_shuffle_xor(bv[g], mask); uint oi = simd_shuffle_xor(bi[g], mask);
            if (better_value(ov, oi, bv[g], bi[g])) { bv[g] = ov; bi[g] = oi; }
        }
        uint r = l32_r0(lane) + 8u * g;
        if ((lane & 9u) == 0u) { sv[sg * MTP_ROWS + r] = bv[g]; si[sg * MTP_ROWS + r] = bi[g]; }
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
//! rows-max: 16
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
    threadgroup float sv[NUM_SG * MTP_ROWS]; threadgroup uint si[NUM_SG * MTP_ROWS];
    LwMat<FMT_Q4K_AL> W(output_weight, VOCAB, HIDDEN);
    device half* x = reinterpret_cast<device half*>(const_cast<device uint*>(mtp_rxh));
    device const float* sums = reinterpret_cast<device const float*>(mtp_rxh) + xt_sums_at(HIDDEN, MTP_ROWS);
    uint c0 = l32_c0(lane);
    float bv[MTP_RG]; uint bi[MTP_RG];
    for (uint g = 0u; g < MTP_RG; ++g) { bv[g] = NEG_INF; bi[g] = 0xffffffffu; }
    // Uniform over the launch: greedy in every region, the noise is not computed.
    bool sampled = (sample_temp_think | sample_temp_answer | sample_temp_tool) != 0u;
    float cap = sample_cap_of(sample_cap);
    float temp[MTP_RG]; uint key[MTP_RG];
    for (uint g = 0u; g < MTP_RG; ++g) {
        uint row = l32_r0(lane) + 8u * g;
        temp[g] = sample_region_temp(tree_region(mtp_rtree, row, sample_region[0]),
                                     sample_temp_think, sample_temp_answer, sample_temp_tool);
        key[g] = sample_key(sample_seed, 0u, pos[0] + 1u + tree_depth(mtp_rtree, row));
    }
    for (uint t = gid.x * NUM_SG + sg_id; t < VOCAB / 32u; t += nwg.x * NUM_SG) {
        float4 o[2u * MTP_RG];
        l32_matrix<FMT_Q4K_AL, MTP_ROWS>(W, t, x, HIDDEN, sums, 0u, HIDDEN / 256u, lane, nullptr, nullptr, o);
        // A greedy row in a sampled step adds T 0 times its finite noise: +0, so its pick is the greedy one.
        if (sampled)
            for (uint g = 0u; g < MTP_RG; ++g)
                for (uint e = 0u; e < 4u; ++e) {
                    uint id = 32u * t + c0 + e;
                    o[2u * g][e] += temp[g] * sample_gumbel(key[g], id, cap);
                    o[2u * g + 1u][e] += temp[g] * sample_gumbel(key[g], id + 16u, cap);
                }
        for (uint g = 0u; g < MTP_RG; ++g)
            for (uint e = 0u; e < 4u; ++e) {
                uint id = 32u * t + c0 + e;
                if (better_value(o[2u * g][e], id, bv[g], bi[g])) { bv[g] = o[2u * g][e]; bi[g] = id; }
                if (better_value(o[2u * g + 1u][e], id + 16u, bv[g], bi[g])) { bv[g] = o[2u * g + 1u][e]; bi[g] = id + 16u; }
            }
    }
    l32_vocab_candidates(bv, bi, verify_rows, lidx, lane, sg_id, gid.x, sv, si, mtp_rcand, NUM_VOCAB_WGS);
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
    uint fm = lw_row(lane), fn = lw_col(lane), g = fn >> 1u;
    device const float* scales = reinterpret_cast<device const float*>(hidden_quantized + 9u * BPR_H);
    device const int* sums = reinterpret_cast<device const int*>(hidden_quantized + 8u * BPR_H);
    float2 bv = float2(NEG_INF); uint2 bi = uint2(0xffffffffu);
    float temp = sample_region_temp(sample_region[0], sample_temp_think, sample_temp_answer, sample_temp_tool);
    bool sampled = temp != 0.0f;
    float cap = sample_cap_of(sample_cap);
    uint key = sample_key(sample_seed, 0u, pos[0] + 1u);
    for (uint tile = gid.x * NUM_SG + sg_id; tile < VOCAB / 8u; tile += nwg.x * NUM_SG) {
        float2 acc = 0.0f;
        uint n = 8u * tile + fm;
        for (uint sb = 0u; sb < HIDDEN / 256u; ++sb) {
            uint dd = W.dd()[W.at_sb(n, sb)];
            for (uint j = 0u; j < 8u; ++j) {
                uint kk = 8u * sb + j;
                half4 a0 = fn == 0u ? half4(as_type<char4>(hidden_quantized[fm * BPR_H + kk])) : half4(0.0h);
                float2 xs = float2(scales[kk], 0.0f), s = float2(float(sums[kk]), 0.0f);
                // Lw<Q4K>::ops and coef on the u4 planes: code x sc the operand, d and dmin m closing it.
                uint sm = W.sm()[W.at_block(n, kk)];
                half4 w0, w1;
                lw_pairs(W.code(n, kk, g), tables + LW_SIGN_BYTES, w0, w1);
                half sc = half(sm & 63u);
                w0 *= sc; w1 *= sc;
                float m = as_type<half2>(dd).y * float((sm >> 8u) & 63u);
                float2 dot = 0.0f;
                for (uint q = 0u; q < 4u; ++q) lw_mma(dot, half2(w0[q], w1[q]), half2(a0[q], 0.0h));
                acc = fma(dot, float(as_type<half2>(dd).x) * xs, acc) - xs * (m * s);
            }
        }
        uint id = 8u * tile + fm;
        // Only the lanes of column 0 hold the row (lw_vocab_candidates keeps them); the others' noise is never read.
        if (sampled) acc.x += temp * sample_gumbel(key, id, cap);
        if (better_value(acc.x, id, bv.x, bi.x)) { bv.x = acc.x; bi.x = id; }
    }
    lw_vocab_candidates(bv, bi, 1u, lidx, lane, sg_id, gid.x, sv, si, candidates, 0u);
}

//! entry mtp_v_select
//! Select the verified greedy ids and the longest accepted path of the draft tree.
//! rows-max: 16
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
    // A row's greedy id a simdgroup (rows g, g + 8).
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
    // The accepted path, the row at depth i in nibble i.
    mtp_depth[0]=path.x; mtp_depth[1]=path.y;
    bool rare=false;
    for(uint a=0u;a<=accepted;++a) rare=rare||(mtp_rtok[a]>=98304u&&mtp_rtok[a]<248044u);
    mtp_dwide[0]=rare?64u:(mtp_dwide[0]>0u?mtp_dwide[0]-1u:0u);
}

//! entry mtp_v_features
//! Gather the accepted path's captured features, in depth order, into the draft block's sixteen-row table.
//! rows-max: 16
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
    device const uint4* from = reinterpret_cast<device const uint4*>(reinterpret_cast<device const half*>(mtp_rxf) + xt_half_at(K, row, 0u));
    device uint4* to = reinterpret_cast<device uint4*>(reinterpret_cast<device half*>(dspine_xf) + xt_half_at(K, depth, 0u));
    for (uint i = lidx; i < K / 8u; i += WG_SIZE) to[i] = from[i];
    device const float* sums = reinterpret_cast<device const float*>(mtp_rxf) + xt_sums_at(K, MTP_ROWS);
    device float* out = reinterpret_cast<device float*>(dspine_xf) + xt_sums_at(K, MTP_PATH);
    for (uint i = lidx; i < K / 16u; i += WG_SIZE) out[i * MTP_PATH + depth] = sums[i * MTP_ROWS + row];
}
