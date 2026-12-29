#pragma once
// Prompt attention on tensor cores.

#define FA_TQ 16u  // prompt rows per unit (the MMA's 16 rows)
#define FA_CT 32u  // prompt rows per CTA (two units of each head)
#define FA_BC 16u  // keys per tile
#define FA_THREADS 128u  // 4 warps: one a unit
#define FA_CTAS 3u  // CTAs per (key/value head, FA_CT rows)
#define FA_KSTRIDE 24u  // keys per dim4 row of the K tile (conflict-free B loads)
#define FA_VSTRIDE (HEAD_DIM + 8u)  // halves per key row of the V tile (conflict-free ldmatrix)

// One 16-key K/V tile.
struct fa_stage {
    union {
        uint2 k[HD4][FA_KSTRIDE];  // K tile: [dim4][key] x 4 halves (12,288 B)
        struct {  // the q8_0 cache's, in its place
            u32 k[HD4][FA_KSTRIDE];  // [dim4][key] x 4 int8
            float d[HEAD_DIM / 32u][FA_BC];  // the keys' block scales
        } k8;
    };
    __half v[FA_BC][FA_VSTRIDE];  // V tile: [key][dim] (8,448 B)
};
struct fa_smem {
    union {
        struct {
            fa_stage st[2];  // two tiles (the q8_0 pass uses the first)
        } tile;
        float o[FA_THREADS / 32u][FA_TQ / 2u][HEAD_DIM];  // half of each unit's rows at a time (32,768 B)
    };
};

static_assert(sizeof(fa_smem) == 41472u, "tools/gen_reflection.py declares the prompt attention's shared bytes");

// cp.async of `bytes` (8 or 16) from g to s, zero-filled when !live (the source is then not read).
template<u32 BYTES>
__device__ __forceinline__ void fa_cp(void* s, const void* g, bool live) {
    const u32 a = (u32)__cvta_generic_to_shared(s), n = live ? BYTES : 0u;
    if constexpr (BYTES == 16u) asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(a), "l"(g), "r"(n));
    else asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" :: "r"(a), "l"(g), "r"(n));
}

__device__ __forceinline__ u32 fa_pack(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<u32*>(&h);
}
__device__ __forceinline__ void fa_mma(float (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// A fresh s32 tile: sixteen rows x a 32-dim block against eight keys.
__device__ __forceinline__ void fa_mma_s8(i32 (&c)[4], const u32 (&a)[4], u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0), "r"(0), "r"(0), "r"(0));
}
__device__ __forceinline__ void fa_ldmatrix_trans(u32 (&r)[4], const void* p) {
    const u32 a = (u32)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// `out(token, word, value)` publishes one float4 word of a token's head vectors.
template<bool Q8, class Out>
__device__ __forceinline__ void attention_prefill_fa(const float* q_cur, const void* kvq, Out out, u32 max_seq,
                                                     u32 base, u32 tokens) {
    const __half* kv = static_cast<const __half*>(kvq);  // the f16 cache
    const unsigned char* kv8 = static_cast<const unsigned char*>(kvq);  // the q8_0 cache
    extern __shared__ __align__(16) unsigned char fa_raw[];
    fa_smem& sm = *reinterpret_cast<fa_smem*>(fa_raw);
    const u32 tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    const u32 g = lane >> 2u, t = lane & 3u;
    const u32 kvh = blockIdx.x / FA_CTAS, unit = (blockIdx.x % FA_CTAS) * (FA_THREADS / 32u) + warp;
    const u32 head = unit % GROUP_SIZE, qhead = kvh * GROUP_SIZE + head;
    const u32 ctok0 = blockIdx.y * FA_CT, tok0 = ctok0 + (unit / GROUP_SIZE) * FA_TQ;  // the CTA's rows, the unit's

    static_assert(GROUP_SIZE * (FA_CT / FA_TQ) == FA_CTAS * (FA_THREADS / 32u), "the units fill the CTAs");
    // Query fragments (A, 16 tokens x 256 dims), rounded to f16.
    u32 qa[16][4];
    float qd[8][2];
    if constexpr (Q8) {
        #pragma unroll
        for (u32 b = 0; b < 8u; ++b) {
            #pragma unroll
            for (u32 rr = 0; rr < 2u; ++rr) {
                const u32 token = tok0 + g + 8u * rr, dim = 32u * b + 4u * t;
                float4 x0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f), x1 = x0;
                if (token < tokens) {
                    const float* q = q_cur + (size_t)token * 2u * Q_WIDTH + qhead * 2u * HEAD_DIM + dim;
                    x0 = *reinterpret_cast<const float4*>(q);
                    x1 = *reinterpret_cast<const float4*>(q + 16u);
                }
                float amax = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                                   fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
                amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 2));
                const float id = amax != 0.0f ? __fdiv_rn(127.0f, amax) : 0.0f;
                qa[b][rr] = i8x4_pack_rn(x0, id);
                qa[b][2u + rr] = i8x4_pack_rn(x1, id);
                qd[b][rr] = __half2float(__float2half_rn(__fdiv_rn(amax, 127.0f)));
            }
        }
    } else {
        #pragma unroll
        for (u32 ks = 0; ks < 16u; ++ks) {
            #pragma unroll
            for (u32 i = 0; i < 4u; ++i) {
                const u32 row = g + (i & 1u) * 8u, dim = ks * 16u + 2u * t + (i >> 1u) * 8u;
                const u32 token = tok0 + row;
                float2 q = make_float2(0.0f, 0.0f);
                if (token < tokens) q = *reinterpret_cast<const float2*>(q_cur + (size_t)token * 2u * Q_WIDTH + qhead * 2u * HEAD_DIM + dim);
                qa[ks][i] = fa_pack(q.x, q.y);
            }
        }
    }
    const float scale = rsqrtf((float)HEAD_DIM);
    float o[32][4];
    #pragma unroll
    for (u32 d = 0; d < 32u; ++d) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.0f;
    float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.0f, 0.0f};
    const u32 qpos[2] = {base + tok0 + g, base + tok0 + g + 8u};

    const u32 last_token = min(ctok0 + FA_CT, tokens) - 1u;
    const u32 key_end = base + last_token + 1u;
    const __half* kbase = kv;  // K: [head][dim4][pos] x 4 halves
    const __half* vbase = kv + (size_t)max_seq * KV_WIDTH;  // V: [pos][head x 256]
    auto stage_f16 = [&](u32 st, u32 p0) {
        for (u32 c = tid; c < HD4 * FA_BC; c += FA_THREADS) {
            const u32 j = c / FA_BC, key = c % FA_BC, p = p0 + key;
            const bool live = p < key_end;
            fa_cp<8u>(&sm.tile.st[st].k[j][key], kbase + 4u * ((size_t)(kvh * HD4 + j) * max_seq + (live ? p : 0u)), live);
        }
        for (u32 c = tid; c < FA_BC * (HEAD_DIM / 8u); c += FA_THREADS) {
            const u32 key = c / (HEAD_DIM / 8u), q = c % (HEAD_DIM / 8u), p = p0 + key;
            const bool live = p < key_end;
            fa_cp<16u>(&sm.tile.st[st].v[key][8u * q], vbase + (size_t)(live ? p : 0u) * KV_WIDTH + kvh * HEAD_DIM + 8u * q, live);
        }
        asm volatile("cp.async.commit_group;");
    };
    if constexpr (!Q8) stage_f16(0u, 0u);
    u32 it = 0u;
    for (u32 p0 = 0; p0 < key_end; p0 += FA_BC, ++it) {
        const u32 st = Q8 ? 0u : (it & 1u);
        // Tiles: K as [dim4][key] and V as [key][dim]; keys past key_end load as zeros.
        if constexpr (!Q8) {
            // Tile it is here; every warp has left tile it - 1, so its stage takes tile it + 1.
            asm volatile("cp.async.wait_all;" ::: "memory");
            __syncthreads();
            if (p0 + FA_BC < key_end) stage_f16(st ^ 1u, p0 + FA_BC);
        } else {
            __syncthreads();  // every warp has left the previous tile
            for (u32 c = tid; c < HD4 * FA_BC; c += FA_THREADS) {
                const u32 j = c / FA_BC, key = c % FA_BC, p = p0 + key;
                sm.tile.st[0].k8.k[j][key] = p < key_end ? k8_word(kv8, kvh, j, p, max_seq) : 0u;
            }
            for (u32 c = tid; c < (HEAD_DIM / 32u) * FA_BC; c += FA_THREADS) {
                const u32 b = c / FA_BC, key = c % FA_BC, p = p0 + key;
                sm.tile.st[0].k8.d[b][key] = p < key_end ? k8_scale(kv8, kvh, b, p, max_seq) : 0.0f;
            }
            for (u32 c = tid; c < FA_BC * (HEAD_DIM / 8u); c += FA_THREADS) {
                const u32 key = c / (HEAD_DIM / 8u), q = c % (HEAD_DIM / 8u), p = p0 + key;
                uint4 w = make_uint4(0u, 0u, 0u, 0u);
                if (p < key_end) w = v8_halves(kv8, kvh, q, p, max_seq);
                *reinterpret_cast<uint4*>(&sm.tile.st[0].v[key][8u * q]) = w;
            }
            __syncthreads();
        }

        // q.k for the tile's 32 keys over all 256 dims.
        float s[2][4];
        #pragma unroll
        for (u32 nt = 0; nt < 2u; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
        if constexpr (Q8) {
            // B: column g's key, dims 32 b + 4 t .. and 32 b + 16 + 4 t ..; C's columns are keys 2 t and 2 t + 1.
            #pragma unroll
            for (u32 b = 0; b < 8u; ++b) {
                #pragma unroll
                for (u32 nt = 0; nt < 2u; ++nt) {
                    const u32 key = nt * 8u + g, kc = nt * 8u + 2u * t;
                    i32 c[4];
                    fa_mma_s8(c, qa[b], sm.tile.st[0].k8.k[8u * b + t][key], sm.tile.st[0].k8.k[8u * b + 4u + t][key]);
                    const float kd0 = sm.tile.st[0].k8.d[b][kc], kd1 = sm.tile.st[0].k8.d[b][kc + 1u];
                    s[nt][0] += (float)c[0] * (qd[b][0] * kd0);
                    s[nt][1] += (float)c[1] * (qd[b][0] * kd1);
                    s[nt][2] += (float)c[2] * (qd[b][1] * kd0);
                    s[nt][3] += (float)c[3] * (qd[b][1] * kd1);
                }
            }
        } else {
            #pragma unroll
            for (u32 ks = 0; ks < 16u; ++ks) {
                const u32 j0 = ks * 4u;
                #pragma unroll
                for (u32 nt = 0; nt < 2u; ++nt) {
                    const u32 key = nt * 8u + g;
                    const uint2 k0 = sm.tile.st[st].k[j0 + (t >> 1u)][key], k1 = sm.tile.st[st].k[j0 + 2u + (t >> 1u)][key];
                    const u32 b0 = (t & 1u) ? k0.y : k0.x, b1 = (t & 1u) ? k1.y : k1.x;
                    fa_mma(s[nt], qa[ks], b0, b1);
                }
            }
        }

        // The online softmax; only a tile that reaches past the CTA's first row needs the causal mask.
        const bool diag = p0 + FA_BC > base + ctok0;
        float rowmax[2] = {NEG_INF, NEG_INF};
        #pragma unroll
        for (u32 nt = 0; nt < 2u; ++nt) {
            #pragma unroll
            for (u32 i = 0; i < 4u; ++i) {
                const u32 key = nt * 8u + 2u * t + (i & 1u);
                float v = s[nt][i] * scale;
                if (diag && p0 + key > qpos[i >> 1u]) v = NEG_INF;
                s[nt][i] = v;
                rowmax[i >> 1u] = fmaxf(rowmax[i >> 1u], v);
            }
        }
        float corr[2];
        #pragma unroll
        for (u32 r = 0; r < 2u; ++r) {
            rowmax[r] = fmaxf(rowmax[r], __shfl_xor_sync(FULL_MASK, rowmax[r], 1));
            rowmax[r] = fmaxf(rowmax[r], __shfl_xor_sync(FULL_MASK, rowmax[r], 2));
            const float mn = fmaxf(m[r], rowmax[r]);
            corr[r] = __expf(m[r] - mn);  // m = -inf on a row's first live tile: exp(-inf) = 0
            m[r] = mn;
        }
        float rowsum[2] = {0.0f, 0.0f};
        u32 pa[4];
        #pragma unroll
        for (u32 nt = 0; nt < 2u; ++nt) {
            float p[4];
            #pragma unroll
            for (u32 i = 0; i < 4u; ++i) {
                p[i] = __expf(s[nt][i] - m[i >> 1u]);  // a masked key
                rowsum[i >> 1u] += p[i];
            }
            // S fragments of n-tiles 0 and 1 are the A fragment of the tile's one 16-key step.
            pa[2u * nt] = fa_pack(p[0], p[1]);
            pa[2u * nt + 1u] = fa_pack(p[2], p[3]);
        }
        #pragma unroll
        for (u32 r = 0; r < 2u; ++r) {
            rowsum[r] += __shfl_xor_sync(FULL_MASK, rowsum[r], 1);
            rowsum[r] += __shfl_xor_sync(FULL_MASK, rowsum[r], 2);
            l[r] = l[r] * corr[r] + rowsum[r];
        }
        // A tile that moves no row's maximum leaves corr = 1 on every lane: the rescale would multiply by 1 exactly.
        if (!__all_sync(FULL_MASK, corr[0] == 1.0f && corr[1] == 1.0f)) {
            #pragma unroll
            for (u32 d = 0; d < 32u; ++d) {
                o[d][0] *= corr[0]; o[d][1] *= corr[0];
                o[d][2] *= corr[1]; o[d][3] *= corr[1];
            }
        }
        // P V over all 256 dims: B from V rows by ldmatrix.trans.
        #pragma unroll
        for (u32 d = 0; d < 32u; d += 2u) {
            u32 vb[4];
            const u32 mat = lane >> 3u, row = lane & 7u;
            const u32 key = (mat & 1u) * 8u + row, dim = d * 8u + (mat >> 1u) * 8u;
            fa_ldmatrix_trans(vb, &sm.tile.st[st].v[key][dim]);
            fa_mma(o[d], pa, vb[0], vb[1]);
            fa_mma(o[d + 1u], pa, vb[2], vb[3]);
        }
    }
    __syncthreads();  // every warp has left the last tile

    // Normalized rows through shared memory, eight token rows at a time.
    const float inv[2] = {1.0f / l[0], 1.0f / l[1]};
    #pragma unroll
    for (u32 pass = 0; pass < 2u; ++pass) {
        #pragma unroll
        for (u32 d = 0; d < 32u; ++d) {
            const u32 dim = d * 8u + 2u * t;
            sm.o[warp][g][dim] = o[d][2u * pass] * inv[pass];
            sm.o[warp][g][dim + 1u] = o[d][2u * pass + 1u] * inv[pass];
        }
        __syncthreads();
        // 8 rows x 4 units, 64 words each: a warp takes a (row, unit) and its words in two sweeps.
        constexpr u32 W = FA_THREADS / 32u;
        for (u32 pair = warp; pair < (FA_TQ / 2u) * W; pair += W) {
            const u32 r = pair / W, uw = pair % W, uu = (blockIdx.x % FA_CTAS) * W + uw;
            const u32 hh = uu % GROUP_SIZE, token = ctok0 + (uu / GROUP_SIZE) * FA_TQ + pass * 8u + r;
            if (token >= tokens) continue;
            #pragma unroll
            for (u32 w0 = 0; w0 < HD4; w0 += 32u) {
                const u32 w = w0 + lane;
                const float4 v = *reinterpret_cast<const float4*>(&sm.o[uw][r][4u * w]);
                out(token, (kvh * GROUP_SIZE + hh) * HD4 + w, v);
            }
        }
        __syncthreads();
    }
}
