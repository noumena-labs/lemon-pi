// The model's QSA attention layers on Apple10 matmul2d (qsa.metalh, kv.metalh, rope.metalh).
#include "qsa.metalh"

[[max_total_threads_per_threadgroup(256)]]
kernel void hc_up_attn(device const uint* verify_rows [[buffer(0)]], device const float* attn_lo [[buffer(1)]], device const float* attn_ss [[buffer(2)]],
                       device const float* res [[buffer(3)]], device const float* hc_attn_norm [[buffer(4)]], device const uchar* hc_attn_up [[buffer(5)]],
                       device float* mix [[buffer(6)]], device float* hc_gains [[buffer(7)]],
                       device long* router_sum [[buffer(8)]], device uint* ffn_amax [[buffer(9)]],
                       device half* mix_h [[buffer(10)]], device float* mix_xsum [[buffer(11)]], device uint* attn_amax [[buffer(12)]],
                       device const uint* cursor [[buffer(13)]], device const uint* gdn_prev [[buffer(14)]], device const uint* tree_path [[buffer(15)]],
                       device char* kv_k [[buffer(16)]], device char* kv_v [[buffer(17)]], device float* kv_d [[buffer(18)]], device float* idx_raw [[buffer(19)]],
                       device bfloat* mix_bf [[buffer(20)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup UpShared sh;
    hc_up_attn_body(sh, verify_rows[0], attn_lo, attn_ss, res, hc_attn_norm, hc_attn_up, mix, hc_gains, router_sum, ffn_amax,
                    mix_h, mix_xsum, mix_bf, attn_amax, cursor, gdn_prev, tree_path, kv_k, kv_v, kv_d, idx_raw, lid, tg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_in_q4k(device const uint* verify_rows [[buffer(0)]], device const bfloat* mix_bf [[buffer(1)]], device const half* mix_h [[buffer(2)]],
                       device const float* mix_xsum [[buffer(3)]], device const uchar* attn_qkv [[buffer(4)]], device const ushort* attn_kv [[buffer(5)]],
                       device const float* attn_q_norm [[buffer(6)]], device const float* attn_k_norm [[buffer(7)]], device const ushort* indexer_kq [[buffer(8)]],
                       device const float* indexer_q_norm [[buffer(9)]], device const float* indexer_k_norm [[buffer(10)]], device const uint* cursor [[buffer(11)]],
                       device const uint* rope_shift [[buffer(12)]], device char* aq [[buffer(13)]], device float* aq_d [[buffer(14)]],
                       device float* agz [[buffer(15)]], device char* kv_k [[buffer(16)]], device char* kv_v [[buffer(17)]], device float* kv_d [[buffer(18)]],
                       device float* idx_raw [[buffer(19)]], device half* idx_pool [[buffer(20)]], device half* idx_vpool [[buffer(21)]],
                       device half* idx_q [[buffer(22)]], device const uint* tree [[buffer(23)]], device const uint* gdn_prev [[buffer(24)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup QsaInShared<FMT_Q4K> sh;
    BY_ROWS(verify_rows[0], (qsa_in_body<FMT_Q4K, R>(sh, verify_rows[0], mix_bf, mix_h, mix_xsum, attn_qkv, attn_kv, attn_q_norm, attn_k_norm, indexer_kq, indexer_q_norm, indexer_k_norm,
                         cursor[0], rope_shift[0], aq, aq_d, agz, kv_k, kv_v, kv_d, idx_raw, idx_pool, idx_vpool, idx_q, tree, gdn_prev, lid, tg)));
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_in_q5k(device const uint* verify_rows [[buffer(0)]], device const bfloat* mix_bf [[buffer(1)]], device const half* mix_h [[buffer(2)]],
                       device const float* mix_xsum [[buffer(3)]], device const uchar* attn_qkv [[buffer(4)]], device const ushort* attn_kv [[buffer(5)]],
                       device const float* attn_q_norm [[buffer(6)]], device const float* attn_k_norm [[buffer(7)]], device const ushort* indexer_kq [[buffer(8)]],
                       device const float* indexer_q_norm [[buffer(9)]], device const float* indexer_k_norm [[buffer(10)]], device const uint* cursor [[buffer(11)]],
                       device const uint* rope_shift [[buffer(12)]], device char* aq [[buffer(13)]], device float* aq_d [[buffer(14)]],
                       device float* agz [[buffer(15)]], device char* kv_k [[buffer(16)]], device char* kv_v [[buffer(17)]], device float* kv_d [[buffer(18)]],
                       device float* idx_raw [[buffer(19)]], device half* idx_pool [[buffer(20)]], device half* idx_vpool [[buffer(21)]],
                       device half* idx_q [[buffer(22)]], device const uint* tree [[buffer(23)]], device const uint* gdn_prev [[buffer(24)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup QsaInShared<FMT_Q5K> sh;
    BY_ROWS(verify_rows[0], (qsa_in_body<FMT_Q5K, R>(sh, verify_rows[0], mix_bf, mix_h, mix_xsum, attn_qkv, attn_kv, attn_q_norm, attn_k_norm, indexer_kq, indexer_q_norm, indexer_k_norm,
                         cursor[0], rope_shift[0], aq, aq_d, agz, kv_k, kv_v, kv_d, idx_raw, idx_pool, idx_vpool, idx_q, tree, gdn_prev, lid, tg)));
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_in_iq4xs(device const uint* verify_rows [[buffer(0)]], device const bfloat* mix_bf [[buffer(1)]], device const half* mix_h [[buffer(2)]],
                         device const float* mix_xsum [[buffer(3)]], device const uchar* attn_qkv [[buffer(4)]], device const ushort* attn_kv [[buffer(5)]],
                         device const float* attn_q_norm [[buffer(6)]], device const float* attn_k_norm [[buffer(7)]], device const ushort* indexer_kq [[buffer(8)]],
                         device const float* indexer_q_norm [[buffer(9)]], device const float* indexer_k_norm [[buffer(10)]], device const uint* cursor [[buffer(11)]],
                         device const uint* rope_shift [[buffer(12)]], device char* aq [[buffer(13)]], device float* aq_d [[buffer(14)]],
                         device float* agz [[buffer(15)]], device char* kv_k [[buffer(16)]], device char* kv_v [[buffer(17)]], device float* kv_d [[buffer(18)]],
                         device float* idx_raw [[buffer(19)]], device half* idx_pool [[buffer(20)]], device half* idx_vpool [[buffer(21)]],
                         device half* idx_q [[buffer(22)]], device const uint* tree [[buffer(23)]], device const uint* gdn_prev [[buffer(24)]],
                         uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup QsaInShared<FMT_IQ4XS> sh;
    BY_ROWS(verify_rows[0], (qsa_in_body<FMT_IQ4XS, R>(sh, verify_rows[0], mix_bf, mix_h, mix_xsum, attn_qkv, attn_kv, attn_q_norm, attn_k_norm, indexer_kq, indexer_q_norm, indexer_k_norm,
                           cursor[0], rope_shift[0], aq, aq_d, agz, kv_k, kv_v, kv_d, idx_raw, idx_pool, idx_vpool, idx_q, tree, gdn_prev, lid, tg)));
}

[[max_total_threads_per_threadgroup(256)]]
kernel void idx_score(device const uint* verify_rows [[buffer(0)]], device const half* idx_q [[buffer(1)]], device const half* idx_pool [[buffer(2)]],
                      device const uint* cursor [[buffer(3)]], constant uint& max_seq [[buffer(4)]], device ushort* block_score [[buffer(5)]],
                      uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]], uint tgs [[threadgroups_per_grid]]) {
    idx_score_body(verify_rows[0], idx_q, idx_pool, cursor[0], max_seq, block_score, lid, tg, tgs);
}
[[max_total_threads_per_threadgroup(1024)]]
kernel void idx_select(device const uint* verify_rows [[buffer(0)]], device ushort* block_score [[buffer(1)]], device const uint* cursor [[buffer(2)]],
                       constant uint& max_seq [[buffer(3)]], device const uint* tree [[buffer(4)]], device const half* idx_q [[buffer(5)]],
                       device const half* idx_vpool [[buffer(6)]], device uint* qsa_list [[buffer(7)]], device uint* qsa_count [[buffer(8)]],
                       device atomic_uint* qsa_umask [[buffer(9)]], device atomic_uint* qsa_upres [[buffer(10)]],
                       device uint* qsa_uticket [[buffer(11)]], device uint* qsa_union [[buffer(12)]], device uint* qsa_ucount [[buffer(13)]],
                       uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup SelectStage st;
    idx_select_body(st, verify_rows[0], block_score, cursor[0], max_seq, tree, idx_q, idx_vpool, qsa_list, qsa_count, qsa_umask, qsa_upres, qsa_uticket,
                    qsa_union, qsa_ucount, lid, tg);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_attn(device const char* aq [[buffer(0)]], device const float* aq_d [[buffer(1)]], device const char* kv_k [[buffer(2)]],
                     device const char* kv_v [[buffer(3)]], device const float* kv_d [[buffer(4)]], device const uint* qsa_list [[buffer(5)]],
                     device const uint* qsa_count [[buffer(6)]], device const uint* cursor [[buffer(7)]], device const uint* tree [[buffer(8)]],
                     device float* qsa_po [[buffer(9)]], device float* qsa_pm [[buffer(10)]], device const uint* qsa_union [[buffer(11)]],
                     device const uint* qsa_ucount [[buffer(12)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup AttnStage st;
    qsa_attn_body(st, aq, aq_d, kv_k, kv_v, kv_d, qsa_list, qsa_count, cursor[0], tree, qsa_po, qsa_pm, qsa_union, qsa_ucount, lid, tg);
}
[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_merge(device const float* qsa_po [[buffer(0)]], device const float* qsa_pm [[buffer(1)]], device const uint* qsa_count [[buffer(2)]],
                      device const float* agz [[buffer(3)]], device half* gated_h [[buffer(4)]], device float* gated_xsum [[buffer(5)]],
                      uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    qsa_merge_body(qsa_po, qsa_pm, qsa_count, agz, gated_h, gated_xsum, lid, tg);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_out_q4k(device const uint* verify_rows [[buffer(0)]], device const half* gated_h [[buffer(1)]], device const float* gated_xsum [[buffer(2)]],
                        device const uchar* attn_output [[buffer(3)]], device const float* hc_gains [[buffer(4)]], device float* res [[buffer(5)]],
                        device const float* hc_ffn_norm [[buffer(6)]], device half* hc_y [[buffer(7)]],
                        device float* ffn_ss [[buffer(8)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup OutShared<FMT_Q4K> sh;
    BY_ROWS(verify_rows[0], (mixer_out<FMT_Q4K, R>(sh, gated_h, gated_xsum, attn_output, hc_gains, res, hc_ffn_norm, hc_y, ffn_ss, verify_rows[0], tg, lid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_out_q5k(device const uint* verify_rows [[buffer(0)]], device const half* gated_h [[buffer(1)]], device const float* gated_xsum [[buffer(2)]],
                        device const uchar* attn_output [[buffer(3)]], device const float* hc_gains [[buffer(4)]], device float* res [[buffer(5)]],
                        device const float* hc_ffn_norm [[buffer(6)]], device half* hc_y [[buffer(7)]],
                        device float* ffn_ss [[buffer(8)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup OutShared<FMT_Q5K> sh;
    BY_ROWS(verify_rows[0], (mixer_out<FMT_Q5K, R>(sh, gated_h, gated_xsum, attn_output, hc_gains, res, hc_ffn_norm, hc_y, ffn_ss, verify_rows[0], tg, lid)));
}
[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_out_q6k(device const uint* verify_rows [[buffer(0)]], device const half* gated_h [[buffer(1)]], device const float* gated_xsum [[buffer(2)]],
                        device const uchar* attn_output [[buffer(3)]], device const float* hc_gains [[buffer(4)]], device float* res [[buffer(5)]],
                        device const float* hc_ffn_norm [[buffer(6)]], device half* hc_y [[buffer(7)]],
                        device float* ffn_ss [[buffer(8)]], uint lid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup OutShared<FMT_Q6K> sh;
    BY_ROWS(verify_rows[0], (mixer_out<FMT_Q6K, R>(sh, gated_h, gated_xsum, attn_output, hc_gains, res, hc_ffn_norm, hc_y, ffn_ss, verify_rows[0], tg, lid)));
}
