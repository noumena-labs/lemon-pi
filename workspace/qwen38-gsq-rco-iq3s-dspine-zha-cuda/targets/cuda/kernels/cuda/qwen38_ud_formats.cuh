//! entry mtp_v_qkv_iq2xxs_iq3s_iq3s
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: iq2xxs.lanes.tiles, iq3s.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_iq2xxs_iq3s_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_IQ2XXS, FMT_IQ3S_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q2k_iq4xs_iq3s
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: q2k.planes.tiles, iq4xs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q2k_iq4xs_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_Q2K, FMT_IQ4XS_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q2k_iq2s_iq3xxs
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: q2k.planes.tiles, iq2s.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q2k_iq2s_iq3xxs(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_Q2K, FMT_IQ2S, FMT_IQ3XXS_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q2k_q4k_iq3s
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: q2k.planes.tiles, q4k.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q2k_q4k_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_Q2K, FMT_Q4K_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q2k_iq3xxs_iq3s
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: q2k.planes.tiles, iq3xxs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q2k_iq3xxs_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_Q2K, FMT_IQ3XXS_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_iq3s_q4k_q4k
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: iq3s.lanes.tiles, q4k.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_iq3s_q4k_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_IQ3S_AL, FMT_Q4K_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_iq4xs_iq4xs_q4k
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: iq4xs.lanes.tiles, iq4xs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_iq4xs_iq4xs_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_IQ4XS_AL, FMT_IQ4XS_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q2k_iq4xs_q4k
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: q2k.planes.tiles, iq4xs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q2k_iq4xs_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_Q2K, FMT_IQ4XS_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_iq3s_iq4xs_q4k
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: iq3s.lanes.tiles, iq4xs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_iq3s_iq4xs_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_IQ3S_AL, FMT_IQ4XS_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_iq3s_iq4xs_iq4xs
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: iq3s.lanes.tiles, iq4xs.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_iq3s_iq4xs_iq4xs(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_IQ3S_AL, FMT_IQ4XS_AL, FMT_IQ4XS_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_iq4xs_q4k_q4k
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: iq4xs.lanes.tiles, q4k.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_iq4xs_q4k_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_IQ4XS_AL, FMT_Q4K_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_iq3xxs_iq4xs_q4k
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: iq3xxs.lanes.tiles, iq4xs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_iq3xxs_iq4xs_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_IQ3XXS_AL, FMT_IQ4XS_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_iq3xxs_q4k_q4k
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: iq3xxs.lanes.tiles, q4k.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_iq3xxs_q4k_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_IQ3XXS_AL, FMT_Q4K_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q4k_iq4xs_iq3s
//! Verification rows: Q(+gate)/K/V of every row from the Q8_K fragment rows; V at each row's position. (q, k, v: q4k.lanes.tiles, iq4xs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q4k_iq4xs_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, __half* __restrict__ kvq, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<false, FMT_Q4K_AL, FMT_IQ4XS_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, kvq, nullptr, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_iq2xxs_iq3s_iq3s
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: iq2xxs.lanes.tiles, iq3s.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_iq2xxs_iq3s_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_IQ2XXS, FMT_IQ3S_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_q2k_iq4xs_iq3s
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: q2k.planes.tiles, iq4xs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_q2k_iq4xs_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_Q2K, FMT_IQ4XS_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_q2k_iq2s_iq3xxs
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: q2k.planes.tiles, iq2s.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_q2k_iq2s_iq3xxs(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_Q2K, FMT_IQ2S, FMT_IQ3XXS_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_q2k_q4k_iq3s
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: q2k.planes.tiles, q4k.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_q2k_q4k_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_Q2K, FMT_Q4K_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_q2k_iq3xxs_iq3s
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: q2k.planes.tiles, iq3xxs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_q2k_iq3xxs_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_Q2K, FMT_IQ3XXS_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_iq3s_q4k_q4k
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: iq3s.lanes.tiles, q4k.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_iq3s_q4k_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_IQ3S_AL, FMT_Q4K_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_iq4xs_iq4xs_q4k
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: iq4xs.lanes.tiles, iq4xs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_iq4xs_iq4xs_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_IQ4XS_AL, FMT_IQ4XS_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_q2k_iq4xs_q4k
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: q2k.planes.tiles, iq4xs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_q2k_iq4xs_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_Q2K, FMT_IQ4XS_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_iq3s_iq4xs_q4k
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: iq3s.lanes.tiles, iq4xs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_iq3s_iq4xs_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_IQ3S_AL, FMT_IQ4XS_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_iq3s_iq4xs_iq4xs
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: iq3s.lanes.tiles, iq4xs.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_iq3s_iq4xs_iq4xs(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_IQ3S_AL, FMT_IQ4XS_AL, FMT_IQ4XS_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_iq4xs_q4k_q4k
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: iq4xs.lanes.tiles, q4k.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_iq4xs_q4k_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_IQ4XS_AL, FMT_Q4K_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_iq3xxs_iq4xs_q4k
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: iq3xxs.lanes.tiles, iq4xs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_iq3xxs_iq4xs_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_IQ3XXS_AL, FMT_IQ4XS_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_iq3xxs_q4k_q4k
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: iq3xxs.lanes.tiles, q4k.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_iq3xxs_q4k_q4k(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_IQ3XXS_AL, FMT_Q4K_AL, FMT_Q4K_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_qkv_q8_q4k_iq4xs_iq3s
//! Verification rows, q8_0 cache: Q(+gate)/K/V of every row from the Q8_K fragment rows; V into its f32 row. (q, k, v: q4k.lanes.tiles, iq4xs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_qkv_q8_q4k_iq4xs_iq3s(const u32* __restrict__ pos, const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, const uint4* __restrict__ v_weight, float* __restrict__ mtp_rq, float* __restrict__ mtp_rk, float* __restrict__ mtp_rv, u32 max_seq, const __half* __restrict__ lora_qkv_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    qkv_rows<true, FMT_Q4K_AL, FMT_IQ4XS_AL, FMT_IQ3S_AL>(pos[0], mtp_rhq, q_weight, k_weight, v_weight, mtp_rq, mtp_rk, nullptr, mtp_rv, max_seq, LoraOut{lora_qkv_b, lora_rows, MTP_ROWS, lora_r});
}

//! entry mtp_v_attn_out_iq3s
//! Verification rows: O projection + residual of every row's merged gated attention output. (attn_out: iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_attn_out_iq3s(const u32* __restrict__ mtp_raq, const uint4* __restrict__ oproj_weight, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_out_b, const u32* __restrict__ lora_rows) {
    residual_rows<FMT_IQ3S_AL>(mtp_raq, Q_WIDTH, oproj_weight, mtp_rx4, TcLora{LoraOut{lora_out_b, lora_rows, MTP_ROWS}});
}

//! entry mtp_v_attn_out_iq3xxs
//! Verification rows: O projection + residual of every row's merged gated attention output. (attn_out: iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_attn_out_iq3xxs(const u32* __restrict__ mtp_raq, const uint4* __restrict__ oproj_weight, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_out_b, const u32* __restrict__ lora_rows) {
    residual_rows<FMT_IQ3XXS_AL>(mtp_raq, Q_WIDTH, oproj_weight, mtp_rx4, TcLora{LoraOut{lora_out_b, lora_rows, MTP_ROWS}});
}

//! entry mtp_v_attn_out_iq4xs
//! Verification rows: O projection + residual of every row's merged gated attention output. (attn_out: iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_attn_out_iq4xs(const u32* __restrict__ mtp_raq, const uint4* __restrict__ oproj_weight, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_out_b, const u32* __restrict__ lora_rows) {
    residual_rows<FMT_IQ4XS_AL>(mtp_raq, Q_WIDTH, oproj_weight, mtp_rx4, TcLora{LoraOut{lora_out_b, lora_rows, MTP_ROWS}});
}

//! entry mtp_v_attn_out_q4k
//! Verification rows: O projection + residual of every row's merged gated attention output. (attn_out: q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_attn_out_q4k(const u32* __restrict__ mtp_raq, const uint4* __restrict__ oproj_weight, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_out_b, const u32* __restrict__ lora_rows) {
    residual_rows<FMT_Q4K_AL>(mtp_raq, Q_WIDTH, oproj_weight, mtp_rx4, TcLora{LoraOut{lora_out_b, lora_rows, MTP_ROWS}});
}

//! entry mtp_v_gdn_proj_iq4xs_iq4xs
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq4xs.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq4xs_iq4xs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ4XS_AL, FMT_IQ4XS_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3s_iq3xxs
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3s.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3s_iq3xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3S_AL, FMT_IQ3XXS_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3xxs_iq3s
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3xxs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3xxs_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3XXS_AL, FMT_IQ3S_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3s_iq3s
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3s.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3s_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3S_AL, FMT_IQ3S_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3s_q2k
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3s.lanes.tiles, q2k.planes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3s_q2k(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3S_AL, FMT_Q2K>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3xxs_q2k
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3xxs.lanes.tiles, q2k.planes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3xxs_q2k(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3XXS_AL, FMT_Q2K>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq2xs_iq3xxs
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq2xs.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq2xs_iq3xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ2XS, FMT_IQ3XXS_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3xxs_iq4xs
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3xxs.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3xxs_iq4xs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3XXS_AL, FMT_IQ4XS_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3s_iq2s
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3s.lanes.tiles, iq2s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3s_iq2s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3S_AL, FMT_IQ2S>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_q2k_iq3xxs
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: q2k.planes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_q2k_iq3xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_Q2K, FMT_IQ3XXS_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3xxs_q4k
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3xxs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3xxs_q4k(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3XXS_AL, FMT_Q4K_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3s_iq4xs
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3s.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3s_iq4xs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3S_AL, FMT_IQ4XS_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3xxs_iq3xxs
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3xxs.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3xxs_iq3xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3XXS_AL, FMT_IQ3XXS_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq4xs_iq3s
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq4xs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq4xs_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ4XS_AL, FMT_IQ3S_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3s_q4k
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3s.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3s_q4k(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3S_AL, FMT_Q4K_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq4xs_iq3xxs
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq4xs.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq4xs_iq3xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ4XS_AL, FMT_IQ3XXS_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq3xxs_iq2s
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq3xxs.lanes.tiles, iq2s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq3xxs_iq2s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ3XXS_AL, FMT_IQ2S>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_q4k_iq3s
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: q4k.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_q4k_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_Q4K_AL, FMT_IQ3S_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_proj_iq2xxs_iq4xs
//! Verification rows: the GDN in/z projections of every row from the Q8_K fragment rows. (wqkv, z_gate: iq2xxs.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_proj_iq2xxs_iq4xs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ q_weight, const uint4* __restrict__ k_weight, float* __restrict__ mtp_rconv, float* __restrict__ mtp_rz) {
    gdn_proj_rows<FMT_IQ2XXS, FMT_IQ4XS_AL>(mtp_rhq, q_weight, k_weight, mtp_rconv, mtp_rz);
}

//! entry mtp_v_gdn_out_iq4xs
//! Verification rows: the conv base advanced past the accepted rows and this step's conv inputs pending; GDN out projection + residual. (ssm_out: iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_out_iq4xs(const float* __restrict__ mtp_rconv, float* __restrict__ conv_state, const u32* __restrict__ mtp_slot, const u32* __restrict__ mtp_raq, const uint4* __restrict__ oproj_weight, float4* __restrict__ mtp_rx4) {
    gdn_out_rows<FMT_IQ4XS_AL>(mtp_rconv, conv_state, mtp_slot, mtp_raq, oproj_weight, mtp_rx4);
}

//! entry mtp_v_gdn_out_q4k
//! Verification rows: the conv base advanced past the accepted rows and this step's conv inputs pending; GDN out projection + residual. (ssm_out: q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_out_q4k(const float* __restrict__ mtp_rconv, float* __restrict__ conv_state, const u32* __restrict__ mtp_slot, const u32* __restrict__ mtp_raq, const uint4* __restrict__ oproj_weight, float4* __restrict__ mtp_rx4) {
    gdn_out_rows<FMT_Q4K_AL>(mtp_rconv, conv_state, mtp_slot, mtp_raq, oproj_weight, mtp_rx4);
}

//! entry mtp_v_gdn_out_iq3s
//! Verification rows: the conv base advanced past the accepted rows and this step's conv inputs pending; GDN out projection + residual. (ssm_out: iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_out_iq3s(const float* __restrict__ mtp_rconv, float* __restrict__ conv_state, const u32* __restrict__ mtp_slot, const u32* __restrict__ mtp_raq, const uint4* __restrict__ oproj_weight, float4* __restrict__ mtp_rx4) {
    gdn_out_rows<FMT_IQ3S_AL>(mtp_rconv, conv_state, mtp_slot, mtp_raq, oproj_weight, mtp_rx4);
}

//! entry mtp_v_gdn_out_iq3xxs
//! Verification rows: the conv base advanced past the accepted rows and this step's conv inputs pending; GDN out projection + residual. (ssm_out: iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_gdn_out_iq3xxs(const float* __restrict__ mtp_rconv, float* __restrict__ conv_state, const u32* __restrict__ mtp_slot, const u32* __restrict__ mtp_raq, const uint4* __restrict__ oproj_weight, float4* __restrict__ mtp_rx4) {
    gdn_out_rows<FMT_IQ3XXS_AL>(mtp_rconv, conv_state, mtp_slot, mtp_raq, oproj_weight, mtp_rx4);
}

//! entry mtp_v_ffn_iq2xs_iq2xxs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq2xs.lanes.tiles, iq2xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq2xs_iq2xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ2XS, FMT_IQ2XXS>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq3xxs_iq3s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq3xxs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq3xxs_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ3XXS_AL, FMT_IQ3S_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq3xxs_iq3xxs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq3xxs.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq3xxs_iq3xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ3XXS_AL, FMT_IQ3XXS_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq3s_iq2s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq3s.lanes.tiles, iq2s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq3s_iq2s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ3S_AL, FMT_IQ2S>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq3s_iq3s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq3s.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq3s_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ3S_AL, FMT_IQ3S_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq2s_iq3xxs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq2s.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq2s_iq3xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ2S, FMT_IQ3XXS_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq2s_iq3s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq2s.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq2s_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ2S, FMT_IQ3S_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq2xs_iq3xxs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq2xs.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq2xs_iq3xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ2XS, FMT_IQ3XXS_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq2s_iq2xs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq2s.lanes.tiles, iq2xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq2s_iq2xs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ2S, FMT_IQ2XS>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq1m_iq2s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq1m.tiles, iq2s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq1m_iq2s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ1M, FMT_IQ2S>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq2xxs_iq2s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq2xxs.lanes.tiles, iq2s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq2xxs_iq2s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ2XXS, FMT_IQ2S>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq3xxs_iq2s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq3xxs.lanes.tiles, iq2s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq3xxs_iq2s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ3XXS_AL, FMT_IQ2S>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq3xxs_iq4xs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq3xxs.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq3xxs_iq4xs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ3XXS_AL, FMT_IQ4XS_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_q2k_iq3s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: q2k.planes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_q2k_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_Q2K, FMT_IQ3S_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq3s_q4k
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq3s.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq3s_q4k(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ3S_AL, FMT_Q4K_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_q4k_iq4xs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: q4k.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_q4k_iq4xs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_Q4K_AL, FMT_IQ4XS_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq3s_iq3xxs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq3s.lanes.tiles, iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq3s_iq3xxs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ3S_AL, FMT_IQ3XXS_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq4xs_iq3s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq4xs.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq4xs_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ4XS_AL, FMT_IQ3S_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq4xs_iq4xs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq4xs.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq4xs_iq4xs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ4XS_AL, FMT_IQ4XS_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq3s_iq4xs
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq3s.lanes.tiles, iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq3s_iq4xs(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ3S_AL, FMT_IQ4XS_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_q4k_iq3s
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: q4k.lanes.tiles, iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_q4k_iq3s(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_Q4K_AL, FMT_IQ3S_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_iq4xs_q4k
//! Verification rows: SwiGLU gate/up of every row from the Q8_K fragment rows into the f16 mid (`mtp_v_ffn_quant` quantizes it). (ffn_gate, ffn_up: iq4xs.lanes.tiles, q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_iq4xs_q4k(const u32* __restrict__ mtp_rhq, const uint4* __restrict__ ffn_gate_weight, const uint4* __restrict__ ffn_up_weight, __half2* __restrict__ mtp_rmid, const __half* __restrict__ lora_ffn_b, const u32* __restrict__ lora_rows, const float* __restrict__ lora_r) {
    const LoraOut lora{lora_ffn_b, lora_rows, MTP_ROWS, lora_r};
    ffn_rows_tc<FMT_IQ4XS_AL, FMT_Q4K_AL>(mtp_rhq, ffn_gate_weight, ffn_up_weight, mtp_rmid, TcLora{lora}, TcLora{lora.at(INTERMEDIATE, 1u)});
}

//! entry mtp_v_ffn_down_iq2s
//! Verification rows: FFN down projection + residual of every row. (ffn_down: iq2s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_down_iq2s(const uint4* __restrict__ ffn_down_weight, const u32* __restrict__ mtp_rmq, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_down_b, const u32* __restrict__ lora_rows) {
    ffn_down_rows<FMT_IQ2S>(ffn_down_weight, mtp_rmq, mtp_rx4, LoraOut{lora_down_b, lora_rows, MTP_ROWS});
}

//! entry mtp_v_ffn_down_iq3s
//! Verification rows: FFN down projection + residual of every row. (ffn_down: iq3s.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_down_iq3s(const uint4* __restrict__ ffn_down_weight, const u32* __restrict__ mtp_rmq, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_down_b, const u32* __restrict__ lora_rows) {
    ffn_down_rows<FMT_IQ3S_AL>(ffn_down_weight, mtp_rmq, mtp_rx4, LoraOut{lora_down_b, lora_rows, MTP_ROWS});
}

//! entry mtp_v_ffn_down_iq3xxs
//! Verification rows: FFN down projection + residual of every row. (ffn_down: iq3xxs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_down_iq3xxs(const uint4* __restrict__ ffn_down_weight, const u32* __restrict__ mtp_rmq, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_down_b, const u32* __restrict__ lora_rows) {
    ffn_down_rows<FMT_IQ3XXS_AL>(ffn_down_weight, mtp_rmq, mtp_rx4, LoraOut{lora_down_b, lora_rows, MTP_ROWS});
}

//! entry mtp_v_ffn_down_iq4xs
//! Verification rows: FFN down projection + residual of every row. (ffn_down: iq4xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_down_iq4xs(const uint4* __restrict__ ffn_down_weight, const u32* __restrict__ mtp_rmq, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_down_b, const u32* __restrict__ lora_rows) {
    ffn_down_rows<FMT_IQ4XS_AL>(ffn_down_weight, mtp_rmq, mtp_rx4, LoraOut{lora_down_b, lora_rows, MTP_ROWS});
}

//! entry mtp_v_ffn_down_iq2xs
//! Verification rows: FFN down projection + residual of every row. (ffn_down: iq2xs.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_down_iq2xs(const uint4* __restrict__ ffn_down_weight, const u32* __restrict__ mtp_rmq, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_down_b, const u32* __restrict__ lora_rows) {
    ffn_down_rows<FMT_IQ2XS>(ffn_down_weight, mtp_rmq, mtp_rx4, LoraOut{lora_down_b, lora_rows, MTP_ROWS});
}

//! entry mtp_v_ffn_down_q2k
//! Verification rows: FFN down projection + residual of every row. (ffn_down: q2k.planes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_down_q2k(const uint4* __restrict__ ffn_down_weight, const u32* __restrict__ mtp_rmq, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_down_b, const u32* __restrict__ lora_rows) {
    ffn_down_rows<FMT_Q2K>(ffn_down_weight, mtp_rmq, mtp_rx4, LoraOut{lora_down_b, lora_rows, MTP_ROWS});
}

//! entry mtp_v_ffn_down_q4k
//! Verification rows: FFN down projection + residual of every row. (ffn_down: q4k.lanes.tiles)
//! rows-max: 16
extern "C" __global__ __launch_bounds__(TC_THREADS, 2) void mtp_v_ffn_down_q4k(const uint4* __restrict__ ffn_down_weight, const u32* __restrict__ mtp_rmq, float4* __restrict__ mtp_rx4, const __half* __restrict__ lora_down_b, const u32* __restrict__ lora_rows) {
    ffn_down_rows<FMT_Q4K_AL>(ffn_down_weight, mtp_rmq, mtp_rx4, LoraOut{lora_down_b, lora_rows, MTP_ROWS});
}
