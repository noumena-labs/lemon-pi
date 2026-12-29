// Sampled token selection: a perturbed argmax keyed by position.

#define SAMPLE_U_SCALE 1.1920928955078125e-7f
#define SAMPLE_E_FLOOR 5.9604644775390625e-8f

// Decode regions: each tagged region of the output selects at its own temperature, per mille (0: greedy).
#define SAMPLE_THINK_OPEN 248068u
#define SAMPLE_THINK_CLOSE 248069u  // </think>
#define SAMPLE_TOOL_OPEN 248058u  // <tool_call>
#define SAMPLE_TOOL_CLOSE 248059u  // </tool_call>
#define SAMPLE_REGION_ANSWER 0u  // the default: outside any tag (`sample_temp_answer`)
#define SAMPLE_REGION_THINK 1u  // <think> .. </think> (`sample_temp_think`)
#define SAMPLE_REGION_TOOL 2u  // <tool_call> .. </tool_call> (`sample_temp_tool`)
#define SAMPLE_REGION_NONE 3u  // sample_tag_region of a token that is no tag

// The region after a token.
__device__ __forceinline__ u32 sample_region_after(u32 region, u32 token) {
    if (token == SAMPLE_THINK_OPEN) return SAMPLE_REGION_THINK;
    if (token == SAMPLE_TOOL_OPEN) return SAMPLE_REGION_TOOL;
    if ((token == SAMPLE_THINK_CLOSE && region == SAMPLE_REGION_THINK) ||
        (token == SAMPLE_TOOL_CLOSE && region == SAMPLE_REGION_TOOL)) return SAMPLE_REGION_ANSWER;
    return region;
}

// `sample_region` is three words of sequence state (the program's `state` block).

// The region a prompt's tag leaves the next token in (a close tag returns to the answer), or SAMPLE_REGION_NONE.
__device__ __forceinline__ u32 sample_tag_region(u32 token) {
    if (token == SAMPLE_THINK_OPEN) return SAMPLE_REGION_THINK;
    if (token == SAMPLE_TOOL_OPEN) return SAMPLE_REGION_TOOL;
    if (token == SAMPLE_THINK_CLOSE || token == SAMPLE_TOOL_CLOSE) return SAMPLE_REGION_ANSWER;
    return SAMPLE_REGION_NONE;
}
// The key of a tag at an absolute position, and the region a key holds.
__device__ __forceinline__ u32 sample_prompt_key(u32 position, u32 region) { return ((position + 1u) << 2u) | region; }
__device__ __forceinline__ u32 sample_key_region(u32 key) { return key & 3u; }
// The region a whole prompt ends in, its pending tail included.
__device__ __forceinline__ u32 sample_prompt_region(const u32* sample_region) {
    return sample_key_region(sample_region[0] > sample_region[2] ? sample_region[0] : sample_region[2]);
}

__device__ __forceinline__ u32 sample_mix(u32 x) {
    x ^= x >> 16u; x *= 0x7feb352du;
    x ^= x >> 15u; x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

// The key of all_ids index p, once a row: every id's noise at p is one mix from it.
__device__ __forceinline__ u32 sample_key(u32 seed, u32 p) {
    return sample_mix(sample_mix(sample_mix(p ^ 0x5bd1e995u) ^ seed));
}

// `cap` is the tail cut (sample_cap_of).
__device__ __forceinline__ float sample_gumbel(u32 key, u32 id, float cap) {
    const u32 h = sample_mix(key ^ (id * 0x9e3779b1u));
    const float u = ((float)(h >> 9u) + 0.5f) * SAMPLE_U_SCALE;
    return fminf(-logf(fmaxf(-logf(u), SAMPLE_E_FLOOR)), cap);
}

// The temperature a per-mille scalar carries (0: greedy).
__device__ __forceinline__ float sample_temperature(u32 per_mille) { return (float)per_mille * 0.001f; }
// The noise cap a per-mille scalar carries.
__device__ __forceinline__ float sample_cap_of(u32 per_mille) { return per_mille == 0u ? 1.0e30f : (float)per_mille * 0.001f; }
// A region's value of three tunings, one a region.
__device__ __forceinline__ u32 sample_region_value(u32 region, u32 think, u32 answer, u32 tool) {
    return region == SAMPLE_REGION_THINK ? think : region == SAMPLE_REGION_TOOL ? tool : answer;
}
// A region's temperature from the three per-mille tunings.
__device__ __forceinline__ float sample_region_temp(u32 region, u32 think, u32 answer, u32 tool) {
    return sample_temperature(sample_region_value(region, think, answer, tool));
}
