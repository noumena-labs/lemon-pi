//! plane row_tok: 8 * 4 bytes
//! plane seq_tok: 4 bytes per 1 positions after 16
//! plane cursor: 4 * 4 bytes
//! plane gdn_prev: 4 * 4 bytes
//! plane rope_shift: 4 bytes
//! plane draft_pos: 4 * 4 bytes
//! plane verify_rows: 4 bytes
// The step's draft tree (tree.cuh).
//! plane tree: 8 * 4 bytes
//! plane tree_path: 8 * 4 bytes
//! plane rows: 4 bytes
// `df_wide`: steps left in which the drafter's head reads the whole vocabulary.
//! plane df_wide: 4 bytes
// A gated-delta-net layer
//! plane gdn_conv: 16 * 8192 * 4 bytes per layer
//! plane gdn_s: 32 * 128 * 128 * 4 bytes per layer
//! plane gdn_k: 16 * 2048 * 4 bytes per layer
//! plane gdn_d: 16 * 4096 * 4 bytes per layer
//! plane gdn_l: 16 * 32 * 4 bytes per layer
// An attention layer
//! plane kv_k: 32768 bytes per 64 positions after 8 per layer
//! plane kv_v: 32768 bytes per 64 positions after 8 per layer
//! plane kv_d: 1024 bytes per 64 positions after 8 per layer
//! plane idx_raw: 16 * 128 * 4 bytes per layer
//! plane idx_pool: 4096 bytes per 64 positions after 8 per layer
// A draft layer: keys and values of the last 2,048 positions, [key head][position % 2048][128] in halves.
//! plane df_k: 2 * 2048 * 128 * 2 bytes per layer
//! plane df_v: 2 * 2048 * 128 * 2 bytes per layer
// The n-gram memory's convolution inputs, a ring of 32 positions.
//! plane ple_hist: 32 * 8192 * 4 bytes
// A verified step, [rows][...].
//! plane res: 8 * 8192 * 4 bytes
//! plane hc_gains: 8 * 4 * 4 bytes
//! plane mix: 8 * 2048 * 4 bytes
//! plane attn_lo: 8 * 1040 * 8 bytes
//! plane attn_ss: 8 * 4 * 8 bytes
//! plane ffn_lo: 8 * 1040 * 8 bytes
//! plane ffn_ss: 8 * 4 * 8 bytes
//! plane attn_amax: 8 * 8 * 4 bytes
//! plane ffn_amax: 8 * 8 * 4 bytes
//! plane ba_sum: 8 * 64 * 8 bytes
//! plane router_sum: 8 * 257 * 8 bytes
//! plane moe_ids: 8 * 8 * 8 bytes
//! plane moe_p: 8 * 9 * 4 bytes
// What a mixer's tail hands the block that reads it.
//! plane mix_q8: 8 * 2208 bytes
//! plane ffn_ticket: 8 * 4 bytes
// The grid barrier of the out-projections (qwen4.cuh `grid_barrier`).
//! plane grid_bar: 8 bytes
//! plane mid: 8 * 9 * 512 * 4 bytes
//! plane mid_amax: 8 * 9 * 2 * 4 bytes
//! plane gated: 8 * 4096 * 4 bytes
// gdn_out's stage, quantized by gdn_step.
//! plane gated_q8: 8 * 4608 bytes
//! plane gated_ticket: 16 * 4 bytes
// The same for qsa_out, quantized by qsa_value.
//! plane value_ticket: 8 * 16 * 4 bytes
// qsa_in's stage (ActStage8<8, 8>), quantized by hc_up_attn: a CTA's hidden block is a whole Q8_0 block, so no ticket.
//! plane attn_q8: 8 * 2304 bytes
// qsa_in's two halves of a unit.
//! plane qsa_part: 45 * 8 * 32 * 16 bytes
//! plane qsa_ticket: 25 * 4 bytes
//! plane qsa_max: 8 * 16 * 4 bytes
//! plane co: 8 * 8192 * 4 bytes
//! plane gz: 8 * 4096 * 4 bytes
//! plane aq: 8 * 4096 bytes
//! plane aq_d: 8 * 16 * 4 bytes
//! plane agz: 8 * 4096 * 4 bytes
//! plane idx_q: 4 * 512 * 4 bytes
// A row's pooled indexer key for the block it completes past the step's root (qsa.cuh): its path's, so siblings differ.
//! plane idx_vpool: 8 * 128 * 2 bytes
//! plane block_score: 512 bytes per 128 positions
//! plane qsa_list: 8 * 513 * 4 bytes
//! plane qsa_count: 8 * 4 bytes
//! plane qsa_s: 2 * 8 * 129 * 128 * 4 bytes
//! plane ple_idx: 8 * 16 * 4 bytes
//! plane ple_rows: 8 * 16 * 136 bytes
//! plane ple_value: 8 * 2048 * 4 bytes
//! plane ple_sums: 8 * 16 * 8 bytes
//! plane ple_ss: 8 * 4 * 8 bytes
//! plane best: 8 * 8 bytes
// The drafter's pass over its block of 8 rows (dflash.cuh), and the features of the rows the step verified: its context.
//! plane df_h: 8 * 2048 * 4 bytes
//! plane df_dyn: 8 * 512 * 8 bytes
//! plane df_ss: 8 * 8 bytes
//! plane df_fdyn: 8 * 512 * 8 bytes
//! plane df_fss: 8 * 8 bytes
//! plane df_q: 16 * 8 * 128 * 2 bytes
//! plane df_bk: 2 * 2048 * 2 bytes
//! plane df_bv: 2 * 2048 * 2 bytes
//! plane df_ao: 8 * 2048 * 4 bytes
//! plane df_mid: 8 * 6144 bytes
//! plane df_mid_d: 192 * 8 * 4 bytes
//! plane df_amax: 8 * 8 * 4 bytes
//! plane df_best: 8 * 820 * 8 bytes
//! plane df_part: 8 * 272 * 4 bytes
//! plane df_ticket: 4 bytes
//! plane df_p: 8 * 4 bytes
//! plane df_c: 8 * 2048 * 4 bytes
// A prompt chunk of 4,096 rows.
//! plane pres: 64 * 4 * 4096 * 32 * 2 bytes
//! plane pirms: 4096 * 4 * 4 bytes
//! plane plo: 2 * 4 * 4096 * 272 * 4 bytes
//! plane psq: 2 * 4096 * 4 * 4 bytes
//! plane lq: 8 * 4096 * 32 bytes
//! plane ld: 8 * 4096 * 4 bytes
//! plane pgain: 4096 * 4 * 4 bytes
//! plane pmix: 4096 * 2048 * 2 bytes
//! plane xq: 128 * 4096 * 32 bytes
//! plane xs: 16 * 4096 * 16 * 2 bytes
//! plane xr: 4096 * 2048 bytes
//! plane xd: 128 * 4096 * 4 bytes
//! plane y: 768 * 4096 * 16 * 2 bytes
//! plane pba: 4096 * 64 * 4 bytes
//! plane pkq: 2 * 16 * 4096 * 128 * 2 bytes
//! plane pkt: 16 * 256 * 128 * 16 * 2 bytes
//! plane pv: 32 * 4096 * 128 * 2 bytes
//! plane pm: 32 * 257 * 256 * 2 bytes
//! plane pe: 32 * 257 * 256 * 2 bytes
//! plane pb: 32 * 257 * 16 * 4 * 4 bytes
//! plane po: 32 * 4096 * 128 * 2 bytes
//! plane prt: 4096 * 272 * 4 bytes
//! plane pid: 4096 * 8 * 4 bytes
//! plane pp: 4096 * 9 * 4 bytes
//! plane pchosen: 256 * 128 * 4 bytes
//! plane pplace: 256 * 4096 * 2 bytes
//! plane plist: 256 * 4096 * 4 bytes
//! plane poff: 257 * 4 bytes
//! plane ptask: 1281 * 16 bytes
//! plane pmid: 32768 * 512 * 2 bytes
//! plane mq: 32768 * 512 bytes
//! plane md: 2 * 32768 * 4 bytes
//! plane fq: 64 * 4096 * 32 bytes
//! plane fd: 64 * 4096 * 4 bytes
//! plane sq: 16 * 4096 * 32 bytes
//! plane sd: 16 * 4096 * 4 bytes
//! plane eo: 128 * 32768 * 16 * 2 bytes
//! plane pple_idx: 4096 * 16 * 4 bytes
//! plane pple_rows: 4096 * 16 * 136 bytes
//! plane pemb: 4096 * 1024 * 4 bytes
//! plane pgate: 4096 * 8 * 4 bytes
//! plane phist: 9 * 8192 * 4 bytes
//! plane pidx: 4099 * 640 * 4 bytes
//! plane prope: 4099 * 64 * 4 bytes
//! plane paq: 16 * 4096 * 256 bytes
//! plane paq_d: 16 * 4096 * 4 bytes
//! plane piq: 4096 * 512 * 2 bytes
//! plane pscore: 131072 bytes per 128 positions
//! plane pkeep: 16384 bytes per 128 positions
//! plane pdc: 4096 * 2048 * 4 bytes
//! plane v_x: 589824 bytes per 32 positions
//! plane v_xn: 294912 bytes per 32 positions
//! plane v_qkv_out: 884736 bytes per 32 positions
//! plane v_a: 294912 bytes per 32 positions
//! plane v_y: 294912 bytes per 32 positions
//! plane v_ff: 1179648 bytes per 32 positions
//! plane v_px: 196608 bytes per 32 positions
//! plane image_output: 131072 bytes per 32 positions
//! plane v_slot: 42485888 bytes
