# Warp continuation audit — 2026-09-21

## Follow-up: new sessions after the cache fixes

The source checkout now includes Warp `6340a08d` (through merge `349407c8`). It addresses both pool findings below: pool capacity is passed to physical allocation, partial final slabs are sized accordingly, loads refuse missing slabs, and failed spills clear the pooled metadata. The local Pi changes also propagate cache-hit counts into `usage.cacheRead`. Those earlier findings describe the previously audited revision, not outstanding defects in the current source. Binary provenance is still only as strong as the recorded import manifest.

### Confirmed P1: Unicode decoding can replay the entire answer

`runtime/engine/src/text.rs:114–121`, `DecodeStream::push`, decodes the old and new cumulative token lists and returns `after.strip_prefix(&before).unwrap_or(&after)`. A token ending midway through a UTF-8 character can decode to `�`. When the next token completes it, the new decoding no longer starts with the old decoding. The fallback emits **the entire generated prefix again**.

Sipp's `crates/warp/src/lib.rs` feeds this returned string into `OutputReader`, which appends it. Replayed `<think>`/`</think>` markers also reopen reasoning/text regions. Both the stream and final result are assembled from that same reader, so Pi's streamed-versus-final consistency check cannot detect the duplication.

Evidence from session `2026-09-21T05-57-01-374Z_01a0c28a-093d-702d-9271-eadebf258645.jsonl`:

- The final assistant message has 31 thinking blocks and 31 text blocks, repeatedly restarting the same answer around tree-drawing characters and checkmarks.
- It reports 1,332 output tokens but stores 65,128 text characters. The last text block alone is 5,344 characters; earlier blocks are repeated growing prefixes.
- A device-free reproducer compiles the **current `text.rs` unchanged** and uses the configured artifact's actual tokenizer. A 24-token fixture containing `├`, `│`, `└`, and `✅` causes four full-prefix replays. The ASCII control decodes correctly. No inference, cache, or GPU is involved.
- Reproducer: `.pi-warp/audit-unicode.rs`; captured output: `.pi-warp/audit-unicode-results.txt`.

The correction belongs in the runtime's incremental decoder: retain a stable emitted prefix, buffer incomplete character sequences, and emit only newly completed text. Unexpected prefix changes must never silently replay the answer. Define and test flushing at EOS, token cutoff, and cancellation, including genuine replacement characters and reasoning/tool markers. Simply substituting tokenizers 0.20.4's `decode_stream` was also tested against the same fixture and panicked inside its `step_decode_stream` with subtraction overflow, so that substitution alone is not a validated fix.

This defect corrupts persisted assistant history and can affect later turns. It predates the latest pool fix. **It does not establish the cause of the separate ASCII reasoning loop below.** No production decoder fix has been applied in this audit.

### Attached audit log: one reasoning response degenerates into repetition

Session `2026-09-21T05-57-49-341Z_01a0c28a-c49c-702d-9271-eae17a4d548e.jsonl` records thinking level **high**, 79 tool results, and no automatic continuation messages. Its last assistant response is one 57,425-character thinking block, then an abort. It contains 484 identical complete lines claiming `dist` is absent from `.gitignore`. The tool had successfully returned `.gitignore` containing `dist/` immediately before this final phase. Other claims are also contradicted by the source: `validateRequest` is called, `textOnly` is used, and `continueTruncatedResponses` is registered by the extension.

The repeated block is entirely ASCII, contains no replacement characters, and has only one opening summary header. Its shape differs from the confirmed full-prefix replay. This is not another series of repeated tool calls or automatic continuation requests. It is consistent with generation-level repetition, but the persisted log does not contain raw generated token IDs or logits, so model behavior versus a native decode-execution fault is not settled by this evidence.

The two sessions are separate; the corrupted explanation is not shown in the audit session's history. The next discriminating check is a capture of raw generated IDs for the final audit turn, comparing a single full decode against streamed text, then comparing the generated IDs with the same rendered prompt on an independent oracle. The earlier cached/fresh comparisons below covered tool selection; they do not establish correctness of a long reasoning response.

## Scope and current conclusion

Audited Sipp `105f3ce4dc0eb055436ba88494d306db5f9b19bc` and its Warp update from `bbc1db57` to `85f2a08d499a9a9dd363d154d3b49ee8c367ec85`. Later checked-out commits are documentation changes. No production code was changed during this audit.

The reported no-thinking run **does execute tools and receive their results**. It has 200 tool calls and 200 tool results, zero thinking blocks, and zero `warp-continue` messages. Three bash commands recur 49 times each. The native model repeatedly requests those commands; Pi is not replaying a single tool event or automatically continuing a length-truncated answer.

There is also direct evidence of repetition before this commit. The September 19 session contains one user request, 70 tool calls/results, and 15 repeated command signatures. Each of `development.test.mjs`, `development-e2e.test.mjs`, and `development-rpc.test.mjs` was read three times successfully. The same thought, “Let me continue reading more source files to identify potential bugs,” accompanied these reads. That session eventually failed in `embedding_prefill_f16` after a request with 65,292 input tokens. Repetition therefore predates the new prefix cache; it cannot be attributed to this commit from the newer log alone.

The commit moves the embedding and RoPE token grid axes to X because CUDA grid Y is limited to 65,535. The older failure is consistent with that limit. Fixing the launch limit and making later turns faster can expose a much longer repeating run. This is an inference, not a proof that continuation has no correctness bugs.

## Native comparisons

Environment: RTX 3090, CUDA, MiniCPM5-2B artifact identity `0f6ef71f227baa917c81e55fa2903afd756cc936ddcaea22e3283c1a52cd7f3e`, model revision `492d3ac0af2ebfea3957766beedb9da5a62e5a7bd2d2c06b6f330b7ad664ffbf`.

Installed and vendored native binaries have the same SHA-256: `97182ecba03f72a4a4d4aed61913e336808f9b03b8c3373468611360e6a3a17f`. The vendor manifest records the Sipp revision above but explicitly does not attest to binary build provenance.

- Native tool-result marker test: cached and fresh answers matched; cached run reused 252 of 279 input tokens and correctly consumed the tool result.
- Three additional marker-recall comparisons with growing prefixes matched, including a 2,101-token cache hit.
- Twenty successive comparisons with deliberately shortened recorded tool results all matched in text, thinking, tool names/arguments, and finish reason, excluding generated call IDs. Inputs ranged from 1,338 to 6,712 tokens; the largest live cache hit was 6,590 tokens. Turn seven generated a `read` call on both paths, confirming that the updated native model still selects that tool. These cases used a 16,384-token context and are not substitutes for the long-history test.
- Long recorded-history comparison: the cached and fresh runs returned exactly the same first bash command in the repeating cycle, with the same 72-token output and `tool_use` finish reason (excluding generated call IDs). Cached execution reused 69,596 tokens and prefilled 3,643 of 73,239 input tokens; fresh execution had zero cache hits and prefilled all 73,239. End-to-end times were 44.35 seconds cached versus 396.37 seconds fresh. Results are recorded in `.pi-warp/audit-session-prefix-results.json`.

This rules out live prefix reuse being necessary to produce this particular command. It does not prove equivalence for every later turn, nor does it compare against an older artifact.

The replay reconstructs the default Pi system prompt and preserves recorded user/assistant/tool messages. Its input count is 627 tokens below the original session, so it is not a byte-for-byte recreation of the original full prompt. It uses thinking off, greedy decoding, a 131,072-token context, and a 128-token output limit. No returned tool commands are executed. `kv_cache_bytes: 0` disables the displaced-state pool; it **does not disable live prefix reuse**. A fresh endpoint is used for the cold comparison.

## Source findings

### P2: Pool allocations can exceed the byte budget used to fit the context

New code in `runtime/execution/src/realize/pool.rs` computes `blocks_per_slab` solely from a backend slab limit, and `slab()` allocates that full slab even when the cache owns only one block. CUDA passes a fixed 256 MiB limit at `runtime/backends/cuda/crates/lkl-cuda/src/backend.rs:814`. The configured pool block count or remaining budget is not passed to `StatePool`.

However, `runtime/engine/src/footprint.rs:83` budgets individual blocks, not whole slabs. For this MiniCPM shape, one 256-position K/V block is 10.5 MiB (42 layers × 256 K/V dimensions × two caches × two bytes × 256 positions). A 16 MiB pool admits one block, but the first spill can allocate 24 blocks = 252 MiB. The final partially used slab also overallocates. This can exceed the promised device budget or fail allocation despite a successful context fit.

Correction: make physical slab sizing honor the admitted pool size, including the last slab, and validate allocation totals with a fake device adapter. This is a source-confirmed budget defect; no evidence ties an allocation failure to the user's successful repeating tool calls.

### P2: A failed spill leaves cache metadata claiming unwritten state is valid

At `runtime/engine/src/lib.rs:1521`, `PrefixCache::insert` mutates the tree before `backend.save_state(...).await?`. If allocation/copy fails, the error returns without rolling back or invalidating that metadata. A retry can skip the missing spill because the tree already contains the prefix, overwrite live state, and later restore from the invalid pooled entry. `StatePool::load` can allocate a missing slab, so a later lookup need not fail cleanly; it can read state that was never saved.

Correction: commit metadata only after a successful spill, or invalidate the pooled tree on every failed spill. Test an injected save failure followed by a retry and return to the displaced prefix. This is a source-confirmed error-path defect; the recorded loop shows no corresponding generation errors.

### Unresolved numerical risk: cached state depends on how tokens were processed

`workspace/minicpm5-2b-bf16/targets/cuda/kernels/cuda/base/lfm2_f16_prefill.cu:47` rounds normalized activations to half precision before projection. Decode's `dot_row_partial_norm` in `base/lfm2_f16.cu:113` keeps them as float. Prefill also rounds rotated queries to half precision, whereas decode attention consumes float queries. Projection/attention reduction paths vary with prompt length.

These differences predate the commit, but enabling `continues = true` newly preserves previously decoded state across requests instead of recomputing every prior token through cold prefill. Token-prefix equality by itself does not prove numerical equivalence. A long sequence can combine state computed by several routes. This is a plausible mechanism for divergence, but the comparisons above did not produce an observable mismatch. It is not a demonstrated cause of the observed repetitive commands. Do not change sampling or add repetition penalties and call that a numerical fix.

### Test coverage does not establish long-session equivalence

Sipp `crates/warp/tests/generates.rs:240` onward tests pooled, forked, mid-window and tier-changing continuation. These CUDA tests are ignored without a device/artifact and generally compare eight output tokens at context sizes 512 or 1,024. They are useful, but they do not cover the failing session's roughly 74k–109k input extent or its 200 tool steps. Warp's old CUDA continuation file was deleted; relevant CUDA coverage exists in Sipp, so it would be inaccurate to say all CUDA coverage was removed.

Add a many-turn tool-history comparison that records cache-hit counts and checks native generated IDs against a fresh reference. Include varied suffix lengths, transitions around 32/80/128/320 tokens, and long absolute positions. Validate the artifact numerics against an independent oracle as required by Warp's contributor instructions.

## Integration observations

- `src/runtime/sipp-warp.ts` forwards the full message history, including tool results and their IDs/names. The targeted Pi adapter/agent-loop tests pass (19 tests across three files).
- `src/provider/continuation.ts` only adds continuation messages for sufficiently long `length` outputs, up to its limit. That mechanism did run three times in the earlier thinking-only session, but did not run at all in the no-thinking tool loop.
- The provider drops Sipp's `localStats` and initializes Pi's `cacheRead` to zero without updating it. Consequently, the session's zero cache count does not establish that requests were cold. This is an observability gap, not a mechanism that would alter model output.
- The original stale `contextWindow` artifact-identity error is a configuration validation failure before generation. The current configured artifact loads successfully and advertises tool/thinking support; that initial blocked status does not explain the later repeating run.

## Evidence and reproduction

All diagnostics are under ignored `.pi-warp/`; no tool calls emitted by the diagnostics execute:

- `audit-prefix.mjs` / `audit-prefix-results.json`: small native cached/fresh marker comparisons.
- `audit-session-prefix.mjs` / `audit-session-prefix-results.json`: long recorded-history comparison.
- `audit-session-short.mjs` / `audit-session-short-results.json`: bounded history comparison; tool results truncated deliberately to isolate smaller cases.
- `audit-session-history.mjs` / `audit-session-history-results.json`: old/new session counts and timestamped repeated reads.

Four existing prefix-cache tree tests passed from the local prebuilt `lkl_runtime` test executable. Those are device-free tree tests, not GPU state-correctness tests. No old native binary/artifact was rebuilt, and no before/after binary bisection is claimed.
