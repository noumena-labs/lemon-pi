# Pi–Forge CUDA inference comparison (2026-09-23)

## What changed

The Pi endpoint retains its 124,928-token f16 KV context and sets Sipp's additional settled-state pool (`runtime.warp.kv_cache_bytes`) to zero. At this context size the pool competed with active inference for a 24 GiB GPU. Live continuation still uses the normal context cache. The Sipp CUDA Node binding was rebuilt from the current Sipp source and vendored. Pi now exposes the last request's native decode rate, native and Pi first-token times, Pi wall rate after first token, and accepted tokens per decode window through `/warp info`. The existing Pi footer remains a session-wide average over completed assistant steps.

## Matched short-prompt comparison

Hardware: NVIDIA GeForce RTX 3090, 24,576 MiB VRAM, driver 581.95. Model: `qwen38-gsq-rco-iq3s-mtp-cuda.uma`, 12,657,459,200 bytes, semantic artifact identity `5fcb94af48d39234c178e354ed0689004f6912897de05f2cb93776689edd7a4a`, sealed build ID `ed6795f4e19f51bef3056e378656d9e5b81b1af97126b2fcd8f6ae795ef15d17`. Native Node binary SHA256: `1d82eb0a5d3ee74d4cee7a0421d88a4bf39145188407b482693c1eeb0839843c`. Forge CLI SHA256: `c023f088f4818abf95952e93af334022348ac70adc014c5205418ab4376138e8`; Forge CUDA runner SHA256: `20fc19c09c9ce4fe674715bd7e09dc0351b09022b6a693a5fc049d2c3b56e752`.

The same chat prompt was 73 tokens in both paths. Each request used greedy decoding, normal stop handling, 256 generated tokens, one warmup and five measured rounds. Node was measured with streaming off and on. Forge's benchmark ran after unloading the Node endpoint. A separate direct Forge run verified exact generated text against Node at both contexts. All measured rounds returned 256 tokens; text was stable across Node rounds, contexts, and streaming modes. Forge direct output matched Node exactly. Both paths averaged 25 decode windows, or 10.24 output tokens per window.

| Context | Node nonstream wall tok/s | Node stream wall tok/s | Node stream native decode tok/s | Forge tok/s | Streamed Node / Forge |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 73.83 | 73.23 | 77.05 | 78.04 | 93.8% |
| 124,928 | 75.31 | **74.90** | 78.70 | 72.95 | **102.7%** |

At 124,928 context, Node registration took 8.1 seconds and endpoint load took 151.8 seconds; these are reported separately and excluded from throughput. Mean Node first streamed token was observed at 158.7 ms of caller wall time, versus native TTFT 105.3 ms. Forge TTFT averaged 93.7 ms. Node's 74.90 tok/s exceeds both the 90% matched-Forge target and the 67 tok/s floor, and is slightly above the supplied 74.6 tok/s reference.

`tok/s` timing differs by source: Node wall rate divides 256 output tokens by elapsed time from `client.chat()` to completed response, including prefill and binding overhead. Native decode rate comes from Sipp's `localStats` and excludes prefill. Forge's `tok_per_s` is generated tokens divided by its benchmark's prefill-plus-decode `total_ms`; its load and per-request session setup are separate. `/warp info`'s Pi wall rate starts at the first streamed output and ends when the provider finishes. The Pi footer's session-wide average covers completed assistant steps and can include deep prompts, tools, and interruptions; it is not a matched single-request benchmark.

## Prompt depth

The same Node configuration and 256-token limit were measured with longer prompts, at 124,928 context, one warmup and five measured rounds per mode. Output text and counts remained stable.

| Prompt tokens | Node nonstream end-to-end tok/s | Node stream end-to-end tok/s | Node stream after-first-token tok/s | Native stream decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 6,074 | 23.87 | 21.90 | 52.39 | 52.46 |
| 14,074 | 6.52 | 8.14 | 33.64 | 33.62 |

At 6,074 tokens, native TTFT was 6.2–7.1 seconds. At 14,074 it was 22.8–26.4 seconds. During the 14k run `nvidia-smi` reported 24,109 MiB used of 24,576 MiB, with 100% GPU utilization. Decode varied substantially between rounds, particularly at 6k, so these depth figures describe this run rather than a quiet-GPU hardware limit. They demonstrate how prefill and active prompt depth can reduce an end-to-end Pi/footer rate even when shallow decode is fast. The full configured window remains available; a request near the 124,928-token boundary was not timed.

## Reproduce

From `pi-warp`, run `npm run bench:inference -- --forge <absolute path to forge.exe>` for the short-prompt comparison, or add `--cases all --contexts 124928` for the depth cases. The script records model registration and endpoint load separately, hashes the native and Forge binaries, checks prompt/output counts, and verifies Forge text when `--forge` is supplied. `--pool-bytes auto` reproduces Sipp's automatic settled-state pool; the default `0` matches the Pi endpoint. Benchmark JSON output can be redirected into `.pi-warp/`, which is ignored by Git. This report used `.pi-warp/bench-final.log` and `.pi-warp/bench-depth.log`.

## Verification and limits

`npm run typecheck` passed. `npm test` passed all 121 tests in 27 files. The Sipp `sipp-rs` and binding DTO unit suites passed (707 and 18 tests); the focused `sipp-warp` crate test build passed and contains no unit tests. `node --check` passed for the benchmark and vendor scripts. The comparison checked identical generated text and token counts at both contexts and streaming modes.

The first process-level Pi acceptance attempt timed out while the 124,928-token CUDA endpoint was cold-loading: its RPC harness allowed 60 seconds, versus a measured load near 152 seconds. A longer-timeout rerun was stopped when the investigation was wrapped up. Tool/reasoning streams, cancellation, session resume, and a prompt near the full context boundary therefore remain unverified in a completed native Pi run. The short-prompt throughput acceptance passed in the direct Node/Forge comparison; this report does not claim completion of those remaining behavior checks.
