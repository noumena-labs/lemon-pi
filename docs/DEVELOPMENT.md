# Development

## Layout

```text
extensions/warp.ts      Pi entry point: reads the catalog and registers the provider and /warp
src/provider/           Pi-facing: provider, streaming, message conversion, catalog, commands, compaction
src/runtime/            Sipp-facing: coordinator, SippWarpRuntime, UMA reader, fitting, readiness
src/telemetry/          Last-request metrics and opt-in diagnostic traces
scripts/dev.mjs         npm run setup | dev | doctor
scripts/warp-cli.mjs    the lemon-pi shell command (shipped)
scripts/native.mjs      opt-in CUDA acceptance suites
scripts/bench.mjs       Sipp throughput benchmark and Forge comparison
scripts/watchdog.mjs    RAM/VRAM/time guard for native runs
scripts/vendor-sipp.mjs replace vendor/sipp from ../Sipp-Internal
scripts/release-*.mjs   stage and smoke-test the npm release packages (see README, Releasing)
scripts/lib/            shared script helpers (env, Pi RPC client, Sipp install)
```

Pi loads `extensions/warp.ts` from TypeScript source, so `npm run dev` does not build. The scripts and
the `lemon-pi` CLI use the compiled `dist/`; `npm run setup`, `npm run warp` and the native suites
build it first.

## Tests

```sh
npm run typecheck
npm test
```

`npm test` needs no GPU: runtimes are faked below the `WarpRuntime` boundary, and a few tests start
stock Pi in RPC mode to prove package discovery, model selection and resume.

## Native runs and the watchdog

Every run that loads a model on the GPU goes through `scripts/watchdog.mjs`, which kills the whole
process tree when free RAM, free VRAM or wall time crosses a limit:

```sh
node scripts/watchdog.mjs [--timeout 20m] [--min-free-ram 1.5GiB] [--min-free-vram 256MiB] -- <command...>
```

It samples `os.freemem()` every 500 ms and `nvidia-smi` every second, and logs samples to
`.pi-warp/watchdog/`. `npm run test:native` and `npm run bench` already use it. Loading weights
briefly takes their size out of free RAM (Qwen3.8 27B dips a 32 GB machine to about 2.5 GiB free),
which is why the RAM floor is 1.5 GiB rather than higher; a runaway still crosses it well before
the machine stalls.

```sh
npm run test:native                                   # tools and repo suites on the default model
npm run test:native -- --suite tools --model <id>
npm run test:native -- --suite switch --artifact a.uma --artifact b.uma
npm run test:native -- --suite tools --catalog path/to/warp.json   # another catalog, e.g. a small model
```

- **tools**: read, edit with explicit readback, skill, thinking, abort and recovery, then resume, in
  one isolated Pi agent. Each scenario is capped at six agent turns; nothing retries automatically.
- **repo**: unchanged repository questions ("Explain this repo."), three fresh processes each, graded
  on inspection, replay of the tool result into the next request, and grounded answers. Uses traces.
- **switch**: in-process load of one artifact, switch to another and back, then release.

Reports, fixtures and sessions stay under `.pi-warp/native-acceptance/` and
`.pi-warp/repository-acceptance/`; they contain conversation and file content.

Status on an RTX 3090: native read, edit, readback and skill loops pass through Pi (LFM2.5 F16).
Unchanged repository questions and separated thinking output remain unverified; the LFM artifact
declares thinking markers but has not emitted a thinking block for the arithmetic prompt the tools
suite uses.

## Benchmark

`npm run bench` measures Sipp Node streaming and non-streaming decode with the configured UMA. Model
registration and endpoint load are reported separately and excluded from the rates. Options:
`--contexts 4096,124928`, `--cases short|6k|14k|all`, `--rounds`, `--warmup`, `--tokens`,
`--pool-bytes auto` (Sipp's automatic prefix pool instead of Pi's 0), `--forge <forge.exe>` to verify
output and compare against Forge's CUDA runner, `--native <binding.node>` to test a staged binding.

Baseline, 2026-09-23, RTX 3090, `qwen38-gsq-rco-iq3s-mtp-cuda.uma` (12.66 GB), 256 greedy tokens:

| Context | Prompt | Node stream wall tok/s | Native decode tok/s | Native TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 73 | 73.2 | 77.1 | ~0.1 s |
| 124,928 | 73 | 74.9 | 78.7 | 0.105 s |
| 124,928 | 6,074 | 21.9 (52.4 after first token) | 52.5 | 6.2-7.1 s |
| 124,928 | 14,074 | 8.1 (33.6 after first token) | 33.6 | 22.8-26.4 s |

At 124,928 context, registration took 8.1 s and endpoint load 151.8 s. Forge measured 73.0 tok/s on
the short prompt at the same context. Both averaged 10.24 output tokens per decode window.

## Diagnostic traces

Set `WARP_TRACE_ID=<letters, digits, _ or ->` to append every Pi request, Warp request, runtime event
and result to `.pi-warp/traces/<id>.jsonl`. Traces contain conversation and source-file content.
Tracing is best-effort: an invalid ID or a write failure disables it without affecting the request,
and `/warp info` reports why.

## Vendoring Sipp

`npm run vendor:sipp` expects an already-built `../Sipp-Internal` (build CUDA last:
`cargo xtask build node --backend cuda`). It records the source revision and whether the checkout
was dirty; that describes the source at staging time, not proven binary provenance. Re-vendor from
a clean checkout when the build is meant to be reproducible.

Before merging a vendor PR, check that the manifest's `sourceRevision` pins the Warp commit you expect (0.1.5 shipped
an SDK 27 build from before the M5 Metal fix) and that the darwin binary comes from the newest Xcode:

```bash
git -C ../Sipp-Internal ls-tree <sourceRevision> vendor/Sipp-WarpEngine
vtool -show-build vendor/sipp/sipp-server-darwin-arm64/native/sipp_node_metal.darwin-arm64.node | grep sdk
```
