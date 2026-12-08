# Development

For how lemon-pi works, see [design](DESIGN.md). For using it, see the [README](../README.md).

## Start here

```sh
git lfs pull --include="vendor/sipp/**"
npm run setup -- --artifact /path/to/model.uma   # or: npm run setup, then /warp hub in Pi
npm run dev
```

Requires Node >=22.19.0. Setup installs locked dependencies and verified copies of the vendored Sipp
build, builds, registers this checkout as a Pi Package, and runs static checks. It never loads a
model: a model's context window is fitted to the GPU the first time Pi loads it. State, configuration
and sessions live under the ignored `.pi-warp/`; your normal Pi configuration is untouched.
Interactive setup also offers to import the latest staged Sipp build from
`../Sipp-Internal/.build/artifacts/npm/` (default No; `--update-sipp` for automation).

`dev` opens stock Pi on this repository with its normal tools, skills and extensions, using the
dedicated `.pi-warp/agent` directory. The selected model starts loading in the background as soon as
Pi opens; a prompt sent meanwhile waits for that load. The loaded model stays resident across
prompts, `/new`, `/resume` and `/fork`, and is released at quit, `/reload`, or when you switch to a
non-Warp model.

| Command | Purpose |
| --- | --- |
| `npm run dev` | Open Pi with its saved default or resumed session model |
| `npm run dev -- --model <id>` | Start with a specific Warp model |
| `npm run dev -- --project "D:\path"` | Use another working directory; add `--continue` to resume |
| `npm run dev -- --safe-mode` | Offline text chat; tools and resource discovery disabled |
| `npm run warp -- <command>` | The `/warp` commands from the shell, against `.pi-warp/agent` |
| `npm run doctor` | Read-only package, catalog, vendor and Pi registration checks |
| `npm test` | Unit and stock-Pi integration tests (no GPU) |
| `npm run test:native` | Opt-in CUDA acceptance through Pi, under the watchdog |
| `npm run bench` | Sipp throughput benchmark, under the watchdog |
| `npm run vendor:sipp` | Maintainer: replace the vendored runtime from a local Sipp build |

Development observability (`pi-token-speed` for tok/s and a context inspector, pinned in
`scripts/dev-observability.json`) is synchronized into `.pi-warp/agent/settings.json` by setup and
`dev`. Pi downloads them on first launch. They are development tools, not provider dependencies;
`/tps` configures the speed display. Its tok/s is a 1 s sliding window while Pi streams, then the
agent run's average, and it leaves out the first prefill and most tool time. `/warp info` separates
the first token and decode rate Pi observes from Sipp's native measurements.

Doctor checks package discovery with an isolated copy of the Pi settings and sends no inference
prompt. Safe mode also disables startup networking, loads only the provider, and disables telemetry.

**LFS pointer errors** mean the native binaries were not downloaded: run the `git lfs pull` command
above.

## Layout

```text
extensions/warp.ts      Pi entry point: reads the catalog and registers the provider and /warp
src/provider/           Pi-facing: provider, streaming, message conversion, catalog, commands, compaction
src/runtime/            Sipp-facing: coordinator, SippWarpRuntime, UMA reader, fitting, readiness
src/telemetry/          Last-request metrics and opt-in diagnostic traces
scripts/dev.mjs         npm run setup | dev | doctor
scripts/warp-cli.mjs    the lemon-pi shell command (shipped)
scripts/native.mjs      opt-in CUDA acceptance suites
scripts/watchdog.mjs    RAM/VRAM/time guard for native runs
scripts/release-*.mjs   stage and smoke-test the npm release packages (see Releasing)
scripts/lib/            shared script helpers (env, Pi RPC client, Sipp install)
scripts/eval/           evaluation tools:
  bench.mjs             Sipp throughput benchmark and Forge comparison
  tiny-tasks.mjs        opt-in: seven different tasks at a tiny/small context window, one table
  tiny-tasks/           the tasks' seed files
  browser-check.mjs     headless browser check of the game task
  session-diff.mjs      the first entry at which two Pi sessions differ
scripts/maintainer/     maintainer tools:
  vendor-sipp.mjs       replace vendor/sipp from ../Sipp-Internal
  pi-opening.mjs        write Pi's opening (tools + shared system prompt) for a Forge baked prompt
```

Pi loads `extensions/warp.ts` from TypeScript source, so `npm run dev` does not build. The scripts and
the `lemon-pi` CLI use the compiled `dist/`; `npm run setup`, `npm run warp` and the native suites
build it first.

## The shell command

The `/warp` grammar also runs as `lemon-pi` (`npm run warp -- <command>` in this checkout, against
`.pi-warp/agent`). It targets `PI_CODING_AGENT_DIR` or Pi's default agent directory;
`--agent-dir <dir>` selects another. Without a running Pi, "the selected model" is Pi's startup
model: `lemon-pi models <model>` sets it and `lemon-pi config …` changes its settings. Loading and
unloading need Pi; a shell download runs in the foreground (Ctrl+C stops it and keeps the partial
file) and needs `/<file.uma>` when a repository has several variants. Shell GPU fitting refuses while
a Pi process is active for that agent.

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
`.pi-warp/watchdog/`. `npm run test:native` and `npm run bench` already use it. Warp streams a
model's weights from disk to the GPU in pieces of at most 4 MiB, so a load holds the artifact's
metadata and two pieces in host memory (about 0.5 GiB for a 13 GiB Qwen3.8 artifact) whatever the
model's size; a runaway crosses the 1.5 GiB floor well before the machine stalls.

```sh
npm run test:native                                   # tools and repo suites on the default model
npm run test:native -- --suite tools --model <id>
npm run test:native -- --suite cache --model <id>     # a request that extends the last one reads it from Warp's live state
npm run test:native -- --suite switch --artifact a.uma --artifact b.uma
npm run test:native -- --suite tools --catalog path/to/warp.json   # another catalog, e.g. a small model
```

- **tools**: read, edit with explicit readback, skill, thinking, abort and recovery, then resume, in
  one isolated Pi agent. Each scenario is capped at six agent turns; nothing retries automatically.
- **repo**: unchanged repository questions ("Explain this repo."), three fresh processes each, graded
  on inspection, replay of the tool result into the next request, and grounded answers. Uses traces.
- **cache**: in-process, a tool step whose request extends the last one; it must read at least the
  whole last prompt from Warp's live state (`cacheHits`).
- **switch**: in-process load of one artifact, switch to another and back, then release.

Reports, fixtures and sessions stay under `.pi-warp/native-acceptance/` and
`.pi-warp/repository-acceptance/`; they contain conversation and file content.

## Small-window evaluation

```sh
node scripts/eval/tiny-tasks.mjs                  # opt-in, on the GPU: seven tasks at the configured tiny window
node scripts/eval/tiny-tasks.mjs --window 24576   # stage a 24K config to test 16K–32K
node scripts/eval/session-diff.mjs <session A> <session B>
```

`scripts/eval/tiny-tasks.mjs` runs seven tasks of different kinds through stock Pi: a Python tool with
tests, a bug in a module larger than the window, a Node CLI in three files, a long Markdown guide, a
game in one HTML file, a multi-checkpoint Python spreadsheet engine with a hidden test suite, and a
dense-line multi-bug Python edit. It prints the same measures for each: whether it finished, turns,
checkpoints, reads, cache hit rate, longest stretch without a file change, failed edits, lost calls,
guard refusals, minimum reply room, longest line, and whether the result passes the task's functional
check. The `game` check opens the page in headless Chrome or Edge (`scripts/eval/browser-check.mjs`)
and requires no uncaught exceptions, a running animation loop, and a canvas that changes on input.

Judge a change across all tasks. A failure seen in one task alone is not a reason for a new
mechanism.

Decoding is greedy, so a run repeats token for token as long as every text the model is sent
repeats. Each task works in the same folder every run (`.pi-warp/tiny-tasks/work/<task>`), with one
fixed time on the folder and its seed files, because Pi puts the working directory in the prompt and
a listing shows modification times. What still varies is the clock in a command's own output, such
as `ls -la` or a test run's duration, and one changed line can change a run's turn count a great
deal. So compare runs entry by entry where they repeat; `session-diff.mjs` prints the first entry at
which two sessions differ. Otherwise judge on whether the check passes.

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

## Pi's opening as a baked prompt

Every Pi session opens with the same tokens: the template's tool block with Pi's coding tools, then
the preamble, tools and rules sections of Pi's system prompt (about 1,250 tokens for Qwen3.8; the
`<docs>` section after them names install paths, and everything after it is per project). A Forge
package can carry the state those tokens leave, so the first turn starts after them:

```sh
node scripts/maintainer/pi-opening.mjs <package>/serving/pi-opening.json [request.json]
```

The package declares `[serving.prefix] opening = "serving/pi-opening.json"`, and `forge bake`
captures the state it leaves: the baked prompt. Qwen3.8's package seals its template with the
reasoning-effort line written last in the system turn, so thinking off, `low`, `medium` and `high`
(the template's `xhigh`) all start with the same 1,213-token baked prompt and share it. Nothing in
lemon-pi changes: it still sends Pi's whole prompt, and Warp begins a request that starts with the
baked prompt's ids after them (the turn's cache hit) and runs any other request — another Pi
version, compaction without tools — from the start. `/warp config details` shows the baked prompt's
length and the template's reasoning levels. The optional `request.json` is a complete first turn for
checking the hit on the device.
Qwen3.8 DFlash2 on an M4: first token 6.2–6.8 s instead of about 25 s, same output. The vendored
runtime must include Warp's baked prompts (`serving.baked_prompts`) and reasoning levels
(`warpFeatures()` includes `reasoning-effort`).

## Updating Sipp

```sh
npm run vendor:sipp
npm run setup -- --refit
```

`vendor:sipp` expects an already-built `../Sipp-Internal` (build CUDA last:
`cargo xtask build node --backend cuda`). It runs Sipp's Node packaging script (never a compiler),
merges the staged wrapper and native packages with existing vendored targets, rewrites their platform
dependencies to relative paths, validates, and swaps in the replacement with rollback.
`--staged --in-place` copies already staged packages when Windows denies the directory rename. The
manifest records the source revision and whether the checkout was dirty; that describes the source
at staging time, not proven binary provenance. Re-vendor from a clean checkout when the build is
meant to be reproducible. Native binaries use Git LFS; `.uma` files stay outside Git.

`--refit` drops every fitted window, because a new Sipp may budget GPU memory differently; each model
fits its window again at its next load. Setup itself loads nothing.

Before merging a vendor PR, check that the manifest's `sourceRevision` is the Sipp commit you expect and that it pins the intended Warp revision (0.1.5 shipped
an SDK 27 build from before the M5 Metal fix) and that the darwin binary comes from the newest Xcode:

```bash
vtool -show-build vendor/sipp/sipp-server-darwin-arm64/native/sipp_node_metal.darwin-arm64.node | grep sdk
```

## Releasing

Users install one package, `@sipphq/lemon-pi`. A release publishes it together with one package per
platform, staged from this checkout without compiling anything:

| Package | Contents |
| --- | --- |
| `@sipphq/lemon-pi` | The Pi package: the extension, runtime and CLI as compiled JavaScript, and Sipp's router (`sipp/`); the repository's README is its README |
| `@sipphq/lemon-pi-<platform>` | One vendored native binary; npm installs only the one matching the machine, as an optional dependency of lemon-pi |

All of them take `version` from package.json. The repository package itself is `private` and is never
published. `vendor/sipp` keeps the layout the Sipp vendor PRs write; only the staged copies
are renamed.

```sh
npm run build && npm run release:stage   # .build/release/packages and tarballs, in publish order
npm run release:smoke                    # install them like Pi does and check this platform
```

To release:

1. Bump `version` in package.json.
2. Merge to `main` and wait for **CI** to pass.
3. Run the **Release lemon-pi** workflow (Actions → Release lemon-pi) with `dry_run` on. It stages the
   packages, runs `npm publish --dry-run`, and smoke-tests the install on Windows, Linux and macOS runners.
4. Run it again with `dry_run` off. It publishes the platform packages, then lemon-pi (skipping versions
   already on npm), tags `lemon-pi-v<version>` and creates a GitHub release.

One-time setup: add an **`NPM_TOKEN`** repository secret (Settings → Secrets and variables → Actions)
holding an npm automation or granular access token that can publish to the `@sipphq` scope. Git LFS
must be enabled for the repository; only the release workflow downloads the binaries.

The published package's postinstall downloads NVIDIA's CUDA 13 libraries when none is installed
(`src/runtime/cuda.ts`); the files come from the "Publish CUDA bundle" workflow.
