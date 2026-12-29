# Development

See the [README](../README.md) for using lemon-pi and [design](DESIGN.md) for how it works.

## Setup

Requires Node 22.19 or newer.

```sh
git lfs pull --include="vendor/sipp/**"
npm run setup -- --artifact /path/to/model.uma   # or: npm run setup, then /warp hub in Pi
npm run dev
```

`setup` installs locked dependencies and the vendored Sipp build, builds, registers this checkout as
a Pi package, and runs static checks. It loads no model. When `SIPP_SOURCE` names a Sipp source
checkout, interactive setup also offers to import its latest staged build from
`.build/artifacts/npm/` (default No; `--update-sipp` says yes).

`dev` opens stock Pi on this repository with its own agent folder, `.pi-warp/agent`. State and sessions
stay in the ignored `.pi-warp/`, apart from your normal Pi setup. The selected model loads in the
background when Pi opens, and stays loaded until quit, `/reload` or a switch to a non-Warp model.
LFS pointer errors mean the `git lfs pull` above did not run.

| Command | Purpose |
| --- | --- |
| `npm run dev -- [--model <id>] [--project <dir> [--continue]]` | Open Pi, optionally with a model or another working folder |
| `npm run dev -- --safe-mode` | Offline text chat: no tools, discovery, startup networking or telemetry |
| `npm run warp -- <command>` | Run `/warp` commands from the shell |
| `npm run doctor` | Read-only checks of the package, catalog, vendored build and Pi registration |
| `npm run typecheck`, `npm test` | Type check, and unit and stock-Pi tests (no GPU) |
| `npm run test:native` | GPU acceptance suites, under the watchdog |
| `npm run bench` | Throughput benchmark, under the watchdog |
| `npm run vendor:sipp` | Replace the vendored Sipp build |

Setup and `dev` add two development extensions to `.pi-warp/agent/settings.json`, pinned in
`scripts/dev-observability.json`: `pi-token-speed` (tok/s; `/tps` configures it) and a context
inspector.

The `/warp` commands also run as `lemon-pi` (`npm run warp` here). It targets `PI_CODING_AGENT_DIR`,
Pi's default agent folder or `--agent-dir <dir>`. Without a running Pi, "the selected model" is Pi's
startup model. Loading needs Pi, and shell downloads run in the foreground.

## Layout

```text
extensions/warp.ts      Pi entry point: reads the catalog, registers the provider and /warp
src/provider/           Pi side: provider, streaming, messages, catalog, commands, compaction
src/runtime/            Sipp side: coordinator, SippWarpRuntime, UMA reader, fitting, readiness
src/telemetry/          last-request metrics and opt-in traces
scripts/dev.mjs         npm run setup | dev | doctor
scripts/warp-cli.mjs    the lemon-pi shell command (shipped)
scripts/native.mjs      GPU acceptance suites
scripts/watchdog.mjs    RAM/VRAM/time guard for GPU runs
scripts/release-*.mjs   stage and smoke-test the npm packages
scripts/lib/            shared helpers (env, Pi RPC client, Sipp install)
scripts/eval/           evaluation tools:
  bench.mjs             throughput benchmark and Forge comparison
  tiny-tasks.mjs        seven tasks at a small context window, one table
  tiny-tasks/           the tasks' seed files
  browser-check.mjs     headless browser check of the game task
  session-diff.mjs      the first entry at which two Pi sessions differ
scripts/maintainer/     maintainer tools:
  vendor-sipp.mjs       replace vendor/sipp from the SIPP_SOURCE checkout
  pi-opening.mjs        write Pi's opening for a Forge baked prompt
workspace/              model sources for reference: forge.toml, .forge and kernels (not built here)
```

Pi loads `extensions/warp.ts` from source, so `dev` does not build. The scripts and the `lemon-pi`
command use the compiled `dist/`.

## GPU runs

`test:native`, `bench` and `tiny-tasks.mjs` run under `scripts/watchdog.mjs`; wrap other GPU runs in it too. It kills the process tree when free
RAM, free VRAM or wall time crosses a limit, and logs to `.pi-warp/watchdog/`:

```sh
node scripts/watchdog.mjs [--timeout 20m] [--min-free-ram 1.5GiB] [--min-free-vram 256MiB] -- <command...>
```

A load holds only metadata and two 4 MiB weight pieces in host memory (about 0.5 GiB for a 13 GiB
model), so a runaway crosses the RAM floor long before the machine stalls.

```sh
npm run test:native                                   # tools and repo suites, default model
npm run test:native -- --suite tools --model <id>
npm run test:native -- --suite cache --model <id>
npm run test:native -- --suite switch --artifact a.uma --artifact b.uma
npm run test:native -- --suite tools --catalog path/to/warp.json
```

| Suite | Checks |
| --- | --- |
| `tools` | Read, edit and readback, skill, thinking, abort and recovery, resume; at most six turns a scenario |
| `repo` | "Explain this repo." in three fresh processes, graded on inspection and grounded answers |
| `cache` | A request that extends the last one reads the whole last prompt from Warp's live state |
| `switch` | Load one model, switch to another and back, release |

Reports and sessions stay under `.pi-warp/` and contain conversation and file content.

## Small-window evaluation

```sh
node scripts/eval/tiny-tasks.mjs                  # seven tasks at the configured tiny window
node scripts/eval/tiny-tasks.mjs --window 24576   # a 24K window, for the 16K–32K behavior
node scripts/eval/session-diff.mjs <session A> <session B>
```

The tasks are a Python tool with tests, a bug in a module larger than the window, a three-file Node
command, a long Markdown guide, a one-file HTML game (checked in headless Chrome or Edge by
`scripts/eval/browser-check.mjs`), a Python spreadsheet engine with hidden tests, and a dense
multi-bug Python edit. The table shows, for each: finished, turns, checkpoints, reads, cache hit
rate, lost calls, minimum reply room, minutes, and whether its check passes; `report.json` in the
run folder holds every measure.

Judge a change across all tasks: a failure in one task is not a reason for a new mechanism. Decoding
is greedy and each task runs in the same folder with fixed file times, so runs repeat until a
command's output differs (a clock, a test duration). Compare runs with `session-diff.mjs`; otherwise
judge on whether the checks pass.

## Benchmark

`npm run bench` measures streaming and non-streaming decode with the configured model; registration
and load are reported apart. Options: `--contexts 4096,124928`, `--cases short|6k|14k|all`,
`--rounds`, `--warmup`, `--tokens`, `--pool-bytes auto`, `--forge <forge.exe>` with
`--forge-runner <runner.exe>` (check output and compare with Forge), and `--native <binding.node>`
(test a staged binding).

Baseline, 2026-09-23, RTX 3090, `qwen38-gsq-rco-iq3s-mtp-cuda.uma` (12.66 GB), 256 greedy tokens:

| Context | Prompt | Node stream tok/s | Native decode tok/s | Native TTFT |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 73 | 73.2 | 77.1 | ~0.1 s |
| 124,928 | 73 | 74.9 | 78.7 | 0.105 s |
| 124,928 | 6,074 | 21.9 (52.4 after first token) | 52.5 | 6.2-7.1 s |
| 124,928 | 14,074 | 8.1 (33.6 after first token) | 33.6 | 22.8-26.4 s |

## Traces

`WARP_TRACE_ID=<id>` (letters, digits, `_` or `-`) appends each Pi request, Warp request, runtime
event and result to `.pi-warp/traces/<id>.jsonl`. Traces contain conversation and file content. A
failed trace never affects the request; `/warp info` says why it stopped.

## Pi's opening as a baked prompt

Every Pi session with the stock prompt and tools starts with the same tokens: the tool block and the fixed sections of Pi's system
prompt (about 1,250 tokens for Qwen3.8). A Forge package can carry the state those tokens leave:

```sh
node scripts/maintainer/pi-opening.mjs <package>/serving/pi-opening.json [request.json]
```

The package declares `[serving.prefix] opening = "serving/pi-opening.json"`, and `forge bake` saves
the state. lemon-pi still sends the whole prompt; Warp skips the baked part when a request starts
with it. `/warp config details` shows the baked length. The optional `request.json` is a first turn
for checking the hit on the device. On an M4, Qwen3.8 reached its first token in about 6.5 s instead
of 25 s. The vendored runtime must include Warp's baked prompts and reasoning levels.

## Updating Sipp

```sh
npm run vendor:sipp
npm run setup -- --refit
```

`vendor:sipp` needs `SIPP_SOURCE` set to an already-built Sipp source checkout (build CUDA last:
`cargo xtask build node --backend cuda`). It runs Sipp's packaging script, merges the new packages
with the existing targets, validates them, and swaps them in with rollback. `--staged --in-place`
copies already staged packages when Windows denies the rename. The manifest records the source
revision and whether it was dirty; vendor from a clean checkout for a reproducible build. `--refit`
drops every fitted window, so those models fit again at their next load.

Before merging a vendor pull request, check that `sourceRevision` is the expected Sipp commit with
the intended Warp revision, and that the macOS binary comes from the newest Xcode:

```sh
vtool -show-build vendor/sipp/sipp-server-darwin-arm64/native/sipp_node_metal.darwin-arm64.node | grep sdk
```

## Releasing

A release publishes `@sipphq/lemon-pi` (the compiled extension, command and Sipp's router, with the
root README) and one `@sipphq/lemon-pi-<platform>` package per native binary, which npm installs
only on matching machines. All take the same release version; the repository package itself is never
published.

```sh
npm run build && npm run release:stage   # packages and tarballs under .build/release
npm run release:smoke                    # install them like Pi does, and check this platform
```

1. Merge to `main` and wait for CI. The workflow's `bump` input (`patch`, `minor` or `major`) raises
   the highest version on npm; a higher `version` in package.json is used instead.
2. Run the **Release lemon-pi** workflow with `dry_run` on. It stages, runs `npm publish --dry-run`,
   and smoke-tests on Windows, Linux and macOS.
3. Run it with `dry_run` off. It publishes the platform packages, then lemon-pi, tags
   `lemon-pi-v<version>` and creates a GitHub release.

The workflow needs an `NPM_TOKEN` secret that can publish to `@sipphq`, and Git LFS enabled for the
repository.
