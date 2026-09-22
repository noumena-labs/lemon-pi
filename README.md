# Warp for Pi

Run Pi's normal terminal UI with versioned context-recovery changes and a repository-vendored Windows CUDA runtime.
Node >=22.19.0, Windows x64, and a CUDA-capable NVIDIA GPU are required for native inference.

## Start here

```sh
git lfs pull --include="vendor/sipp/**"
npm run setup -- --artifact "D:\models\model.uma"
npm run dev
```

Interactive `npm run setup` first asks whether to import the latest staged Sipp
packages from `../Sipp-Internal/.build/artifacts/npm/`. It then displays the current
UMA path and asks `Replace the configured UMA? [y/N]`. Yes requests a new local
path; No preserves the descriptor and its advanced overrides. Model files are not
overwritten. A replacement is validated before saving; new artifacts use metadata
defaults rather than inheriting the old model's overrides.

Both confirmations default to No. Without a terminal setup preserves existing
choices; use explicit flags for automation:

```sh
npm run setup -- --update-sipp --artifact "D:\models\new-model.uma"
```

`--artifact` selects a replacement without a second UMA confirmation.
`--update-sipp` imports complete staged wrapper/CUDA packages, validates them before
replacement, updates the relative lockfile, and refreshes installed copies. Missing
or incomplete staged packages stop setup without replacing the current vendored
build. Setup does not compile Sipp or rerun its packaging script; a checkout without
the sibling build can simply answer No. Model identity, display
family, backend and maximum context come from bounded, digest-checked UMA metadata.
No Sipp checkout, global Pi install, model download, login or API key is needed.
Pi preserves its own system-prompt assembly and conversation handling.

Setup installs locked dependencies and verified local Sipp copies, registers this
checkout as a Pi Package, and creates a persistent playground. State, configuration
and sessions live under ignored `.pi-warp/`. Repeated setup preserves developer
edits and sessions. Your normal Pi configuration is unchanged.

Native `dev` opens this repository by default; `demo` opens the playground.
Setup migrates the exact old generated playground default to the repository root;
launch also resolves that legacy setting. Saved custom projects and explicit
`--project` overrides are preserved. `--continue` resumes sessions for the selected
project. Resume older playground conversations with
`npm run dev -- --project .pi-warp/playground --continue`.

`dev` defaults to normal online Pi startup with tools, skills, extensions, project
context, themes and prompt templates enabled, subject to Pi's normal trust/settings.
It still uses the dedicated `.pi-warp/agent` environment; it does not copy your
personal Pi packages or settings. Telemetry follows Pi and inherited preferences.

Development observability is defined in `scripts/dev-observability.json`: a pinned
revision of [pi-turn-metrics](https://github.com/leon-zym/pi-turn-metrics) and
[pi-context-inspector](https://github.com/yuriteixeira/pi-context-inspector) 1.1.1.
Setup and normal `npm run dev` synchronize these entries into `.pi-warp/agent/settings.json`,
preserving unrelated packages and personal settings. Pi downloads missing packages on
the first normal launch, which requires network access; later launches reuse them.
The footer shows TTFT, tok/s and model/tool timings after completed responses;
`/context` inspects prompts, tools and messages. Thinking is visible by default
(Ctrl+T toggles it); an existing visibility preference is preserved.
These are development tools, not Warp provider dependencies. The demo and safe mode
do not load them. Downloads, model paths, credentials and sessions remain gitignored.
Change the shared manifest to update the team defaults; for an already-installed Git
extension, use Pi's `update --extensions` with `PI_CODING_AGENT_DIR` set to the absolute
`.pi-warp/agent` path to reconcile its checkout to a changed revision.

**Tools and reasoning come from the artifact.** When a UMA is baked, Forge reads
the chat-template family its package declares (`[model] chat` in `forge.toml`,
verified against the template) and seals the tool-call and reasoning formats in
the artifact; Warp renders the conversation and reads the model's output by them.
Pi then offers tools, runs the calls, and shows reasoning separately when emitted.
Thinking uses Pi's `high` label for model-default behavior, not graded effort.
Only artifacts declaring `thinking.switchable: true` also offer off. The rebuilt
LFM F16 artifact cannot disable thinking and has not emitted separate thinking in
our hardware acceptance task. An artifact that declares no tool-call family — including
any baked before families were declared — refuses Pi's tool definitions
explicitly, even for a greeting; rebake it, or use safe mode for text chat.

| Command | Purpose |
| --- | --- |
| `npm run dev` | Open stock Pi with the artifact-selected Warp model |
| `npm run dev -- --safe-mode` | Offline text chat; disable tools and resource discovery except the provider |
| `npm run dev -- --project "D:\path\to\project"` | Use another working directory |
| `npm run dev -- --continue` | Resume the latest session for that project |
| `npm run doctor` | Read-only package, metadata, completeness and discovery checks |
| `npm run demo` | Explicit scripted runtime with real Pi tools; separate sessions |
| `npm run test:e2e` | Deterministic stock-Pi loading and tool-flow tests |
| `npm run test:native` | Opt-in real CUDA read/edit/skill/thinking/cancellation acceptance |
| `npm run test:native:repo` | Opt-in unchanged repository prompts, three fresh trials each, with request traces |
| `npm run vendor:sipp` | Maintainer operation: replace vendored runtime from local build |

`dev` checks installed contents against the vendored manifest and refreshes stale
copies even if package versions did not change. It never imports from a sibling
checkout automatically. Static readiness does not prove a GPU can execute the
artifact: Pi loads it once on its first prompt and surfaces native failures.
`/warp` reports readiness, limitations and current/last-request metrics.

## Manual walkthrough

Native `dev -- --safe-mode`: ask a short question, ask a follow-up, request a long response,
press Esc to interrupt, then ask another question. Exit and resume with
`npm run dev -- --safe-mode --continue`. An immediately submitted prompt waits up to five
seconds for cancellation cleanup; no native requests overlap.

For the tool walkthrough, run `npm run dev -- --project .pi-warp/playground` with a tool-capable artifact, or
`npm run demo` for deterministic inference:

1. Say hello.
2. Read message.txt and report its contents.
3. Edit greeting.js: change Hello to Hi.
4. Read greeting.js to inspect the edit.
5. Write a long response; interrupt with Esc, then say hello again.
6. Exit and resume using the same command with `-- --continue`.

The demo is scripted, runs no model, and is never selected by `dev`.

In normal repository-root `npm run dev`, try: “Summarize this repository and tell me
how to run its checks.” This is a native acceptance gate. The current LFM artifact
fails it despite receiving the tools and system instructions.

Safe mode also suppresses project context, other extensions, skills, themes and
prompt templates, and disables startup telemetry. It is a diagnostic startup
mode, not a security sandbox or an OS-level network firewall. It preserves sessions
and configuration; use a fresh session if prior history contains tool results.

## Configuration

Context boundaries and checkpoints are managed by stock Pi. The model advertises the
context Sipp allocates, every response reports exact token usage, and a request that does
not fit fails with a `context_length_exceeded` error that Pi answers by compacting and
retrying. The loaded model stays resident through that error and through Esc.

Warp uses a bounded summary policy through Pi's compaction hook. If a summary still fails
after its bounded retry, generation pauses with history preserved. Use `/compact` to recover
or start a new session; further tool reads cannot continue filling the failed context.

Pi's compaction defaults (`reserveTokens: 16384`, `keepRecentTokens: 20000`) assume a very
large window. For a local window set them in Pi's `settings.json`; `npm run setup` prints
the values for the configured artifact and applies them to the development agent.
For a 131,072-token window with the default 16,384-token output limit:

```json
{ "compaction": { "enabled": true, "reserveTokens": 20480, "keepRecentTokens": 32768 } }
```

The rule is `reserveTokens = max(context / 8, maxTokens + 4096)` and `keepRecentTokens = context / 4`.
See [context management](docs/CONTEXT_RECOVERY.md).

### Context window and GPU memory

Warp allocates a session in full for its context window, so the window is fitted to the
GPU rather than assumed. `npm run setup` gives Warp a budget of the weights, which are
always resident, plus a share of the GPU memory they leave, loads the artifact without
stating a window, and saves the window Warp serves: the largest whose session fits that
budget beside the weights. The share is of what the weights leave rather than of the whole
card, so it scales with the model: a large model is not squeezed into a fixed fraction of
the GPU, and a small one does not claim most of it.

```sh
npm run setup -- --artifact "D:\models\model.uma"   # weights + 75% of the memory they leave
npm run setup -- --vram 0.5                          # weights + half of what they leave instead
npm run setup -- --context 32768                     # or state the window outright
```

```text
NVIDIA GeForce RTX 3090: 24.00 GiB; Warp may use the 8.00 GiB of weights + 75% of the 16.00 GiB they leave = 20.00 GiB
Largest context window that fits: 131072 tokens
```

Pi has no per-extension settings, so the configuration follows Pi's convention for
extensions: `extensions/warp.json` under the agent directory (`~/.pi/agent`, or
`.pi-warp/agent` under `npm run dev`). `/warp` prints its path.

```json
{ "artifactPath": "D:/models/model.uma", "vramFraction": 0.75, "contextWindow": 131072 }
```

`contextWindow` is required and may be edited by hand, up to the artifact maximum;
`vramFraction` marks a fitted window, which every later `npm run setup` refits.
Run setup again after changing the artifact or the GPU: the file records the artifact
build the window was fitted for, and Pi reports a configuration error when it differs.
`maxTokens` is the most one response may generate, reasoning and tool calls included, and
defaults to `min(16384, max(1, floor(context / 4)))`. Pi reports "Response was truncated
before completion" when a response reaches it, and pi-warp then tells the model it was cut
off and gives it another turn, up to three times in a row. Raise the limit in this file, up
to the window, if responses are routinely cut off.
Warp allocates nothing for output, so a higher limit costs no GPU memory, only room the
input may not use. Relative artifact paths
resolve against the file's directory. URL/UNC sources are rejected.

## Updating Sipp

With the already-built sibling `../Sipp-Internal` available:

```sh
npm run vendor:sipp
npm run setup
```

This invokes Sipp's existing Node packaging script, copies the complete staged
wrapper and Windows CUDA package, rewrites its platform dependency to a relative
local path, checks completeness, and swaps in the validated replacement. It does
not compile Sipp, alter its source, commit, or push. The manifest records the source
revision, dirty status, import time and versions. Dirty status describes the
source checkout at staging time, not independently proven binary build provenance.

Native binaries under `vendor/sipp/` use Git LFS; wrapper and metadata use normal
Git. Commit those files together in your own workflow. Model `.uma` files remain
outside Git. If checkout contains LFS pointers, run the exact `git lfs pull`
command above. Both Sipp dependencies use relative `file:` paths and installed
copies, with no released Sipp fallback. Distributable npm archives include vendor
files and bundled Sipp copies so npm does not reinterpret local dependencies as
consumer-directory paths. Pi packages remain unbundled peers.

## Verification status

- [x] Artifact-only setup and metadata/default validation
- [x] Stock Pi package discovery and model selection
- [x] Deterministic read/edit tool loops and cancellation coverage
- [x] Real Windows CUDA text streaming and a second conversational turn
- [x] Real mid-stream interruption, immediate next prompt, clean process exit
- [x] Structured tools and reasoning through the vendored Sipp build (fake native module)
- [x] Native read, edit, readback and skill tool loops through Pi on LFM F16 CUDA
- [ ] Unchanged repository questions autonomously inspect files and answer correctly
- [ ] Native separated thinking output (declared, but not observed)
- [ ] Qwen3.8-27B hardware acceptance

Native checks used LFM2.5-230M F16 on an RTX 3090. Multi-step instruction following
remains imperfect; explicit edit-readback follow-up passed. These checks establish transport and lifecycle,
not model quality. See [native acceptance](docs/NATIVE_ACCEPTANCE.md).
Unknown internal usage stays unknown; Pi's required numeric fields use zero when
unavailable. Matching profiles still execute generic Warp; no specialization or
benchmark result is claimed.

`test:native` uses the configured artifact and production package, normal online Pi
startup, disposable fixtures, and isolated persistent sessions. Reports and fixture
sessions are retained under ignored `.pi-warp/native-acceptance/`. Scenarios have
60-second RPC/event timeouts and a six-turn bound; failures are never automatically
retried. Missing thinking output is recorded as unverified and exits nonzero.
The acceptance project is disposable but this runner is not an OS sandbox.

`test:native` also runs the repository-question gate. Its reports and disposable
projects live under `.pi-warp/repository-acceptance/`; opt-in request traces live
under `.pi-warp/traces/`. These contain conversation and source-file content.
Normal launches do not log prompt content. Failed attempts remain available;
explicit-read controls do not count as passing the repository-question gate.

```sh
npm run typecheck
npm test
npm run build
```

See [architecture](docs/ARCHITECTURE.md), [upstream notes](docs/UPSTREAM_NOTES.md),
and [application profiles](docs/APPLICATION_PROFILES.md).
