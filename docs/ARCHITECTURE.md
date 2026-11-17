# Architecture

```text
Stock Pi (TUI, agent loop, prompts, conversation, tools)
  -> pi-warp provider (conversion, streaming, compaction policy, metrics)
  -> WarpRuntimeCoordinator (one resident model; serializes generation, release and fitting)
  -> SippWarpRuntime (lazy UMA loading, chat with tools and reasoning, cancellation, cleanup)
  -> repository-vendored Sipp Node / Windows CUDA or macOS Metal binding
  -> Warp engine / local UMA
```

## Ownership and capabilities

Pi owns system-prompt assembly, conversation storage and terminal behavior.
Sipp/Warp owns tokenization, chat templates, loading and inference. pi-warp neither
assembles model templates nor parses text as tool calls. Sipp renders tools and
call history through the artifact's own chat template — Warp's renderer, never
llama.cpp — and returns completed calls with ids, reasoning and answer text
separately; results go back naming the call they answer. Tool and thinking
capabilities are read from the formats sealed in the artifact's
`model_interface.serving` record — the family its package declared — so an
artifact without a tool-call family reports none and Pi's tool definitions are
refused. Thinking output support and switchability are distinct. Pi high means
model-default thinking; Pi's lower levels are offered only where the artifact's
template declares a level of that name (`thinking.efforts`), sent as the request's
`reasoningEffort`, and Pi's thinking budgets are otherwise ignored.
History is normalized as Pi's own providers do: images become Pi's omission
placeholder, another model's reasoning becomes text, opaque signatures are dropped,
and aborted or failed turns are left out. Only switchable artifacts offer
off; non-switchable artifacts omit the Sipp reasoning override entirely.
Successful tool results preserve text exactly; failures prepend
`[Tool execution failed]` and a newline because the Node contract lacks an error flag.
Completed calls are validated as a group before being emitted. Unknown stream
kinds and unsupported required/named tool policies fail explicitly.
Optional `--safe-mode` disables tools.

The extension registers a complete provider with ambient empty auth and zero
inference costs. Pi types remain in provider code; Sipp types remain in the runtime
adapter. One request runs at a time. Partial messages follow Pi's event protocol
and finish with exactly one terminal event. Abort closes Pi's stream immediately,
forwards cancellation, suppresses late deltas and retains the native concurrency
lease until cleanup settles. A following prompt can wait up to five seconds for
that cleanup; overlapping active requests still fail. Session shutdown cancels
and removes the native endpoint. Loaded resources are reused between requests.

## Repository-vendored runtime

`vendor:sipp` invokes the upstream staging script, never a compiler. It copies
complete packages into temporary repository-local staging, rewrites platform
dependencies to relative file paths, validates, and replaces the old vendor directory
with rollback on swap failure. The manifest records source revision/dirty status,
import time, versions and targets. LFS handles
native binaries; model weights are never included.

npm installs copies using relative file dependencies. The installed copy keeps the
manifest of the import it came from; setup/dev compare it with the vendored manifest
and atomically replace the owned packages when it differs, which covers
unchanged-version updates. Validation is completeness, matching versions and an
unmaterialized-LFS-pointer check. Nothing is hashed: it runs on every Pi start, and
the native library alone is over 150 MB. npm archives
include vendor files plus bundled Sipp dependencies; Pi peers remain unbundled.
Test-only code is excluded from package contents.

## UMA and configuration

Configuration is `extensions/warp.json` under Pi's agent directory, the convention Pi's own
extensions follow; Pi has no per-extension settings. The version-2 catalog holds separate
artifact paths and context windows for each model; it accepts version 2 only.
The metadata reader validates the UMA header/schema, bounded table
and metadata ranges, non-overlap, required fields and BLAKE3 section digests. It reads
manifest, target, model_interface and execution_space (for tuning domains), never the weight arena. Pi's readable model ID comes
from the UMA family; a build suffix distinguishes collisions. Revision and build hashes
remain internal identities. A coordinator serializes requests, endpoint release, and GPU
fitting so one artifact is resident at a time. CUDA is required.

A Warp session is allocated in full for its window, so no window is derived at startup. A
model is set up without one, and its first load fits it: the weight arena's length from the
artifact's table plus vramFraction (0.75 by default) of what it leaves of the GPU's total memory,
capped at the free memory less the GPU reserve (`gpu-reserve`; by default 1 GiB on an evictable
WDDM card, where Sipp's own `warpDeviceBudget` would keep a sixth, and Sipp's budget elsewhere),
goes to Sipp as `warp.device_memory_bytes` with no `n_ctx`, and the window Warp chose is read from
`prepareChat`. The coordinator re-keys the resident model to that window and the catalog saves it,
so saving does not reload. Fitting and loading build their Sipp runtime
options with one function, `warpRuntimeConfig` in `src/runtime/sipp.ts`, including the entry's
UMA tuning (`warp.tuning`), which Warp fits the window with; tuning is part of the load key. A later load states the window
and the same reserve-capped budget (or leaves the budget to Sipp when Warp keeps no reserve of its
own): what the window leaves goes to longer prefill submissions.
`config tune` measures decode windows in the same maintenance slot fitting uses, one load per
candidate, and saves results per UMA build and GPU under `~/.sipp/tuning`.
The prefix-state pool is off (`warp.kv_cache_bytes: 0`): at 124,928 positions on a 24 GiB card
Sipp's automatic pool cut short-prompt decode from ~75 to 15-40 tok/s, and live continuation
reuses the resident prefix without it. Warp sizes a session without
allocating it, so only the weights are loaded to ask. At run time the saved window is stated
as `n_ctx`, which Warp serves or refuses at load; it is never shrunk. A missing window or a different artifact build is a configuration
error. Output defaults to min(16384, max(1, floor(context / 4))): a
response that reasons and then writes a file in one tool call needs thousands of tokens, and
Warp allocates nothing for them.

Registration/readiness do not initialize the native library or model. The first
Pi prompt verifies installed provenance, pins the CUDA loader, registers the UMA
and supplies the same context to Sipp as Pi. Loading and device errors propagate
as stream errors. No fallback runtime or model download is used.

## Sipp API in use

- `new SippClient()`, `client.models.add([umaPath])`, `Endpoint.local(model, { runtime })` and
  `client.add(id, endpoint)`; `client.remove(id)` releases the endpoint.
- `client.chat({ messages, tools, reasoning }, { endpoint, maxTokens, temperature, emitTokens: true })`: the input
  is what the template renders, the options how the run goes. `client.prepareChat` takes the same arguments;
  each turn measures its input with it and runs with the room the window leaves as `maxTokens`.
  `run.tokens` yields `text`/`thinking` batches; `run.response` carries final text, thinking,
  `toolCalls`, `finishReason` (`stop`, `length`, `tool_use`), usage and `localStats`.
- `run.cancel('caller_cancelled')` cancels. `getActiveBackend()` verifies CUDA after pinning
  `SIPP_NODE_BACKEND=cuda`; inherited native-path overrides are cleared before loading.
- Sipp routes `SourceFormat::Uma` to the Warp engine. Warp decodes greedily and refuses sampling
  overrides, stop strings, grammars and media rather than ignoring them.

## Developer environment

Small Node scripts bootstrap missing locked dependencies before TypeScript is needed.
`.pi-warp/` stores the dedicated Pi agent directory (settings, catalog, sessions) and development
reports. Package registration uses Pi settings; doctor checks discovery using an isolated copy of
them and sends no inference prompt. Dev inherits terminal I/O, uses normal online startup and
resource discovery, and supports project selection and resume. Safe mode disables tools, discovery
and startup networking, loads only the provider, and disables telemetry.

## Metrics

Metrics keep only the current and last request's timing, identity and counts, with no prompt or
output content. Unknown counts stay absent internally and become Pi's required numeric zeros at the
boundary.
