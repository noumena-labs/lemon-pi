# Architecture

```text
Stock Pi (TUI, agent loop, prompts, conversation, tools)
  -> pi-warp provider (conversion, streaming, profiles, metrics)
  -> WarpRuntime boundary
  -> SippWarpRuntime (lazy UMA loading, text chat, cancellation, cleanup)
  -> repository-vendored Sipp Node / Windows CUDA binding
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
model-default thinking, without graded effort. Only switchable artifacts offer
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
complete packages into temporary repository-local staging, rewrites the platform
dependency to a relative file path, validates, and replaces the old vendor directory
with rollback on swap failure. The manifest records source revision/dirty status,
import time, versions and platform/backend. LFS handles
native binaries; model weights are never included.

npm installs copies using relative file dependencies. The installed copy keeps the
manifest of the import it came from; setup/dev compare it with the vendored manifest
and atomically replace the two owned packages when it differs, which covers
unchanged-version updates. Validation is completeness, matching versions and an
unmaterialized-LFS-pointer check. Nothing is hashed: it runs on every Pi start, and
the native library alone is over 150 MB. npm archives
include vendor files plus bundled Sipp dependencies; Pi peers remain unbundled.
Test-only code is excluded from package contents.

## UMA and configuration

Configuration is `extensions/warp.json` under Pi's agent directory, the convention Pi's own
extensions follow; Pi has no per-extension settings. The version-2 catalog holds separate
artifact paths, context and output limits, and fitted build identities for each model.
Legacy single-artifact files remain readable and migrate on the first explicit save.
The metadata reader validates the UMA header/schema, bounded table
and metadata ranges, non-overlap, required fields and BLAKE3 section digests. It reads
manifest, target and model_interface, never the weight arena. Pi's readable model ID comes
from the UMA family; a build suffix distinguishes collisions. Revision and build hashes
remain internal identities. A coordinator serializes requests, endpoint release, and GPU
fitting so one artifact is resident at a time. CUDA is required.

A Warp session is allocated in full for its window, so no window is derived at startup.
Setup takes the weight arena's length from the artifact's table plus vramFraction (0.75 by
default) of what it leaves of the GPU's total memory, which Sipp reports in
`backendObservabilityJson`, as `warp.device_memory_bytes`, registers the artifact with no
`n_ctx`, and reads the window Warp chose from `prepareChat`. Warp sizes a session without
allocating it, so only the weights are loaded to ask. At run time the saved window is stated
as `n_ctx`, which Warp serves or refuses at load; it is never shrunk. A missing window or a different artifact build is a configuration
error. Output defaults to min(16384, max(1, floor(context / 4))): a
response that reasons and then writes a file in one tool call needs thousands of tokens, and
Warp allocates nothing for them.

Registration/readiness do not initialize the native library or model. The first
Pi prompt verifies installed provenance, pins the CUDA loader, registers the UMA
and supplies the same context to Sipp as Pi. Loading and device errors propagate
as stream errors. No fallback runtime or model download is used.

## Developer environment

Small Node scripts bootstrap missing locked dependencies before TypeScript is
needed. `.pi-warp/` stores the descriptor, dedicated Pi configuration, sessions,
and persistent playground. Setup creates starter files exclusively when absent.
Package registration uses Pi settings, and discovery is checked using an isolated
copy of those settings. Dev inherits terminal I/O, uses normal online startup and
resource discovery, selects Warp/model explicitly, and supports project selection/resume.
Safe mode disables tools, discovery and startup networking, loads only the provider,
and disables telemetry. Diagnostic probes remain offline independently of dev mode.

The private demo package has separate settings/sessions and deterministic fixture
inference. It executes stock Pi read/edit tools and is never selected automatically.
Doctor's RPC probe does not send an inference prompt or mutate persistent state.

## Profiles and metrics

Profile matching is pure and compatibility-only: every request executes generic
Warp. Metrics retain only current/last request timing, identity, profile match and
available counts, with no prompt/output telemetry. Unknown counts remain absent
internally and use Pi-required numeric zero defaults at the boundary. Native chat
readiness and future structured tool readiness are distinct.
