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
dependency to a relative file path, hashes every file, validates, and replaces the
old vendor directory with rollback on swap failure. The manifest records source
revision/dirty status, versions, platform/backend and SHA-256 hashes. LFS handles
native binaries; model weights are never included.

npm installs copies using relative file dependencies. Setup/dev additionally
compare each installed file with the manifest and atomically replace the two owned
packages when stale, including unchanged-version updates. Doctor verifies the same
checksums without mutation and detects unmaterialized LFS pointers. npm archives
include vendor files plus bundled Sipp dependencies; Pi peers remain unbundled.
Test-only code is excluded from package contents.

## UMA and configuration

Setup persists only artifactPath and optional explicit contextWindow/maxTokens.
The metadata reader validates the UMA header/schema, bounded table and metadata
ranges, non-overlap, required fields and BLAKE3 section digests. It reads manifest,
target and model_interface, never the weight arena. The artifact model revision is
Pi's model ID and the family is its display name. CUDA is required. Effective
context defaults to the artifact maximum; output defaults to min(2048, max(1,
floor(context / 4))). Validated overrides cannot exceed artifact limits.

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
