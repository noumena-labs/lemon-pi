# Architecture

```text
                    Stock Pi
               agent loop / tools / TUI
                        |
                 @sipphq/pi-warp
                        |
              +---------+----------+
              |                    |
         Pi Provider        Profile Resolver
              |                    |
              +---------+----------+
                        |
                   WarpRuntime
                        |
                  SippWarpRuntime
              (currently fails closed)
                        |
           @sipphq/sipp-server [prerequisite]
                        |
                  Warp → local model
```

## Ownership

Pi owns the agent loop, system prompt assembly, conversation, tools and TUI.
pi-warp owns model registration, representation conversion, streaming protocol,
profile compatibility checks and local metrics. Sipp/Warp owns loading,
tokenization/chat templating, tool parsing, inference, kernels, graphs and devices.

`extensions/warp.ts` registers a complete Pi provider and lifecycle handlers.
`createWarpProvider` also accepts an explicit internal runtime, allowing tests
to exercise real Pi types without importing native bindings. There is no
production configuration switch for fake inference.

## Request and response contract

Conversion preserves ordered messages and structured tools. The internal runtime
uses JSON-schema objects but imports no Pi types. `generate` receives the entire
request, an AbortSignal and an event callback. Its resolved result is authoritative
for stop reason and usage; rejection is authoritative for runtime failure.

Events contain text/thinking deltas, incremental tool lifecycles, or complete
tool calls. Stream state assigns Pi content indices, assembles JSON, strictly
parses final arguments and emits one terminal event. Incomplete calls or missing
finish reasons fail. This is an internal contract, not a claimed Sipp API.

The provider permits one active generation per instance. Abort closes the Pi
stream promptly and signals native work. Late callbacks are ignored. A native
operation that ignores cancellation keeps its concurrency lease until it settles;
new work cannot overlap it. Shutdown aborts active generation and disposes once.

The future Sipp adapter must load lazily and reuse session resources; it must
forward cancellation through the actual native handle, verify Warp/CUDA identity,
and dispose resources using the verified upstream API. Today it allocates no
native resources and always returns the documented blocker.

## Model configuration and availability

The extension reads one user-owned descriptor before registration. No configured
limits means no model registration. Limits in the descriptor are explicit user
inputs, not confirmed runtime metadata. Registration is not proof of native
readiness; `/warp` states the unavailable status.

Pi requires an auth strategy even for local runtimes. Empty resolved auth is
sufficient on Pi 0.85.1, as tested through its model registry. No dummy key or
HTTP endpoint is needed. Inference cost remains zero independent of model overrides.

## Profiles and observability

Profile resolution is pure and accepts explicitly supplied manifests. There is
no automatic directory scan. Matching reports compatibility only; every request
uses generic execution. Metrics retain only the current and last generation and
never include prompts, outputs, or network transmission. `firstTextMs` measures
the first visible text delta, not an inferred tokenizer event.
