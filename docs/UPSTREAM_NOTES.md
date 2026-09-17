# Upstream baseline and vendored contract

Inspected 2026-09-15. Pi 0.85.1 is the installed development baseline; adjacent Pi
revision: `ceea48f5d5d12fd7915dfefba2835ccd55f23bb9`.

Sipp build snapshot: see `vendor/sipp/manifest.json` for the authoritative source
revision, dirty status, package versions, platform and every copied file hash.
The initial snapshot is revision `8fba10b4d6b5e721fb145bf97534c0dcbd5b8d59`,
dirty checkout, wrapper/platform version 0.1.0. Staging-time source state does not
prove the pre-existing native binary was compiled from precisely those bytes.

## Native API verified from copied declarations and source

- `new SippClient()`; `client.models.add([localUmaPath])`.
- `Endpoint.local(model, { runtime: { context: { n_ctx } } })`.
- `client.add(id, endpoint)`, followed by `client.chat({ endpoint, messages,
  options: { maxTokens, temperature }, emitTokens: true })`.
- `run.tokens` yields text batches; `run.response` supplies final text,
  `finishReason` and optional usage. Stop/length map directly; other outcomes fail.
- `run.cancel('caller_cancelled')` and `client.remove(id)` provide cancellation
  and endpoint cleanup. There is no invented `client.close()` call.
- `getActiveBackend()` verifies CUDA after pinning `SIPP_NODE_BACKEND=cuda`.
  Inherited native-path overrides are cleared before loading the verified package.

Sipp `crates/sipp/src/client/client.rs` routes `SourceFormat::Uma` to `WarpEngine`.
The Node CUDA feature includes Warp. This source routing, UMA-only metadata
validation, backend selection and hardware execution support the Warp/CUDA claim;
CUDA alone would not distinguish Warp from another Sipp engine.

`SippChatRequest` carries `tools` and `reasoning`; `ChatMessage` carries `thinking`,
`toolCalls` with ids, and a `tool` role with `toolCallId`/`toolName` for results;
`SippTextResponse` returns `toolCalls`, `thinking` and `finishReason: 'tool_use'`;
token batches carry `kind`. Each engine owns its chat: Warp renders a UMA
conversation and reads its output by the formats Forge sealed from the checkpoint's
template at bake; llama.cpp does the same for a GGUF. Optional `--safe-mode` uses
`--no-tools` for native chat. Vision remains unsupported.

## UMA contract

The inspected `vendor/Sipp-WarpEngine/runtime/contract/uma/src/lib.rs` defines
magic `UMA!`, schema 1, a 64-byte header, little-endian u64 table offset/length,
and JSON section rows with kind, codec, offset, len and BLAKE3 digest.

pi-warp bounds the table/metadata reads to 32 MiB each, validates ranges and
non-overlap, and checks digests for manifest, target and model_interface. It reads
model_revision_id, model_family_id, artifact_build_id, target.backend and
generation.max_context. It never reads or hashes the weight arena during setup.
The runtime remains responsible for full executable artifact validation.

## Pi integration

A complete provider owns getModels/stream/streamSimple. Pi 0.85.1 accepts empty
ambient auth; no placeholder API key is necessary. Stock Pi owns prompts, history,
TUI and tools. Shared mutable partial messages receive one terminal result.
Shutdown calls runtime disposal. Pi dependencies remain unbundled peers.

The old manual-link and permanent-blocker workflow is superseded by the vendored
tool-capable adapter. On 2026-09-17 the current build at source revision
`0c2a9282e535ec86f5d0d428b16cdda6b0a61fd8` (dirty, version 0.1.0) completed real
Pi read/edit/skill tool loops with the rebuilt LFM F16 CUDA artifact.
Native separated thinking remains unobserved. The artifact has thinking markers
but `switchable: false`; do not interpret Pi high as a graded effort setting.
