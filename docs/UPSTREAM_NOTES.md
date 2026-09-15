# Upstream baseline

Inspected 2026-09-15 before implementation. npm reports both Pi packages at
0.85.1, matching the adjacent source checkout.

- Pi revision: `ceea48f5d5d12fd7915dfefba2835ccd55f23bb9`.
- Sipp-Internal revision: `8fba10b4d6b5e721fb145bf97534c0dcbd5b8d59`.
- Pi sources: `packages/coding-agent/docs/{custom-provider,packages,extensions}.md`,
  `packages/ai/src/{models,types}.ts`, auth types and event-stream utilities;
  `api/mistral-conversations.ts` and the custom-provider-anthropic example.
- Native registration: `pi.registerProvider(createProvider(...))`; complete
  provider owns `getModels`, `stream`, `streamSimple`, and ambient auth.
- `createAssistantMessageEventStream` uses shared mutable partial messages,
  indexed text/thinking/tool blocks, and exactly one `done` or `error` terminal.
  Assistant messages begin with `stopReason: pending`.
- Pi core dependencies are unbundled peers. TypeScript extension manifests are
  supported. Node minimum is 22.19.0. Session resources must be released through
  `session_shutdown`.

## Sipp inspection and blocking prerequisite

`lib/node/index.d.ts`, `router.d.ts`, `router.js`, the staging script, and native
bindings were inspected. No compatible linked package exists in pi-warp.

The source manifest currently names `@noumena-labs/sipp-server` 0.1.0, while its
README names the public package `@sipphq/sipp-server`. The staging script supports
`SIPP_NODE_PACKAGE_NAME` and stages platform packages separately.

Existing APIs are `new SippClient`, `client.models.add`, `Endpoint.local`,
`client.add`, `client.chat/query`, `SippTextRun.tokens`/async iteration,
`run.response`, and `run.cancel('caller_cancelled')`. Responses expose optional
input/output/total token counts. `ChatMessage` only has `role` and `content`;
there is no structured tool-call request/response contract. Native backend
selection is CPU/CUDA/Metal/Vulkan; that is not proof of Warp execution.

The inspected Node API has no explicit Warp artifact loading or Warp identity
contract. It must not be relabeled as Warp. The production runtime therefore
fails closed with an actionable prerequisite error. It does not call invented
methods, use a fake runtime, or run the existing GGUF path instead.

The separately supplied package must expose verified Warp/CUDA identity, local
artifact loading, model limits/capabilities, structured chat/tools/results,
streaming and final status, cancellation, and disposal. Its exact exported API
must be inspected before replacing the blocked adapter. Raw text parsing or
custom Qwen prompt templating in pi-warp is not a substitute.

Vendored workspace `qwen38-ud` identifies `qwen38-27b-ud`, architecture `qwen35`,
and CUDA/WebGPU targets. No context/output limit or ready CUDA artifact was
verified. These limits must be supplied explicitly; no defaults are invented.

## Verified implementation checks

The installed Pi 0.85.1 model registry accepts `{ auth: {} }` for this provider;
no placeholder API key is necessary. Offline CLI loading lists the configured
fixture model. A test also uses Pi's own Agent and createReadTool to read a real
temporary file, feed its tool result into the next runtime request, and finish
the turn. Only inference in that test is deterministic/fake.
