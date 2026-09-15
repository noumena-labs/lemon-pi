# Windows CUDA native acceptance gate

Status: BLOCKED by the separate Sipp Node package contract. No native result is
claimed. Adapter tests and stock-Pi loading do not satisfy this gate.

1. In Sipp-Internal, supply and stage the compatible `@sipphq/sipp-server` wrapper
   and Windows CUDA backend dependencies. Build/package operations belong there.
2. Inspect its exports and TypeScript declarations. Record exact loading,
   structured chat/tool, streaming, finish, cancellation and disposal APIs in
   UPSTREAM_NOTES. Confirm it runs Warp, not merely a CUDA-enabled GGUF backend.
3. Replace the blocked SippWarpRuntime with a mapping from those verified APIs to
   the existing internal interface. Add boundary tests for the actual package.
   Do not add dynamic guessed method probing or raw model-output parsing.
4. Manually link the staged wrapper and dependencies into pi-warp. Verify the
   loaded package path/version and reported engine/backend identity.
5. Obtain a ready Qwen3.8 CUDA artifact and its supported context/output limits.
   Configure an explicit descriptor. Validate identity/limits, local path existence,
   and CUDA availability before generating; fail on any mismatch.
6. In stock Pi with `--offline`, explicitly select `warp/qwen38-27b-ud`. Generate
   text, then ask it to read a harmless fixture using only the `read` tool. Verify
   a real model-generated call, Pi execution, tool-result replay and follow-up text.
7. Interrupt generation, including while loading if supported. Confirm native
   cancellation, clean stream termination, subsequent generation and shutdown.
8. Record exact package/artifact versions, hardware, commands, observed outcomes,
   and remaining limits. Only then check native README acceptance boxes.

No model download, Sipp source change, or native build is performed by this repo.
