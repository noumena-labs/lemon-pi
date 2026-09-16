# Native acceptance

Verified on 2026-09-15 with Windows x64, NVIDIA RTX 3090 (24 GiB), Pi 0.85.1,
and the build identified by `vendor/sipp/manifest.json`.

Artifact: LFM2.5-230M Q4KM CUDA, outside Git.
Model revision: `e4754bf83b0eca409cd3fdb4c59da65d53733486a99bb260ac9546b14a33a5fa`.
Artifact build: `84dc15d4c80e1a2e78ebabd1b5b6bfc366f464765e5c9b6123226b865d3bf012`.
Artifact maximum context 128000; effective context 8192; max output 2048.

## Observed

- Artifact-only setup selected the metadata model and registered the production
  Pi Package in the persistent dedicated environment.
- Stock Pi RPC loaded that package with `--no-tools`; two prompts returned actual
  streamed native text, stop status and output token counts (45 and 40).
- Aborting after the first text delta produced an aborted turn. An immediately
  submitted follow-up waited for native cleanup and returned a new native answer.
- Closing Pi exited cleanly without the RPC client's forced-kill fallback.
- Model responses followed instructions poorly. Transport success is not a model
  quality evaluation or proof of semantic recall.

The interactive `npm run dev` path was also exercised in a terminal: stock Pi
opened with the production extension, a typed prompt received real CUDA text,
`/quit` exited cleanly, and `npm run dev -- --continue` restored that conversation.
The interruption/recovery check above used stock Pi
RPC. Qwen3.8-27B and native structured tools remain unverified/unsupported.

## Reproduce manually

1. `git lfs pull --include="vendor/sipp/**"`.
2. `npm run setup -- --artifact "D:\models\model.uma"`.
3. `npm run dev`; ask a short question and a follow-up.
4. Ask for a long response, press Esc, then submit another prompt.
5. Exit and resume using `npm run dev -- --continue`.
6. After a maintainer replaces the vendored build, launch again. Check that
   installed hashes match the manifest with `npm run doctor`.

Static doctor checks never load a model. Hardware/loading failures surface on the
first prompt, within the one Pi-owned load. Native structured tool acceptance must
wait for a Sipp API supporting tool schemas, calls and results. The explicit demo
already checks Pi's actual read/edit tools with deterministic inference.
