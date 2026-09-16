# Warp for Pi

Run stock Pi's normal terminal UI with a repository-vendored Windows CUDA runtime.
Node >=22.19.0, Windows x64, and a CUDA-capable NVIDIA GPU are required for native inference.

## Start here

```sh
git lfs pull --include="vendor/sipp/**"
npm run setup -- --artifact "D:\models\model.uma"
npm run dev
```

Interactive `npm run setup` asks only for the artifact path. Model identity, display
family, backend and maximum context come from bounded, digest-checked UMA metadata.
No Sipp checkout, global Pi install, model download, login or API key is needed.
Pi preserves its own system-prompt assembly and conversation handling.

Setup installs locked dependencies and verified local Sipp copies, registers this
checkout as a Pi Package, and creates a persistent playground. State, configuration
and sessions live under ignored `.pi-warp/`. Repeated setup preserves developer
edits and sessions. Your normal Pi configuration is unchanged.

**Native mode currently supports text chat only. Tools are disabled explicitly.**
The supplied Sipp Node contract has no structured tool-call support. Use the
separate deterministic demo to exercise Pi's actual read/edit tools.

| Command | Purpose |
| --- | --- |
| `npm run dev` | Open stock Pi with the artifact-selected Warp model |
| `npm run dev -- --project "D:\path\to\project"` | Use another working directory |
| `npm run dev -- --continue` | Resume the latest session for that project |
| `npm run doctor` | Read-only package, metadata, checksums and discovery checks |
| `npm run demo` | Explicit scripted runtime with real Pi tools; separate sessions |
| `npm run test:e2e` | Deterministic stock-Pi loading and tool-flow tests |
| `npm run vendor:sipp` | Maintainer operation: replace vendored runtime from local build |

`dev` checks installed contents against the vendored manifest and refreshes stale
copies even if package versions did not change. It never imports from a sibling
checkout automatically. Static readiness does not prove a GPU can execute the
artifact: Pi loads it once on its first prompt and surfaces native failures.
`/warp` reports readiness, limitations and current/last-request metrics.

## Manual walkthrough

Native `dev`: ask a short question, ask a follow-up, request a long response,
press Esc to interrupt, then ask another question. Exit and resume with
`npm run dev -- --continue`. An immediately submitted prompt waits up to five
seconds for cancellation cleanup; no native requests overlap.

For the tool walkthrough, run `npm run demo`:

1. Say hello.
2. Read message.txt and report its contents.
3. Edit greeting.js: change Hello to Hi.
4. Read greeting.js to inspect the edit.
5. Write a long response; interrupt with Esc, then say hello again.
6. Exit and resume using `npm run demo -- --continue`.

The demo is scripted, runs no model, and is never selected by `dev`.

## Configuration

`.pi-warp/warp.json` needs only:

```json
{ "artifactPath": "D:/models/model.uma" }
```

Optional advanced `contextWindow` and `maxTokens` overrides must be positive
integers, with output <= effective context <= artifact maximum. Defaults are
`min(artifact maximum, 8192)` and `min(2048, max(1, floor(context / 4)))`.
Pi and Sipp receive the same effective context. Relative artifact paths resolve
against the descriptor directory. Existing descriptors remain readable, but
manual model IDs are replaced by artifact metadata. URL/UNC sources are rejected.
Use `npm run setup -- --config path/to/descriptor.json` to import overrides.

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
revision, dirty status, versions and SHA-256 hashes. Dirty status describes the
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
- [ ] Native structured tools (upstream contract unavailable)
- [ ] Qwen3.8-27B hardware acceptance

Native checks used LFM2.5-230M Q4KM on an RTX 3090. Responses were generated but
instruction following was weak; these checks establish transport and lifecycle,
not model quality. See [native acceptance](docs/NATIVE_ACCEPTANCE.md).
Unknown internal usage stays unknown; Pi's required numeric fields use zero when
unavailable. Matching profiles still execute generic Warp; no specialization or
benchmark result is claimed.

```sh
npm run typecheck
npm test
npm run build
```

See [architecture](docs/ARCHITECTURE.md), [upstream notes](docs/UPSTREAM_NOTES.md),
and [application profiles](docs/APPLICATION_PROFILES.md).
