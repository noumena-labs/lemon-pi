# `src/` Code Audit — `@sipphq/pi-warp`

Audit of all 34 source files under `src/` (`hub/`, `provider/`, `runtime/`, `telemetry/`, ~3,590 lines).
Findings are ordered by severity. Line references are approximate.

---

## High severity

### H1. `releaseError` permanently poisons the coordinator (`runtime/coordinator.ts`)
Once `unload()` fails, `this.releaseError` is set and **never cleared**. Every subsequent
`unload()`, `release()`, `update()`, and even `dispose()` throws the same stale error for the
rest of the process lifetime. A single transient failure (GPU driver hiccup, transient
`remove` timeout) makes the Warp provider unusable until Pi restarts.
- Suggested fix: allow a retry path (e.g. clear `releaseError` on a successful `dispose`, or
  expose a reset), or at least surface a distinct "poisoned" state in `/warp info`.

### H2. `dispose()` can hang forever on a stuck native stream (`runtime/sipp-warp.ts`)
`SippWarpRuntime.dispose()` does `await this.pending?.catch(() => {})` with **no timeout**.
If the native Sipp stream hangs (driver wedge, dead endpoint), `dispose()` never resolves,
which blocks `WarpRuntimeCoordinator.dispose()`, which blocks `integration.dispose()` on
`session_shutdown`/`quit`/`reload` — Pi's shutdown hangs. The watchdog script covers tests
only; there is no production guard.
- Suggested fix: race the pending await against a bounded timeout (e.g. 10–30 s) and force
  `run.cancel()` / endpoint removal on expiry.

### H3. `final.text.startsWith` can throw `TypeError` on non-string finals (`runtime/sipp-warp.ts`)
In `generateOnce`, `if (!final.text.startsWith(text))` assumes `final.text` is a string.
If Sipp ever returns `undefined`/`null` for `final.text` (e.g. a tool-only or empty
completion), this throws a confusing `TypeError` instead of the intended
"final text differs" error.
- Suggested fix: `const finalText = typeof final.text === 'string' ? final.text : '';`

### H4. Stale `pi-warp-fit` endpoint can make `fitContext` fail (`runtime/fitting.ts`)
`fitContext` always `client.add('pi-warp-fit', ...)`. If a previous fit in the same process
crashed between `add` and the `finally` `remove` (e.g. process kill mid-fit is fine, but an
uncaught throw path or a double fit racing through a non-coordinator caller is not), the
endpoint name collides and the fit fails with an opaque error.
- Suggested fix: `await client.remove('pi-warp-fit').catch(() => {})` before `add`, or use a
  unique endpoint id per call.

---

## Medium severity

### M1. Fire-and-forget coordinator disposal races the replacement (`runtime/residency.ts`)
`residentCoordinator` does
`void existing.coordinator.dispose().catch(() => {})` when the protocol changes, then
immediately creates and returns a new coordinator. The old coordinator's `dispose()`
awaits its exclusive queue (in-flight generation), so both coordinators can briefly coexist
while the new one may start loading a model — transient double GPU pressure and an
unobserved failure if the old dispose rejects.
- Suggested fix: await the old dispose (bounded) before creating the new coordinator, or
  serialize through a shared per-file queue.

### M2. `saveTuneRecord` read-modify-write without locking (`runtime/tune.ts`)
`{ ...await readTuneRecords(identity), [record.gpu]: record }` is not atomic. Two concurrent
tune runs (two Pi processes tuning the same artifact) can lose each other's per-GPU
records. Low probability, but the file is shared across processes by design.
- Suggested fix: reuse the `lock()` helper from `hub/download.ts` (or an `O_EXCL` temp+rename
  loop) around the read-modify-write.

### M3. `measureTuning` can crown a "best" trial when no stats were collected (`runtime/tune.ts`)
`speeds.push(response.localStats?.decodeTokensPerSecond ?? 0)` — if Sipp reports no
`localStats` for every trial, all speeds are 0, and `chooseTrial`'s
`best.decodeTokensPerSecond >= baseline * 1.03` is `0 >= 0` → true, so a non-default tuning
is persisted as "best" with no evidence.
- Suggested fix: treat all-zero speeds as "no data" and keep the baseline; or require
  `baseline > 0` before accepting a challenger.

### M4. `fitContext` result is not validated (`runtime/fitting.ts`)
`const { contextWindow } = await client.prepareChat(...)` — if Sipp omits `contextWindow`,
the catalog entry is written with `contextWindow: undefined`, and the failure surfaces
later as the generic "contextWindow is not set" from `parseConfiguration`, far from the
cause.
- Suggested fix: validate `Number.isSafeInteger(contextWindow) && contextWindow > 0` in
  `fitContext` and throw a fitting-specific error.

### M5. `assertLocalArtifactPath` rejects drive-relative Windows paths (`provider/models.ts`)
The scheme test `/^[a-z][a-z\d+.-]*:/i` matches `C:foo`, and the Windows-absolute exception
requires a slash (`/^[a-z]:[\\/]/i`), so a valid drive-relative path like `C:models\m.uma`
is rejected as a URL. Edge case, but surprising on Windows (the only supported platform).
- Suggested fix: exclude single-letter drive prefixes from the URL scheme test.

### M6. `readUncached` double-`stat`s and can read a file that changed between calls (`runtime/uma.ts`)
`readUmaMetadata` stats the file to build the cache key, then `readUncached` stats again and
reads. A file modified between the two stats (same size/mtime is unlikely but possible with
manual timestamp preservation) yields a cache entry keyed to the old identity. Also the
double stat is wasted I/O on every miss.
- Suggested fix: pass the `stat` result from `readUmaMetadata` into `readUncached`.

### M7. `activePiProcesses` PID-reuse false positives (`runtime/live-process.ts`)
Liveness is checked with `process.kill(pid, 0)`. If a marker's PID is recycled by an
unrelated process, the marker is treated as an active Pi, blocking fits/loads until the
marker is manually deleted. Rare, but the failure mode is a confusing "another Pi process
is active" with no way to diagnose it.
- Suggested fix: store a start-time or random token in the marker and verify it (e.g. via
  `creationTime` on Windows) before trusting liveness.

### M8. `dispose()` in `stream.ts` doesn't await its own `settled` before `runtime.dispose()` (`provider/stream.ts`)
`dispose()` calls `active?.abort()` then `await runtime.dispose()`. Correctness currently
depends on the coordinator's `dispose()` queueing `unload` after the in-flight generation —
a cross-module invariant that is easy to break if either side changes. `detach()` does
await `settled` (with a 5 s cap); `dispose()` does not.
- Suggested fix: mirror `detach()`'s bounded wait in `dispose()` for defense in depth.

### M9. `initialize` can leak a `SippClient` on the abort path (`runtime/sipp-warp.ts`)
If `initialize` is aborted between `this.client = client` and the `try` block (the
`this.guard(signal)` after `models.add` is inside the try, so the realistic leak is if a
future edit moves code), the catch resets `this.client = undefined` without closing the
client. Today the paths are covered, but there is no `client.dispose()`/close call anywhere
in the file — the client lifecycle is entirely implicit.
- Suggested fix: add an explicit client teardown in the catch and in `dispose()`.

### M10. `completeWarpArgument`/`tokenizeWarpArguments` treat backslash as a quote escape only inside quotes (`provider/commands.ts`)
Outside quotes, `\` is a literal character, so a Windows path with escaped quotes
(`"C:\dir\"file\".uma"`) tokenizes differently than intended. Minor UX edge; document or
normalize.

---

## Low severity / design notes

### L1. Hardcoded family name for tuning guidance (`provider/config-options.ts`)
`tuningGuidance` special-cases `qwen38-27b-gsq-rco-iq3s-mtp` by exact string. A renamed or
new family silently loses all guidance text. Consider keying on a capability flag in the
UMA metadata instead of the family string.

### L2. `WarpRuntimeCoordinator.capabilities` is a static `{ tools: false, thinking: false }` (`runtime/coordinator.ts`)
Per-model capabilities come only via `modelFor()`. Any consumer that reads
`runtime.capabilities` directly (rather than through `stream.ts`'s `modelFor` fallback)
gets the wrong answer. The `WarpRuntime` interface makes `capabilities` look authoritative.

### L3. `exclusive()` abort-rejection path creates a new `Error` when `signal.reason` is not an `Error` (`runtime/coordinator.ts`)
Fine in practice, but the created error loses the original reason. Prefer
`new DOMException(..., 'AbortError')` or wrap with a cause.

### L4. `readUmaSource` TOC overlap check doesn't guard TOC-vs-header overlap directly (`runtime/uma.ts`)
It is covered indirectly (`tocOffset < 64` check + `read` bounds), but the invariant is
spread across three checks. A single `ranges`-based check for the TOC row would be clearer.

### L5. `listLocalModels` regex matches `.uma.partial` case-insensitively but sidecar lookup is exact (`hub/models-dir.ts`)
A `MODEL.UMA` file with a lowercase `model.uma.json` sidecar (or vice versa) is listed as
`partial: false` but has no source metadata. Windows is case-insensitive on disk, so this
is mostly theoretical; normalize case when matching sidecars.

### L6. `downloadFile` re-hashes the entire partial on resume (`hub/download.ts`)
Correct but O(size) on every resume of a large artifact (12 GB+). Acceptable for now; a
stored partial-hash sidecar would avoid it.

### L7. `defaultRepos` module-level cache is never invalidated on success (`hub/menu.ts`)
`repoCache` persists for the process lifetime after the first successful fetch. Intentional
(perf), but a long-lived Pi session never sees new hub repos. Consider a TTL.

### L8. `continueTruncatedResponses` counter resets on any `model_select`, including re-selecting the same model (`provider/continuation.ts`)
Benign, but means a user who switches models mid-truncation gets a fresh continuation
budget. Document or key the counter by model id.

### L9. `warnCompaction` dedupe key includes `reserveTokens`/`keepRecentTokens` (`provider/management.ts`)
If the user changes compaction settings, the warning re-fires. Probably desirable; noted
for completeness.

### L10. `telemetry/state.ts` and `metrics.ts` are process-global singletons
Two Pi processes (or a test + a session) in the same process share state. Fine for the
current single-process usage; would need namespacing if Pi ever hosts multiple sessions
in-process.

### L11. `vendor.js` is the only `.js` file in an otherwise TypeScript tree (`runtime/vendor.js`)
No type checking on the vendor verification logic. Consider porting to `.ts` (it's small).

### L12. `parseBytes` accepts `2.5GiB` (fractional) but `Math.floor` silently truncates (`provider/commands.ts`)
`2.5GiB` → `2684354560` bytes. Fine, but the help text should say values are floored.

---

## Things that look correct (checked, no issue found)

- **Atomic catalog writes**: `saveCatalog` uses `wx` temp + `rename` + optimistic
  source-check. Correct.
- **Download integrity**: SHA-256 verified before rename; resume re-hashes the partial;
  disk-space pre-check via `statfs`. Correct.
- **UMA parsing**: header/TOC/section bounds, overlap, digest, and size-limit checks are
  thorough; cache is keyed by `path|size|mtimeMs` and `structuredClone`d on read.
- **Stream lifecycle**: `busy`/`settled`/`fail` race handling, `rejectFailure` wiring, and
  unhandled-rejection guards (`void fail.catch`, `void pending.finally`) are sound.
- **Message conversion**: strict capability gating (tools/thinking/toolChoice/temperature)
  with clear errors.
- **Compaction**: split-turn handling, `SummaryTokenLimit` retry with halving, and
  blocked-state recovery on `session_compact` are consistent.
- **Coordinator queueing**: `exclusive()` serializes all GPU mutations; preload cancellation
  on catalog change is handled.
