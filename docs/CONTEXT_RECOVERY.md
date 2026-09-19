# Context management

pi-warp runs on stock Pi. Pi owns the conversation, compaction and retry; pi-warp's job is
to give it true numbers and a recognisable failure.

## Window

The context window is fixed for the life of the loaded model. It defaults to the artifact's
maximum context and is the same number Pi is told and Sipp allocates (`n_ctx`). Output
defaults to `min(2048, max(1, floor(context / 4)))`. `contextWindow` and `maxTokens` in
`.pi-warp/warp.json` override both, up to the artifact maximum.

The window is allocated on the GPU at the first prompt. When the artifact maximum does not
fit in device memory that prompt fails with the native allocation error; set a smaller
`contextWindow`.

## What Pi needs from the provider

| Pi mechanism | Trigger | What pi-warp supplies |
| --- | --- | --- |
| Threshold compaction before each assistant turn | last reported usage, plus a characters/4 estimate of newer messages, exceeds `contextWindow - reserveTokens` | exact `usage` from Warp on every successful response; the allocated `contextWindow` |
| Overflow recovery: drop the failed response, compact, retry once | the error message reads as a context overflow | Sipp's error text, unchanged: `context_length_exceeded: N input + M output tokens exceeds C context tokens`, with the counts attached as a `context_length_exceeded` diagnostic |

Warp checks the rendered request against the window before it allocates a session, so an
overflow costs one tokenization. The loaded endpoint is released only when the Pi session
shuts down: an overflow, a failed generation or Esc never reloads the model, which is what
keeps Pi's compact-and-retry fast.

## Compaction settings

Pi's defaults, `reserveTokens: 16384` and `keepRecentTokens: 20000`, assume a very large
window. At 32K they compact at half the window and keep more recent history than the
threshold allows, so there is nothing left to summarise; below 16K they compact every turn.
Scale them to the window in Pi's `settings.json`:

```text
reserveTokens    = max(4096, contextWindow / 8)
keepRecentTokens = contextWindow / 4
```

`compactionSettings()` in `src/provider/models.ts` is that rule. `npm run setup` prints the
values for the configured artifact and writes them to the development agent's settings.
`reserveTokens` has to cover the output limit plus whatever the next tool result adds,
because Pi only estimates messages newer than the last response.

## Limits

- One message larger than the window cannot be recovered: compaction summarises history,
  not the newest message. Pi's built-in tools cap their output well below a default window,
  so this needs a small `contextWindow` override to occur. It surfaces as Pi's overflow error.
- Every turn re-prefills the whole conversation; Warp keeps no KV between requests. Cross-request
  reuse and on-demand growth of the allocation are designed but not scheduled; see
  `docs/plans/warp-context-growth.md` in Sipp-Internal.

## Verification

```sh
npm test                                  # unit, e2e and RPC suites against stock Pi
node scripts/context-budget-native.mjs    # GPU: exact usage, the boundary, the overflow error, endpoint survives
node scripts/context-recovery-native.mjs  # GPU: stock Pi compacts an 8192 window and carries on
```

`/warp` in a Pi session reports the context in use, the last exact usage and how many
compactions the session holds.
