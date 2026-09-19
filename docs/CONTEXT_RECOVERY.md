# Context management

pi-warp runs on stock Pi. Pi owns the conversation, compaction and retry; pi-warp's job is
to give it true numbers and a recognisable failure.

## Window

The context window is fixed for the life of the loaded model and is the same number Pi is
told and Sipp allocates (`n_ctx`). Warp allocates a session in full for that window: KV
cache, prefill planes and scratch all scale with it, whatever the prompt length. For
`minicpm5-2b-bf16` that is 85,126 bytes per token beside 4.69 GiB of weights:

| window | session | with weights |
| --- | --- | --- |
| 32,768 | 2.60 GiB | 7.3 GiB |
| 65,536 | 5.20 GiB | 9.9 GiB |
| 131,072 | 10.39 GiB | 15.1 GiB |

So the window is fitted, never assumed. `npm run setup` reads the GPU's total memory,
takes `vramFraction` of it (0.75 unless `--vram` says otherwise) as Warp's device budget,
and loads the artifact without stating a window. Warp then serves the largest window whose
session fits that budget beside the weights - it sizes the session without allocating it -
and reports it. The result is saved as `contextWindow` in `extensions/warp.json` under
Pi's agent directory, with the artifact build it was fitted for. `--context` states a
window instead, and a stated window is never refitted. Startup only reads that file; a
missing window or a different artifact build is a configuration error that says to run setup.

At run time the saved window is stated to Warp, which serves it or refuses the load with the
bytes it needs and the bytes that remain; a stated window is never shrunk. That check is
against the memory free at that moment, so when other processes hold more than setup
assumed, the model fails to load with that message instead of running the GPU out of
memory. Lower `--vram`, or free the GPU.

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
reserveTokens    = max(contextWindow / 8, maxTokens + 4096)
keepRecentTokens = contextWindow / 4
```

`compactionSettings()` in `src/provider/models.ts` is that rule. `npm run setup` prints the
values for the configured artifact and writes them to the development agent's settings.
`reserveTokens` has to cover the output limit plus whatever the next tool result adds,
because Pi only estimates messages newer than the last response.

## Output limit

`maxTokens` bounds one response: reasoning, text and tool-call arguments together. It
defaults to `min(16384, max(1, floor(contextWindow / 4)))`. Warp treats it as a stopping
point and allocates nothing for it, so it costs no GPU memory; a request only has to satisfy
`input + maxTokens <= contextWindow`, which is why the compaction reserve includes it. A
response that reaches the limit ends with stop reason `length`, which Pi shows as "Response
was truncated before completion." At the old 2,048 default a reasoning model could spend the
whole allowance thinking and never reach its tool call.

A response that reaches the limit does not end the run. Pi already handles the other kind of
`length` stop, one that ended *below* the limit because the window was full: it compacts and
retries. Warp never produces that kind, because it refuses up front a request whose input and
output limit do not fit together. For a stop *at* the limit, `src/provider/continuation.ts`
listens for `agent_end`, tells the model it was cut off, and triggers another turn with
`pi.sendMessage(..., { triggerTurn: true, deliverAs: "followUp" })`; Pi compacts before that
turn if the window needs it. The message differs when the whole allowance went to reasoning:
the model is told to act instead of deliberating again. After three consecutive cut-off
responses the run is handed back with a warning, so a model that never finishes cannot loop.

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
