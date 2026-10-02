# Context management

pi-warp runs on stock Pi. Pi owns the conversation, compaction boundaries and checkpoint
persistence. Warp supplies exact usage, recognisable overflow errors, and a bounded
summary policy through Pi's supported compaction hook.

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

So the window is fitted, never assumed. `npm run setup` reads the GPU's total and free memory
and the artifact's weight arena, gives Warp the weights plus `vramFraction` (0.75 unless
`--vram` says otherwise) of the memory they leave, capped at the budget Sipp gives a load now
(free memory less the reserve Warp keeps, a sixth of a Windows desktop card), as its device
budget, and loads the
artifact without stating a window. Warp then serves the largest window whose
session fits that budget beside the weights - it sizes the session without allocating it -
and reports it. The result is saved on that model's entry in `extensions/warp.json` under
Pi's agent directory. `--context` states a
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
| Length recovery: compact, retry once | a `length` stop below the model's `maxTokens` | a response limited to the room the input leaves, when the input fits but the output limit does not (see Output limit) |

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
keepRecentTokens = contextWindow / 8
reserveTokens    = min(max(contextWindow / 8, maxTokens + min(4096, contextWindow / 8)),
                       contextWindow - contextWindow / 4 - contextWindow / 8)
```

`compactionSettings()` in `src/provider/models.ts` computes this initial rule.
Pi never cuts earlier than the previous checkpoint's kept tail, so a compaction finds
something to summarise only once the history after that tail outgrows `keepRecentTokens`.
At a quarter of a 9,216-token window (2,304) that history - a few tool calls and replies whose
reasoning Pi does not replay - stayed below it while the prompt plus the output limit outgrew
the window: Pi wanted to compact before every request, found nothing to summarise, skipped
it without a message, and its overflow recovery did the same. An eighth leaves that history
room to grow past the limit first. The reserve keeps its quarter-window ceiling, so this
change does not move the threshold.
Fresh development agents receive values for the smallest configured window;
later setup runs preserve Pi settings. Warp also narrows summary boundaries for the
selected model when a session switches context sizes, keeping at least one eighth of
the window for a new prompt.
`reserveTokens` has to cover the output limit plus whatever the next tool result adds,
because Pi only estimates messages newer than the last response. That allowance is 4,096
tokens, or an eighth of a window too small to spare it. A fixed 4,096 held every window under
about 11K at the ceiling, where compaction is due at three eighths of the window: in a 9,216-token
window that was 3,456 tokens, less than Pi's system prompt (about 1,600), a checkpoint and the
kept tail fill, so a compaction was due again as soon as it finished and ran before every turn.
The scaled allowance moves that threshold to 5,760; an estimate it misses ends in the length
recovery above, not an overflow.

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
retries. Sipp refuses up front a request whose input and output limit do not fit together;
when the input alone fits, `src/runtime/sipp-warp.ts` measures it exactly with `prepareChat`
and runs the request again with the room that is left as its limit, so a response that would
have fit is not lost, and one that fills the window ends in that recoverable kind of stop. A
request whose input alone outgrows the window keeps Sipp's overflow error for Pi's overflow
recovery. For a stop *at* the limit, `src/provider/continuation.ts`
listens for `agent_end`, tells the model it was cut off, and triggers another turn with
`pi.sendMessage(..., { triggerTurn: true, deliverAs: "followUp" })`; Pi compacts before that
turn if the window needs it. The message differs when the whole allowance went to reasoning:
the model is told to act instead of deliberating again. After three consecutive cut-off
responses the run is handed back with a warning, so a model that never finishes cannot loop.

## Summary generation and failure recovery

Manual, threshold and overflow compaction use Pi's exported summary helper through
`session_before_compact`. Warp disables reasoning for summaries only when the artifact
declares it switchable; normal responses keep the session's thinking setting. Mandatory
thinking artifacts keep their native policy.

Summary prose targets `min(4000, maxTokens)` characters, divided between history and
turn-prefix summaries when both are needed. Pi's file-operation appendix is excluded.
Instructions prioritize the task, constraints, verified findings, unresolved work and next
actions, consolidating repeated details rather than copying source files. This is prompt
guidance: complete summaries exceeding the target are accepted without truncation or retry.
A summary that hits its output token limit gets one fresh attempt with half the prose target
and the same generation token allowance. Pi updates a previous checkpoint with a prompt that
preserves every item it holds and adds the new ones, so each checkpoint is longer than the last
until one no longer fits the allowance; asked again for a shorter one under that prompt, it still
cannot drop anything. The retry therefore hands the previous checkpoint over as history and
summarises it with the new messages under Pi's initial-summary prompt, so the checkpoint is
rewritten and can shrink. Empty output, tool calls, provider errors and cancellation do
not retry. Incomplete checkpoints are never saved.

If compaction fails, the extension preserves history and stops the active run. A provider
gate blocks normal generation and further automatic compaction attempts until `/compact`
succeeds or a new session starts. This also prevents a fresh prompt from bypassing the stop
with a new abort signal. Manual compaction can still use the same loaded runtime; it clears
the gate only after Pi persists a successful checkpoint. Esc cancels without a warning,
but still requires successful compaction before normal generation resumes.

This policy prevents repeated failed summaries followed by more tool reads and eventual
overflow. It cannot guarantee that every model will produce a usable summary. If `/compact`
continues to fail, start a new session with a concise handoff. Cumulative read/modified file
metadata is carried forward explicitly for extension-produced checkpoints.

## Limits

- One message larger than the window cannot be recovered: compaction summarises history,
  not the newest message. Pi's built-in tools cap their output well below a default window,
  so this needs a small `contextWindow` override to occur. It surfaces as Pi's overflow error.
- Warp reuses the resident state of the live conversation by exact token prefix, so a turn
  prefills only what was added since the last one; Pi reports those tokens as cache reads.
  Settled branches are not kept (`warp.kv_cache_bytes: 0`), so returning to an older branch,
  or a compaction that rewrites history, prefills again.

## Verification

```sh
npm test   # compaction policy, continuation and a stock-Pi session with a growing read loop
```

`/warp info` in a Pi session reports the context in use and the last request's usage.
