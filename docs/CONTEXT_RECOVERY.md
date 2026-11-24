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

So the window is fitted, never assumed. A model's first load reads the GPU's free memory, gives
Warp that less the GPU reserve (`gpu-reserve`, 512 MiB by default) as its device budget, and loads
the artifact without stating a window. Warp then serves the largest window whose
session fits that budget beside the weights - it sizes the session without allocating it -
and reports it. The result is saved on that model's entry in `extensions/warp.json` under
Pi's agent directory. `--context` states a
window instead, and a stated window is never refitted. Until the first load, Pi plans with a
provisional window of 32,768 tokens (or the UMA maximum), and its compaction limits follow the
fitted one once it is saved.

At run time the saved window is stated to Warp, which serves it or refuses the load with the
bytes it needs and the bytes that remain; a stated window is never shrunk. That check is
against the memory free at that moment, so when other processes hold more than setup
assumed, the model fails to load with that message instead of running the GPU out of
memory. State a smaller window, store the KV cache as q8_0 (`kv_format 1`), or free the GPU.

## What Pi needs from the provider

| Pi mechanism | Trigger | What pi-warp supplies |
| --- | --- | --- |
| Threshold compaction before each assistant turn | last reported usage, plus a characters/4 estimate of newer messages, exceeds `contextWindow - reserveTokens` | exact `usage` from Warp on every successful response; the allocated `contextWindow` |
| Overflow recovery: drop the failed response, compact, retry once | the error message reads as a context overflow | Sipp's error text, unchanged: `context_length_exceeded: N input + M output tokens exceeds C context tokens`, with the counts attached as a `context_length_exceeded` diagnostic |
| Length recovery: drop the response, compact, retry once | a `length` stop below the model's `maxTokens` | `maxTokens` set to the window, so every `length` stop is a full window (see Responses) |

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
reserveTokens    = min(max(contextWindow / 8, responseReserve + min(4096, contextWindow / 8)),
                       contextWindow - contextWindow / 4 - contextWindow / 8)
responseReserve  = min(16384, max(1, contextWindow / 4))
```

`compactionSettings()` in `src/provider/models.ts` computes this initial rule.
Pi never cuts earlier than the previous checkpoint's kept tail, so a compaction finds
something to summarise only once the history after that tail outgrows `keepRecentTokens`.
At a quarter of a 9,216-token window (2,304) that history - a few tool calls and replies whose
reasoning Pi does not replay - stayed below it while the prompt plus the room kept for a response outgrew
the window: Pi wanted to compact before every request, found nothing to summarise, skipped
it without a message, and its overflow recovery did the same. An eighth leaves that history
room to grow past the limit first. The reserve keeps its quarter-window ceiling, so this
change does not move the threshold.
Fresh development agents receive values for the smallest configured window;
later setup runs preserve Pi settings. Warp also narrows summary boundaries for the
selected model when a session switches context sizes, keeping at least one eighth of
the window for a new prompt.
`reserveTokens` has to cover the room kept for a response plus whatever the next tool result adds,
because Pi only estimates messages newer than the last response. That allowance is 4,096
tokens, or an eighth of a window too small to spare it. A fixed 4,096 held every window under
about 11K at the ceiling, where compaction is due at three eighths of the window: in a 9,216-token
window that was 3,456 tokens, less than Pi's system prompt (about 1,600), a checkpoint and the
kept tail fill, so a compaction was due again as soon as it finished and ran before every turn.
The scaled allowance moves that threshold to 5,760; an estimate it misses ends in the length
recovery above, not an overflow.

## Responses

A response has no limit of its own. Warp allocates nothing for output, so the only bound is the
window: before each turn `src/runtime/sipp-warp.ts` measures the rendered input with
`prepareChat` and runs it with the room that is left (`contextWindow - inputTokens`) as Sipp's
`maxTokens`. A response ends at the model's stop token, after its tool calls, or when the window
is full. Pi sets a limit of its own only for summaries, and the runtime holds that to the room
left too. An input that alone outgrows the window still asks for one token, so Sipp's overflow
error reaches Pi's overflow recovery unchanged.

Warp tells Pi `maxTokens = contextWindow`, the convention of Pi's own llama provider, so every
`length` stop reads to Pi as one the window ended: Pi drops the response, compacts and retries
once, and a second full window ends the run with Pi's message. Nothing in such a response could be
continued anyway, since Sipp discards a tool call cut off partway. The compaction reserve keeps
`responseReserve` tokens free (`src/provider/models.ts`), so a full window takes a response longer
than that, or one that loops: Warp decodes greedily and Sipp does not detect repetition, so a loop
runs until the window is full. Esc stops it.

Responses were once capped at `responseReserve`; one that reached the cap was told it had been cut
off and given another turn, up to three times. The cap reserved no memory, and a reasoning model
could spend all of it drafting a file in its reasoning, then need a second turn and a second
prefill to write it.

## Summary generation and failure recovery

Manual, threshold and overflow compaction use Pi's exported summary helper through
`session_before_compact`. Warp disables reasoning for summaries only when the artifact
declares it switchable; normal responses keep the session's thinking setting. Mandatory
thinking artifacts keep their native policy.

Summary prose targets `min(4000, responseReserve)` characters, divided between history and
turn-prefix summaries when both are needed. Pi's file-operation appendix is excluded.
Instructions prioritize the task, constraints, verified findings, unresolved work and next
actions, consolidating repeated details rather than copying source files. This is prompt
guidance: complete summaries exceeding the target are accepted without retry, and truncated
only in a small window (see Small windows).
A summary that hits its output token limit gets one fresh attempt with half the prose target
and the same generation token allowance. Pi updates a previous checkpoint with a prompt that
preserves every item it holds and adds the new ones, so each checkpoint is longer than the last
until one no longer fits the allowance; asked again for a shorter one under that prompt, it still
cannot drop anything. The retry therefore hands the previous checkpoint over as history and
summarises it with the new messages under Pi's initial-summary prompt, so the checkpoint is
rewritten and can shrink. Empty output, tool calls, provider errors and cancellation do
not retry. Outside a small window, incomplete checkpoints are never saved.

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

## Small windows

In a window of 32,768 tokens or less (`smallWindow()` in `src/provider/small-window.ts`)
one reply can use up the whole window, and Pi's system prompt and tools alone can take a
third of it. Stock recovery then stops the task: Pi compacts and retries once, finds nothing to
compact when the history since the last checkpoint is one reply, and skips compaction without a
message. Warp instead keeps each response within the window and keeps the checkpoint small.
Larger windows keep everything above unchanged.

In the runtime (`src/runtime/sipp-warp.ts`), for requests that offer tools:

- **Output room.** The final user or tool message states the room the window leaves and a
  size for each tool call. Above 16K tokens it also asks for a large file as a skeleton first:
  every constant, the state with all its fields, and every function as a one-line stub with a
  `STUB` comment, then one edit per stub (a tiny window's prompt says this instead). The note
  goes on the last message, not the system prompt. Pi never stores it, so Warp sends it again
  with the requests that extend this one, which keeps their prompts extending this one's (see
  Limits).
- **Replay cuts.** Pi sizes recent history at four characters a token, so its kept tail can fill
  the window by itself, and it skips a compaction that would cut into that tail. The largest
  replayed texts are cut in the middle at line boundaries, for that request and the ones that
  extend it, with a `[Warp: …]` line naming the lines not repeated and saying the file itself is
  unchanged, so the model does not take the cut for damage to the file. Earlier reasoning and the
  arguments of calls that already ran (file parts that are on disk) go first, until a reply has
  three eighths of the window, room for the parts the model writes; a tool result the model
  asked for is cut only until a reply has a quarter.
- **Passes.** One response may take up to three Sipp runs. Reasoning that passes a third of
  the room is stopped and handed to a run without reasoning that acts on it. A run that loses
  its tool call runs again, asking for a part half the size of the last. Sipp streams text and
  reasoning but returns a call only once it finishes, so a run whose output mostly never
  streamed is a call the window cut off (`lostCall()`). Each shows as a `[Warp: …]` line in the
  response's reasoning, which Pi keeps with it.
- **Repeats.** Warp decodes greedily, and a checkpoint the summarizer has nothing to add to
  brings the same context back, so a task can loop between the same calls. Per session, Warp
  remembers the calls made from each context (call ids and replayed reasoning ignored). When a
  context comes back, the model is told which calls it already made from there.

File facts (`src/provider/file-facts.ts`, `src/provider/file-check.ts`):

- **What Warp reads from a file.** A file written in parts is written from checkpoints, not from
  the code already written, so one part calls a helper no part defines, reads a field another part
  stores under a different name, or adds the same handlers again. Warp reads each written file
  from disk lexically: its syntax, top-level variables and their values, the keys of its objects
  and of the objects it builds (`S.bricks.push({…})`), its functions with their parameters and
  lines, and the stubs still to fill. The problems it reports are calls to functions nothing
  declares, functions defined twice, properties read that nothing sets (built-in JavaScript and
  browser properties aside, and those of an object written by computed key, like
  `S.keys[e.key] = true`), and event types given a listener twice. JavaScript only (`.js`,
  `.mjs`, `.cjs`, and the scripts of `.html`). The scan is lexical: a name declared in another
  file reads as undeclared, and a field whose name is also a browser property (`keys.left`) is
  not reported.
- **After each write and edit** (16K–32K tokens). Warp appends a one-line check of the file to the
  tool result: syntax, problems, stubs left and the functions it defines.
- **After an edit that matched nothing.** In any small window, Warp quotes the file lines closest
  to its `oldText`, or the lines where a repeated `oldText` begins, so the next edit can copy them.
- **In each checkpoint** (16K–32K tokens). The file view (below) of every written file is appended
  as a `## File State` section, rebuilt from disk at each compaction.

In compaction (`src/provider/compaction.ts`), above 16K tokens:

- **Checkpoint cap.** Pi's checkpoint grows with every update until it fills the window it is
  meant to free. Summary instructions ask for one-line items, the latest three completed ones,
  and, under In Progress, the functions of each file still to write or fill. The summary and the
  File State section share an eighth of the window (`checkpointChars()`); a summary over its part is trimmed: the oldest
  completed items, then the oldest decisions, then the last critical-context and constraint
  items, each section noting how many it lost. The goal, work in progress, blockers and next
  steps stay whole; the files hold what was done.
- **Cut-off summaries.** When the shorter retry also reaches its output limit, the checkpoint is
  kept to its last complete line, with a note, rather than failing and stopping the task.

A call cut off at the limit cannot be recovered: Sipp does not return its text. When every pass
of a response loses its call and the history since the last checkpoint is that one response,
Pi still has nothing to compact and ends the run with "Response was truncated before completion."

## Tiny windows

At 16,384 tokens or less (`tinyWindow()`) the code a task writes does not fit in the window, and a
6,144-token run showed what follows from working on it by memory. Pi's prompt and tool declarations
took 30% of every request. Checkpoints written by the model recalled names, not definitions, and
invented some. The summarizer generated more tokens than the work it summarized. Each part of the
file was written without the parts it called, and the result compiled but did not run. So a tiny
window works from disk instead. Everything in the Small windows section applies too, except where
noted there.

- **Lean prompt** (`src/provider/lean-prompt.ts`). Warp sets Pi's custom prompt to about 1,000
  characters: the files on disk are the truth, use the file view's names exactly, write a file of
  more than about `window / 100` lines as a skeleton of stubs and then fill one stub per edit, copy
  `oldText` from the view, and fix every problem before finishing. Pi then leaves out its own
  tools, rules and documentation sections. A user's own `SYSTEM.md` or `--system-prompt` is
  kept, and the mode does without it. The prompt also drops other extensions' tool guidelines. Pi's
  built-in tools are declared with one-line descriptions and no parameter descriptions, for that
  request only, so the prompt and tools take about 800 tokens instead of 1,840.
- **File view** (`src/provider/file-view.ts`). Each request ends with a `[Warp file view …]`
  message, read from disk at that moment, for every file the session wrote or edited, most recent
  first: variables, object fields, objects built, functions with parameters and lines, stubs exactly
  as on disk, and problems. Names never used are listed only once no stub is left: until then the
  stubs' callers do not exist yet, and listing them sent the model looking for those callers for
  ten turns. It takes at most a sixth of the window. When over that, it drops values, then the
  objects built, then parameters, then lines of its lists, but never a stub or a problem. Pi never
  stores it.
- **Step list** (`src/provider/steps.ts`). The model copies whatever its history shows. Shown its
  earlier edits with their code culled, it wrote the placeholders as its next edit. Shown its
  earlier reasoning, it repeated it word for word and read the same ten lines five times. So each
  request replaces the model's replies and their results with one `[Warp: your steps …]` message
  per run, one line per call (`edit game.html: replaced moveBall, update (76 lines now)`), the
  latest twelve. User messages stay in place. On the stalled request of that run the history went
  from 10,494 characters to 3,940. Pi still stores every call and result.
  Results are shown in full in the room the request has left once a third of the window is kept
  for the reply: the latest call's results first, then what the model read of files it has not
  changed since, newest first, skipping a read whose lines newer reads already show. A third is
  what the reply needs: filling eight stubs took 1,100 tokens of a 6,144-token window, and nine at
  once were cut off. Shown only its latest result, a model read a file's two halves by turns, each
  read hiding the other, for 30 turns. A read of lines read before, with no write to that file
  since, says so.
- **Culled history** (`src/provider/cull.ts`). At the end of each turn Warp replaces spent payloads
  in the stored session with Pi context edits, so Pi's own size estimate and the summarizer see the
  culled history. A `write` or `edit` loses its code as soon as it has run; its call keeps its id,
  name and path, with a `[Warp: N lines written; on disk and in the file view]` placeholder, and an
  edit keeps the first line of its old text, which names what it replaced. Once a later write or
  edit changes a file, its earlier reads become a reference; one turn later, other results over an
  eighth of the window keep their first line, earlier reasoning is dropped, and reply text keeps
  300 characters. User messages are never
  edited. A `write` or `edit` whose code starts with `[Warp:` is refused, so the model cannot copy
  a placeholder into a file.
- **Hybrid checkpoint** (`src/provider/tiny-compaction.ts`). The model summarizes the culled history,
  the previous checkpoint and the file view in at most six lines (`window / 24` tokens). Warp writes
  the rest from what it knows exactly: the user's requests verbatim, one line per tool call with any
  failure, and each file's lines, stubs and problem count, carried across checkpoints in their
  details. The checkpoint stays within an eighth of the window: later requests, then older steps,
  then the summary give way. If the summary fails, the checkpoint is written without it and the
  task goes on. Pi's threshold estimate counts the stored history, but the request lists it as
  steps, so a threshold checkpoint is skipped until the request is full. That is when the
  system prompt, the tools, the file view, the user's messages and the step lines, with a third
  of the window kept for the reply, leave less room than the least a result is cut to (a
  sixteenth of the window): the same room the step list shows results in. Two checkpoints in one
  run each left the next request no smaller and dropped what the model had read. Checkpoints for
  an overflow or `/compact` always run.
- **Completion gate** (`src/provider/completion-gate.ts`). When a run is about to settle with the
  model's answer, and a file written since the user's last message has stubs left or problems,
  Warp adds a message listing them and continues the run. It does this at most twice per request,
  and never after an abort.

## Limits

- One message larger than the window cannot be recovered: compaction summarises history,
  not the newest message. Pi's built-in tools cap their output well below a default window,
  so this needs a small `contextWindow` override to occur. It surfaces as Pi's overflow error.
- Warp keeps one live state: that of the last prompt it ran. A request that begins with that
  whole prompt prefills only what follows it; Pi reports the rest as cache reads. For a model
  with recurrent layers, such as Qwen3.8, that is the only reuse: a request that differs from
  the last prompt anywhere, even in its last token, prefills from zero, and the state settles at
  the end of the prompt, so the response is prefilled again with the request that replays it.
  Warp's small-window notes and cuts are therefore sent again with the requests that extend
  their own (`continuing()` in `src/runtime/sipp-warp.ts`). A pass that follows stopped
  reasoning in the same response changes the last message and the reasoning setting, so it
  prefills again. Settled branches are not kept (`warp.kv_cache_bytes: 0`), so a side request
  such as a compaction summary, returning to an older branch, or a compaction that rewrites
  history, prefills again.

## Verification

```sh
npm test   # compaction policy, window-full recovery and a stock-Pi session with a growing read loop
```

`/warp info` in a Pi session reports the context in use and the last request's usage.
