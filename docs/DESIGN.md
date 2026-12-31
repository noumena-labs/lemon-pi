# Design

```text
Stock Pi (TUI, agent loop, prompts, conversation, tools)
  -> pi-warp provider (conversion, streaming, compaction policy, metrics)
  -> WarpRuntimeCoordinator (one resident model; serializes generation, release and fitting)
  -> SippWarpRuntime (lazy UMA loading, chat with tools and reasoning, cancellation, cleanup)
  -> vendored Sipp Node binding (CUDA or Metal)
  -> Warp engine / local UMA
```

## Ownership

- **Pi** owns the system prompt, the conversation, compaction boundaries, checkpoints and the
  terminal. **Sipp/Warp** owns tokenization, chat templates, loading and inference. lemon-pi never
  builds a template or parses text as a tool call: Sipp renders tools through the artifact's own
  template and returns calls, reasoning and text apart.
- **Capabilities** come from the formats sealed in the artifact's `model_interface.serving`. Without
  a tool-call family, Pi's tools are refused (rebake, or use `--safe-mode`). Pi offers
  the reasoning levels the template declares, under the template's names (`thinking.efforts`, sent as
  `reasoningEffort`), and off only for switchable artifacts. A template that declares none of
  Pi's levels reasons at its default, shown as `high`. Pi's thinking budgets are ignored.
- **History** is normalized as Pi's own providers do: images become a placeholder, another model's
  reasoning becomes text, signatures are dropped, and aborted turns are left out. A failed tool result
  starts with `[Tool execution failed]`, because the Node contract has no error flag. Completed calls
  are validated as a group. Unknown stream kinds and required or named tool policies fail.
- **One request runs at a time.** Abort closes Pi's stream at once, cancels the run, and holds the
  native lease until cleanup settles; the next prompt waits up to five seconds for it. Session
  shutdown removes the endpoint.

## Vendored runtime

`vendor/sipp` holds complete Sipp packages and a manifest of the import (source revision, dirty
state, versions, targets); [development](DEVELOPMENT.md#updating-sipp) shows how to replace it. LFS
stores the native binaries. npm installs the packages through relative file dependencies. Setup and
`dev` compare the installed manifest with the vendored one, and replace the installed copy when they
differ. The check covers completeness, versions and LFS pointers; nothing is hashed, because it runs
at every Pi start.

Registration never initializes Sipp; the first load (a preload or the first prompt) does. It checks
the installed copy, pins the CUDA loader and registers the UMA. Load and device errors become stream errors; there is no fallback
runtime. Sipp's model registry is shared per user under `~/.sipp/store` (`SIPP_HOME` moves it).

Sipp calls in use:

- `new SippClient()`, `client.models.add([umaPath])`, `Endpoint.local(model, { runtime })`,
  `client.add(id, endpoint)` and `client.remove(id)`.
- `client.chat({ messages, tools, reasoning }, { endpoint, maxTokens, temperature, emitTokens: true })`.
  `client.prepareChat` takes the same arguments and measures the input. `run.tokens` yields
  `text`/`thinking` batches; `run.response` carries text, thinking, `toolCalls`, `finishReason`
  (`stop`, `length`, `tool_use`), usage and `localStats`. `run.cancel('caller_cancelled')` cancels.
- `getActiveBackend()` confirms CUDA after `SIPP_NODE_BACKEND=cuda` is pinned.
- Warp decodes greedily, and refuses sampling overrides, stop strings, grammars and media.

## Catalog

The catalog is `extensions/warp.json` under Pi's agent folder, as for Pi's own extensions:

```json
{ "version": 2, "models": [
  { "id": "qwen38-27b-gsq-rco-iq3s-mtp", "artifactPath": "D:/models/qwen.uma", "fitted": true, "contextWindow": 124928 }
] }
```

Only version 2 is accepted. Relative paths resolve against the catalog's folder; URL and UNC paths
are refused. Pi reads it again at session start and before each `/warp` command. The UMA reader
checks the header, tables, ranges and BLAKE3 digests of the sections it reads (manifest, target,
model_interface, weight_table, execution_space); it never reads the weights. The model ID comes from the UMA
family, with a build suffix on a collision.

## Fitting the window

Warp allocates a session in full for its window (KV cache, prefill planes, scratch), whatever the
prompt length. For `minicpm5-2b-bf16` a 32K window takes 2.6 GiB and a 128K window 10.4 GiB, beside
4.69 GiB of weights. So the window is fitted to the GPU, never assumed:

1. A new model has no window. Until its first load, Pi plans with 32,768 tokens (or the UMA maximum).
2. The first load passes the free memory, less `gpu-reserve`, as `engines.warp.device_memory_bytes`, without
   `n_ctx`. Warp sizes the largest session that fits beside the weights without allocating it.
   lemon-pi reads the window from `prepareChat` and saves it (`fitted: true`) without reloading.
3. Later loads state the window as `n_ctx`. Warp loads it, or refuses with the bytes needed and
   free; it never shrinks it. When Warp refuses a fitted window, because less memory is free or a new
   Sipp build needs more, lemon-pi fits the window again, saves it and says so.

A stated window (`--context`) is never refitted. Changing the pool, the GPU or the tuning drops a
fitted one. `warpRuntimeConfig` in `src/runtime/sipp.ts` builds the options for both kinds of load,
including the UMA tuning, which is part of the load key.

The prefix pool is off (`engines.warp.kv_cache_bytes: 0`). At 124,928 positions on a 24 GiB card, Sipp's
automatic pool cut short-prompt decode from about 75 to 15–40 tok/s, and a request that extends the
last prompt reuses the live state anyway. `config tune` runs in the same slot as fitting, one load
per window, and saves results per build and GPU under `~/.sipp/tuning`.

## Context management

| Pi mechanism | Trigger | What lemon-pi supplies |
| --- | --- | --- |
| Threshold compaction | usage plus a chars/4 estimate exceeds `contextWindow - reserveTokens` | exact `usage` from Warp, and the allocated `contextWindow` |
| Overflow recovery: drop, compact, retry once | the error reads as an overflow | Sipp's `context_length_exceeded: N input + M output tokens exceeds C context tokens`, unchanged |
| Length recovery: drop, compact, retry once | a `length` stop below `maxTokens` | `maxTokens = contextWindow`, so every `length` stop is a full window |

An overflow costs one tokenization, and no error reloads the model, so compact-and-retry is fast.

**Responses** have no limit of their own. Each turn measures its input with `prepareChat` and runs
with the room left as `maxTokens`. An input that alone overflows still asks for one token, so Sipp's
overflow error reaches Pi. Reasoning that repeats itself is stopped (see below); a loop in the answer
itself runs until the window is full (Esc stops it).

**Cut-off replies** in windows above 32,768 tokens are nearly always reasoning that never reached a
step. Pi's length recovery stops after one retry, when there is nothing to compact, or when the reply
hit an output limit of its own. The completion gate (`src/provider/completion-gate.ts`) then leaves
the reply out of the context with a `context_edit`, says that no step was taken
(`warp-gate-cutoff`), and continues the run. It does so at most twice in a row; a tool call that ran
starts the count again. A cut-off text answer is kept as it is.

**Compaction settings** are scaled to the window in Pi's `settings.json` by `compactionSettings()` in
`src/provider/models.ts`. Above 16,384 tokens:

```text
keepRecentTokens = contextWindow / 8
reserveTokens    = min(max(contextWindow / 8, responseReserve + min(4096, contextWindow / 8)),
                       contextWindow - contextWindow / 4 - contextWindow / 8)
responseReserve  = min(16384, max(1, contextWindow / 4))
```

Pi's defaults assume a huge window: at 32K they keep more history than the threshold allows, and
below 16K they compact every turn. An eighth lets the history after a checkpoint outgrow the kept
tail, so a compaction always has something to summarize. `reserveTokens` also covers the next tool
result, which Pi does not estimate. Setup writes values for the smallest window and then keeps your
edits. At 16K or less, `reserveTokens` is only an eighth: Warp writes checkpoints itself, and Pi's
threshold is the backstop.

**Summaries** use Pi's helper through `session_before_compact`, with reasoning off where it is
switchable. The prose targets `min(4000, responseReserve)` characters. Pi sets no output limit,
because thinking could use it up before the summary is written. With thinking off, Warp sets one:
four fifths of the reserve, so a summary that repeats itself stops. A summary cut off there is kept
to its last complete line, and a warning is shown. Pi refuses such a summary; Warp keeps it, because a
summary is decoded at temperature 0 and another attempt writes the same text. A marker stands where the
text stops, after trimming. The place matters: in live runs the model then found the next step in the
files, but it repeated finished steps when the marker came first, or when the missing sections were
copied from the checkpoint before it. A list item repeated within a section
is kept once. Pi's update prompt preserves every item, so each checkpoint grows; one longer than an
eighth of the window (`checkpointChars()`) loses its oldest completed items, then decisions, then
context, but keeps the goal, work in progress, blockers and next steps. If compaction fails (no text,
a tool call, an error), the history is kept, the run stops, and a gate blocks generation until
`/compact` succeeds or a new session starts.

### Reasoning that does not end

Sampled reasoning can fall into a loop, and a reply cut off while thinking takes no step. In a
request with tools, `complete()` in `src/runtime/sipp-warp.ts` stops reasoning that repeats itself
(`src/runtime/repeated-lines.ts`: five lines in a row, each written three times) or passes a third of
the room. The reasoning before the repeat goes on the last message, and a second run without
reasoning, or at a lower level where it cannot be off, acts on it. A message alone does not help: the
same reasoning leads back into the loop. Pi stores one reply without the repeat. The second run
prefills the prompt again where the model has recurrent layers.

### Small windows

In 32,768 tokens or less (`smallWindow()` in `src/provider/small-window.ts`), one reply can fill the
window, and Pi's stock recovery then stops the task. For requests with tools, the runtime
(`src/runtime/sipp-warp.ts`) adds:

- **Output room:** the last message states the room left and a size for each call; above 16K it
  asks for a large file as an outline of `STUB` lines first. Requests that extend this one send the
  note again.
- **Replay cuts:** the largest replayed texts are cut in the middle with a `[Warp: …]` line, earlier
  reasoning and old call arguments first, until a reply has three eighths of the window (tool
  results only until a quarter). Tiny windows are never cut.
- **Passes:** up to three runs per response. Reasoning is stopped as above and handed to a
  run without reasoning. A run whose call the window cut off (`lostCall()`) runs again,
  asking for a part half the size.
- **Repeats:** when a context comes back, the model is told which calls it already made from it.

What Warp says about files (`src/provider/outline.ts`, `src/provider/file-check.ts`):

- **Outline:** the lines that define something, quoted from disk with their line numbers:
  definition keywords (`function`, `def`, `class`, `struct`, `fn`, `type` and the like), block
  headers with a signature, top-level assignments (a literal that closes within twelve lines on one
  line), and Markdown headings. Nothing is inferred, so nothing said about a file can be false.
- **STUB lines:** any line with `STUB` that the session wrote marks unfinished work.
- **Syntax:** only JavaScript that is certainly a script (`.js` and `.cjs` non-modules, inline
  `<script>`) and JSON are parsed, with bare STUB lines masked. Correctness is the model's to check.
- A write or edit result gets one line (length, syntax, STUB lines left) when Warp has a syntax or
  STUB check to report. An edit that
  matched nothing gets the closest file lines. Checkpoints in 16K–32K windows add a `## File State`
  section built from disk.

In 16K–32K windows (`src/provider/compaction.ts`), the summary shares its eighth of the window with
File State. Partial edits, the output and repeat guards, and the continuation gates stay off until the
current request hits a trigger (`smallWindowEscalated()`): a `length` stop, a cut-off
summary (`cutOffMarker`) or a session-written STUB.

### Tiny windows

At 16,384 tokens or less (`tinyWindow()`), the files a task works on do not fit in the window. Three
rules apply:

- **The model keeps its own turns.** When the next reply would lack room, Warp writes a checkpoint in
  their place, from the session and from disk.
- **Warp quotes; it does not interpret.** It shows lines of files with their numbers, and asks for a
  fix only where it is certain: a session STUB left, or JavaScript or JSON that does not parse.
- **Correctness is the model's to check**, with its shell, tests or compiler.

The model acts on stated facts and ignores advice; a plan in its reasoning is lost at the next
checkpoint, so plans go into STUB lines on disk.

Rejected approaches: Pi's history with model-written summaries (costlier than the work); rebuilding
each request from a list of steps (every request read as the first); asking the model to keep notes
(it wrote none); heuristic JavaScript checks and a stand-in browser (false reports on ordinary code);
JavaScript facts in the file view (replaced by the language-neutral outline); a "no file changed in N
steps" line (no effect).

Mechanisms:

- **Lean prompt** (`src/provider/lean-prompt.ts`): a custom prompt of about 1,400 characters, with
  no language or program type, replaces Pi's tool, rule and doc sections. Tools get one-line
  descriptions, so prompt and tools take about 1,000 tokens instead of 1,840. A user's `SYSTEM.md` or
  `--system-prompt` is kept.
- **Reasoning** (`replayedReasoning` in `src/provider/small-window.ts`): replayed whole up to an
  eighth of the window. Longer reasoning is dropped after a write, an edit or a guard refusal, and
  sent as its last eighth after a read. Replaying it keeps the next request's prefix reusable.
- **Checkpoint** (`src/provider/checkpoint.ts`): when the next request would leave the reply less
  than a quarter of the window (sized with `calibratedCharsPerToken()`, 1.8–2.4), Warp writes a Pi
  compaction without asking the model. Within a fifth of the window it holds: the user's requests;
  the last eight steps, one line each, with an `Already read since last change:` line; an excerpt of
  the latest shell output (failing commands first); the file view; and the next certain work item.
  Up to three recent exchanges without file changes stay verbatim when the headroom allows.
- **File view** (`src/provider/file-view.ts`): for each written file, its length, syntax, outline and
  session STUB lines. It shrinks in fixed steps, but never drops a stub or a syntax error.
- **Bounded results** (`src/provider/tiny-guard.ts`): a turn's reads and passing commands share an
  eighth of the window (`readChars()`). A failing command gets a sixth (`turnChars()`) and keeps its
  first and last lines.
- **Repeated reads and calls** (`sameRuns`, `readRepeatCount`): a read already shown unchanged is
  refused once. A call that returned the same output twice is not run a third time. A read mostly
  covered twice on an unchanged file is refused once (checked against disk by `readMatchesDisk()`).
  Asked again at once, the call runs.
- **Edits** (`src/provider/file-check.ts`): the parts of an edit that match are applied, and the
  result names the rest. Two slips are mended: a STUB comment worded differently, and an unmatched
  first or last line. A write that starts with one of Warp's notes is refused.
- **Completion gate** (`src/provider/completion-gate.ts`): an answer that leaves a session STUB or a
  parse error gets a `warp-gate` message, and the run continues, at most twice per request.
- **Cut-off replies** (`cutOffReply` in `src/provider/checkpoint.ts`): Pi's own retry does not always
  run, so a reply cut off after three passes that lost a call or left unfinished work continues from
  a fresh checkpoint (`warp-gate-cutoff`, two attempts in a row, reset by a successful edit).

At 6,144 tokens, the prompt and tools take about 1,000 tokens, a checkpoint up to 1,228, and a
turn's reads up to 768, so two or three targeted reads fit between checkpoints.

### Limits

- A single message larger than the window cannot be recovered; it ends in Pi's overflow error.
- Warp keeps only the last prompt's live state. For a model with recurrent layers, such as Qwen3.8,
  any request that differs from it prefills from zero. So Warp sends its notes again with the
  requests that extend them (`continuing()` in `src/runtime/sipp-warp.ts`). Side requests, such as a
  summary or an older branch, prefill again.
- Tool calls arrive only when a reply ends, so a long edit looks like a hang.

## Metrics

Metrics keep only the current and last request's timing, identity and counts, never prompt or output
text. Unknown counts become Pi's required zeros at the boundary.
