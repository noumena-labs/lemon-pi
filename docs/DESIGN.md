# Design

```text
Stock Pi (TUI, agent loop, prompts, conversation, tools)
  -> pi-warp provider (conversion, streaming, compaction policy, metrics)
  -> WarpRuntimeCoordinator (one resident model; serializes generation, release and fitting)
  -> SippWarpRuntime (lazy UMA loading, chat with tools and reasoning, cancellation, cleanup)
  -> repository-vendored Sipp Node / CUDA or Metal binding
  -> Warp engine / local UMA
```

## Ownership and capabilities

Pi owns system-prompt assembly, conversation storage, compaction boundaries, checkpoint persistence
and terminal behavior. Sipp/Warp owns tokenization, chat templates, loading and inference. pi-warp
neither assembles model templates nor parses text as tool calls. Sipp renders tools and call history
through the artifact's own chat template and returns completed calls with ids, reasoning and answer
text separately; results go back naming the call they answer.

Tool and thinking capabilities are read from the formats sealed in the artifact's
`model_interface.serving` record, so an artifact without a tool-call family reports none and Pi's
tool definitions are refused (rebake it, or use safe mode for text chat). Thinking output support and
switchability are distinct. Pi `high` means model-default thinking; Pi's lower levels are offered only
where the artifact's template declares a level of that name (`thinking.efforts`), sent as the
request's `reasoningEffort`, and Pi's thinking budgets are otherwise ignored. Only switchable
artifacts offer off; non-switchable artifacts omit the Sipp reasoning override entirely.

History is normalized as Pi's own providers do: images become Pi's omission placeholder, another
model's reasoning becomes text, opaque signatures are dropped, and aborted or failed turns are left
out. Successful tool results preserve text exactly; failures prepend `[Tool execution failed]` and a
newline because the Node contract lacks an error flag. Completed calls are validated as a group
before being emitted. Unknown stream kinds and unsupported required/named tool policies fail
explicitly. `--safe-mode` disables tools.

The extension registers a complete provider with ambient empty auth and zero inference costs. Pi
types remain in provider code; Sipp types remain in the runtime adapter. One request runs at a time.
Partial messages follow Pi's event protocol and finish with exactly one terminal event. Abort closes
Pi's stream immediately, forwards cancellation, suppresses late deltas and retains the native
concurrency lease until cleanup settles. A following prompt can wait up to five seconds for that
cleanup; overlapping active requests still fail. Session shutdown cancels and removes the native
endpoint. Loaded resources are reused between requests.

## Repository-vendored runtime

`vendor:sipp` invokes the upstream staging script, never a compiler. It copies complete packages into
temporary repository-local staging, rewrites platform dependencies to relative file paths, validates,
and replaces the old vendor directory with rollback on swap failure. The manifest records source
revision/dirty status, import time, versions and targets. LFS handles native binaries; model weights
are never included.

npm installs copies using relative file dependencies. The installed copy keeps the manifest of the
import it came from; setup/dev compare it with the vendored manifest and atomically replace the owned
packages when it differs, which covers unchanged-version updates. Validation is completeness,
matching versions and an unmaterialized-LFS-pointer check. Nothing is hashed: it runs on every Pi
start, and the native library alone is over 150 MB.

Registration and readiness do not initialize the native library or model. The first Pi prompt
verifies installed provenance, pins the CUDA loader, registers the UMA and supplies the same context
to Sipp as Pi. Loading and device errors propagate as stream errors. No fallback runtime or model
download is used. Sipp's model registry is shared per user under `~/.sipp/store` (`SIPP_HOME` moves
it), so opening a new project does not register and hash the artifact again.

## Sipp API in use

- `new SippClient()`, `client.models.add([umaPath])`, `Endpoint.local(model, { runtime })` and
  `client.add(id, endpoint)`; `client.remove(id)` releases the endpoint.
- `client.chat({ messages, tools, reasoning }, { endpoint, maxTokens, temperature, emitTokens: true })`: the input
  is what the template renders, the options how the run goes. `client.prepareChat` takes the same arguments;
  each turn measures its input with it and runs with the room the window leaves as `maxTokens`.
  `run.tokens` yields `text`/`thinking` batches; `run.response` carries final text, thinking,
  `toolCalls`, `finishReason` (`stop`, `length`, `tool_use`), usage and `localStats`.
- `run.cancel('caller_cancelled')` cancels. `getActiveBackend()` verifies CUDA after pinning
  `SIPP_NODE_BACKEND=cuda`; inherited native-path overrides are cleared before loading.
- Sipp routes `SourceFormat::Uma` to the Warp engine. Warp decodes greedily and refuses sampling
  overrides, stop strings, grammars and media rather than ignoring them.

## Catalog

Configuration is `extensions/warp.json` under Pi's agent directory, the convention Pi's own
extensions follow; Pi has no per-extension settings. The catalog accepts version 2 only and holds
separate artifact paths and context windows for each model:

```json
{ "version": 2, "models": [
  { "id": "qwen38-27b-gsq-rco-iq3s-mtp", "artifactPath": "D:/models/qwen.uma", "fitted": true, "contextWindow": 124928 }
] }
```

Relative artifact paths resolve against the catalog's directory; URL and UNC sources are rejected.
Pi re-reads the catalog at session start and before each `/warp` command.

The metadata reader validates the UMA header/schema, bounded table and metadata ranges,
non-overlap, required fields and BLAKE3 section digests. It reads manifest, target, model_interface
and execution_space (for tuning domains), never the weight arena. Pi's readable model ID comes from
the UMA family; a build suffix distinguishes collisions. Revision and build hashes remain internal
identities.

## Fitting the window

The context window is fixed for the life of the loaded model and is the same number Pi is told and
Sipp allocates (`n_ctx`). Warp allocates a session in full for that window: KV cache, prefill planes
and scratch all scale with it, whatever the prompt length. For `minicpm5-2b-bf16` that is 85,126
bytes per token beside 4.69 GiB of weights:

| window | session | with weights |
| --- | --- | --- |
| 32,768 | 2.60 GiB | 7.3 GiB |
| 65,536 | 5.20 GiB | 9.9 GiB |
| 131,072 | 10.39 GiB | 15.1 GiB |

So the window is fitted, never assumed. A model is set up without one, and its first load fits it:
the free memory less the GPU reserve (`gpu-reserve`, 512 MiB by default, where Sipp's own
`warpDeviceBudget` would keep a share of the card: a sixth on a WDDM card) goes to Sipp as
`warp.device_memory_bytes` with no `n_ctx`. Warp sizes the session without allocating it, serves the
largest window that fits beside the weights, and the window it chose is read from `prepareChat`. The
coordinator re-keys the resident model to that window and the catalog saves it (`fitted: true`), so
saving does not reload. Until then Pi plans with a provisional window of 32,768 tokens (or the UMA
maximum, if smaller). `--context` states a window instead, and a stated window is never refitted.

Fitting and loading build their Sipp runtime options with one function, `warpRuntimeConfig` in
`src/runtime/sipp.ts`, including the entry's UMA tuning (`warp.tuning`), which Warp fits the window
with; tuning is part of the load key. Changing the pool, the GPU or tuning drops a fitted window.
At run time the saved window is stated as `n_ctx` with the same budget; what the window leaves goes
to longer prefill submissions. Warp serves it or refuses the load with the bytes it needs and the
bytes that remain; it is never shrunk. That check is against the memory free at that moment, so when
other processes hold more than at fitting, the load fails with that message instead of running the
GPU out of memory. A missing window or a different artifact build is a configuration error.

The prefix-state pool is off (`warp.kv_cache_bytes: 0`): at 124,928 positions on a 24 GiB card
Sipp's automatic pool cut short-prompt decode from about 75 to 15-40 tok/s, and a request that
extends the last prompt continues the live state without it. `config tune` measures decode windows
in the same maintenance slot fitting uses, one load per candidate, and saves results per UMA build
and GPU under `~/.sipp/tuning`. On a Windows display (WDDM) GPU, too small a reserve lets Windows
page the model out to shared memory when other applications grow, which slows decode several times;
shared memory above zero on the model's process is the sign.

## Context management

Warp supplies exact usage, recognizable overflow errors, and a bounded summary policy through Pi's
supported compaction hook.

| Pi mechanism | Trigger | What pi-warp supplies |
| --- | --- | --- |
| Threshold compaction before each assistant turn | last reported usage, plus a characters/4 estimate of newer messages, exceeds `contextWindow - reserveTokens` | exact `usage` from Warp on every successful response; the allocated `contextWindow` |
| Overflow recovery: drop the failed response, compact, retry once | the error message reads as a context overflow | Sipp's error text, unchanged: `context_length_exceeded: N input + M output tokens exceeds C context tokens`, with the counts attached as a `context_length_exceeded` diagnostic |
| Length recovery: drop the response, compact, retry once | a `length` stop below the model's `maxTokens` | `maxTokens` set to the window, so every `length` stop is a full window (see Responses) |

Warp checks the rendered request against the window before it allocates a session, so an overflow
costs one tokenization. The loaded endpoint is released only when the Pi session shuts down: an
overflow, a failed generation or Esc never reloads the model, which keeps Pi's compact-and-retry
fast.

### Compaction settings

Pi's defaults, `reserveTokens: 16384` and `keepRecentTokens: 20000`, assume a very large window. At
32K they compact at half the window and keep more recent history than the threshold allows, so there
is nothing left to summarize; below 16K they compact every turn. Warp scales them to the window in
Pi's `settings.json`:

```text
keepRecentTokens = contextWindow / 8
reserveTokens    = min(max(contextWindow / 8, responseReserve + min(4096, contextWindow / 8)),
                       contextWindow - contextWindow / 4 - contextWindow / 8)
responseReserve  = min(16384, max(1, contextWindow / 4))
```

`compactionSettings()` in `src/provider/models.ts` computes this rule. Pi never cuts earlier than the
previous checkpoint's kept tail, so a compaction finds something to summarize only once the history
after that tail outgrows `keepRecentTokens`; an eighth lets that history grow past the limit before
the prompt and the response room outgrow the window. `reserveTokens` covers the room kept for a
response plus what the next tool result adds, because Pi only estimates messages newer than the last
response; scaling that allowance to an eighth of a small window keeps compaction from coming due again
as soon as it finishes. An estimate it misses ends in the length recovery above, not an overflow.

Fresh development agents receive values for the smallest configured window; later setup runs
preserve Pi settings. Warp also narrows summary boundaries for the selected model when a session
switches context sizes, keeping at least one eighth of the window for a new prompt. A window of
16,384 tokens or less reserves only an eighth: Warp writes that window's checkpoint itself when a
reply would lack its room (see Tiny windows), and Pi's threshold is the backstop.

### Responses

A response has no limit of its own. Warp allocates nothing for output, so the only bound is the
window: before each turn `src/runtime/sipp-warp.ts` measures the rendered input with `prepareChat`
and runs it with the room that is left (`contextWindow - inputTokens`) as Sipp's `maxTokens`. A
response ends at the model's stop token, after its tool calls, or when the window is full. Pi sets a
limit of its own only for summaries, and the runtime holds that to the room left too. An input that
alone outgrows the window still asks for one token, so Sipp's overflow error reaches Pi's overflow
recovery unchanged.

Warp tells Pi `maxTokens = contextWindow`, the convention of Pi's own llama provider, so every
`length` stop reads to Pi as one the window ended: Pi drops the response, compacts and retries once,
and a second full window ends the run with Pi's message. Sipp discards a tool call cut off partway, so
nothing in such a response could be continued anyway. The compaction reserve keeps `responseReserve`
tokens free, so a full window takes a response longer than that, or one that loops: Warp decodes
greedily and Sipp does not detect repetition, so a loop runs until the window is full. Esc stops it.

### Summaries and failure recovery

Manual, threshold and overflow compaction use Pi's exported summary helper through
`session_before_compact`. Warp disables reasoning for summaries only when the artifact declares it
switchable; normal responses keep the session's thinking setting.

Summary prose targets `min(4000, responseReserve)` characters, divided between history and
turn-prefix summaries when both are needed. Pi's file-operation appendix is excluded. Instructions
prioritize the task, constraints, verified findings, unresolved work and next actions. This is prompt
guidance: complete summaries over the target are accepted without retry, and truncated only in a
small window. A summary that hits its output token limit gets one fresh attempt with half the prose
target. Pi updates a previous checkpoint with a prompt that preserves every item it holds, so the
retry hands the previous checkpoint over as history under Pi's initial-summary prompt instead, and the
checkpoint can shrink. Empty output, tool calls, provider errors and cancellation do not retry.
Outside a small window, incomplete checkpoints are never saved.

If compaction fails, the extension preserves history and stops the active run. A provider gate
blocks normal generation and further automatic compaction until `/compact` succeeds or a new session
starts, so a fresh prompt cannot bypass the stop with a new abort signal. Manual compaction can still
use the loaded runtime; it clears the gate only after Pi persists a successful checkpoint. If
`/compact` keeps failing, start a new session with a concise handoff. Cumulative read/modified file
metadata is carried forward explicitly for extension-produced checkpoints.

### Small windows

In a window of 32,768 tokens or less (`smallWindow()` in `src/provider/small-window.ts`) one reply
can use up the whole window, and Pi's system prompt and tools alone can take a third of it. Stock
recovery then stops the task: Pi compacts and retries once, finds nothing to compact when the history
since the last checkpoint is one reply, and skips compaction without a message. Warp instead keeps
each response within the window and keeps the checkpoint small. Larger windows keep everything above
unchanged.

In the runtime (`src/runtime/sipp-warp.ts`), for requests that offer tools:

- **Output room.** The final user or tool message states the room the window leaves and a size for
  each tool call. Above 16K tokens it also asks for a large file as an outline first: every
  declaration, and each function or section as one line marked `STUB` that says what it must do, then
  one or two per edit. The note goes on the last message, not the system prompt. Pi never stores it,
  so Warp sends it again with the requests that extend this one (see Limits).
- **Replay cuts.** Pi sizes recent history at four characters a token, so its kept tail can fill the
  window by itself. The largest replayed texts are cut in the middle at line boundaries, for that
  request and the ones that extend it, with a `[Warp: …]` line naming the lines not repeated and
  saying the file itself is unchanged. Earlier reasoning and the arguments of calls that already ran
  go first, until a reply has three eighths of the window; a tool result the model asked for is cut
  only until a reply has a quarter. A request that still leaves less runs in passes all the same. A
  tiny window is never cut.
- **Passes.** One response may take up to three Sipp runs. Reasoning that passes a third of the room
  (sized at 2.4 characters a token in a tiny window, 3 above 16K) is stopped and handed to a run
  without reasoning that acts on it. A run that loses its tool call runs again, asking for a part half
  the size of the last, with earlier stopped reasoning cleared so it can re-plan a smaller call. Sipp
  streams text and reasoning but returns a call only once it finishes, so a run whose output mostly
  never streamed is a call the window cut off (`lostCall()`). Each shows as a `[Warp: …]` line in the
  response's reasoning, which Pi keeps with it.
- **Repeats.** Warp decodes greedily, so a task can loop between the same calls. Per session, Warp
  remembers the calls made from each context (call ids and replayed reasoning ignored). When a context
  comes back, the model is told which calls it already made from there.

What Warp says about a file (`src/provider/outline.ts`, `src/provider/file-check.ts`):

- **Outline** (`src/provider/outline.ts`). A file written in parts is written from checkpoints, not
  from the code already there. So Warp shows the model an outline of each file the session wrote or
  edited: the lines that define something, each with its line number (and `start–end` span when
  multi-line), quoted as they are on disk. Truncated lines never split an identifier, and minified
  single-line definitions over 100 characters collapse to their signature header up to `{`. Nothing is
  inferred from them, so nothing Warp says about a file can be false; a rule that misses costs one line
  too many or too few. A line is in the outline when it
  - starts, after its indentation and modifiers, with a definition keyword (`function`, `def`,
    `class`, `interface`, `struct`, `enum`, `trait`, `impl`, `fn`, `func`, `type`, `module`,
    `namespace`);
  - is a block header with a signature and no keyword (`load(path) {`), which is a method in a C-like
    language, and not a control statement;
  - is at top level (column 0, or at the base indentation of an indented inline HTML `<script>`) and
    gives a name a value (`const W = 800`, `LIMIT = 10`). A literal that closes within twelve lines is
    shown on one line, so the fields of a shared object are visible in any language;
  - is a heading, in a Markdown file.

  **STUB lines.** A long file is written as an outline first, with one comment line marked `STUB` for
  each part still to write. Any line containing the word is one, in any language. Only the STUB lines
  the session itself wrote are counted (read from its `write` and `edit` calls).

  **Syntax.** Warp checks JavaScript it can be certain about (`.js` and `.cjs` files that are not
  modules, and inline `<script>` blocks in HTML) and JSON (`JSON.parse`). An error that only a module
  or a function body explains (a top-level `await` or `return`, an `import`) is not reported. When an
  uncommented `STUB` line fails parsing first, Warp checks the script with bare `STUB` lines masked so
  a real syntax error later in the file is not hidden. Other languages are not checked. Whether the
  code is right is the model's to check with its tools.
- **After each write and edit** (`src/provider/file-check.ts`). The tool result gets one line: the
  file's length, `syntax OK` or the syntax error with its line quoted, and the STUB lines left by line
  number, or `no STUB left`. A file Warp did not compile, in a session that wrote no stub, gets no line.
- **After an edit that matched nothing.** In any small window, Warp quotes the file lines closest to
  its `oldText`, or the lines where a repeated `oldText` begins, so the next edit can copy them.
- **In each checkpoint** (16K–32K tokens). The file view (below) of every written file is appended as
  a `## File State` section, rebuilt from disk at each compaction.

In compaction (`src/provider/compaction.ts`), above 16K tokens:

- **Checkpoint cap.** Summary instructions ask for one-line items, the latest three completed ones,
  and, under In Progress, the parts of each file still to write or fill. The summary and the File
  State section share an eighth of the window (`checkpointChars()`); a summary over its part is
  trimmed: the oldest completed items, then the oldest decisions, then the last critical-context and
  constraint items, each section noting how many it lost. The goal, work in progress, blockers and
  next steps stay whole.
- **Cut-off summaries.** When the shorter retry also reaches its output limit, the checkpoint is kept
  to its last complete line, with a note, rather than failing and stopping the task.

A call cut off at the limit cannot be recovered: Sipp does not return its text. When every pass of a
response loses its call and Pi's one compact-and-retry has nothing to compact or is skipped, Warp
continues the run from a fresh checkpoint (see "Cut-off replies" under Tiny windows). In 16K–32K
windows, Warp leaves sessions on stock Pi until an objective trigger occurs on the current request
(`smallWindowEscalated()` in `src/provider/small-window.ts`): a `length` stop, a cut-off summary
(`cutOffMarker`), or a session-written `STUB` line. Once triggered on that request, partial edits,
window-scaled output/repeat guards, and the completion and cut-off continuation gate activate without
changing the system prompt; the next unrelated user request starts clean again.

### Tiny windows

At 16,384 tokens or less (`tinyWindow()`) the files a task works on do not fit in the window. What
Warp does there rests on three rules.

- **The model keeps its own turns.** Its recent replies and their results stay exactly as it made
  them. When the next reply would lack room, Warp writes a checkpoint in their place, itself and at
  once, from the session and from disk.
- **Warp quotes; it does not interpret.** What it shows of a file is lines of that file with their
  numbers. It asks the model to fix only what it is certain of: a STUB line the session wrote that is
  still there, and JavaScript or JSON that does not parse.
- **Correctness is the model's to check.** It has a shell: it can run the code, its tests or a
  compiler. Warp does not stand in for those.

The model acts on what Warp states as fact and ignores what it is only advised to do. A plan kept in
its reasoning is lost at the next checkpoint, so plans go into STUB lines on disk. A read must
survive the checkpoint after it, and a line Warp names must be shown, or the model reads the file to
find it.

Rejected approaches, so they are not built again:

- Pi's own history with model-written summaries: parts written apart did not see each other, and the
  summaries cost more tokens than the work.
- Rebuilding the request every turn from a list of the model's steps: every request read as the first
  one, and the model repeated reads.
- Asking the model to write notes for itself: it wrote none.
- Heuristic JavaScript checks (undeclared calls, unset properties, unused state) and a stand-in
  browser that ran the page: they assumed one self-contained browser file and reported false
  problems in ordinary scripts.
- JavaScript facts in the file view (variable values, keys, unused names): replaced by the outline,
  which is the same for every language.
- A "no file has changed in N steps" line in the checkpoint: it changed nothing.

Mechanisms:

- **Lean prompt** (`src/provider/lean-prompt.ts`). Warp sets Pi's custom prompt to about 1,400
  characters. It names no language and no kind of program: the files on disk are the truth; the file
  view shows the lines that define something, with their numbers; a new file of more than about
  `window / 100` lines is written as an outline with shared constants/state and coarse STUB items,
  then filled a few per edit; what is planned and not written goes into a STUB line; `oldText` is
  copied exactly, and earlier helpers are read before guessing their fields or return values; a read
  returns what fits, and a search comes before reading a file through; a bug is fixed in the step that
  notices it; Warp checks only that JavaScript or JSON parses and that no STUB is left. On Windows one
  more line says that `bash` is a Unix shell (`rm`, not `del`) and that scratch files belong in the
  working directory, not in `/tmp`. Pi then leaves out its own tools, rules and documentation
  sections. A user's own `SYSTEM.md` or `--system-prompt` is kept. Pi's built-in tools are declared
  with one-line descriptions and no parameter descriptions, for that request only, so the prompt and
  tools take about 1,000 tokens instead of 1,840.
- **Reasoning** (`replayedReasoning` in `src/provider/small-window.ts`, `src/provider/messages.ts`). A
  reply's reasoning is sent again with it, whole, when it is at most an eighth of the window. Longer
  reasoning of a reply that wrote or edited is left out: what it planned is on disk and in the file
  view. Reasoning of a reply whose calls were all refused by a Warp guard is also left out, so greedy
  decoding does not echo a refusal's reasoning across turns. Longer reasoning of a reply that only
  read or ran something is sent as its end, an eighth of the window from a line or sentence start,
  since what it found is nowhere else and its conclusion comes last. Warp reuses its live state only
  for a request that begins with the whole prompt before it, and that prompt ends where the reply's
  reasoning starts, so replayed reasoning also keeps the next request's prefill short.
- **Checkpoint** (`src/provider/checkpoint.ts`). At the end of a turn that called tools, Warp sizes
  the next request using a characters-per-token ratio calibrated from the latest turn's exact Warp
  usage (`calibratedCharsPerToken()`, clamped to `[1.8, 2.4]`, defaulting to 2.4). If it would leave
  the reply less than a quarter of the window, Warp writes a checkpoint as a Pi compaction, itself and
  at once. No request goes to the model, so it costs no prefill and states nothing that is not in the
  session or on disk. It holds, within a fifth of the window (accounting for `keptNote` before sizing
  the file view):
  - the user's requests, verbatim;
  - the latest steps taken (capped at eight lines), one line per call
    (`edit store.py: replaced "def save(path, items):" (12 lines now)`), using the actual clamped line
    range returned for `read` calls, with a merged `Already read since last change:` coverage line
    whenever a file was read twice or more since it last changed on disk (verified against disk across
    shell calls);
  - a compact verbatim excerpt (up to 700 characters, halved when STUBs remain) of the active shell
    command's output when no file changed after it and its exchange is not kept verbatim, preferring
    an unfixed failing command (`isError: true`) over later passing lookups such as `grep`, stripping
    divider lines and repeated working-directory prefixes, and keeping diagnostic lines across
    multi-failure runs; or a one-line reminder to re-run it if a failing command was followed by a
    later edit;
  - the file view (below), read from disk at that moment (modified files first, then up to three
    recently read files in any remaining budget, or the full budget when no file is modified yet);
  - the next piece of work, where Warp is certain of one: a file that does not parse (saying the line
    is quoted above so no read is needed), or the first STUB line left (quoted as exact `oldText`).

  Older steps give way first beyond the latest eight (and whenever over share); the latest three
  always stay. Recent exchanges stay as the model made them when they leave enough headroom: an
  exchange that only changed files stays alone and only within a fifth of the window. During
  investigation (reads, searches, commands, failed or partial edits), up to three trailing non-change
  exchanges stay together with tiered headroom floors (three need 7/16 of the window, two need 3/8,
  one needs a quarter), so cross-section reads survive together without thrashing checkpoints. A
  tiny-guard refusal is never kept alone without the exchange it refers to. The checkpoint says that
  the kept steps are done, that they are the last ones listed and that the view already includes
  them. A turn that called no tool is the run's answer and is never checkpointed. Pi's own threshold
  is set to an eighth of the window and acts as a backstop. When Pi asks (threshold, overflow or
  `/compact`), Warp writes the same checkpoint; after an overflow or `/compact` nothing before it is
  kept. Pi holds the limits it read when it started, so after Warp changes them it asks too early
  until `/reload`; when Pi asks well below Warp's limit, Warp says so once a session.
- **File view** (`src/provider/file-view.ts`). For every file the session wrote or edited, most
  recent first: its length, `syntax OK` or the syntax error with its line quoted, its outline as
  `line: text` (or `start–end: text` for multi-line definitions), and the STUB lines the session
  wrote, exactly as on disk, each the whole `oldText` of an edit. Over its room it shows a literal's
  first line in place of the whole, cuts lines to 60 characters without splitting identifiers and
  names all but the first four stubs by line, then drops the top-level values, then the indented
  definitions, then lines from the end, saying how many. It never drops a stub or a syntax error. Room
  left at the level that fits goes to quoting more stubs, since a model fills several per edit.
- **Bounded results** (`src/provider/tiny-guard.ts`). What enters the history stays in it until the
  next checkpoint, so it is bounded when it is made. A turn's `read` calls and passing (`isError:
  false`) shell/search outputs share an eighth of the window (`readChars()`, ~770 tokens at 6,144), so
  two reads fit in view together between checkpoints with KV-cache reuse; a single minified line wider
  than that budget is also bounded. Failing commands (`isError: true`) keep the full sixth of the
  window (`turnChars()`) and keep their first and last whole lines, with a count of what was left out
  between them: a command says what it ran at the start, and a test run or a compiler puts what
  failed at the end.
- **Redundant reads** (`src/provider/tiny-guard.ts`). A `read` of three lines or more whose exact
  lines are already in an earlier read of the same file is refused once, with a note that the lines
  are above and unchanged. Prior refusals are tracked by overlapping range, so nudging `offset` passes
  on retry instead of looping. Other lines, a file that changed, the same text in some other tool's
  output, and an overlapping retry all pass.
- **Repeated calls and overlapping reads** (`sameRuns` and `readRepeatCount` in
  `src/provider/tiny-guard.ts`). Decoding is greedy, so a model that reaches a call from some output
  reaches it again from the same output. A call other than `write` or `edit` that has just returned
  the very same output twice is not run a third time; the refusal says how often it ran and holds that
  output. Likewise, a `read` (or pure `sed -n 'A,Bp' file` shell read) of three lines or more where at
  least 80% of the requested lines were already read at least twice on the unchanged file is refused
  once (`readRepeatCount()`, verifying earlier reads against the file on disk via `readMatchesDisk()`).
  For `sameRuns()`, any user message, successful `write`/`edit`, non-read-only call, or different
  output resets the count; for `readRepeatCount()`, a user message, a successful `write`/`edit` of that
  file, or a disk mismatch after a shell call resets it. Asked again right after the refusal, the call
  runs, since something outside the session may have changed.
- **Edits** (`src/provider/file-check.ts`). Pi applies the parts of an `edit` all or none. A tiny
  window's model edits lines it last saw before a checkpoint, so one part of three often cannot match.
  Here the parts that match exactly are applied, and the result says which were left out, with the
  lines each was closest to; the step is listed as `applied only edits[0], edits[2]`. Two slips are
  mended instead, and the result says so: a STUB line quoted with its comment worded differently is
  taken for the one stub of the file with the same text before the marker, and a part whose `oldText`
  starts or ends with a line found nowhere in the file (two at most) is matched without it. A call with
  a part Pi might still match loosely is left as it was. A `write` or `edit` whose text starts with one
  of Warp's notes (`[Warp:`, `[Warp check of`, `[Warp file view`) is refused.
- **No cuts.** The runtime does not shorten earlier messages in a tiny window: a cut told the model to
  read the lines again, and changed the prompt the next request continues.
- **Completion gate** (`src/provider/completion-gate.ts`). When a run is about to settle with the
  model's answer, and a file written since the user's last message has a STUB line the session wrote
  or does not parse, Warp adds a `warp-gate` message saying so and continues the run. It does this at
  most twice per request, and never after an abort.
- **Cut-off replies** (`cutOffReply` in `src/provider/checkpoint.ts`, and the gate). A reply the limit
  cuts off after the runtime's three passes reaches Pi with the stop reason `length`, and a tool call
  it was writing is lost whole; the runtime reports the lost call as a diagnostic. Pi then leaves the
  reply out and retries once from a checkpoint it asks Warp for. That retry does not always happen:
  Pi has nothing to compact right after a checkpoint, makes one attempt only, and skips a reply stamped
  with the same millisecond as Warp's last checkpoint. So the gate also continues a run that ends on a
  cut-off reply (in tiny windows, or in 16K–32K windows once escalated) when the reply lost a tool call
  or left a STUB line or a syntax error. Cut-off recoveries use a separate `warp-gate-cutoff` budget of
  two consecutive attempts that resets after any successful file edit. It continues from a checkpoint
  that keeps nothing before it, which gives the reply the most room the window can. That checkpoint
  ends by saying the last reply was cut off, how large the lost call was, that nothing of it was
  written, and to write less in one call. A reply cut off in plain text with nothing unfinished on disk
  is left as the answer.

At 6,144 tokens the prompt and tools take about 1,000 tokens, a checkpoint up to 1,228, and one turn's
read or passing command up to 768 (failing command output up to 1,024), so two to three targeted reads
fit between checkpoints and survive a checkpoint together. Each turn between checkpoints begins with
the previous turn's whole prompt, so only what follows is prefilled.

### Limits

- One message larger than the window cannot be recovered: compaction summarizes history, not the
  newest message. Pi's built-in tools cap their output well below a default window, so this needs a
  small `contextWindow` override to occur. It surfaces as Pi's overflow error.
- Warp keeps one live state: that of the last prompt it ran. A request that begins with that whole
  prompt prefills only what follows it; Pi reports the rest as cache reads. For a model with recurrent
  layers, such as Qwen3.8, that is the only reuse: a request that differs from the last prompt
  anywhere prefills from zero, and the state settles at the end of the prompt, so the response is
  prefilled again with the request that replays it. Warp's small-window notes and cuts are therefore
  sent again with the requests that extend their own (`continuing()` in `src/runtime/sipp-warp.ts`).
  A pass that follows stopped reasoning changes the last message and the reasoning setting, so it
  prefills again. Settled branches are not kept (`warp.kv_cache_bytes: 0`), so a side request such as
  a compaction summary, returning to an older branch, or a compaction that rewrites history, prefills
  again. A tiny window's checkpoint makes no request, but the first request after it starts a new
  prompt and prefills in full, and so does the request after a reply whose reasoning was too long to
  send again.
- While the model writes a tool call, nothing is shown. Sipp streams a reply's text and reasoning
  token by token, and its tool calls only when the reply ends, so a long edit at a slow decode rate
  cannot be told from a hang.

`npm test` covers the compaction policy, window-full recovery, auto-escalation and stock-Pi
tiny-window sessions; [development](DEVELOPMENT.md) describes the opt-in GPU evaluation.
`/warp info` in a Pi session reports the context in use and the last request's usage.

## Metrics

Metrics keep only the current and last request's timing, identity and counts, with no prompt or
output content. Unknown counts stay absent internally and become Pi's required numeric zeros at the
boundary.
