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

A window of 16,384 tokens or less reserves only an eighth. Warp writes that window's checkpoint
itself when a reply would lack its room (see Tiny windows), and Pi's threshold is the backstop.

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
  size for each tool call. Above 16K tokens it also asks for a large file as an outline first:
  every declaration, and each function or section as one line marked `STUB` that says what it
  must do, then one or two per edit (a tiny window's prompt says this instead). The note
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
  asked for is cut only until a reply has a quarter. A request that still leaves less runs in
  passes all the same: sent as it was, a 6,144-token request that left 1,499 tokens reasoned
  through all of them and was cut off, and Pi's compact-and-retry left it less room still. A tiny
  window is never cut (see Tiny windows).
- **Passes.** One response may take up to three Sipp runs. Reasoning that passes a third of
  the room (sized at 2.4 characters a token in a tiny window, 3 above 16K) is stopped and handed
  to a run without reasoning that acts on it. A run that loses its tool call runs again, asking
  for a part half the size of the last; any earlier stopped reasoning is cleared so the retry
  reclaims that room and can re-plan a smaller call instead of repeating the oversized plan. Sipp
  streams text and reasoning but returns a call only once it finishes, so a run whose output mostly
  never streamed is a call the window cut off (`lostCall()`). Each shows as a `[Warp: …]` line in
  the response's reasoning, which Pi keeps with it.
- **Repeats.** Warp decodes greedily, and a checkpoint the summarizer has nothing to add to
  brings the same context back, so a task can loop between the same calls. Per session, Warp
  remembers the calls made from each context (call ids and replayed reasoning ignored). When a
  context comes back, the model is told which calls it already made from there.

What Warp says about a file (`src/provider/outline.ts`, `src/provider/file-check.ts`):

- **Outline** (`src/provider/outline.ts`). A file written in parts is written from checkpoints,
  not from the code already there, and a file being edited is larger than the window. So Warp
  shows the model an outline of each file the session wrote or edited: the lines that define
  something, each with its line number (and `start–end` span when multi-line), quoted as they
  are on disk. Truncated lines never split an identifier in half (preventing phantom names such
  as `els…` from `else`), and minified single-line definitions over 100 characters collapse to
  their signature header up to `{`. Nothing is inferred from them, so nothing Warp says about a
  file can be false; a rule that misses costs one line too many or too few. A line is in the
  outline when it
  - starts, after its indentation and modifiers, with a definition keyword (`function`, `def`,
    `class`, `interface`, `struct`, `enum`, `trait`, `impl`, `fn`, `func`, `type`, `module`,
    `namespace`);
  - is a block header with a signature and no keyword (`load(path) {`), which is a method in a
    C-like language, and not a control statement;
  - is at top level (column 0, or at the base indentation of an indented inline HTML `<script>`)
    and gives a name a value (`const W = 800`, `LIMIT = 10`). A literal that closes within twelve
    lines is shown on one line, so the fields of a shared object, which parts written apart must
    agree on, are visible in any language;
  - is a heading, in a Markdown file.

  **STUB lines.** A long file is written as an outline first, with one comment line marked `STUB`
  for each part still to write, saying what it must do. Any line containing the word is one, in
  any language. Only the STUB lines the session itself wrote are counted (read from its `write`
  and `edit` calls): a `STUB` comment that was in a repository before is not the model's to fill.

  **Syntax.** Warp checks JavaScript it can be certain about (`.js` and `.cjs` files that are not
  modules, and inline JavaScript `<script>` blocks in HTML) and JSON (`.json` via `JSON.parse`).
  An error that only a module or a function body explains (a top-level `await` or `return`, an
  `import`) is not reported. When an uncommented `STUB` line fails parsing first, Warp checks the
  script with bare `STUB` lines masked so a real syntax error later in the file is not hidden.
  Other languages are not checked.

  Whether the code is right is not Warp's to say. The model checks its work with its tools.
- **After each write and edit** (`src/provider/file-check.ts`). The tool result gets one line:
  the file's length, `syntax OK` or the syntax error with its line quoted, and the STUB lines
  left by line number, or `no STUB left`. A file Warp did not compile, in a session that wrote
  no stub, gets no line at all.
- **After an edit that matched nothing.** In any small window, Warp quotes the file lines closest
  to its `oldText`, or the lines where a repeated `oldText` begins, so the next edit can copy them.
- **In each checkpoint** (16K–32K tokens). The file view (below) of every written file is appended
  as a `## File State` section, rebuilt from disk at each compaction.

In compaction (`src/provider/compaction.ts`), above 16K tokens:

- **Checkpoint cap.** Pi's checkpoint grows with every update until it fills the window it is
  meant to free. Summary instructions ask for one-line items, the latest three completed ones,
  and, under In Progress, the parts of each file still to write or fill. The summary and the
  File State section share an eighth of the window (`checkpointChars()`); a summary over its part is trimmed: the oldest
  completed items, then the oldest decisions, then the last critical-context and constraint
  items, each section noting how many it lost. The goal, work in progress, blockers and next
  steps stay whole; the files hold what was done.
- **Cut-off summaries.** When the shorter retry also reaches its output limit, the checkpoint is
  kept to its last complete line, with a note, rather than failing and stopping the task.

A call cut off at the limit cannot be recovered: Sipp does not return its text. When every pass
of a response loses its call and Pi's one compact-and-retry has nothing to compact or is skipped,
Warp continues the run from a fresh checkpoint (see "Cut-off replies" under Tiny windows). Above
16K (`16K–32K`), Warp leaves sessions on stock Pi until an objective output/truncation trigger
occurs on the current request (`smallWindowEscalated()` in `src/provider/small-window.ts`): a
`length` stop, a cut-off summary (`cutOffMarker`), or a session-written `STUB` line. Once
triggered on that request, partial edits, window-scaled output/repeat guards, and the completion
and cut-off continuation gate activate automatically without changing the system prompt; the next
unrelated user request starts clean again.

## Tiny windows

At 16,384 tokens or less (`tinyWindow()`) the files a task works on do not fit in the window.
What Warp does there rests on three rules.

- **The model keeps its own turns.** Its recent replies and their results stay exactly as it
  made them. When the next reply would lack room, Warp writes a checkpoint in their place,
  itself and at once, from the session and from disk.
- **Warp quotes; it does not interpret.** What it shows of a file is lines of that file with
  their numbers. It asks the model to fix only what it is certain of: a STUB line the session
  wrote that is still there, and JavaScript or JSON that does not parse.
- **Correctness is the model's to check.** It has a shell: it can run the code, its tests or a
  compiler. Warp does not stand in for those.

### Tried and removed

The layer was developed on one task, a game in a single HTML file at 6,144 tokens, and each
failed run got a mechanism for its failure. Several of those were specific to that task and
were removed. They are listed so they are not built again.

- **Pi's own history with model-written summaries.** Each part was written without seeing the
  others, and 21 summaries cost more tokens than the work.
- **The request rebuilt every turn.** With the model's turns replaced by a list of its steps,
  every request read as the first one. A run spent 49 turns on one write, three edits and 50
  reads of the same file.
- **Notes the model was asked to write for itself.** It wrote none in two runs, through ten
  checkpoints that said how.
- **Heuristic checks of JavaScript**: calls to functions nothing declares, properties nothing
  sets, fields an object lacks, a state compared with a string it is never set to, state written
  and never read, listeners added twice. They assumed one self-contained browser file. Run on
  17 ordinary scripts of this repository and its dependencies, they reported problems in all
  17, every one false: `import.meta` and `.on` as properties nothing sets, imported names and
  `async` as functions never declared, a top-level `await` as a syntax error. In a tiny window
  those became the "next work" of every checkpoint.
- **A stand-in browser that ran a finished page** and reported what threw, canvas calls given
  `NaN`, controls that changed nothing and functions never called. Every check in it was about
  canvas games. With all of it in place the game it was built for still could not be played,
  and the model, sent back to review, reported it verified.
- **JavaScript facts in the file view**: variables with values, object keys, the string values
  of a state, listeners, names never used. Replaced by the outline, which is the same for every
  language. One of them did harm: `never used: MAXB` got a constant "used" as a speed cap of 15
  pixels a second in a function the model saw twelve lines of.
- **"No file has changed in your last N steps"** in the checkpoint. It appeared up to N = 78 in
  one run and changed nothing.

What those runs did establish, and what stays: the model acts on what Warp states as fact and
ignores what it is only advised to do; a plan kept in its reasoning is lost at the next
checkpoint, so plans go into STUB lines on disk; a read must survive the checkpoint after it;
and a line Warp names must be shown, or the model reads the file to find it.

### Mechanisms

- **Lean prompt** (`src/provider/lean-prompt.ts`). Warp sets Pi's custom prompt to about 1,400
  characters. It names no language and no kind of program: the files on disk are the truth; the
  file view shows the lines that define something, with their numbers; a new file of more than
  about `window / 100` lines is written as an outline with shared constants/state (noting field names
  in inline comments) and coarse section STUB items saying what each does, then filled a few per
  edit; what is planned and not written goes into a STUB line; `oldText` is copied exactly, and
  earlier helpers are read before guessing their fields or return values; a read returns what fits, and a search comes before reading a
  file through; a bug is fixed in the step that notices it; Warp checks only that JavaScript or JSON
  parses and that no STUB is left, and the rest is the model's to check with its tools. On Windows one more line says that `bash` is a Unix shell
  (`rm`, not `del`) and that scratch files belong in the working directory, not in `/tmp`: one
  run spent six turns on those two. Pi then leaves out its own tools, rules and documentation
  sections. A user's own `SYSTEM.md` or `--system-prompt` is kept, and the mode does without
  it. Pi's built-in tools are declared with one-line descriptions and no parameter
  descriptions, for that request only, so the prompt and tools take about 1,000 tokens instead
  of 1,840.
- **Reasoning** (`replayedReasoning` in `src/provider/small-window.ts`, `src/provider/messages.ts`).
  A reply's reasoning is sent again with it, whole, when it is at most an eighth of the window.
  Longer reasoning of a reply that wrote or edited is left out: what it planned is on disk and in
  the file view. Reasoning of a reply whose calls were all refused by a Warp guard is also left out,
  so greedy decoding does not verbatim-echo a refusal's reasoning across consecutive turns.
  Longer reasoning of a reply that only read or ran something is sent as its end, an eighth of
  the window from a line or sentence start, since what it found is nowhere else and its
  conclusion comes last. Left out whole, one reply's 1,852 characters (9 over the limit) held
  the complete fix for a bug; the next reply began "The file looks complete" and took eight
  turns to find the bug again.
  Warp reuses its live state only for a request that begins with the whole prompt before it, and
  that prompt ends where the reply's reasoning starts. Sent without their reasoning, none of 28
  requests reused anything and each prefilled 2,100 to 4,200 tokens. A finding the model only
  reasoned about also reaches its next turn this way.
- **Checkpoint** (`src/provider/checkpoint.ts`). At the end of a turn that called tools, Warp
  sizes the next request using an empirically calibrated characters-per-token ratio derived from
  the latest turn's exact Warp usage (`calibratedCharsPerToken()`, clamped to `[1.8, 2.4]`,
  defaulting to 2.4). If it would leave the reply less than a quarter of the window, Warp writes a
  checkpoint as a Pi compaction, itself and at once. No request goes to the model, so it costs no
  prefill and states nothing that is not in the session or on disk. It holds, within a fifth of
  the window (accounting for `keptNote` before sizing the file view):
  - the user's requests, verbatim;
  - the latest steps taken (capped at eight lines so old reads do not pad the checkpoint), one line
    per call (`edit store.py: replaced "def save(path, items):" (12 lines now)`), using the actual
    clamped line range returned for `read` calls, with a merged `Already read since last change:`
    coverage line whenever a file was read twice or more since it last changed on disk (verified
    against disk across shell calls);
  - a compact verbatim excerpt (up to 700 characters, halved when STUBs remain) of the active shell
    command's output when no file changed after it and its exchange is not kept verbatim—preferring
    an unfixed failing command (`isError: true`) over later passing lookup commands such as `grep`,
    stripping decorative underline/divider lines and repeated working-directory path prefixes, and
    retaining diagnostic/error lines across multi-failure runs—or a one-line reminder to re-run it
    if a failing command was followed by a later edit;
  - the file view (below), read from disk at that moment (modified files first, then up to three
    recently read files in any remaining budget, or the full budget when no file is modified yet);
  - the next piece of work, where Warp is certain of one: a file that does not parse (saying the
    line is quoted above so no read is needed), or the first STUB line left (saying it is quoted
    as exact `oldText` and to check earlier helpers if their exact fields or return values are
    needed).

  Older steps give way first beyond the latest eight (and whenever over share); the latest three
  always stay (capped if over budget). Recent exchanges stay as the model made them when they leave
  enough headroom for subsequent turns: an exchange that only changed files stays alone and only
  within a fifth of the window (the view holds what it did, and the next edit needs the room).
  During investigation (reads, searches, commands, failed or partial edits), up to three trailing
  non-change exchanges stay together with tiered headroom floors—three exchanges require 7/16 of
  the window, two require 3/8 (leaving room for another read or edit instead of immediately
  re-compacting), and a single exchange (or a guard refusal paired with its referent) requires at
  least a quarter—so cross-section reads survive together without thrashing checkpoints. A tiny-guard
  refusal ("lines X–Y are already above", "were already read", or "not run. This same call") is
  never kept alone without the exchange it refers to. The checkpoint says that the kept step(s) are done,
  that they are the last ones listed and that the view already includes them ("Your last step
  follows as you made it" was once read as a request to make it again). A turn that called no tool
  is the run's answer and is never checkpointed. Pi's own threshold is set to an eighth of the
  window and acts as a backstop. When Pi asks (threshold, overflow or `/compact`), Warp writes the
  same checkpoint; after an overflow or `/compact` nothing before it is kept. Pi holds the limits
  it read when it started, so after Warp changes them it asks too early until `/reload`; when Pi
  asks well below Warp's limit, Warp says so once a session.
- **File view** (`src/provider/file-view.ts`). For every file the session wrote or edited, most
  recent first: its length, `syntax OK` or the syntax error with its line quoted, its outline as
  `line: text` (or `start–end: text` for multi-line definitions), and the STUB lines the session
  wrote, exactly as on disk, each the whole `oldText` of an edit. Over its room it shows a
  literal's first line in place of the whole, cuts lines to 60 characters without splitting
  identifiers and names all but the first four stubs by line, then drops the top-level values,
  then the indented definitions, then lines from the end, saying how many. It never drops a stub
  or a syntax error. Room left at the level that fits goes to quoting more stubs: a model fills
  several per edit, and shown four it read the file for the others.
- **Bounded results** (`src/provider/tiny-guard.ts`). What enters the history stays in it until the
  next checkpoint, so it is bounded when it is made. A turn's `read` calls and passing (`isError:
  false`) shell/search outputs share an eighth of the window (`readChars()`, ~770 tokens at 6,144),
  so two reads or `sed`/`grep` inspections fit in view together between checkpoints with KV-cache
  reuse; a single minified line wider than that budget is also bounded in `tool_result`. Failing
  commands (`isError: true`) keep the full sixth of the window (`turnChars()`) and keep their first
  and last whole lines, with a count of what was left out between them: a command says what it ran
  at the start, and a test run or a compiler puts what failed at the end.
- **Redundant reads** (`src/provider/tiny-guard.ts`). A `read` of three lines or more whose exact
  lines are already in an earlier read of the same file is refused once, with a note that the
  lines are above and unchanged. Prior refusals are tracked by overlapping range (so nudging
  `offset` by `+1` passes on retry instead of triggering a refusal loop). Other lines, a file that
  changed, the same text in some other tool's output, and an overlapping retry all pass.
- **Repeated calls and overlapping reads** (`sameRuns` and `readRepeatCount` in
  `src/provider/tiny-guard.ts`). Decoding is greedy, so a model that reaches a call from some
  output reaches it again from the same output: one run made the same shell command 27 times in a
  row, each with the same output and the same reasoning, while every checkpoint changed its
  context by one step line. A call other than `write` or `edit` that has just returned the very
  same output twice is not run a third time; the refusal says how often it ran and holds that
  output. Likewise, a `read` (or pure `sed -n 'A,Bp' file` shell read) of three lines or more where
  at least 80% of the requested lines were already read at least twice on the unchanged file—even
  with shifted `offset`/`limit`, edits to unrelated files, or read-only shell commands (`unittest`,
  `grep`) in between—is refused once (`readRepeatCount()`, verifying earlier reads before a shell
  command verbatim against the file on disk via `readMatchesDisk()`). For `sameRuns()`, any user message, successful `write`/`edit`,
  non-read-only call, or different output resets the count; for `readRepeatCount()`, a user
  message, a successful `write`/`edit` of that file, or a disk mismatch after a shell call resets
  it. Asked again right after the refusal (for an overlapping range on `readRepeatCount()`), the
  call runs, since something outside the session may have changed.
- **Edits** (`src/provider/file-check.ts`). Pi applies the parts of an `edit` all or none. A tiny
  window's model edits lines it last saw before a checkpoint, so one part of three often cannot
  match, and sending all three again once took seven turns. Here the parts that match exactly
  are applied, and the result says which were left out, with the lines each was closest to; the
  step is listed as `applied only edits[0], edits[2]`. Two slips are mended instead, and the
  result says so. A STUB line quoted with its comment worded differently is taken for the one
  stub of the file with the same text before the marker. And a part whose `oldText` starts or
  ends with a line found nowhere in the file (two at most) is matched without it: the model had
  meant its `newText` to stand there, so that goes in whole. A call with a part Pi might still
  match loosely is left as it was. A `write` or `edit` whose text starts with one of Warp's notes
  (`[Warp:`, `[Warp check of`, `[Warp file view`) is refused.
- **No cuts.** The runtime does not shorten earlier messages in a tiny window. A cut told the
  model to read the lines again, and changed the prompt the next request continues.
- **Completion gate** (`src/provider/completion-gate.ts`). When a run is about to settle with the
  model's answer, and a file written since the user's last message has a STUB line the session
  wrote or does not parse, Warp adds a `warp-gate` message saying so and continues the run. It
  does this at most twice per request, and never after an abort.
- **Cut-off replies** (`cutOffReply` in `src/provider/checkpoint.ts`, and the gate). A reply the
  limit cuts off after the runtime's three passes reaches Pi with the stop reason `length`, and
  a tool call it was writing is lost whole; the runtime reports the lost call and the reply
  carries it as a diagnostic. Pi then leaves the reply out of the context and retries once from
  a checkpoint it asks Warp for. That retry does not always happen: Pi has nothing to compact
  right after a checkpoint, makes one attempt only, and skips a reply stamped with the same
  millisecond as Warp's last checkpoint, taking it for an older one. Of 36 stored sessions 7
  ended that way, with nothing said. So the gate also continues a run that ends on a cut-off
  reply (in tiny windows, or automatically in 16K–32K windows once escalated), when the reply lost
  a tool call (the step did not happen, whatever is on disk) or left a STUB line or a syntax error.
  Cut-off recoveries use a separate `warp-gate-cutoff` budget of two consecutive attempts that
  resets after any successful file edit, so early cut-offs never disable the unfinished-file gate
  later in a long session. It continues from a checkpoint that keeps nothing before it, which
  gives the reply the most room the window can. Whichever of the two writes the checkpoint, it
  ends by saying the last reply was cut off, how large the lost call was, that nothing of it was
  written, and to write less in one call. A reply cut off in plain text with nothing unfinished on
  disk is left as the answer.

At 6,144 tokens the prompt and tools take about 1,000 tokens, a checkpoint up to 1,228, and one
turn's read or passing command up to 768 (failing command output up to 1,024), so two to three targeted reads fit between
checkpoints and survive a checkpoint together. Each turn between checkpoints begins with the
previous turn's whole prompt, so only what follows is prefilled.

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
  history, prefills again. A tiny window's checkpoint makes no request, but the first request
  after it starts a new prompt and prefills in full, and so does the request after a reply whose
  reasoning was too long to send again.
- On a Windows display GPU, a window fitted to the memory free at load can leave the card
  oversubscribed, and then most of a run's time is waiting. A 12.9 GiB model at 6,144 tokens on a
  16 GiB laptop card prefilled at about 200 tokens a second for five minutes of one run and at 2
  to 40 for the rest; the first request waited 28 minutes for its first token. Sampled during a
  stall, the model's process held 15.1 GiB of dedicated memory and 458 MiB of shared (system)
  memory, the desktop compositor had 4.6 GiB committed, and the card showed 16.1 of 16.4 GiB in
  use with 2.8 GiB shared. Nothing in this document changes that: free GPU memory before loading
  (browsers, remote-desktop hosts), or raise `gpu-reserve` and use the `context` preset
  (`kv_format 1`) so the same window takes less. With a 768 MiB reserve and that preset, the
  same task on the same card prefilled at about 300 tokens a second throughout and took under
  four minutes. It is not a cure: with those settings a later run waited 20 minutes for its
  first token, because the model takes about 15.3 GiB whatever the reserve and the desktop
  needs the rest. Shared memory above zero on the model's process is the sign.
- While the model writes a tool call, nothing is shown. Sipp streams a reply's text and reasoning
  token by token, and its tool calls only when the reply ends. A 1,500-token edit at one token a
  second is 25 minutes of silence, which cannot be told from a hang.

## Verification

```sh
npm test   # compaction policy, window-full recovery, auto-escalation and stock-Pi tiny-window sessions
node scripts/tiny-tasks.mjs   # opt-in, on the GPU: seven tasks at the configured tiny window
node scripts/tiny-tasks.mjs --window 24576   # opt-in, on the GPU: stage a 24K config to test 16K–32K
```

The tiny-window layer was once tuned on a single task and grew checks that only fitted it (see
"Tried and removed"). `scripts/tiny-tasks.mjs` runs seven tasks of different kinds through stock
Pi (a Python tool with tests, a bug in a module larger than the window, a Node CLI in three
files, a long Markdown guide, a game in one HTML file verified in headless Chrome/Edge via
`scripts/lib/browser-check.mjs`, a multi-checkpoint Python spreadsheet engine `py-engine` with a
hidden functional test suite, and a dense-line multi-bug Python editing task `dense-edit`) and
prints the same measures for each: whether it finished, turns, checkpoints, reads, cache hit rate,
longest stretch without a file change, failed edits, lost calls, guard refusals, minimum reply
room, longest line, and whether the result passes the task's functional check. A change is judged
across all tasks. A failure seen in one task alone is not a reason for a new mechanism.

Decoding is greedy, so a run repeats token for token as long as every text the model is sent
repeats. The script removes two things that changed between runs. Pi puts the working directory
in the prompt, so each task works in the same folder every run
(`.pi-warp/tiny-tasks/work/<task>`) and its files are copied to the run's own folder afterwards.
And a listing shows when a folder last changed, so the folder and its seed files are given one
fixed time. What remains is the clock in a command's own output: `ls -la` after the task wrote a
file, or the duration a test run reports (`Ran 14 tests in 0.002s`). The tasks whose commands
print no time (the Python tool, the Node CLI, the guide) repeated token for token; the bug fix
took six turns in one run and seven in the next, with nothing changed but that duration.

One changed line can change a run a great deal. Three runs of the game that differed in the time
shown by their first `ls -la` took 26, 59 and 127 turns, and all three passed the check. The long
ones spent most of their turns reading the file again, a checkpoint after nearly every read. So a
task's turn count from one run is a sample, not a measure: compare runs entry by entry where
they repeat, and otherwise judge on whether the check passes and on what the session shows.
`node scripts/session-diff.mjs <session A> <session B>` prints the first entry at which two
sessions differ, so a difference that is only a time can be told from one a change made.

The `game` check in `scripts/tiny-tasks.mjs` (test tooling only, outside Warp) opens the generated
page in headless Chrome or Edge via CDP and verifies zero uncaught exceptions on load or during
input, an active `requestAnimationFrame` loop, a non-blank canvas, and visible canvas pixel
updates after start and key/mouse input. (All three November 30 game runs that passed the old
syntax-only check fail this browser check.)

`/warp info` in a Pi session reports the context in use and the last request's usage.
