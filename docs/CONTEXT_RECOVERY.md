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
  asked for is cut only until a reply has a quarter. A request that still leaves less runs in
  passes all the same: sent as it was, a 6,144-token request that left 1,499 tokens reasoned
  through all of them and was cut off, and Pi's compact-and-retry left it less room still. A tiny
  window is never cut (see Tiny windows).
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
  lines, and the stubs still to fill. A stub is any block whose body is only a comment naming
  `STUB`, a listener's as much as a function's, or such a comment on a line of its own: a page
  whose four input listeners were stubs was once reported finished. A syntax error has its line,
  and a name declared twice has the line of its first declaration too
  (`Identifier 'AC' has already been declared (first declared at line 20)`): Node names only the
  second, and a model with ten lines in view took two turns to find the first. The problems it
  reports are:
  - calls to functions nothing declares, and functions defined twice;
  - properties read that nothing sets (built-in JavaScript and browser properties aside, and
    those of an object written by computed key, like `S.keys[e.key] = true`);
  - properties read on the objects of a collection that those objects lack:
    `S.bricks objects have no .w (line 155)` when every `S.bricks.push({…})` leaves `w` out, or
    `S.balls objects built at line 173 have no .trail (line 150)` when one of two does. The name
    `w` is set elsewhere in such a file (the paddle's), so the check above says nothing. An object
    is followed from its collection through `for…of`, the array callbacks, `C[i]` and `C.find()`,
    and into a function every call of which passes one. Only a collection every part can reach (a
    dotted path or a top-level variable) that is filled with object literals alone is checked, and
    a property assigned after the object is built counts as there;
  - string values a state is compared with but never set to:
    `compares S.mode with 'menu' (line 194), but it is only set to 'title', 'play', 'over'`. Only a
    top-level variable, or a field of a top-level object literal, that is only ever set to string
    literals is checked;
  - event types given a listener twice.

  JavaScript only (`.js`, `.mjs`, `.cjs`, and the scripts of `.html`). The scan is lexical: a name
  declared in another file reads as undeclared, and a field whose name is also a browser property
  (`keys.left`) is not reported.
- **What Warp runs** (`src/provider/page-run.ts`, `scripts/page-run.mjs`). A page that parses can
  still fail the moment it runs, and no reading of it shows that: a 388-line game finished with no
  stub left drew nothing, because no part declared the canvas the others drew on, and its first
  level indexed a font that had no such letter. Reading the file again took eight turns and found
  neither. So once an HTML page compiles and has no stub left, Warp runs its inline scripts and
  reports the first error they throw as a problem of the file, with the line and function:
  `fails when run (in frame 1): ReferenceError: ctx is not defined at line 276 in render`. A page
  can also throw nothing and still not work. The next run's game showed no bricks, drawn with a
  width no part had set, and an earlier one kept its keys by their code and moved its paddle by
  `keys.left`. So more is reported when nothing throws:
  - the first drawing call or style a canvas would skip without a word, because it was given
    `undefined`, `NaN` or an infinity:
    `when run at line 181 in drawBricks: fillRect was given undefined, so it draws nothing`;
  - controls that do nothing. The page is run again with only the input that starts a game
    (space, enter, a click or tap in the middle), and with none. Time is virtual and
    `Math.random` is seeded, so the runs differ only by their input, and everything the page puts
    on screen (canvas calls, and what it sets on elements and their styles) is hashed. The same
    screen with and without any input is reported as
    `when run, nothing on screen changes for keys (space, enter, arrows, WASD), the mouse or a touch`;
    the same screen with and without the directions, as
    `… for the arrow keys, WASD, or moving the mouse or a touch`. A page that listens for none of
    this, or only for some other key, is not judged;
  - a page in which nothing runs. One defined its loop and never started it, so no frame ran and
    nothing could throw. A page whose code asks for a frame that is never asked for when it runs
    is reported as `when run, nothing calls requestAnimationFrame: the loop that asks for it is
    never started`, and one that takes a canvas and makes no call on it as
    `when run, nothing is drawn on the canvas`.

  A page with none of these is reported as `runs without errors`.
  - The scripts run in a Node process of their own, so a page that loops, crashes or rejects a
    promise cannot touch Pi. It is given five seconds; a handler gets one. The process runs under
    Node's permission model (`--permission`) with leave to read the runner only, and without Pi's
    environment, so the page gets no files, processes or keys.
  - The browser is a stand-in that draws nothing: every object accepts any call and remembers what
    is set on it. Elements come from the page's markup, with a canvas's size, and an id the page
    does not have is `null`, as in a browser. What a browser throws for is thrown too: a canvas
    call with too few arguments, a negative radius, a gradient given `NaN`, a colour stop that is
    no colour.
  - Time is virtual: about twelve seconds of frames and timers. In each of six rounds the keys
    that start a game are held with one direction (left, right, then up and down), the pointer
    moves to that side, and a click and a touch follow, so the code behind "press space to start"
    runs and left does not cancel right.
  - A page with a script from elsewhere or a module is not run, nor is anything when Pi does not
    run on Node. An error with no line of the page is the stand-in's and is not reported.
  - It is not a browser: layout, what is actually drawn and real timing are not checked, and a
    page that runs without errors can still play wrongly. The run that showed no bricks also let
    its ball pass through them, and nothing here sees that.
- **After each write and edit.** Warp appends a one-line check of the file to the tool result:
  syntax, problems, stubs left and the functions it defines. A tiny window gets a shorter form.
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

At 16,384 tokens or less (`tinyWindow()`) the code a task writes does not fit in the window. Two
designs failed at 6,144 tokens before this one, and each shaped it.

- **Working from memory.** With Pi's own history and summaries written by the model, each part of
  a file was written without the parts it called, and the result compiled but did not run. The
  summaries recalled names, not definitions, invented some, and cost more tokens than the work.
  About 30% of turns changed a file.
- **Rebuilding every request.** With the model's turns replaced by a list of its steps and a file
  view added to each request, every request looked like the first turn of the task. The model
  opened with "let me check the current state of the file" on 40 of 49 turns, read the two halves
  of a 137-line file by turns, and changed a file on 8% of turns. Nothing the request reused was
  kept from one turn to the next, so every turn prefilled from zero.

So in a tiny window the model keeps its own recent turns exactly as it made them, and Warp
rebuilds the start of the conversation from disk only when the reply runs out of room. Nothing
already sent is rewritten in between. Everything in the Small windows section applies too, except
where noted there.

The first run on this design finished: 28 turns and 12 minutes for a 388-line game, 9 of them
writing. It also showed three things the points below now cover. The game threw on its first
frame, which only running it shows (What Warp runs, above). No request reused the one before it,
because the reasoning that ended each prompt was left out of the next. And Pi, still on the
limits it had read at startup, asked for a checkpoint after 22 of the 28 turns.

The run after that reused the request before it on 32 of 49 requests (every one that did not
follow a checkpoint or over-long reasoning), and its game ran: particles, power-ups, combos,
sound. It still could not be played. No brick showed, the title screen was blank, an extra ball
froze the game, and four input listeners were still stubs when Warp said none were left. Each was
two parts disagreeing about something they shared, and none of them threw. The model fixed
whatever Warp named in the turn it was named, and reading the file found none of these in 22
turns of reads. So Warp's checks now name them (What Warp reads from a file, What Warp runs).

The next run filled 25 of its 31 stubs in 14 turns, then read for 19 turns without a change. The
six stubs left were the ones tied to everything else (the loop, the input handlers, the HUD, the
menu), and the model read to learn what they had to agree with: the values of `S.mode`, whether
`paddle.x` is the paddle's centre, how a ball is launched. That is the right thing to do; the
run before wrote such code without looking and got those very things wrong. But each read is
2,500 characters, a checkpoint follows every two turns, and a checkpoint listed the read and not
what it had shown. Twice the model began again with nothing and made the same three reads. The
file view now answers two of the questions it read the file for. Warp also kept any line the
model started with `NOTE:` and showed those lines in every checkpoint. The model wrote none in
the two runs that followed, through ten checkpoints that said how, so that was removed.

Those two runs showed where the reading came from. In both, the skeleton held every function as
a stub and nothing else: no listener, and no call that starts the loop. The model believed it
had written them. In one run it ended an edit's `oldText` with `requestAnimationFrame(loop);`,
which the file never had; nothing matched, and eleven functions (3,200 tokens) were lost. It
then read the file's three parts in turn, twice, for key handlers that were not there. In the
other run every stub was filled in five turns, and Warp reported `runs without errors` for a
page whose loop was defined and never started: nothing ran, so nothing threw. The model found
it only because the next checkpoint's view said `never used: startGame · launch`. So a
skeleton now ends with the lines that wire and start it, the view says what a file listens
for, an edit is matched without an end line the file never had, and a page that never starts
is a problem (below). With the GPU no longer oversubscribed (Limits), that second run took 12
requests and 3 minutes 45 seconds, and its game plays.

A run on that code took 58 requests and 15 minutes. Its skeleton ended with `init();`, the
listeners inside `init`, and no edit quoted wiring that was not there. `never used: spawnDrop`
beside the first run error got the missing call added in the same edit. After the page ran
clean the model read on for 32 turns and fixed four real bugs no check had named. The game it
left still cannot be played: the skeleton had no constant for the paddle's height on the page,
the second turn wrote `TOP-40` (the top of the bricks) for it, and every later part agreed
with that. Warp reports what throws, what draws nothing and what does not respond; a page that
does all of that in the wrong place passes.

- **Lean prompt** (`src/provider/lean-prompt.ts`). Warp sets Pi's custom prompt to about 1,500
  characters: the files on disk are the truth, use the file view's names exactly, write a file of
  more than about `window / 100` lines as a skeleton of stubs that declares every shared variable
  and ends with the lines that wire and start it (event listeners, the first call), then fill
  the stubs a few per edit, copy `oldText` from the view, work on the part of a file that is in
  view, fix a bug in the step that notices it, fix what Warp finds when it runs a
  finished page, and fix every problem before finishing. Pi then leaves out its own tools, rules and documentation sections. A
  user's own `SYSTEM.md` or `--system-prompt` is kept, and the mode does without it. The prompt
  also drops other extensions' tool guidelines. Pi's built-in tools are declared with one-line
  descriptions and no parameter descriptions, for that request only, so the prompt and tools take
  about 1,000 tokens instead of 1,840.
- **Reasoning** (`replayedReasoningChars` in `src/provider/small-window.ts`). A reply's reasoning
  is sent again with it when it is at most an eighth of the window, and left out when longer.
  Warp reuses its live state only for a request that begins with the whole prompt before it, and
  that prompt ends where the reply's reasoning starts. Sent without their reasoning, none of 28
  requests reused anything and each prefilled 2,100 to 4,200 tokens; the nine requests of earlier
  runs that sent it reused the whole prompt before them. A finding the model only reasoned about
  also reaches its next turn this way.
- **Checkpoint** (`src/provider/checkpoint.ts`). At the end of a turn that called tools, Warp
  sizes the next request at 2.4 characters a token (8,549 characters measured 3,567 tokens). If
  it would leave the reply less than a quarter of the window, Warp writes a checkpoint as a Pi
  compaction, itself and at once. No request goes to the model, so it costs no prefill and states
  nothing that is not in the session or on disk. It holds, within a fifth of the window:
  - the user's requests, verbatim;
  - the steps taken, one line per call (`edit game.html: replaced moveBall, update (76 lines
    now)`), a call repeated with no file changed in between marked `(repeated)`;
  - the file view (below), read from disk at that moment;
  - the next piece of work: the stubs left, starting at the first, or the first problem. After
    three steps in a row that changed no file, it says so.

  Older steps give way first when it is over its share; the latest three always stay. The last exchange (the model's reply and
  its results) stays as it was when it takes at most a fifth of the window and still leaves the
  reply its quarter, so the model sees what it just did. The checkpoint then says that this step
  is the last one listed and that the view already includes it: a model that saw its own edit
  below a view already holding the edit's functions took the view for stale and read the file. A turn that called no tool is the run's
  answer and is never checkpointed. Pi's own threshold is set to an eighth of the window and acts
  as a backstop: it counts a reply's reasoning as history, which is not sent again. When Pi asks
  (threshold, overflow or `/compact`), Warp writes the same checkpoint; after an overflow or
  `/compact` nothing before it is kept. Pi holds the limits it read when it started, so after
  Warp changes them it asks too early until `/reload`; when Pi asks well below Warp's limit, Warp
  says so once a session.
- **File view** (`src/provider/file-view.ts`). For every file the session wrote or edited, most
  recent first: variables, object fields, objects built, functions with parameters and lines, the
  events it listens for with their lines (`listeners: keydown 236 · mousemove 240`, or
  `listeners: none` for a page with none), stubs exactly as on disk, and problems. A field only
  ever set to strings shows them
  (`mode='menu'|'play'|'over'`), and a field first set outside the object's literal is listed with
  its line (`slowT (added at line 94)`): a model that saw `slow` in the keys and `S.slowT` in a
  function took the second for a misspelling and renamed it, which broke the timer. Names never used are listed only once no stub is left: until
  then the stubs' callers do not exist yet, and listing them sent the model looking for those
  callers for ten turns. A page Warp ran is marked `runs without errors`, or what it threw is
  among its problems. Over its room it drops the values that are expressions, then the
  numbers, then names all but the first four stubs by line, then drops the objects built, then parameters, then lines of its lists, but never a stub
  or a problem. Room left at the level that fits goes to quoting more stubs, in the file's order:
  a model fills six or so per edit, and shown four it spent five of a run's first seven turns
  reading the file for the others' lines.
- **Bounded results** (`src/provider/tiny-guard.ts`). What enters the history stays in it until the
  next checkpoint, so it is bounded when it is made. The results of one turn share a sixth of the
  window. A `read` is given the `limit` of whole lines that fit, and Pi's own note says where to
  read on; other output keeps its first whole lines and says how many it had. Shown a result cut
  with "the rest is not shown", the model read the rest and lost the first half, for 23 turns.
- **Redundant reads** (`src/provider/tiny-guard.ts`). A `read` whose exact lines are already in a
  result of the request is refused once, with a note that the lines are above and unchanged. Other
  lines, a file that changed, and the same read asked a second time all pass.
- **After each write and edit** (`src/provider/file-check.ts`). The result carries a short check:
  the file's lines, the stubs left by name and line, how a finished page ran, its problems, and
  for an HTML page with no stub left the names nothing uses (`never used: startGame, launch`).
  Pi applies the parts of an `edit` all or none. A tiny window's model edits lines it last saw
  before a checkpoint, so one part of three often cannot match, and sending all three again once
  took seven turns. Here the parts that match exactly are applied, and the result says which were
  left out, with the lines each was closest to; the step is listed as `applied only edits[0],
  edits[2]`. Two slips are mended instead, and the result says so. A line quoted with its
  comment worded differently (a stub, usually) is taken for the one line of the file with that
  code. And a part whose `oldText` starts or ends with a line found nowhere in the file (two at
  most) is matched without it: the model had meant its `newText` to stand there, so that goes
  in whole. A call with a part Pi might still match
  loosely is left as it was. A
  `write` or `edit` whose code starts with one of Warp's notes (`[Warp:`, `[Warp check of`, `[Warp file view`) is refused.
- **No cuts.** The runtime does not shorten earlier messages in a tiny window. A cut told the
  model to read the lines again, and changed the prompt the next request continues.
- **Completion gate** (`src/provider/completion-gate.ts`). When a run is about to settle with the
  model's answer, and a file written since the user's last message has stubs left or problems,
  Warp adds a message listing them and continues the run. It does this at most twice per request,
  and never after an abort.

At 6,144 tokens the prompt and tools take about 1,000 tokens, a checkpoint up to 1,228, a kept
exchange up to 1,228 and one turn's results up to 1,024, so a checkpoint is followed by about two
turns. The second of them begins with the first's whole prompt, so only what follows is prefilled.

A reply cut off at the limit right after a checkpoint that kept nothing ends the run: Pi has
nothing left to compact for its one retry.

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
  four minutes.
- While the model writes a tool call, nothing is shown. Sipp streams a reply's text and reasoning
  token by token, and its tool calls only when the reply ends. A 1,500-token edit at one token a
  second is 25 minutes of silence, which cannot be told from a hang.

## Verification

```sh
npm test   # compaction policy, window-full recovery and a stock-Pi session with a growing read loop
```

`/warp info` in a Pi session reports the context in use and the last request's usage.
