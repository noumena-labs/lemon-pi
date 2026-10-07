# Sipp handoff: responses bounded by the window

## Where pi-warp stands

A Warp response in pi-warp no longer has a limit of its own. Before each turn
`src/runtime/sipp-warp.ts` measures the rendered input with `client.prepareChat` and runs `client.chat`
with `contextWindow - inputTokens` as `maxTokens`. Pi is told `maxTokens = contextWindow`, so every
`length` stop is a full window, which Pi drops, compacts and retries once (see
[Context management](CONTEXT_RECOVERY.md#responses)). Two Sipp behaviours sit under that design.
Sources below are Sipp-Internal at `d8fa4ef`, the `sourceRevision` in `vendor/sipp/manifest.json`.

## Requested

**1. A tool call cut off after a finished one is reported as a clean `tool_use`.**
- When generation is cut off, Warp's output reader drops an unfinished call span and returns the calls
  that completed (`OutputReader::finish_cut_off`,
  `vendor/Sipp-WarpEngine/runtime/contract/uma/src/output.rs`). The engine reports `Length`
  (`crates/sipp/src/engine/warp/mod.rs`).
- The client mapping then replaces the finish reason with `ToolUse` whenever any call is present
  (`crates/sipp/src/client/map.rs`, the response builder: `if tool_calls.is_empty() { result.finish_reason } else { FinishReason::ToolUse }`).
- So a response that finished one call and was cut off inside a second reads as a complete `tool_use`
  with one call. Pi runs that call, and nothing tells the model the second one was lost. With
  responses bounded only by the window this needs a full window, so it is rare, but it is silent.
- Requested: keep `length` when generation hit its limit, even with completed calls. Pi already
  handles that shape: it fails every call in a `length` message and asks the model to re-issue them.
  pi-warp would then allow calls with `length` in its check that calls and `tool_use` agree
  (`complete` in `src/runtime/sipp-warp.ts`).
- The GGUF path drops every call on a cut-off (`crates/sipp/src/engine/driver/chat.rs`), so the two
  engines disagree today. The same rule for both would help.

**2. A way to ask for the room the window leaves.**
- `maxTokens` left out means 64 (`DEFAULT_MAX_TOKENS` in
  `crates/sipp/src/runtime/config/inference_config/mod.rs`, applied in `local_query_options` in
  `crates/sipp/src/client/map.rs`). 0 is refused (`crates/sipp/src/client/validate.rs`).
- pi-warp therefore renders and tokenizes the whole conversation twice per turn: once in
  `prepareChat`, once in `chat`.
- `RequestBudget` does not expose `tail_positions`. Next to a full window `window - input` can still be
  refused (`RequestContext::fits` in `vendor/Sipp-WarpEngine/runtime/engine/src/lib.rs`), which then
  goes through Pi's overflow recovery. That is harmless but avoidable.
- Requested: an explicit chat option, for example `maxTokens: 'window'`, that the engine resolves after
  it has measured the input, honouring `tail_positions`. Changing the default when `maxTokens` is left
  out would affect other callers, so an explicit value is safer.
- pi-warp would then drop its `prepareChat` call and pass that value, keeping a number only for the
  summary limits Pi sets.

## Tests

- **Request 1:**
  - A `map.rs` unit test: a `GenerationResult` with completed calls and `FinishReason::Length` keeps `Length`.
  - The cut-off reader test in `output.rs` already covers the dropped span.
- **Request 2:**
  - A Warp engine test: a `'window'` request on a nearly full session generates up to the window and ends in `length`.
  - An input that alone outgrows the window is still refused with `context_length_exceeded`.
