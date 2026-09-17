# Handoff: structured tools through Sipp + Warp into stock Pi

## Status update — 2026-09-17

The original text-only gaps below describe the pre-update build. The new vendored
Node API and rebuilt LFM F16 CUDA artifact now pass stock-Pi read/result replay,
edit with explicit readback, skill-driven reads, interruption/recovery and session
resume. This verifies the vertical tool loop; it does not claim all upstream
parser/renderer edge cases are covered. See NATIVE_ACCEPTANCE.md for exact identities.
Thinking mapping is deterministically tested, but no separate thinking output was
observed on hardware. This artifact declares thinking markers with switchable=false.
The remaining upstream reproduction and model-reliability findings are recorded in
NATIVE_ACCEPTANCE.md. No Sipp source changes were made by this acceptance work.

## Outcome requested

Enable a developer to run `npm run dev`, ask stock Pi to read/edit a local fixture,
and receive an answer based on the actual Pi-executed result using local Warp
inference. Pi owns execution, permissions, skills and its agent loop. Sipp/Warp
must transport and interpret structured tool requests/results; it must not execute
filesystem/shell tools or introduce a replacement agent loop.

This is an engineering proposal, not an API already implemented. Source inspection
was performed against the sibling Sipp checkout on 2026-09-15. The shipped build's
revision, dirty status and hashes are in `../vendor/sipp/manifest.json` relative to
this document. Recheck source symbols against the build being changed: dirty source
state is not proof of exact binary provenance.

## Why a greeting currently fails

Pi includes enabled tool definitions in its inference request even when the user
only says hello. In pi-warp, `src/provider/messages.ts::convertContext` rejects
these definitions because `src/runtime/sipp-warp.ts` declares `tools: false`.
This is an intentional capability check before Sipp inference, not a model refusal,
CUDA problem, or Pi permission setting. Deleting the check would leave schemas,
call IDs, arguments and results with no supported end-to-end representation.

The native chat path was implemented around text generation. Inspection establishes
the technical gaps below; it does not establish why upstream originally prioritized
that scope. A tool-trained model and a template mentioning tools are insufficient
without request serialization, tool-aware rendering, output parsing and replay.

## Verified source map

Paths below are relative to **Sipp-Internal**, unless marked pi-warp. Search by
symbol as line numbers will move during implementation.

| Boundary | Look here | Observed gap / change needed |
| --- | --- | --- |
| Published Node declarations | `lib/node/index.d.ts`: ChatMessage, SippChatRequest, SippTextResponse, SippTextRun | Messages expose role/content; no typed schemas, calls/results or structured events. Extend source bindings and regenerate declarations, rather than hand-editing generated files. |
| Node binding conversion | `bindings/node/src/lib.rs`: SippChatRequest (~643), ChatMessage (~726), SippTextResponse (~1036), SippClient::chat (~1267) | Carries text-shaped messages into shared DTOs. Add request/result/event fields consistently. |
| Shared binding DTO | `lib/binding-dto/src/lib.rs`: ChatMessage (~709), SippChatRequest (~770), parse_chat_role (~1350) | Role conversion must support tool results and preserve IDs, names, argument objects and result status. Audit all bindings affected by shared enums. |
| Core messages/status | `crates/sipp/src/core/chat.rs`: ChatRole, ChatMessage; `core/result.rs`: FinishReason | Roles are System/User/Assistant; message content is String. Finish reasons are Stop/Length/Cancelled/Error, with no tool handoff. |
| Local endpoint/driver | `crates/sipp/src/client/local_endpoint.rs`: chat; `engine/driver/request.rs`: ChatRequest | Driver request is messages/options/emit_tokens. Carry tools and policies through local routing, not only public DTOs. |
| Sipp Warp bridge | `crates/sipp/src/engine/warp/mod.rs`: WarpEngine::chat, submit, generation_result | Maps three roles to text messages; emits TokenBatch text and computes stop/length/cancelled. Needs structured request forwarding and response interpretation. |
| Warp facade | `crates/warp/src/lib.rs`: Prompt, Message, Generation, Generated | Chat is Vec<Message(role,content)>; output is text + counters and cancellation. Extend typed request/output transport. |
| Engine entry | `vendor/Sipp-WarpEngine/runtime/engine/src/lib.rs`: SequenceInput::Chat, encode_chat; `src/text.rs`: render_chat/encode_chat | Thread the tool-aware request into the shared renderer and output processing. |
| Artifact-driven renderer | `vendor/Sipp-WarpEngine/runtime/contract/uma/src/render.rs`: ChatMessage, PromptRenderer::render_chat | Serializes role/content messages and binds artifact kwargs, messages, generation prompt and BOS/EOS. No explicit per-request tools parameter or tool history fields. |
| Artifact semantics | `vendor/Sipp-WarpEngine/runtime/contract/uma/src/interface.rs`: ModelInterface, ServingContract | Decide how supported tool formatting/parsing capabilities are artifact-declared and versioned. Update Forge/shared rendering parity if contract changes. |
| Pi bridge (pi-warp) | `src/runtime/types.ts`, `events.ts`, `sipp-warp.ts`, `provider/content-stream.ts`, `provider/stream.ts` | Internal calls/results and Pi lifecycle already exist and have deterministic coverage; production Sipp mapping remains to be connected. |

### Existing features that do not solve this

- `SippChatRequest.extra` exists, but the inspected local driver request has no
  structured tool field. An untyped extra value is not a verified local Warp contract.
- `LocalTextOptions.grammar/jsonSchema` are declarations for constrained text
  options; their existence does not establish structured tool parsing or replay.
- `crates/sipp/src/providers/providers/openai_compat.rs` preserves remote tool calls
  in raw metadata for caller-owned handling. That remote provider behavior is not
  the local UMA/Warp execution path and must not be used as a cloud fallback.
- Static template kwargs cannot represent Pi's changing per-request tool schemas
  and multi-turn results by themselves.

## Proposed minimum contract (agree names before implementing)

Prefer additive compatibility for existing text-only clients. These are required
semantics, not mandated TypeScript method/property names:

1. **Tools on each request:** name, description, JSON Schema parameters. Preserve
   nested objects, required fields, arrays, enums and additionalProperties without
   flattening or lossy rewriting. Define supported tool-choice policies explicitly;
   reject unsupported policies instead of silently ignoring them.
2. **Ordered history:** system/user/assistant text, assistant tool calls (stable ID,
   name, JSON argument object), and tool results (matching call ID, tool name, text,
   error status). Support multiple calls and multiple result messages. Never recast
   results as ordinary user messages or drop IDs.
3. **Structured output:** text plus completed calls, with a distinct tool-handoff
   finish reason and available token usage. For v1, completed calls are enough;
   pi-warp already synthesizes Pi's start/delta/end lifecycle for complete calls.
   Incremental argument events can be a later additive capability.
4. **Validation:** invalid/truncated argument JSON produces a typed error. Never
   replace it with `{}`. Unknown tool names/duplicate IDs/mismatched results must
   have documented validation behavior. Never execute a partial call after abort.
5. **Capability discovery:** report support for the loaded model/artifact and
   backend, not just the existence of Node methods. Distinguish text, tools,
   incremental tools, thinking and tool-choice policies. Unsupported artifacts
   fail explicitly rather than selecting a guessed parser by filename.
6. **Lifecycle:** one final response, consistent ordering, error propagation,
   cancellation through parsing/generation, bounded buffering, late-event handling,
   endpoint cleanup and successful next-request recovery.

Illustrative round trip, independent of chosen wire naming:

```text
request tools: read(path: string)
user: Read message.txt and report its marker.
assistant tool call: { id: "call-1", name: "read", arguments: { path: "message.txt" } }
finish: tool handoff
Pi executes read
next request history includes that assistant call, then:
tool result: { callId: "call-1", name: "read", text: "marker: violet-comet-42", isError: false }
assistant: The marker is violet-comet-42.
finish: stop
```

## Work packages and owners

### A. Sipp API/core: define and carry structured data

Agree an end-to-end schema and capability contract with Warp and pi-warp first.
Extend core roles/messages/results and driver requests, shared DTO conversion and
Node bindings. Make tool result conversion exhaustive. Audit other bindings and
remote providers for enum/API compatibility. Regenerate and package matching Node
wrapper, declarations and native binary. Keep existing text-only calls working.

### B. Warp/UMA: render requests using artifact semantics

Extend the shared renderer input to include the current tools and structured
history. Use the artifact's own template and declared semantics. Define precedence
for request-owned bindings versus static artifact kwargs (including tools) and
reject collisions. Preserve Pi's supplied system prompt. Add device-free golden
render tests for first tool-enabled turn, assistant call, tool result and follow-up.
Use the same implementation for runtime and Forge/oracle checks. Assess whether
existing artifacts require regeneration; do not silently reinterpret old artifacts.

### C. Warp response layer: recognize calls and return structured results

Implement model-format-aware output interpretation where the artifact semantics
are available. Keep it out of pi-warp and out of kernels. Buffer ambiguous output
until its type is known so raw control tokens/argument fragments do not leak as
ordinary user-visible text. Bound buffering and specify behavior for mixed text,
multiple calls, malformed JSON, end-of-stream, output limits and interruption.
Start with completed calls plus text; no grammar compiler or kernel specialization
is required merely to demonstrate the generic tool loop. Grammar enforcement can
improve reliability later, but JSON-shaped output alone is not the entire contract.

### D. Sipp bridge/Node streaming: expose actual events

Thread the parsed calls through Warp Generated/engine results into Node final
responses (and optional events). Map tool handoff distinctly from natural stop.
Do not infer tool success solely from a stop token. Keep token counts and resource
ownership correct. Verify cancellation signals reach decode while generation is
active: inspect `engine/warp/mod.rs::Watch::drop` and the surrounding driver polling
path. Its cancellation forwarding occurs on Drop; this is a review point, not a
confirmed cancellation defect. Earlier Pi UI abort tests alone do not establish
exact GPU cancellation latency.

### E. pi-warp integration after the new build exists

Run `npm run vendor:sipp` with the matching staged build. Inspect its actual
exported declarations, map the new API in SippWarpRuntime, derive capabilities,
and remove the tool rejection only when the full path supports it. Keep Pi's
existing loop, converter validation and terminal stream rules. Normal `npm run dev`
already enables Pi tools/skills; `--safe-mode` remains an optional diagnostic mode.

## Tests and delivery gates

1. **DTO/unit:** tool schemas survive Node -> DTO -> core -> Warp unchanged;
   call IDs/arguments/error results survive reverse and replay paths. Text-only
   clients remain compatible. Unsupported policy/model errors are explicit.
2. **Renderer/parser without GPU:** golden request templates and replay; every
   possible split boundary in call markers/UTF-8/JSON escapes; multiple calls,
   mixed text, malformed/truncated arguments, duplicate IDs and unknown tools.
3. **Native Node integration:** one real UMA produces a valid structured call;
   replay a synthetic tool result through client.chat and obtain a final answer.
   Assert no hidden tool execution in Sipp. Verify cancellation during text/call
   output, one terminal, no late completed calls, cleanup and next generation.
4. **Stock Pi Windows CUDA acceptance:** default dev, production package, tools
   enabled. Read a temporary fixture containing a freshly generated random marker,
   verify Pi executes the read and a subsequent native request receives the result,
   then verify the final answer contains the marker. Edit one value in a disposable
   function and inspect it via a subsequent read. No test runtime is allowed here.
5. **Skills/context:** load a fixture skill that instructs a read; verify Pi discovers
   the skill and the model's tool request reaches actual Pi execution. Exercise
   multi-turn follow-up, abort/recovery, exit/resume and no duplicate model load.
6. **Delivery:** provide complete staged wrapper/types/Windows CUDA package,
   build revision and dirty status, protocol/capability notes, artifact identity and
   target, any required artifact migration, test commands and observed results.

Tool transport correctness and model tool-use quality are separate gates. Use an
artifact whose model/template actually supports tools; the small LFM chat acceptance
artifact does not establish tool-use reliability. Qwen3.8 acceptance requires its
actual CUDA artifact and a real run, not an inference from model family naming.

## Definition of done

A real local model chooses a tool, Pi executes it, Sipp/Warp accepts the structured
result in the next request, and the model answers from that result. Read/edit/skill,
cancellation and resume checks pass in ordinary dev mode. Updating a TypeScript
interface, enabling the Pi toolbar, printing JSON, or passing fake-runtime tests
alone does not satisfy this gate.
