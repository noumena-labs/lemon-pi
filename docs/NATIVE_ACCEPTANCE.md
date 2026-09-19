# Native acceptance — 2026-09-17

## Verified baseline

- Windows x64; NVIDIA RTX 3090, driver 581.95, 24576 MiB; Pi 0.85.1.
- Vendored Sipp wrapper/platform version 0.1.0; source revision
  `0c2a9282e535ec86f5d0d428b16cdda6b0a61fd8`, dirty checkout.
- CUDA binary SHA-256:
  `3b7c5f894d09263af22a1f53f5f9585c1613f69b6625dc450dddfc4349bdcccb`.
  Installed, vendored and staged CUDA copies matched; no rebuild or restaging occurred.
- Artifact: `workspace/lfm2-f16/lfm2-f16-cuda.uma` in Sipp-WarpEngine, outside Git.
- Model revision: `3b49bbe2ca04d400ac02abef7f40caf95ee43a75af806d8d05c29d45a1c3041c`.
- Artifact build: `94d7328fff82aad4fc5dc09676043cbdc83508902b75ff808cebbe28afc47448`.
- Family lfm2.5-230m; target CUDA PTX80; maximum context 128000,
  effective context 8192, max output 2048.
- Serving metadata: tools family lfm2; thinking markers `<think>` / `</think>`,
  switchable=false. Pi high means model default; graded effort/off are unavailable.

## Results

`npm run test:native` uses the actual production Pi Package, online startup, tools
and skills enabled, isolated sessions and disposable files. The latest observed
report is `.pi-warp/native-acceptance/2026-09-17T23-33-07.709Z.json` (ignored).
The original run is retained as `2026-09-17T22-11-48.640Z.json`.

The expanded repository gate failed all nine fresh natural-language fixture runs
and the real-checkout quickstart prompt. Report:
`.pi-warp/repository-acceptance/run-7Ftkj4/report.json`. Single-file read, edit,
skill and cancellation controls passed again; thinking remained unobserved.
Direct Sipp replay reproduced the refusal and the separate two-file control's
malformed repeated calls.
The overall native acceptance command correctly exits nonzero.

| Gate | Result |
| --- | --- |
| Structured transport | Deterministic tests pass schemas, IDs, multiple calls, error-result marking, finish status and thinking mapping |
| Read/result replay | Real model called Pi read; subsequent native answer contained the randomly generated fixture marker |
| Edit and readback | Real Pi edit changed 7 to 11; explicit follow-up read returned the changed contents |
| Skill tool loop | Explicit `/skill:native-fixture` invocation discovered the skill and completed the read/result loop |
| Thinking | Declared by artifact, but no thinking events observed; remains unverified |
| Abort/recovery | Aborted active generation; next prompt returned native output |
| Shutdown/resume | No forced child shutdown; reopened saved session with matching identity and message count |

The overall command deliberately exits 1 because the thinking gate is unverified.
The normal terminal workflow was also exercised with `npm run dev -- --project`
against a disposable acceptance project: `/warp` showed the capability distinction,
Pi executed read and answered with the fixture marker, Esc interrupted a counting
response, `/quit` exited cleanly, and `--continue` restored the conversation and
aborted turn. No developer project edits were made in this walkthrough.

There are no automatic retries. The first run also failed the combined edit/readback
instruction: the model read and edited successfully but skipped the requested final
read. The runner now always asks for readback as an explicit follow-up, recording
whether the model performed it unsolicited. This establishes transport without
concealing imperfect multi-step instruction following.

## Reproduce

```sh
npm run setup -- --artifact "D:\path\to\lfm2-f16-cuda.uma"
npm run test:native
npm run dev
```

Reports retain provenance, events, errors, thinking observations, and disposable
fixtures/sessions under `.pi-warp/native-acceptance/`. Each RPC/event wait is bounded
at 60 seconds; each scenario is capped at six agent turns. The runner is not an OS
sandbox. Test sessions do not replace normal developer sessions or playground edits.

For terminal acceptance: `/warp`, ask to read a fixture, request a long response,
interrupt with Esc, ask a follow-up, `/quit`, then resume using the same project
and `--continue`. Default dev keeps normal Pi features enabled. Safe mode remains
available to isolate text chat, but does not disable thinking for this artifact.

## Remaining upstream reproduction: thinking output

With the exact build/artifact above, Pi selects thinking high (the sole supported
mode). The adapter omits the reasoning override because the artifact is not
switchable. Prompt:

> Solve carefully: three boxes contain 17, 24 and 38 items. We remove 9 from each.
> How many remain? Explain your calculation.

Observed: correct arithmetic answer (52), entirely in text events, with no thinking
block. Expected acceptance evidence: at least one native thinking event if the
model actually emits its declared reasoning format. Metadata alone does not promise
that every prompt causes reasoning; this observation does not prove a parser bug.

Sipp/Warp engineers should reproduce directly with client.chat on this artifact,
inspect raw generated tokens and parsed TokenBatch.kind/final.thinking, and determine
whether the checkpoint emits those delimiters. If it does, trace the artifact-driven
parser and Node event conversion. If it does not, supply a documented suitable
prompt/artifact or clarify that this model has format recognition without reliable
reasoning emission. Do not synthesize thinking or advertise graded effort.

Qwen3.8-27B and switchable-thinking hardware acceptance are outside this milestone.
