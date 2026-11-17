# Sipp handoff: UMA deployment tuning

## Delivered (Sipp-Internal working tree on 500d996, vendored here)

- `runtime.warp.tuning?: Record<string, number>` reaches Warp's `EngineConfig::tuning` through the
  Rust config, the binding DTO (whole numbers from 0 to 2^53 - 1, refused otherwise), napi and the
  Python binding. The engine fits the window with it and refuses an undeclared name
  (`FORGE-R0160`) or a value outside the declared domain (`FORGE-R0131`) at load.
- `warpFeatures()` on the Node module reports `deployment-tuning` and `device-budget`; builds
  without the Warp engine report none. lemon-pi vendors a build that has both and does not check.
- `warpDeviceBudget(runtime?)` reports the device budget a load with that runtime config gets now
  (Warp's reserve, capped at free memory less the residency margin). Pi-warp fits windows inside it,
  so a fitted window is one a load serves.

Covered by `sipp-binding-dto` and `engine::warp::device` unit tests, the GPU-gated
`sipp-warp` `generates` and `sipp-rs` `uma_through_the_client` cases, and `lib/node/tests/uma.test.mjs`.

## Still requested

**Option metadata in the UMA.** The digest-checked
`execution_space.sections.interfaces.implementations[].tuning` record carries each option's name and
integer `minimum`, `maximum` and `default`, nothing else. Pi-warp explains `window` itself (the engine
reads it as the decode positions per submission) and has source-verified Qwen3.8 explanations
(`kv_format` 0 = f16, 1 = q8_0), but cannot explain other packages' options. Please add optional
sealed keys per option: a label and description, unit and kind (count, bytes, enumerated), value
labels for enums, whether it is lossy (can change output), when it applies (load or turn), and
constraints between options (Qwen3.8's `window` and `mtp_rows`). `realize.rs` reads keys with
`spec.get`, so this can be additive.

**Effective values.** The engine clamps a value above a probe's `probe_max` silently. Reporting the
values actually in effect after load (and the selected implementation) through the Node runtime
would let `/warp config` show what Warp runs rather than what was saved.

**Per-turn overrides (optional).** `TurnSpec::tunables` exists in the engine but Sipp does not expose
it. `/warp config tune` therefore reloads the model once per candidate, which costs minutes on a
large model. Per-turn overrides would help only for options that do not change what a session
allocates; the engine leaves sizing those to the caller, so they need the metadata above first.

## Device reserve on WDDM (from lemon-pi)

`warpDeviceBudget` keeps `max(512 MiB, total / 6)` free on an evictable (WDDM) device and takes it from
memory that is already free (`sizing.rs`, `DEVICE_RESERVE_FLOOR` and `reserve_share`). What the desktop
and other applications hold is therefore paid twice: once by being in use, and again by a reserve meant
for them to grow into. On a 16 GiB card with ~1.5 GiB in use, a load gets ~11.8 GiB, so a 13 GiB model
is refused however `vram` is set. lemon-pi now states `warp.device_memory_bytes` itself (free less a
`gpu-reserve` of 1 GiB on WDDM by default, user-adjustable down to Sipp's 512 MiB margin). Sipp should
consider making the reserve a deployment setting, or counting memory already in use toward it
(`reserve = max(floor, total / 6 - (total - free))`), so callers that pass no budget get the same.
Note that an explicit `device_memory_bytes` is used as given, with no safety-margin cap.

## Found while verifying (pre-existing at 500d996, unrelated to tuning)

With `lfm2-q4km-cuda.uma` on an RTX 3090, `cargo test -p sipp-warp --test generates -- --ignored`:

- `a_turn_that_ends_inside_a_window_is_continued`, `a_short_turn_continues_a_long_one`,
  `a_conversation_survives_a_side_request_in_the_pool` and `a_fork_keeps_the_branch_it_left` fail
  with "the second turn started over" (no cache hit) on HEAD as well. These use raw text input;
  chat continuation through Pi does reuse the prefix (a follow-up turn reads ~2,000 cached tokens).
- `an_unstated_window_is_fitted_to_the_device_budget` ran for over ten minutes in the debug build
  before the watchdog stopped it.
