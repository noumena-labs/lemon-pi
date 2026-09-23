# Sipp handoff: UMA deployment tuning for the Node endpoint

Pi-warp can read and validate the numeric tuning domains sealed into a UMA's
digest-checked `execution_space` section. The currently vendored Sipp Node
endpoint has no tuning field, so pi-warp rejects `config <id> set/reset <UMA option>` and
catalog entries with nonempty `tuning` rather than loading artifact defaults
while claiming an override is active.

Please add `runtime.warp.tuning?: Record<string, u64>` to the Node endpoint
contract, carry it through Sipp's native configuration and Warp `LoadSpec`, and
call `EngineConfig::tuning` before both model loading and context fitting.
Omitted keys must use the UMA defaults. Unknown keys, values outside the
artifact's declared domain, conflicting declarations, and values unsupported
by the selected backend must return explicit errors. A tuning property must
never be accepted and ignored.

`prepareChat` must report the context window produced with the selected
tuning. The same tuning map must be used for an initial VRAM fit, a later
load, and a refit. Please expose an explicit, queryable runtime feature or
version signal, for example a `warpDeploymentTuning` capability on the Node
module, so pi-warp can reject older vendored builds before attempting an
override. Feature detection by merely passing an extra JavaScript property
is unsafe because the current bridge may ignore it.

Acceptance on the Sipp side should cover omission/defaults, fixed and ranged
domains, unknown/out-of-range values, fitting versus explicit-context loads,
and model disposal before another tuned load. Once a build with this contract
is available, pi-warp can replace its current unsupported-runtime gate,
pass each catalog entry's `tuning` to fit/load, validate explicit windows by
native load before saving, and run the opt-in CUDA comparison for Qwen3.8
`kv_format=0` and `kv_format=1`.
