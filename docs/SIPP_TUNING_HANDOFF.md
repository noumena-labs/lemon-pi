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

## Developer-facing option metadata needed from UMA/Sipp

The current digest-checked `execution_space.sections.interfaces.implementations[].tuning`
record exposes each option's name, integer `minimum`, `maximum`, and `default`.
It does **not** expose a description, unit, or labels for individual values.
For example, the available Qwen3 UMA records `window` as only a numeric domain.
The Qwen3.8 Forge source explains that `kv_format=0` is f16 K/V and `1` is
ggml `q8_0` K/V, but those comments are not sealed into the UMA. Pi-warp has a
source-verified Qwen3.8 explanation for now; it cannot safely explain arbitrary
packages from numeric domains alone.

Please define a versioned, digest-checked UMA metadata contract for each tuning
option with:

- A short display label and plain-language description of what changes.
- Unit and kind: count, bytes, fraction, or enumerated integer. For enums,
  provide every valid value's label and meaning (for example, `0: f16 K/V`,
  `1: ggml q8_0 K/V`), rather than only the numeric interval.
- The package default, allowed domain or explicit value set, and whether an
  option is fixed/read-only for this build.
- Operational effects and tradeoffs: GPU memory/context capacity, speed, and
  any possible output-quality difference. Where effects depend on hardware,
  say so rather than promising a fixed gain.
- When the option takes effect (model load versus request), backend support,
  and any dependencies between options. Qwen3.8's `window`/`mtp_rows` relationship
  is an example that should be expressible as a constraint.
- A stable association between these descriptions and the implementation whose
  domain Sipp actually selected. If implementations disagree, surface the
  selected effective domain or an explicit conflict rather than merging them.

Please also expose through the Node runtime the **effective** selected values
and chosen implementation after load/fit, plus a feature signal for this
descriptive metadata. That lets `/warp config` distinguish a saved override from
the value Sipp is executing, and identify unsupported options before offering
an edit. The UMA should be the portable source of option meaning; Sipp should
report which of those options the current backend can apply.
