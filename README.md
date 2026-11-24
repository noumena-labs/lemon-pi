# lemon-pi: Warp for Pi

> **Using lemon-pi?** Install it with `pi install npm:@sipphq/lemon-pi`; the
> [user guide](release/README.md) covers requirements, your first model and everyday commands.
> This README is for developing lemon-pi.

A [Pi](https://github.com/earendil-works/pi) package that runs sealed `.uma` models locally through the
repository-vendored Sipp/Warp runtime. Stock Pi keeps its TUI, prompts, tools and sessions; Warp
supplies inference. Requires Node >=22.19.0 and Windows x64 or Linux x64 with CUDA 13, or macOS arm64
with Metal. The published package's postinstall downloads NVIDIA's CUDA 13 libraries when none is
installed (`src/runtime/cuda.ts`; the files come from the "Publish CUDA bundle" workflow). Public Sipp packages do not contain the UMA API used here.

## Start here

```sh
git lfs pull --include="vendor/sipp/**"
npm run setup -- --artifact /path/to/model.uma   # or: npm run setup, then /warp hub in Pi
npm run dev
```

Setup installs locked dependencies and verified copies of the vendored Sipp build, builds, registers
this checkout as a Pi Package, and runs static checks. It never loads a model: a model's context
window is fitted to the GPU the first time Pi loads it. `npm run doctor` checks that stock Pi loads
the package. State, configuration and sessions live under the ignored `.pi-warp/`; your normal
Pi configuration is untouched. Interactive setup also offers to import the latest staged Sipp build
from `../Sipp-Internal/.build/artifacts/npm/` (default No; `--update-sipp` for automation).

`dev` opens stock Pi on this repository with its normal tools, skills and extensions, using the
dedicated `.pi-warp/agent` directory. In the terminal UI the selected model starts loading in the
background as soon as Pi opens (the footer shows `Warp · <model> · loading 42 s`, then `loaded`); a
prompt sent meanwhile waits for that load instead of starting another. The loaded model then stays
resident across prompts, `/new`, `/resume` and `/fork`, and is released at quit, `/reload`, or when
you switch to a non-Warp model.

| Command | Purpose |
| --- | --- |
| `npm run dev` | Open Pi with its saved default or resumed session model |
| `npm run dev -- --model <id>` | Start with a specific Warp model |
| `npm run dev -- --project "D:\path"` | Use another working directory; add `--continue` to resume |
| `npm run dev -- --safe-mode` | Offline text chat; tools and resource discovery disabled |
| `npm run warp -- <command>` | The `/warp` commands from the shell, against `.pi-warp/agent` |
| `npm run doctor` | Read-only package, catalog, vendor and Pi registration checks |
| `npm test` | Unit and stock-Pi integration tests (no GPU) |
| `npm run test:native` | Opt-in CUDA acceptance through Pi, under the watchdog |
| `npm run bench` | Sipp throughput benchmark, under the watchdog |
| `npm run vendor:sipp` | Maintainer: replace the vendored runtime from a local Sipp build |

Development observability (`pi-token-speed` for tok/s and a context inspector, pinned in
`scripts/dev-observability.json`) is synchronized into `.pi-warp/agent/settings.json` by setup and
`dev`. Pi downloads them on first launch. They are
development tools, not provider dependencies; `/tps` configures the speed display.

## `/warp`: select, download, configure

`/warp` does three things. Every menu title, the footer (`Warp · lfm2.5-230m · loaded`) and every
typed reply name the Warp model it acts on. Nothing in `/warp` loads a model unless you ask it to
(`config load`, `config tune`): setting a model up, and changing its settings, only saves them.

1. **Manage local models.** Every complete `.uma` in the models folder is set up as a Warp model at
   startup, so Pi's own `/model` lists it next to every other model; switch with `/model` or
   `/warp models`. A model set up this way has no context window yet: the first load fits one to the
   GPU and saves it. `/warp models` also shows each model's state, `Add a file…` sets up a `.uma`
   from anywhere, `Unlist a model…` takes one off the list and keeps its file (a download stays off
   the list until it is added again), and `Delete a downloaded model…` deletes one from disk.
2. **Find and download models from Hugging Face.** `/warp hub` lists the public `noumenalabs` `.uma`
   repositories, with a search row. Picking one downloads it into the models folder; when it
   finishes, Warp sets it up and switches Pi to it (unless a turn is running), and the preload fits
   and loads it.
3. **Settings.** `/warp config` offers two pages. **Model settings** are the selected model's: Warp's
   load settings, then the tuning the UMA itself declares (every UMA has a decode `window`; Qwen3.8
   adds `kv_format` and dispatch caps). Choosing a setting offers its values, with "What does it do?"
   explaining its default, allowed values and when to change it. The same page applies a preset,
   tunes the model for this GPU, loads or unloads it, makes it Pi's startup model, and shows its
   details. **Global settings** apply to every model: `preload`, `models-dir` and `gpu-reserve`.
   With no Warp model selected, `/warp config` still opens; model settings ask which model first.

Type `/warp` and press Enter for the menu. A subcommand without arguments opens its own menu, and
Esc backs out without changing anything. Arguments run the same actions directly:

```text
models [<model>]                           List local models, or select one
models add <file.uma> [--context N]              Set up a local file (nothing loads)
models unlist <model>                      Take a model off the list; its file is kept
models delete <model>                      Delete a downloaded model from disk (and from Warp); hub downloads it again
hub [<query>]                              Public .uma repositories on Hugging Face (noumenalabs)
hub <org/repo>[/<file.uma>] [--revision R] Download into the models folder, set it up and use it
hub cancel                                 Stop the running download; its partial file is kept for resuming
config                                     The selected model's settings, then the global ones
config [model] <setting> [<value> | reset] Explain or change a setting of the selected model
config global [<setting> [<value> | reset]] Global settings: preload, models-dir, gpu-reserve
config load | unload                       Load the selected model now (fitting its window), or free its GPU memory
config default                             Make it Pi's startup model
config details                             Sealed metadata, file provenance, Pi model ID
config tune                                Measure each decode window on this GPU; keep the fastest
config preset speed | context | default    Apply a set of settings
info                                       Status of the selected model, GPU memory, context use, last-request speed
help                                       This reference
```

A global setting can also be named without `global` (`config preload off`).

`<model>` is a list number, a name, a file name, or a unique part of one. `config --model <model> …`
addresses a model other than the selected one. Pi's own model ID (`warp/<id>`, used by `/model`,
`--model` and scripts) is shown by `config details`; you rarely need it.

Completion follows as you type after `/warp `: subcommands, local models and downloaded files,
setting names with their current values, and allowed values. Matching is fuzzy (`/warp cfg` finds
`config`). Pi's `/model` switches models as well; Warp releases the previous GPU endpoint before
loading the next.

`/warp info` separates the first token and decode rate Pi observes from Sipp's native measurements.
The footer's tok/s (`pi-token-speed`) is a 1 s sliding window while Pi streams, then the agent run's
average. Its clock starts at the first streamed token and pauses from each tool call other than an
edit or write until the next token, so it leaves out the first prefill and most tool time.

### From the shell

The same grammar runs as `lemon-pi` (`npm run warp -- <command>` in this checkout, against
`.pi-warp/agent`). It targets `PI_CODING_AGENT_DIR` or Pi's default agent directory;
`--agent-dir <dir>` selects another. Without a running Pi, "the selected model" is Pi's startup
model: `lemon-pi models <model>` sets it and `lemon-pi config …` changes its settings. Loading and
unloading need Pi; a shell download runs in the foreground (Ctrl+C stops it and keeps the partial
file) and needs `/<file.uma>` when a repository has several variants. Shell GPU fitting refuses while
a Pi process is active for that agent. Pi re-reads `warp.json` at session start and before each
`/warp` command, so shell and hand edits appear without a reload.

## Models from Hugging Face

Noumena publishes `.uma` builds as one Hugging Face repository per model, with a file per variant
(for example a quantization or a CUDA target). `/warp hub noumenalabs/<model>-uma`:

1. Pins the requested revision (default `main`) to its commit and lists the repository's `.uma` files;
   with several variants Pi asks which one.
2. Reads only the artifact's sealed metadata with HTTP range requests (a few megabytes) and shows the
   model family, tools and thinking support, maximum context, tunables, and whether its weights fit
   this GPU. Weights that cannot fit are refused before anything is downloaded.
3. Downloads into the shared models folder, `~/.sipp/models/<org>/<repo>/<file>` by default
   (`SIPP_MODELS_DIR` or `/warp config models-dir <path>` changes it), resuming an interrupted
   transfer, verifying size and the published sha256, and recording provenance beside the file.

In Pi the download runs in the background with progress in the footer. When it finishes, Warp sets
the model up and, if Pi is idle, switches to it; the preload then fits its window and loads it. From
the shell, the download becomes Pi's startup model. Only public repositories are supported;
`HF_ENDPOINT` selects a mirror. A file already present with the same hash is reused.

## Models and configuration

`/warp config` is the usual way to change these. They are saved in the catalog,
`extensions/warp.json` under the agent directory (`/warp info` prints its path):

```json
{ "version": 2, "models": [
  { "id": "qwen38-27b-gsq-rco-iq3s-mtp", "artifactPath": "D:/models/qwen.uma", "fitted": true, "contextWindow": 124928 }
] }
```

- **Identity and capabilities come from the artifact.** The ID derives from the UMA family; tools,
  reasoning and continuation are the formats Forge sealed at bake. An artifact without a tool-call
  family refuses Pi's tool definitions; rebake it, or use safe mode for text chat. Pi's `high`
  thinking level means model-default thinking; only `thinking.switchable` artifacts offer off, and
  `low`/`medium` are offered where the artifact's template declares levels of those names (Qwen3.8:
  `low`, `medium`, and `xhigh` as its default).
- **`context`.** Warp allocates a session in full for its window, so the window is fitted to the
  GPU, at the model's first load rather than at setup: the device budget is what is free less the
  GPU reserve, and Warp serves the largest window that fits beside the weights and saves it to
  `contextWindow` (`fitted: true`). Until then Pi plans with a provisional window of 32,768 tokens
  (or the UMA maximum, if smaller). Changing the pool, the GPU or tuning drops a fitted window, and
  the next load fits it again. Setting `context` (or `--context N` when adding) states a smaller
  window instead, to leave memory for other work or load faster; a stated window is never refitted,
  and `context reset` fits one again. At load Warp serves the saved window or refuses with where the
  GPU's memory goes; it never shrinks it.
- **`gpu-reserve`** (global; default 512 MiB, the least) is the GPU memory Warp leaves free beside a
  session, taken from what is free at load, so memory the desktop and other applications already
  use is not counted twice. It is the one knob for how much of the GPU Warp takes. Sipp alone keeps
  a sixth of a Windows desktop (WDDM) card, 2.67 GiB on a 16 GiB card, which refused a 13 GiB model
  outright. More reserve leaves room for other applications to grow; under WDDM, too little lets
  Windows page the model out when they do, which Sipp measured slowing decode 5-13x.
- **`prefix-pool`** (default 0) sizes Warp's pool of settled prefix state. A request that extends
  the last prompt continues the live state; a pool also keeps other branches, but at a large window Sipp's
  automatic pool (`auto`) cut decode from ~75 to 15-40 tok/s on a 24 GiB card. **`gpu`** (CUDA
  ordinal) is the other load setting. Changing the pool or the
  GPU refits a fitted window; edits that do not change what is loaded (an ID, an unchanged reload)
  keep the resident model instead of reloading it.
- **Responses** have no limit of their own: one may use whatever the window leaves, reasoning and
  tool calls included. Pi compacts early enough to keep `min(16384, context / 4)` tokens free for
  one; a response that still fills the window is dropped, and Pi compacts and retries it once.
- **UMA tuning.** `/warp config <tunable> <value>` sets a value within the domain the UMA declares
  and `reset` returns it to the UMA default; Warp fits the window with the tuning applied, so saving
  refits a fitted window, and Sipp refuses a value outside the domain at load. `window` is the
  number of decode positions one GPU submission covers; it never changes the generated text.
  `kv_format 1` (Qwen3.8) stores the KV cache as q8_0, which roughly doubles a fitted window and
  can change output. Other packages' tunables are shown with their domains only; the UMA does not
  describe them yet (see [the Sipp handoff](docs/SIPP_TUNING_HANDOFF.md)).
- **`config tune`** loads the model once for each decode window worth trying (the UMA default and the
  powers of two in its domain), times the same fixed reply at each, and saves the fastest that is at
  least 3% faster than the default and writes the same text. Results are kept per UMA build and GPU
  under `~/.sipp/tuning`. The first run on a large model takes several minutes per load.
- **Presets** are ordinary edits: `speed` (pool off, f16 KV, and the window `config tune` measured on
  this GPU), `context` (all the memory Warp may use plus q8_0 KV where the UMA offers it) and
  `default`. Each refits the window at the next load.
- **Compaction.** Pi's defaults assume a huge window; setup writes initial `compaction` settings sized
  for the smallest model, and later runs preserve your edits. See [context management](docs/CONTEXT_RECOVERY.md).

Relative artifact paths resolve against the catalog's directory; URL and UNC sources are rejected.
Sipp's model registry is shared per user under `~/.sipp/store` (`SIPP_HOME` moves it), so opening a
new project does not register and hash the artifact again.

## Troubleshooting

- **`artifact_build_id ... does not match the sealed content identity ...`**: the UMA itself is
  inconsistent. Rebake it with a Forge CLI built from the same Sipp source as the vendored runtime;
  editing `warp.json` or refitting cannot repair it.
- **Model fails to load with "Not enough free GPU memory"** or "no context window fits beside
  them": the message shows what is in use, the reserve, the weights and what is left. Free the GPU,
  lower a raised reserve (`/warp config gpu-reserve reset`), store the KV cache as q8_0
  (`/warp config kv_format 1`, where the UMA offers it), or state a smaller window
  (`/warp config context 8192`). `npm run setup -- --refit` refits every fitted model at its next
  load. `/warp info` shows the same breakdown.
- **Slow or stalling decode near full VRAM**: on Windows set NVIDIA Control Panel → *CUDA - Sysmem
  Fallback Policy* → *Prefer No Sysmem Fallback*, so running out of VRAM fails fast instead of
  paging GPU memory to system RAM.
- **LFS pointer errors**: run the `git lfs pull` command above.

## Updating Sipp

```sh
npm run vendor:sipp   # from an already-built ../Sipp-Internal
npm run setup -- --refit
```

`--refit` drops every fitted window, because a new Sipp may budget GPU memory differently; each model
fits its window again at its next load. Setup itself loads nothing.
`vendor:sipp` runs Sipp's Node packaging script (never a compiler), merges the staged wrapper and
native packages with existing vendored targets, rewrites their platform dependencies to relative paths, validates, and swaps in
the replacement with rollback. `--staged --in-place` copies already staged packages when Windows
denies the directory rename. The manifest records the source revision and dirty state. Native
binaries use Git LFS; `.uma` files stay outside Git.

## Releasing

Users install one package, `@sipphq/lemon-pi`. A release publishes it together with one package per
platform, staged from this checkout without compiling anything:

| Package | Contents |
| --- | --- |
| `@sipphq/lemon-pi` | The Pi package: the extension, runtime and CLI as compiled JavaScript, and Sipp's router (`sipp/`); [release/README.md](release/README.md) is its README |
| `@sipphq/lemon-pi-<platform>` | One vendored native binary; npm installs only the one matching the machine, as an optional dependency of lemon-pi |

All of them take `version` from package.json. The repository package itself is `private` and is never
published. `vendor/sipp` keeps the layout the Sipp-Internal import PRs write; only the staged copies
are renamed.

```sh
npm run build && npm run release:stage   # .build/release/packages and tarballs, in publish order
npm run release:smoke                    # install them like Pi does and check this platform
```

To release:

1. Bump `version` in package.json.
2. Merge to `main` and wait for **CI** to pass.
3. Run the **Release lemon-pi** workflow (Actions → Release lemon-pi) with `dry_run` on. It stages the
   packages, runs `npm publish --dry-run`, and smoke-tests the install on Windows, Linux and macOS runners.
4. Run it again with `dry_run` off. It publishes the platform packages, then lemon-pi (skipping versions
   already on npm), tags `lemon-pi-v<version>` and creates a GitHub release.

One-time setup: add an **`NPM_TOKEN`** repository secret (Settings → Secrets and variables → Actions)
holding an npm automation or granular access token that can publish to the `@sipphq` scope. Git LFS
must be enabled for the repository; only the release workflow downloads the binaries.

See [architecture](docs/ARCHITECTURE.md) and [development](docs/DEVELOPMENT.md).
