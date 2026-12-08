# lemon-pi

Run local `.uma` models in [Pi](https://github.com/earendil-works/pi) on your own GPU. lemon-pi adds a
**Warp** model provider and a `/warp` command: find a model on Hugging Face, download it, and chat
with it in Pi — no API key, nothing leaves your machine. Pi keeps its terminal UI, prompts, tools and
sessions; Warp runs the model.

## Requirements

| Platform | GPU | Also needed |
| --- | --- | --- |
| Windows x64 | NVIDIA, driver 580 or newer | Nothing: installing lemon-pi downloads the CUDA 13 libraries |
| Linux x64 (glibc) | NVIDIA, driver 580 or newer | Nothing: installing lemon-pi downloads the CUDA 13 libraries |
| macOS, Apple Silicon | Built in (Metal) | Nothing |

On Windows and Linux, installing lemon-pi checks for CUDA 13. When none is installed, it downloads NVIDIA's
CUDA 13 libraries (about 400 MB, once) into `~/.sipp/cuda`, so the install takes a few minutes longer. An
installed CUDA 13 toolkit is used instead when there is one. CUDA 12 or older cannot stand in for it.

You also need Pi 1.0 or a later 1.x release (running on Node.js 22.19 or newer), and disk space for models (the current
Qwen build is about 12.5 GB).

## Install

```sh
pi install npm:@sipphq/lemon-pi
```

npm downloads only the runtime for your platform. To install for the current project only, add
`-l`; to try it for one session without installing, run `pi -e npm:@sipphq/lemon-pi`.

## Your first model

1. Start `pi`.
2. Type `/warp hub` and press Enter. Pick a repository, then the variant for your machine: `cuda` on
   Windows and Linux, `metal` on a Mac.
3. lemon-pi reads the model's details (a few MB, not the weights) and shows whether it fits your GPU.
   Confirm to download. The download runs in the background with progress in Pi's footer; you can keep
   working.
4. When the download finishes, lemon-pi sets the model up and, if Pi is idle, switches to it. (If a
   turn is still running, pick the model afterward with `/model` or `/warp models`.) It loads in the
   background, fitting the context window to your GPU on this first load; the footer shows
   `Warp · <model> · loaded` when it is ready.
5. Chat.

Every downloaded model is listed in Pi's `/model`. Next time Pi starts, pick one there or with
`/warp models`, or make it the default with `/warp config default`.

A download resumes after an interruption, checks the file's size and published sha256, and reuses a
file already present with the same hash. Only public Hugging Face repositories are supported.

## Commands

Type `/warp` for a menu. Every subcommand without arguments opens its own menu, Esc backs out without
changing anything, and Tab completes names as you type.

| Command | What it does |
| --- | --- |
| `/warp models` | List your models and their state; pick one to use it (Pi's `/model` lists them too) |
| `/warp hub` | Browse `.uma` models on Hugging Face |
| `/warp hub <org/repo>[/<file.uma>] [--revision R]` | Download a model, from the `main` revision unless you name another (`/warp hub cancel` stops it; run it again to resume) |
| `/warp config` | Settings: the model in use (context window, KV format, presets) and global ones |
| `/warp config load` / `unload` | Load the model now, or free its GPU memory |
| `/warp config default` | Make it the model Pi starts with |
| `/warp config details` | The model's sealed metadata, file provenance and Pi model ID |
| `/warp info` | What is loaded, GPU memory, context use and the last request's speed |
| `/warp models add <path/to/model.uma>` | Set up a `.uma` file from elsewhere |
| `/warp models unlist <model>` | Take a model off the list; its file stays on disk |
| `/warp models delete <model>` | Delete a downloaded model from disk |
| `/warp config global` | Settings for all models: when models preload, where they are stored, GPU reserve |
| `/warp help` | The full command reference |

`<model>` can be a list number, a name, a file name, or a unique part of one. Nothing in `/warp`
loads a model unless you ask it to (`config load`, `config tune`): setting a model up, and changing
its settings, only saves them.

## Settings

`/warp config` shows each setting with its values, and "What does it do?" explains it. The ones you
are most likely to change:

- **`context`**: the context window. A model's first load fits the largest window that fits on your
  GPU beside the weights and saves it. Setting `context` states a smaller window instead, to leave
  memory for other work or load faster; `context reset` fits one again.
- **`kv_format 1`** (where the model offers it): stores the KV cache as q8_0, which roughly doubles a
  fitted window and can change output.
- **`gpu-reserve`** (global; default and minimum 512 MiB): the GPU memory Warp leaves free for other
  programs. More reserve leaves them room to grow. On Windows, too little lets Windows page the model
  out when they do, which slows it down several times.
- **`prefix-pool`** (default 0): Warp's pool of saved prompt state. Warp always continues a request
  that extends the last prompt; a pool keeps other branches too, but a large one slows decoding.
- **`gpu`**: which CUDA GPU to use.
- **`config tune`**: loads the model once for each decode window worth trying (the model's default
  and the powers of two it allows) and times the same reply at each. It keeps the fastest window that
  writes the same text and is at least 3% faster than the default. The first run on a large model
  takes several minutes per load.
- **`config preset speed | context | default`**: `speed` uses no pool, f16 KV and the tuned decode
  window; `context` uses all the memory Warp may use, plus q8_0 KV where the model offers it.

Changing the pool, the GPU or the tuning makes a fitted window fit again at the next load; a window
you stated stays. Warp never shrinks a window at load: it loads the saved window or refuses with
where the GPU's memory goes. Responses have no length limit of their own: one may use whatever the
window leaves.

## Where things are kept

- **Downloaded models:** `~/.sipp/models/<org>/<repo>/<file>.uma`. Change the folder with
  `/warp config models-dir <path>` or the `SIPP_MODELS_DIR` environment variable.
- **Model settings:** `~/.pi/agent/extensions/warp.json` (`/warp info` prints the exact path). Pi
  reads it again before each `/warp` command, so a hand edit needs no restart.
- **Compaction limits:** lemon-pi keeps `compaction.modelOverrides` for each Warp model in
  `~/.pi/agent/settings.json` sized to its context window, so Pi can compact a long conversation even in a
  small window. When a `/warp` command changes a window, Pi reloads its settings after the command.
- **Tuning results:** `~/.sipp/tuning`, per model build and GPU.

## Update and uninstall

```sh
pi update npm:@sipphq/lemon-pi
pi remove npm:@sipphq/lemon-pi
```

Removing lemon-pi keeps your downloaded models. Delete them first with `/warp models delete`, or
remove the models folder yourself.

## Troubleshooting

- **"Warp needs the CUDA 13 runtime"** (Windows) or **"Warp needs the CUDA 13 libraries"** (Linux): the
  install did not download them. The message says why, for example a missing or old NVIDIA driver. The
  download runs from npm's install script, which pnpm, bun and npm's `ignore-scripts` setting skip:
  reinstall with npm (`pi install npm:@sipphq/lemon-pi`). Or install the CUDA 13 toolkit: lemon-pi finds
  it under the default install folder (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA`, or
  `/usr/local/cuda-13.*`) or `CUDA_PATH`. Anywhere else on Linux, add it to the loader path, for example
  `export LD_LIBRARY_PATH=/opt/cuda-13/lib64:$LD_LIBRARY_PATH`, then restart Pi. CUDA 12 or older does not
  work: each CUDA major version has its own libraries.
- **Installing behind a proxy or mirror**: set `LEMON_PI_CUDA_BASE_URL` to a mirror of the CUDA download,
  or `LEMON_PI_SKIP_CUDA_DOWNLOAD=1` to skip it and install the CUDA 13 toolkit yourself.
- **A model "needs attention"**: `/warp models` says why and which command fixes it — usually a moved
  or deleted file that `/warp hub` can download again.
- **Not enough free GPU memory**: the message (and `/warp info`) shows what other programs use, the
  reserve lemon-pi keeps free, the model's weights and what is left. Close other GPU programs, lower a
  raised reserve (`/warp config gpu-reserve reset`), store the KV cache as q8_0 with
  `/warp config kv_format 1`, or state a smaller window with `/warp config context 8192`.
- **Slow or stalling replies near full GPU memory** (Windows): in the NVIDIA Control Panel, set
  *CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback*, so running out of GPU memory fails
  fast instead of moving it to system RAM.
- **`artifact_build_id ... does not match the sealed content identity ...`**: the `.uma` file itself is
  inconsistent; changing settings cannot repair it. Rebake it with a Forge CLI built from the same
  Sipp source as lemon-pi's runtime.
- **Hugging Face rate limits or a mirror**: set `HF_ENDPOINT` to the mirror's URL.

`/warp info` shows anything that blocks loading.

## Development

See [development](https://github.com/noumena-labs/lemon-pi/blob/main/docs/DEVELOPMENT.md) to build
and test lemon-pi from source, and [design](https://github.com/noumena-labs/lemon-pi/blob/main/docs/DESIGN.md)
for how it works.

## License

Apache-2.0.
