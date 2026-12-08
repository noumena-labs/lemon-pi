# lemon-pi

Run local `.uma` models in [Pi](https://github.com/earendil-works/pi) on your own GPU. lemon-pi adds a
**Warp** model provider and a `/warp` command that finds, downloads and runs models from Hugging Face.
Models run on your GPU: no API key is needed, and your conversations stay on your machine.

## Requirements

| Platform | GPU |
| --- | --- |
| Windows x64 | NVIDIA, driver 580 or newer |
| Linux x64 (glibc) | NVIDIA, driver 580 or newer |
| macOS, Apple Silicon | Built in (Metal) |

On Windows and Linux, the install downloads NVIDIA's CUDA 13 libraries (about 400 MB, once) into
`~/.sipp/cuda`, unless a CUDA 13 toolkit is installed. CUDA 12 or older does not work.

You also need Pi 1.x on Node.js 22.19 or newer, and disk space for models (about 12.5 GB for the
current Qwen build).

## Install

```sh
pi install npm:@sipphq/lemon-pi
```

Add `-l` to install for the current project only, or run `pi -e npm:@sipphq/lemon-pi` to try it for
one session.

## Your first model

1. In Pi, run `/warp hub`. Pick a repository, then the variant for your machine: `cuda` or `metal`.
2. lemon-pi reads the model's metadata (a few MB) and shows whether it fits your GPU. Confirm to
   download. The download runs in the background, with progress in Pi's footer.
3. When it finishes, lemon-pi sets the model up and switches to it if Pi is idle. Otherwise, pick it
   with `/model`. The first load fits the context window to your GPU; the footer then shows
   `Warp · <model> · loaded`.

Downloads resume after an interruption. Each file is checked for its size, and for its sha256 when
the repository publishes one. Only public
Hugging Face repositories are supported.

## Commands

`/warp` opens a menu, and Tab completes names.

| Command | What it does |
| --- | --- |
| `/warp models` | List your models and pick one (Pi's `/model` lists them too) |
| `/warp models add <file.uma>` | Set up a local `.uma` file |
| `/warp models unlist <model>` | Take a model off the list; its file stays |
| `/warp models delete <model>` | Delete a downloaded model from disk |
| `/warp hub [<org/repo>[/<file.uma>] [--revision R]]` | Browse, or download (default revision `main`); `/warp hub cancel` stops a download, and running it again resumes |
| `/warp config` | Settings of the model in use, then the global ones |
| `/warp config load` / `unload` | Load the model now, or free its GPU memory |
| `/warp config default` | Make it the model Pi starts with |
| `/warp config details` | The model's sealed metadata, file provenance and Pi model ID |
| `/warp config global` | Settings for all models: `preload`, `models-dir` and `gpu-reserve` |
| `/warp info` | Status, GPU memory, context use and the last request's speed |
| `/warp help` | The full reference |

`<model>` is a list number, a name, or a unique part of one. Changing settings never loads a model;
`config load` and `config tune` do, and selecting a model may preload it,
per the `preload` setting.

## Settings

| Setting | What it does |
| --- | --- |
| `context` | The context window. The first load fits the largest one your GPU holds. Set a smaller one to leave memory free; `reset` fits again. |
| `kv_format 1` | Stores the KV cache as q8_0, where the model offers it: about twice the window, and output can change. |
| `gpu-reserve` (global) | GPU memory left free for other programs; default and minimum 512 MiB. On Windows, too little lets the model be paged out, which slows it down several times. |
| `prefix-pool` | Saved prompt state for other branches of a conversation. Default 0: a large pool slows decoding. |
| `gpu` | The CUDA GPU to use. |
| `config tune` | Times the model's default decode window and the powers of two it allows, and keeps the fastest that writes the same text and is at least 3% faster than the default. Takes minutes per load on a large model. |
| `config preset speed`, `context`, `default` | `speed`: no pool, f16 KV, and the window `config tune` measured on this GPU, if any. `context`: all the memory Warp may use, and q8_0 KV where the model offers it. |

Changing the pool, the GPU or the tuning refits a fitted window at the next load. Warp never shrinks
a window: it loads it, or refuses and says where the GPU memory goes.

## Where things are kept

- **Models:** `~/.sipp/models/<org>/<repo>/<file>.uma`. Change it with `/warp config models-dir <path>`
  or `SIPP_MODELS_DIR`.
- **Model settings:** `~/.pi/agent/extensions/warp.json` (`/warp info` prints the path).
- **Compaction limits:** `compaction.modelOverrides` in `~/.pi/agent/settings.json`, sized to each
  Warp model's window.
- **Tuning results:** `~/.sipp/tuning`.

## Update and uninstall

```sh
pi update npm:@sipphq/lemon-pi
pi remove npm:@sipphq/lemon-pi
```

Removing lemon-pi keeps your models. Delete them first with `/warp models delete`, or remove the
models folder.

## Troubleshooting

- **"Warp needs the CUDA 13 runtime"** or **"… libraries"**: the install did not download them, and
  the message says why. pnpm, bun and npm's `ignore-scripts` setting skip the download, so reinstall
  with npm. Or install the CUDA 13 toolkit: lemon-pi finds it in its default folder or `CUDA_PATH`.
  Elsewhere on Linux, add its `lib64` folder to `LD_LIBRARY_PATH`.
- **A proxy or mirror:** `LEMON_PI_CUDA_BASE_URL` points to a mirror of the CUDA download, and
  `LEMON_PI_SKIP_CUDA_DOWNLOAD=1` skips it. `HF_ENDPOINT` sets a Hugging Face mirror.
- **A model "needs attention":** `/warp models` says why and which command fixes it.
- **Not enough free GPU memory:** the message and `/warp info` show where the memory goes. Close other
  GPU programs, lower the reserve, use `kv_format 1`, or set a smaller `context`.
- **Slow replies near full GPU memory (Windows):** in the NVIDIA Control Panel, set
  *CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback*.
- **`artifact_build_id ... does not match the sealed content identity ...`:** the `.uma` file is
  inconsistent. Rebake it with a Forge CLI built from the same Sipp source as lemon-pi's runtime.

## Development

See [development](https://github.com/noumena-labs/lemon-pi/blob/main/docs/DEVELOPMENT.md) and
[design](https://github.com/noumena-labs/lemon-pi/blob/main/docs/DESIGN.md).

## License

Apache-2.0.
