# lemon-pi

Run local `.uma` models in [Pi](https://github.com/earendil-works/pi) on your own GPU.

- **Local:** models run on your GPU. No API key is needed, and your conversations stay on your machine.
- **One command:** `/warp` finds models on Hugging Face, downloads them and runs them.
- **Fitted to your GPU:** the first load picks the largest context window that your GPU holds.

The models are built with [Forge](https://www.sipp.sh/forge), our model compiler.

## Requirements

| Platform | GPU |
| --- | --- |
| Windows x64 | NVIDIA RTX 30 series or newer, driver 580 or newer |
| Linux x64 (glibc) | NVIDIA RTX 30 series or newer, driver 580 or newer |
| macOS, Apple M3 or newer | Built in (Metal) |

Before a download, lemon-pi checks that your GPU can run the model.

> **Note:** How lemon-pi reads your GPU is temporary. It asks `nvidia-smi` about an NVIDIA GPU, and
> takes the generation of a Mac from its chip name. A later version will get both from the Warp
> engine.

You also need:

- Pi 1.8 or newer (`pi update self` updates it), on Node.js 22.19 or newer.
- Disk space for models: about 12.5 GB for the current Qwen build.
- On Windows and Linux, the CUDA 13 libraries. The install downloads them once (about 400 MB) into
  `~/.sipp/cuda`, unless a CUDA 13 toolkit is installed. CUDA 12 or older does not work.

## Install

```sh
pi install npm:@sipphq/lemon-pi
```

To install for the current project only, add `-l`. To try it for one session, run
`pi -e npm:@sipphq/lemon-pi`.

## Quick start

1. In Pi, run `/warp hub`. Pick a repository, then the variant for your machine: `cuda` or `metal`.
2. lemon-pi shows whether the model fits your GPU. Confirm to download it. Pi's footer shows the
   progress.
3. When the download finishes, lemon-pi switches to the model if Pi is idle. Otherwise, pick it with
   `/model`.

The footer shows `Warp · <model> · loaded` when the model is ready. Downloads resume after an
interruption. Only public Hugging Face repositories are supported.

## Commands

Run `/warp` for a menu. Tab completes names, and `/warp help` lists every command.

| Command | What it does |
| --- | --- |
| `/warp models` | List your models and pick one |
| `/warp models add <file.uma>` | Add a `.uma` file from your disk |
| `/warp models delete <model>` | Delete a downloaded model |
| `/warp hub` | Find and download models |
| `/warp hub cancel` | Stop a download; run `/warp hub` again to resume it |
| `/warp config` | Show and change the settings |
| `/warp config load` / `unload` | Load the model now, or free its GPU memory |
| `/warp info` | Status, GPU memory, context use and the speed of the last request |

`<model>` is a list number, a name, or a unique part of one. From a shell, run
`lemon-pi <command>`, for example `lemon-pi models`.

## Settings

Change a setting with `/warp config <setting> <value>`. Return it to the default with
`/warp config <setting> reset`.

| Setting | What it does |
| --- | --- |
| `context` | The context window. The first load fits the largest one. Set a smaller one to leave GPU memory free. |
| `kv_format 1` | Stores the KV cache as q8_0, where the model offers it. This about doubles the window, and the output can change. |
| `gpu` | The CUDA GPU to use. |
| `gpu-reserve` | GPU memory left free for other programs, for all models. The default and minimum is 512 MiB. |

To make a model faster on your GPU, run `/warp config tune`. It takes some minutes for a large
model. Then `/warp config preset speed` uses the fastest setup that tune found.
`/warp config preset context` gives the largest window. It uses q8_0 KV where the model offers it,
which can change the output.

## Where your files are

| What | Where |
| --- | --- |
| Models | `~/.sipp/models`. Change it with `/warp config models-dir <path>` or `SIPP_MODELS_DIR`. |
| Model settings | `~/.pi/agent/extensions/warp.json`. `/warp info` shows the path. |
| Tuning results | `~/.sipp/tuning` |

## Update and uninstall

```sh
pi update npm:@sipphq/lemon-pi
pi remove npm:@sipphq/lemon-pi
```

Removing lemon-pi keeps your models. To free the disk space, delete them first with
`/warp models delete`, or remove the models folder.

## Troubleshooting

**"The CUDA backend needs the CUDA 13 runtime" or "… libraries".** The install did not download
them. pnpm, bun and npm's `ignore-scripts` setting skip the download: run the `install-cuda.js`
command that the message names, or reinstall with npm. Or install the CUDA 13 toolkit. lemon-pi
finds it in its default folder or in `CUDA_PATH`. In other folders on Linux, add its `lib64` folder
to `LD_LIBRARY_PATH`.

**Behind a proxy or a mirror.** `SIPP_CUDA_BASE_URL` sets a mirror for the CUDA download, and
`SIPP_SKIP_CUDA_DOWNLOAD=1` skips it. `HF_ENDPOINT` sets a Hugging Face mirror.

**A model "needs attention".** `/warp models` says why and which command fixes it.

**Not enough free GPU memory.** The message and `/warp info` show where the memory goes. Close other
GPU programs, lower `gpu-reserve`, use `kv_format 1`, or set a smaller `context`.

**Slow replies when GPU memory is almost full (Windows).** With too little `gpu-reserve`, Windows can
move the model out of GPU memory, which makes it several times slower. lemon-pi warns when this
happens. Close other GPU programs or raise `gpu-reserve`. Or, in the NVIDIA Control Panel, set *CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback*.

**`artifact_build_id ... does not match the sealed content identity ...`.** The `.uma` file is
inconsistent, and lemon-pi cannot load it. The file must be built again from the same Sipp source as
lemon-pi's runtime.

## Development

See [development](https://github.com/noumena-labs/lemon-pi/blob/main/docs/DEVELOPMENT.md) and
[design](https://github.com/noumena-labs/lemon-pi/blob/main/docs/DESIGN.md).

## License

Apache-2.0, except the model sources in
[workspace](https://github.com/noumena-labs/lemon-pi/tree/main/workspace), which have
[their own license](https://github.com/noumena-labs/lemon-pi/blob/main/workspace/README.md#license).
The npm packages do not include them.
