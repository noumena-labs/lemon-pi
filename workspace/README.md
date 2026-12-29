# Model workspaces

The sources of the models that lemon-pi runs, for reference. They show how each model is described,
scheduled and computed on the GPU.

They are written for Forge, our model compiler. The Forge CLI is in active development, so the file formats
can change. Read these files as a snapshot, not as a stable format to build on.

| Model | CUDA | Apple M3, M4 | Apple M5 |
| --- | --- | --- | --- |
| Qwen3.8 27B, with the DSpine drafter | [folder](qwen38-gsq-rco-iq3s-dspine-zha-cuda), [.forge](qwen38-gsq-rco-iq3s-dspine-zha-cuda/targets/cuda/qwen38-gsq-rco-iq3s-dspine-zha-cuda-cuda.forge) | [folder](qwen38-gsq-rco-iq3s-dspine-zha-m4), [.forge](qwen38-gsq-rco-iq3s-dspine-zha-m4/targets/metal/qwen38-gsq-rco-iq3s-dspine-zha-m4-metal.forge) | [folder](qwen38-gsq-rco-iq3s-dspine-zha-m5), [.forge](qwen38-gsq-rco-iq3s-dspine-zha-m5/targets/metal/qwen38-gsq-rco-iq3s-dspine-zha-m5-metal.forge) |
| Qwen4 35B A3B, with the DFlash2 drafter | [folder](qwen4-35b-a3b-gsq-iq3xxs-cuda), [.forge](qwen4-35b-a3b-gsq-iq3xxs-cuda/targets/cuda/qwen4-35b-a3b-gsq-iq3xxs-cuda-cuda.forge) | [folder](qwen4-35b-a3b-gsq-iq3xxs-m4), [.forge](qwen4-35b-a3b-gsq-iq3xxs-m4/targets/metal/qwen4-35b-a3b-gsq-iq3xxs-m4-metal.forge) | [folder](qwen4-35b-a3b-gsq-iq3xxs-m5), [.forge](qwen4-35b-a3b-gsq-iq3xxs-m5/targets/metal/qwen4-35b-a3b-gsq-iq3xxs-m5-metal.forge) |

Each workspace has three parts:

- `forge.toml`: the model, its drafter and adapters, the chat settings and the target GPU.
- `targets/<backend>/*.forge`: the program. It holds the settings, the state that a turn keeps, and the
  order of the kernels for the prompt and for each decode step.
- `targets/<backend>/kernels/`: the kernels, in CUDA (`.cu`, `.cuh`) or Metal (`.metal`, `.metalh`). The
  `.mil` files run on the Apple Neural Engine.

Start with the `.forge` file, linked in the table. Its `graph` blocks name each kernel in the order that it runs.

You cannot build a model from this folder. The weights, generated files, chat templates and build tools
are not included, so some paths in `forge.toml` point to files that are not here. To run the models, use
the `.uma` files that `/warp hub` downloads.

## License

[MITNC-1.1](LICENSE), which is source-available, not open source. Some files include code from
[ggml](LICENSE-ggml) (MIT) and [Splash](https://github.com/incoai/splash) ([Apache 2.0](../LICENSE)). That
code keeps its own license, as noted in the files.
