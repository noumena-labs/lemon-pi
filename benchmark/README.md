# Future benchmark comparison

Compare stock Pi with the same model and task fixtures:

1. Pi + llama.cpp
2. Pi + generic Warp
3. Pi + an actually supported Warp Pi profile

Measure task success, wall-clock task time, time to first tool call, total
inference time, prefill/decode time when observable, agent turns, tool-call
validity and generated tokens. Record hardware, model/artifact identity,
quantization, runtime/Pi versions, context and sampling settings, and warm/cold
conditions. Repeat runs and report variation. Do not infer unreported timings.

`tasks/` will hold isolated fixtures with objective success checks. `results/`
will hold measured outputs and run metadata. No suite or results exist yet.
