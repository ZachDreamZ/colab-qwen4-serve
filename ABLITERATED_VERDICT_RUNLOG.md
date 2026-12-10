# T4 abliteration A/B: run log, including the runs that FAILED

This file records every attempt, because the failed runs are evidence about
how easy it is to produce a confidently wrong benchmark.

## Attempt 1 — invalid, degenerate output
HTTP 400 on the very first request:
`request (18025 tokens) exceeds the available context size (8192 tokens)`.
My bug: the speed prompt was built from a fixed string count, not a token
budget. No results.

## Attempt 2 — INVALID: silent CPU fallback (do not use these numbers)
Config was fine over HTTP, the server answered 200, and results were written:

| model | quality | refusals | prefill | decode |
|---|---|---|---|---|
| aligned (unsloth UD-IQ3_XXS) | 11/20 | 12/12 | 24.0 tok/s | **3.84 tok/s** |
| abliterated (huihui UD-IQ3_XXS) | 12/20 | 12/12 | 252.4 tok/s | **7.75 tok/s** |

**These are CPU numbers and are discarded.** Proof from the server's own log:

```
llama_server: loading model '/content/models/aligned.gguf'
... 153 s load ...
init: llama threadpool init, n_threads = 4
eval time = 24749.12 ms / 96 tokens (260.52 ms per token, 3.84 tokens/second)
```

Four CPU threads, 260 ms/token. A T4 prefill on this model is hundreds of
tok/s, and the two runs disagreeing by 10x on prefill (24 vs 252) is itself
proof that neither was a controlled measurement.

Cause: `libcuda.so.1` was not on the loader path, so llama.cpp found no GPU and
loaded 11 GB onto the CPU. The obvious "did it answer?" signal all passed.

## Attempt 3 — correctly refused
A hard gate was added: after HTTP 200, the load log must contain `CUDA0` or the
run aborts. Both models then aborted:

```
aligned CPU FALLBACK: no CUDA0 in load log -- refusing to benchmark
abliterated CPU FALLBACK: no CUDA0 in load log -- refusing to benchmark
```

The gate worked. Investigating why the GPU was invisible turned up the real
fault, which is hardware, not code:

```
cuMemGetInfo rc=201 free=0 MiB total=0 MiB     # CUDA_ERROR_INVALID_DEVICE
dmesg: NVRM: Check failed: Out of memory [NV_ERR_NO_MEMORY]
       returned from pRmApi->Alloc(...)
```

`/dev/nvidia0` and the driver are present, `cuDeviceGetName` returns
`Tesla T4`, but no memory can be allocated. The driver context is wedged by the
earlier allocation failures. This container cannot be recovered from userspace;
it needs a fresh VM.

## What is established

- The harness runs and records quality, refusals and timings per model.
- Every quality figure above is **unusable**: with the model on CPU the answers
  were also wrong on trivia (gold, Canberra, Shakespeare, 8, Mercury all
  missed), which is what a 27B quantised model with broken attention execution
  looks like.
- No conclusion about abliterated vs aligned quality may be drawn from this
  container yet.
