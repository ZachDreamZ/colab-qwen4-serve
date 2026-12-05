# Run notes — what was measured, what failed, and why

Every number below was produced on the `t4run` session this week, on the machine
described in `README.md`.

## What works

All four measured with the same 220-token prompt, temp 0:

| config | ctx | KV lives | VRAM | decode |
|---|---|---|---|---|
| `-ctk q8_0 -ctv q8_0` | 16 384 | GPU | 10 935 MiB | 35–37 tok/s |
| **`-ctk q8_0 -ctv q8_0`** | **204 800** | **GPU** | **14 073 MiB** | **32.86 tok/s** |
| `-ctk f16 -ctv f16 -nkvo` | 204 800 | host RAM | 11 435 MiB | 1.58 tok/s |
| `-ctk f16 -ctv f16 -nkvo` | 200 000 | host RAM | 11 415 MiB | 1.61 tok/s |
| **`-ctk f16 -ctv f16`** | **150 000** | **GPU** | **14 553 MiB** | **32.57 tok/s** |

Two conclusions fall straight out of that table:

- q8_0 KV at 200K costs nothing at short context (32.86 vs 35–37 at 16K) and is
  the config the endpoint ships with.
- **Unquantized f16 KV at 150K is exactly as fast as q8_0 at 200K** (32.57 vs
  32.86). If "no KV quantization" matters more than the last 50K of context, this
  is a free swap, not a slowdown.
- `-nkvo` moves the KV into host memory instead of quantizing it, so 200K tokens
  of unquantized KV cost VRAM only for the weights — but every decode step then
  reads the KV over PCIe and the server runs at 1.6 tok/s. 21× slower than the
  same 200K with q8_0 KV on the card. Fits, does not perform.

## What does not work: tqLLM + native MTP on a T4

tqLLM is the only engine that runs Qwen4's built-in `nextn` MTP head (llama.cpp
logs `blk.40.nextn.*` as *unused tensor* and ignores it). Built clean for sm_75:

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
# -> /content/tqllm/build/tqserve (97 MB, ~25 min on 2 vCPU)
```

It reads the GGUF correctly:

```
tqllm: host expert tier: 992 blocks ... 0.9 GB pinned (12.0 GB available ...)
tqllm: Flash-Next ready: 40 layers, 256 experts, 8 slots/layer, context 204800, 5 drafts
tqllm: MMQ kernels loaded: 16.0 MB
```

then dies on the first kernel launch:

```
tqserve: fn_gdn_seq_k<C, VS>: needs 72 KB of shared memory per block, this GPU allows 64 KB
```

This is a hardware wall, not a setting:

- T4 is Turing, **sm_75**: `cudaDevAttrMaxSharedMemoryPerBlockOptin` = 64 KB.
- tqLLM's GDN prefill kernel needs **72 KB**; its Volta path assumes V100's 96 KB,
  its Ampere path assumes 100 KB+.
- Source: `src/models/qwen/qwen4exp/gdn_seq_fast.cuh` picks a tile from
  `smem_optin()` and returns `false` when the tile does not fit; `qwen4exp.cu`
  calls `set_dyn_smem(fn_gdn_seq_k<C, VS>, ssm, ...)` which throws exactly that
  message from `src/core/common.cuh`.
- No CLI flag lowers the tile. `--prefill-chunk`, `--prefill-sub`, `--prefill-stage`
  change rows per launch, not bytes of shared memory per block.

**Conclusion:** on a T4, "no KV quantization" and "native MTP" are mutually
exclusive with "any context": MTP needs tqLLM, and tqLLM needs a card with more
than 64 KB of opt-in shared memory. MTP became reachable again the moment the
session lands on an A100/H100/L4 — none of which this account is entitled to.

## Why the weights must be quantized

Qwen4-35B-A3B at bf16 is ~70 GB. The card is 15.36 GB. No flag changes that. What
can be unquantized is the **cache and the activations**, and at 200K the cache is
the part that decides whether it fits at all:

| KV precision | bytes/token | 200K KV | fits in 15.36 GB? |
|---|---|---|---|
| q8_0 | ~13 KB | ~2.6 GB | yes, on the GPU (14.0 GB total) |
| f16 | ~26 KB | ~5.3 GB | on the GPU: up to ~150K; at 200K only in host RAM |

## First-request page-in

llama.cpp mmaps the model, and `--lazy-mode on` keeps the PLE table on disk. The
first request after a load pays for reading it:

```
first request after cold load : 364 s  (0.21 tok/s)
after that                     : 0.5 – 1.9 s
```

Keep the slot warm; do not judge the server by its first answer.
