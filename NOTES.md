# Run notes — what was measured, what failed, and why

Every number below was produced on the `t4run` session this week, on the machine
described in `README.md`.

## What works

All four measured with the same 220-token prompt, temp 0:

| config | ctx | KV lives | VRAM | decode |
|---|---|---|---|---|
| `-ctk q8_0 -ctv q8_0` | 16 384 | GPU | 10 935 MiB | 35–37 tok/s |
| **`-ctk q8_0 -ctv q8_0`** | **204 800** | **GPU** | **14 073 MiB** | **32.86 tok/s** |
| `-ctk q4_0 -ctv q4_0` | 204 800 | GPU | 12 785 MiB | 33.56 tok/s |
| `-ctk q8_0 -ctv q8_0`, `-np 4 --kv-unified` | 204 800 | GPU | 14 389 MiB | 55.5 tok/s aggregate |
| `-ctk q4_0 -ctv q4_0`, `-np 8 --kv-unified` | 204 800 | GPU | 13 905 MiB | **67.6 tok/s aggregate** |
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
exclusive *in tqLLM*: MTP needs tqLLM, and tqLLM needs a card with more than
64 KB of opt-in shared memory.

The wall is one line, though, and the line is not load-bearing for `dim == 128`:

```cuda
// qwen4exp.cu, ~line 1265 — registered unconditionally
tqllm_dev::set_dyn_smem(fn_gdn_wy_k<C>, int(wsm), "fn_gdn_wy_k<C>");          // 57 KB, fits
tqllm_dev::set_dyn_smem(fn_gdn_seq_k<C, VS>, int(ssm), "fn_gdn_seq_k<C, VS>"); // 72 KB, throws
```

`dim == 128` always takes `fn_gdn_seq_fast` on the next line, so guarding that
registration with `if (dim != 128)` should let the prefill run on sm_75. Patch +
incremental rebuild is staged in the notes' companion script but was not run,
because llama.cpp turned out to have its own MTP path (below).

## llama.cpp has qwen4exp MTP natively

`src/models/qwen4exp.cpp` has `graph_mtp` and
`build_arch_graph` returns it for `LLM_GRAPH_TYPE_DECODER_MTP`; the switch is
`--spec-type draft-mtp`. The block only loads when the GGUF declares
`qwen4exp.nextn_predict_layers` (`src/llama-model.cpp` reads
`LLM_KV_NEXTN_PREDICT_LAYERS` with `required = false`).

Our GGUF ships the tensors — `blk.40.nextn.hc_head_norm/-down/-up` — but the
build logs them as `unused tensor ... ignoring`, which means the key is absent
and `n_layer_nextn == 0`. `--override-kv qwen4exp.nextn_predict_layers=int:1`
is the lever to make the loader build block 40.

## Why the weights must be quantized

Qwen4-35B-A3B at bf16 is ~70 GB. The card is 15.36 GB. No flag changes that. What
can be unquantized is the **cache and the activations**, and at 200K the cache is
the part that decides whether it fits at all:

| KV precision | bytes/token | 200K KV | fits in 15.36 GB? |
|---|---|---|---|
| q8_0 | ~13 KB | ~2.6 GB | yes, on the GPU (14.0 GB total) |
| f16 | ~26 KB | ~5.3 GB | on the GPU: up to ~150K; at 200K only in host RAM |

## The speed ceiling, measured

Decode on this card is one number: **~70 GB/s of effective weight bandwidth**, and
everything follows from it. The model reads 2.23 GB of weights per decoded token:

| group | bytes | read when |
|---|---|---|
| `attn` | 0.99 GB | every token |
| `output` | 0.42 GB | every token |
| `dense_ffn` | 0.31 GB | every token |
| `blk` norms | 0.23 GB | every token |
| `experts` 8 of 256 | 0.278 GB | every token |
| **total** | **2.23 GB** | |

plus, at long context, the KV cache: 10 full-attention layers × 2 KV heads × 256
× 2 (K and V) × 2 bytes = **20.5 KB per token of history** — *if* attention were dense.

Reading llama.cpp's own `eval time = X ms / N tokens` lines (wall-clock hides the
prefill) gives:

| context | decode ms/token | tok/s |
|---|---|---|
| 44 | 29.0 | 34.53 |
| 9 628 | 30.9 | 32.39 |
| 41 367 | 37.0 | 27.01 |
| 93 388 | 55.3 | 18.10 |
| 112 237 | 61.9 | 16.16 |
| 152 136 | 81.8 | 12.23 |

**The KV is not what costs.** The same 93 388-token prompt runs at **18.03 tok/s on
q4_0 KV** and **18.10 on q8_0** — halving the KV bytes changes nothing at all.
Qwen4 is a hybrid **QSA** model (`src/models/qwen4exp.cpp` in b13002):
`llama_memory_hybrid_idx_context` keeps a separate indexer cache, pools indexer keys
in blocks of `compress_ratio` (`indexer_kpool`), and attends only `indexer_top_k`
(2 048) selected cells. Full-attention KV is never streamed, so the long-context
cost is **O(ctx) indexer scoring compute**, not bytes. It cannot be bought back with
a cheaper KV type — only with SM clock or a faster indexer kernel. Corollary: q8_0
KV is free, so always ship it.

### Why 80 GB/s and not 320

The card is **power-bound, not bandwidth-, thermal- or clock-capped**:

| reading | value |
|---|---|
| max SM clock | 1590 MHz |
| decode SM clock | **1350 MHz** at 46 W |
| long-prefill SM clock | ~1035 MHz (prefill eats the power budget) |
| memory clock | 5000 MHz — full spec, all states |
| power limit | **70 W** |
| throttle flags | none active (no HW/SW thermal, no power-brake) |
| temperature | 71–82 °C |

`nvidia-smi -lgc 1590,1590` is accepted and is worth **+12%**:
35.02 → **39.22 tok/s** at short context, with power rising 46 → 66 W and the card
settling near 1245 MHz. That is the whole headroom the 70 W envelope allows; the
earlier 1590 MHz ceiling cannot be held. Put the lock in the launcher — it is free
and it survives until the driver resets.

Disk is not involved either: a 189 s decode read 0.35 GB from block devices while
~99 GB of weights streamed, so the 11.5 GB PLE table is page-cached.

What that leaves is the kernel: a single-token matvec cannot fill 40 SMs, and
IQ2_XXS has to be decompressed through a 256-entry grid LUT on the way out. CUDA
graphs already collapse the 41 layers into one launch (the server logs
`graphs reused = 404`), so launch overhead is not the gap.

Prefill runs at **381–632 tok/s** on the same weights because 512 tokens amortise
each layer pass; decode cannot, because every layer must finish before the next
starts.

### The wall, in one line

200 tok/s × 2.23 GB of weights per token = **446 GB/s**. The T4's HBM2 peak is
**320 GB/s**. That is 1.4× more bandwidth than the card physically has, before any
KV traffic and before any kernel inefficiency — so 200 tok/s is impossible on a T4
for this model *at any context, in any engine*. 500 tok/s would need 1 115 GB/s.

### What was tried against it, and what each returned

| lever | result |
|---|---|
| baseline, 200K q8_0 KV | **35.02 tok/s** (cold first answer: 32.9 — always warm before judging) |
| `nvidia-smi -lgc 1590,1590` | **39.22 tok/s** — +12%, shipped |
| `-ctk q4_0 -ctv q4_0` at 93K | 18.03 vs 18.10 — KV precision is speed-neutral |
| `--spec-type draft-mtp` n=3 / n=5 / n=8 | 23.95 / 16.98 / slower — draft acceptance 0.50 |
| `--spec-type ngram-cache` | 23.60 (numbers) / 28.25 (prose) |
| `GGML_CUDA_FORCE_MMQ=1` | 31.67 — identical, MMQ already active |
| experts to CPU (`-ot ..._exps=CPU`) | **2.65 tok/s** — 12x worse |
| `-nkvo` (f16 KV in host RAM) | 1.58 tok/s |
| `np=2` / `np=4` at 200K | 40.9 / **54.5 tok/s aggregate** (sublinear) |
| `np=8` + q4_0 KV | **67.6 tok/s aggregate**, 13 905 MiB |
| `--override-kv ...indexer.top_k` 2048 → 256 → 128 | **20.43 / 20.43 / 20.13 tok/s at 82K — null** |

Two of those need a note. `top_k` was the one lever that looked like it should work:
the publisher of the DFlash2 draft reports prefill 671 → 2 361 tok/s at `top_k=256`
on a B70. On this T4 it changed **nothing**, and the source says why. In
`src/models/qwen4exp.cpp`:

```c
inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;   // line 804
const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);        // line 885
ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask);
ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool);
```

`indexer_top_k` sets how many cells are **gathered**, but both O(ctx) passes run over
the whole pool either way: `ggml_lightning_indexer` builds a `[n_pool, n_tokens]`
score matrix, and `ggml_top_k` selects from those `n_pool` candidates. `n_pool =
context / kpool`, so both scale with context and neither cares about `top_k`.
Halving the gather 8× left the token time identical to 0.1 ms — which is what a
predicted-null looks like when it lands. Their 3.5× prefill gain is a property of
Vulkan's QSA path with f16 KV, not of CUDA.

`np=8` allocating after the earlier note said it would not: with `--kv-unified` the
slots share one cache, so extra slots cost only compute buffers.

Every speculation scheme loses for the same reason so far: the per-step cost is large
and fixed, so adding *sequential* draft steps can only subtract. Batching amortises it
and one user cannot batch with themselves. The DFlash2 block-draft is the one scheme
pointing the other way — a 0.43 GB draft, and one weight pass verifying a whole block
of drafted tokens. It is the next measurement, not a result.

### What each target actually requires

At a full 200K window the token stream is 6.33 GB, so:

| tok/s wanted | bandwidth at 100% | at a realistic 70% | card that has it |
|---|---|---|---|
| 33 (today) | 210 GB/s | 300 GB/s | T4 (320 peak) |
| 100 | 633 GB/s | 904 GB/s | L4 no, A10G no |
| 200 | 1 266 GB/s | 1 809 GB/s | A100-40G (1 555) borderline, RTX PRO 6000 (1 792) |
| 500 | 3 165 GB/s | 4 521 GB/s | H100 SXM (3 350) no, H200 (4 800) yes |

**A T4 cannot reach 100 tok/s on this model at any context, and cannot reach 200
tok/s at 200K on any model that keeps this quality.** The 320 GB/s bus sets a hard
ceiling of 143 tok/s at zero context and 50 tok/s at a full 200K window, before
kernel inefficiency. This is arithmetic about bytes, not a tuning problem.

The account was checked for a bigger card on 2026-12-05: `A100`, `G4`, `H100`,
`L4` and `V6E1` all return HTTP 400 (not entitled), `V5E1` returns 503. T4 is the
only accelerator this account holds.

## First-request page-in

llama.cpp mmaps the model, and `--lazy-mode on` keeps the PLE table on disk. The
first request after a load pays for reading it:

```
first request after cold load : 364 s  (0.21 tok/s)
after that                     : 0.5 – 1.9 s
```

Keep the slot warm; do not judge the server by its first answer.
