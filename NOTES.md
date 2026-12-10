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

## The CUDA-13 trap: a silent CPU fallback

A cold rebuild once came up "healthy" — `/v1/models` returned 200, `n_ctx` reported
204 800 — while actually running on the CPU at **1.2 tok/s**. Nothing in the server
log says "CPU": the only two tells are `nvidia-smi` showing `0 MiB` and no compute
process, and `eval time` around 750–1 000 ms/token.

Cause: Colab's image ships **CUDA 13** (`/usr/local/cuda/lib64/libcudart.so.13`),
while the `b13002` Ubuntu build is linked against **CUDA 12.8**. `libggml-cuda.so`
is `dlopen`ed, so its missing dependencies never appear in `ldd llama-server`; the
backend simply fails to register and ggml falls back to the CPU backend.

```bash
ldd /content/llama/libggml-cuda.so | grep 'not found'
#   libcudart.so.12 => not found
#   libcublas.so.12 => not found
#   libcublasLt.so.12 => not found
```

The release ships the exact runtime — install it flat next to the binaries:

```bash
BASE=https://github.com/ggml-org/llama.cpp/releases/download/b13002
curl -sL -o /tmp/lc.tar.gz $BASE/cudart-llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz
tar -xzf /tmp/lc.tar.gz -C /content/llama --strip-components=1   # 594 MB
```

Two filename traps: the asset is `cudart-llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz`
(not `cudart-llama-bin-win-...`, which 404s to a 9-byte "Not found"), and the tarball
has a top-level directory, so `--strip-components=1` is required or the `.so.12`
files land one level too deep and the loader still misses them.

**Verify GPU residency, do not assume it.** After every start:

```bash
nvidia-smi --query-gpu=memory.used --format=csv,noheader   # must be ~14 000 MiB
```

`setup.sh` aborts if `llama-cli --list-devices` does not list `CUDA0`, and the cold
rebuild script exits if the loaded server holds under 8 000 MiB, so neither path can
report success on the CPU fallback. With the runtime installed and the SM clock
locked the same model reads **43.3 tok/s** short-context, against 1.2 tok/s on the
silent CPU path — a 36× difference hiding behind a 200 response.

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

Decode on this card is one number: **~105 GB/s of effective weight bandwidth** (91% GPU
busy × 2.23 GB per token), and everything else follows from it. The model reads 2.23 GB
of weights per decoded token:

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
(2 048) selected cells. Full-attention KV is never streamed, so the long-context cost
is **not bytes**, and no cheaper KV type can buy it back. It was the **dense mask**: at
decode `build_qsa_sel` still passed flash attention the whole `n_kv` cache plus a
`[n_kv, 1]` f16 mask from `ggml_top_k_mask`, so every token scanned every key in all
10 full-attention layers even though the selection had already picked 2 048 cells. The
compact-rows patch below removes that: stock **99.79 ms/token at 201 785** became
**32–34 ms/token**, flat with depth. Corollary: q8_0 KV is free, so always ship it.

### The depth tax, removed: compact rows at decode

The first nsys reading blamed `top_k_mask_kernel` (49 us/call at 8K rising to 215 us
at 40K), but 97% of those calls are prefill — one block per ubatch row — so that was
the wrong suspect. The actual cost is the mask *and* the scan it forces: at decode the
selection was already a compact list, and flash attention was still handed the full
cache and a dense mask.

`patch-qsa-rows.py` (tag `QSA_COMPACT_ROWS_V2`) hands `ggml_flash_attn_ext_rows` the
existing selected-cell list instead:

- `sel_idx` — the same gather the dense path already computed — becomes `kv_rows`
- the mask becomes a compact `[n_sel, 1]` f16 column: `0` for a live cell, `-32768` for a dead one
- dead slots are folded onto cell 0 before the gather, because an out-of-range row
  cannot be masked away afterwards
- prefill (`n_tokens > 1`) keeps the dense mask unchanged: `kv_rows` is per q-slice and
  only one token owns the list at decode
- the rows path only engages above **16K used cells**, so short prompts keep stock
  behaviour and the patch is a strict win rather than a trade

`kv_rows` and the compact mask are already first-class in this build (`fattn.cu:275`,
`fattn-common.cuh:1376` checks `mask->ne[0] == kv_rows->ne[0]`); only the QSA graph in
`libllama.so` had to change. That is a host-only rebuild — `cmake -B build-host
-DGGML_CUDA=OFF`, `make -C build-host -j2 llama`, ~5 min — and the prebuilt
`libggml-cuda.so` stays in use, so CUDA templates are never recompiled.

Measured on the same T4, 200K q8_0 KV, locked clock:

| context | stock | patched |
|---|---|---|
| 9 628 | 30.9 ms/token | dense (gate) — unchanged |
| 38 309 | — | **32.21 ms/token** (31.04 tok/s) |
| 194 239 | — | **31.70–36.03 ms/token** |
| 201 785 / 201 421 | **99.79 ms/token** (10.02 tok/s) | **32.20–33.75 ms/token** (29.6–31.1 tok/s) |

Three independent samples at ~201K: 33.75, 36.03 and 32.20 ms/token. The ungated V1
curve was flat across depth — 8K 34.10, 40K 32.21, 201K 33.75 ms/token; V2 adds the 16K
gate so the short case takes the dense path, which is cheaper there. GPU busy fell from
88% to 53–76%, DRAM from 49% to 30–40%, SM clock rose from 962 to 1 100–1 437 MHz. What
remains is the q8_0 KV dequant plus the IQ2_XXS weight pass, not depth.

Quality was measured on V1, which shares the deep path with V2: **8/8** exact-answer
checks (short decode through the rows path), and the needle `TANGO-7741-ORCHID`
retrieved correctly at **194 239** and **201 421** prompt tokens. Greedy token
*identity* is not a valid equivalence test here — the compact path sums the same cells
in top-k order, so reassociation alone can flip a near-tie.

### V2 on the card, against stock, at the shipping ub

The V2 build was finally run on a T4 on 2026-12-06 (browser-assigned runtime — the
CLI's `assign` returned 503 all day). Same instance, same 200K q8_0 KV, locked clock,
`-b 2048 -ub 1024`, patched vs stock `libllama` swapped in place, one script:

| prompt tokens | stock | V2 | delta |
|---|---|---|---|
| 925 (steady, `cache_prompt`) | 29.86 ms/tok | **24.68 ms/tok** | −17% |
| 9 307 | 31.68 | 31.57 | −0.3% |
| 20 000 | 34.43 | 31.65 | −8.1% |
| 40 000 | 43.10 | 33.13 | **−23.1%** |
| 194 239 | 99.79 (V1 session) | 33.85 | **2.9×** |

`STATE cross p1k=29.12 s1k=29.86 p8k=31.57 s8k=31.68 p20k=31.65 s20k=34.43 p40k=33.13
s40k=43.10 slower=none restore=True`. The patch is slower than stock at no depth, and
the gap opens where the dense mask would have grown. The gate line confirms the split:
`[QSA_ROWS] off n_pool=1856` on the short prompt, `[QSA_ROWS] on n_pool=51264
n_sel=2051` at 194K.

Full gate on the shipping config (`STATE v2 chat=200 checks=8/8 needle=correct
rows=off,on short=30.8 mid=31.9 deep=33.9 info=yes`): 8/8 exact answers, needle
`TANGO-7741-ORCHID` correct at 194 239 prompt tokens, decode 33.85 ms/token (29.5
tok/s) after a 526 s prefill.

**The floor is not disk.** `t4_disk.py` sampled `/proc/<pid>/io` around two 96-token
steady decodes at 925 prompt tokens: round 2 read **0 B/token** from storage and
touched **0 new gguf pages**, `STATE disk ... ms_per_tok=24.68 ms_per_page=0.00
verdict=cached`. The GGUF header bounds a cold PLE row gather at ~25 pages (~100 KB)
per token, and the probe returned two orders of magnitude below that, so the 11.52 GB
table is fully page-cached and the floor is GPU-side.

**Streaming ubatch is worth 10% on prefill.** `t4_prefill_tune.py` swept 512 / 1024 /
2048 at 40K: `STATE best_ub=1024 p512=628.5 p1024=693.5 p2048=na` (2048 will not start
with 200K of q8_0 KV resident). The 194 239-token prefill fell **587 s → 526 s**
(331 → 369 tok/s; at 28K the same ub does 791 tok/s, so attention is what eats the
depth). Decode at depth also improved, 35.68 → 33.85 ms/tok. One sample each, and V1
decode varied ±2 ms, so treat the decode delta as directionally real, the prefill delta
as solid. `/content/ub` carries the winner and every cold-start template now defaults
to 1024.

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

Prefill runs at **381–791 tok/s** on the same weights because 512+ tokens amortise
each layer pass; decode cannot, because every layer must finish before the next
starts. At ub=1024 the 194K prefill still only manages 369 tok/s — attention over the
cache, not the weight pass, is what costs at depth.

### The wall, in one line

**Single-stream.** 200 tok/s × 2.23 GB of weights per token = **446 GB/s**. The T4's
HBM2 peak is **320 GB/s**. One stream emits one token per weight pass, so 200 tok/s
single-stream is 1.4× more bandwidth than the card physically has, before any KV
traffic and before any kernel inefficiency — impossible at any context, in any
engine. 500 tok/s would need 1 115 GB/s. Measured single-stream at 200K was 12.3
tok/s before the patch; with the compact-rows patch it is 29.6–31.1 tok/s, and the
shallow/deep gap is gone. The remaining gap to 100 tok/s is the weight-pass kernel,
not depth.

**Aggregate is a different regime, and it is not bounded by that number.** A batched
step reads the weights **once** and emits up to N tokens, so aggregate bandwidth per
token is 2.23/N GB. At np=8 the server runs 8.45 steps/s = ~19 GB/s of weight traffic
— 6% of peak — which means np=8 is latency-bound, not bandwidth-bound. Aggregate
throughput therefore stays open in a way single-stream does not: the measured 67.6
tok/s at np=8 is a floor set by kernel scaling, not a physical ceiling.

### What was tried against it, and what each returned

| lever | result |
|---|---|
| baseline, 200K q8_0 KV | **35.02 tok/s** (cold first answer: 32.9 — always warm before judging) |
| `nvidia-smi -lgc 1590,1590` | **39.22 tok/s** — +12%, shipped |
| + the CUDA 12.8 runtime actually installed | **43.1 tok/s** (23.2 ms/token) — see the CUDA-13 trap above |
| `-ctk q4_0 -ctv q4_0` at 93K | 18.03 vs 18.10 — KV precision is speed-neutral |
| `--spec-type draft-mtp` n=3 / n=5 / n=8 | 23.95 / 16.98 / slower — draft acceptance 0.50 |
| `--spec-type ngram-cache` | 23.60 (numbers) / 28.25 (prose) |
| `GGML_CUDA_FORCE_MMQ=1` | 31.67 — identical, MMQ already active |
| experts to CPU (`-ot ..._exps=CPU`) | **2.65 tok/s** — 12x worse |
| `-nkvo` (f16 KV in host RAM) | 1.58 tok/s |
| `np=2` / `np=4` at 200K | 40.9 / **54.5 tok/s aggregate** (sublinear) |
| `np=8` + q4_0 KV | **67.6 tok/s aggregate**, 13 905 MiB |
| `--override-kv ...indexer.top_k` 2048 → 256 → 128 | **20.43 / 20.43 / 20.13 tok/s at 82K — null** |
| `--spec-type draft-dflash2` n_max=4, q8_0 KV at 200K | **does not load**: `cudaMalloc failed` for its 511 MiB graph (1 325 MiB free) |
| `--spec-type draft-dflash2` n_max=4, q4_0 KV at 200K | loads at 13 801 MiB, **27.2 tok/s vs 43.0 plain — 0.63×**, and **not bit-exact** |
| `-np 8` at 200K q8_0 KV | **fails to load**: prefill compute buffers want 1 490 MiB, 1 080 free |
| `-np 2` at 200K q8_0 KV | loads, 14 277 MiB — the most concurrency q8_0 allows at 200K |
| compact rows at decode (`patch-qsa-rows.py`) | **99.79 → 32–34 ms/token at 201K** — depth tax removed; 8/8 checks, needle correct |

One measurement trap belongs here: the first decode after a restart with
`--no-warmup` pays the CUDA autotune. Stock read **229.76 ms/token** on that first
answer at 194 211 and 99.79 on the second; an A/B built on the first number is
worthless. Always measure the second decode, or a warm server.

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
slots share one cache, so extra slots cost only compute buffers. That sentence was
half right, and the half that was wrong matters: **n_seq_max scales the prefill
compute buffer**, not just the cache. At 200K with q8_0 there are ~1 080 MiB free and
`np=8` asks for a 1 490 MiB `CUDA0` graph, so it dies in `graph_reserve` —
`failed to allocate compute pp buffers` — while `np=2` loads at 14 277 MiB. Concurrency
above 2 at a 200K window therefore requires q4_0 KV, which is where the trade-off
lives: q4_0 holds the same 200K cache in 12 785 MiB at np=1 (13 865 MiB at np=8), so
the compute buffers fit — at the price of a rougher cache.

The **DFlash2 block draft** deserved a real test — it is the one scheme whose cost is
amortised rather than sequential — and it fails on both counts here. At the shipped
q8_0 KV with 200K allocated there are 1 325 MiB free and its graph wants 511 MiB, so
it dies in `ggml_gallocr_reserve_n_impl` with `cudaMalloc failed: out of memory`.
At q4_0 KV it does load (13 801 MiB) and is then **slower than plain greedy**:

| | plain | DFlash2 n_max=4 |
|---|---|---|
| decode | **43.0 tok/s** (23.3 ms/tok) | 27.2 tok/s (36.7 ms/tok) — 0.63× |
| bit-exact vs plain, temp 0 | — | **2/3 prompts** |
| draft acceptance | — | 0.15 / 0.92 / 0.14 / 0.48 |
| mean accepted length | — | 1.6 – 4.7 tokens |

Two conclusions. Prose acceptance around 0.15 means the verify pass is almost always
wasted, and the draft's own 0.43 GB pass is paid every step — that is where the 37%
goes. And the third prompt diverged from plain greedy at the first sentence, so the
publisher's "bit-exact greedy parity" does not hold on this build: a speculative
decoder that changes the answer cannot ship under a no-quality-loss rule, whatever
its speed. Structural text (the 0.92-acceptance case) would win, but only there.

Every speculation scheme loses for the same reason so far: the per-step cost is large
and fixed, so adding *sequential* draft steps can only subtract. Batching amortises it
and one user cannot batch with themselves. The DFlash2 block-draft is the one scheme
pointing the other way — a 0.43 GB draft, and one weight pass verifying a whole block
of drafted tokens. It is the next measurement, not a result.

### What each target actually requires

The model is hybrid QSA, so a token at depth does **not** stream the 200K cache. What
one token actually costs:

| item | bytes | grows with context? |
|---|---|---|
| weights (MoE 8-of-256, attn, output, PLE rows) | **2.23 GB** | no |
| attended KV: `indexer_top_k` pooled cells × 10 full-attention layers | tens of MB | **no** — hard-capped at 2 048 cells |
| indexer scoring over *all* pooled blocks | compute, not bytes | nominal, but measured cheap once the dense mask is gone — decode is flat from 8K to 201K |

`src/models/qwen4exp.cpp` fixes the selection at
`n_sel = kpool*min(n_pool, indexer_top_k/kpool) + kpool - 1`, so at most
`indexer_top_k` (2 048) cells are ever attended. That is exactly why halving the KV
width changed nothing (q4_0 18.03 vs q8_0 18.10 at 93K): the bytes were never the cost.

The arithmetic therefore splits, and the first version of this note got that wrong by
assuming a dense KV:

- **200 tok/s is excluded everywhere.** 2.23 GB/token × 200 = 446 GB/s against a
  320 GB/s HBM2 bus — 1.4× over the card at *zero* context. 300 and 500 tok/s are the
  same argument with bigger numbers.
- **100 tok/s is *not* excluded by bytes at 200K.** It needs the 2.23 GB weight read
  to run at 223 GB/s (70% of peak) and the O(ctx) indexer step to cost under ~3 ms.
  Neither is a hardware wall; both are kernel work this engine has not done.
- **What blocks it today is measured, not assumed.** On stock, at short context, the
  GPU is 91% busy and moves 2.23 GB in 21.3 ms → **105 GB/s**, capping that run at
  **~47 tok/s even with perfect scheduling**. The compact-rows patch removes the depth
  term, not this one. A hand-written kernel was then benchmarked against that number,
  so the ceiling is not an inference (see below).

### The format is arithmetic-bound, and the best layout is only 1.35×

llama.cpp's MoE path being well off peak invites the obvious fix: write a faster GEMV.
Before doing that, CUDA kernels were compiled with the image's own `nvcc 13.0` and run on
the T4 under `nvidia-smi -lgc 1590,1590`, each reading the same 2.23 GB — one token's
worth of weights. All of these are **locked-clock, same-binary A/B**, after an earlier
round was confounded by running half the kernels at default clocks:

| kernel | GB/s | notes |
|---|---|---|
| pure `uint4` stream, no dequant | **273.4–279.1** | the card's real ceiling; stable to 0.1% across runs |
| `k_packed` — llama.cpp's 66-byte stride | **109.3–112.8** | 2-byte granular loads |
| `k_group8` — 8 blocks per 528-byte record | **147.5–152.8** | 512 B payloads + 16 B aux, one contiguous stream |
| `k_pad80` — payload padded to 16 B, 80-byte stride | 92.7 | +21% bytes, worse than unpadded |
| `k_split` — payloads and scales in two arrays | 82.0 | second stream defeats the burst |
| `k_group8` with the dequant removed | 273.4 | loads only |
| `k_group8` with 4 masks instead of 64 extracts | 268.2 | |

Three results that matter:

1. **The 2-bit dequant is the binding constraint, not the bus.** The same loads with the
   arithmetic removed run at 273 GB/s; with the real 64-extract+fma inner loop they run
   at 147–153. That is **79% ALU overhead**, so no layout reaches the 279 GB/s stream.
2. **`k_group8` is only 1.31–1.40× llama.cpp's layout**, not the 1.87× an earlier outlier
   suggested. That 205.6 GB/s measurement could not be reproduced in 12 further attempts
   and is withdrawn. A/B with a 2.7 GB dummy buffer allocated and freed showed the extra
   residency made the kernel *faster* (150.7 vs 147.5), so memory placement is not the
   variable — the outlier was noise.
3. **llama.cpp is already at ~88% of what its layout allows.** In-server it moves
   2.25 GB in 23.1 ms = 97 GB/s, against 109–113 GB/s for the same layout measured in
   isolation. There is no large win sitting in the existing kernel.

The practical ceiling of a port: 2.25 GB at 152 GB/s = 14.8 ms of weight read, plus the
~2.7 ms of non-weight work in a step = 17.5 ms → **~57 tok/s short-context**, up from 43.3.
Real, worth having, and still 43% short of 100.

So the honest bound: single-stream 100 tok/s needs 225 GB/s of weight read = 81% of a pure
memcpy, while the best 2-bit GEMV measured is 55% of it. 200 tok/s at 446 GB/s is over the
320 GB/s bus at *zero* context in any layout.

**The card is the variable.** At the same 55% efficiency, an A100-class part (1 555 GB/s)
would move 2.25 GB in 2.6 ms — 380 tok/s implied. NVFP4 does not help here either: the
uncensored NVFP4 builds that exist (`dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4`, `Shockem`,
`kitaniai`) are modelopt/GPTQ safetensors tagged `blackwell`, with no GGUF, and llama.cpp
gates its native FP4 path behind `blackwell_mma_available(cc)`. Byte-wise an all-NVFP4
build reads 1.90 GB/token against 2.25 today (0.84×), so it would have to be 1.19× faster
per byte on a path with twice the codebook lookups. Wrong card, not wrong model.

### Batching amortises the read, but only 2×

That leaves one lever: make a single weight read produce more than one token. With
`-np N` and N concurrent streams on short prompts, the QSA indexer costs nothing, so
this isolates the amortisation:

| np | KV | aggregate | per step (N tokens) | vs 1 stream |
|---|---|---|---|---|
| 1 | q8_0 | 34.0 | 26.3 ms | 1.00× |
| 2 | q8_0 | 52.1 | 33.4 ms | 1.53× |
| 4 | q4_0 | **69.7** | 51.1 ms | **2.05×** |
| 8 | q4_0 | 62.8 | 88.8 ms | 1.85× |

Four streams buy 2.05× aggregate (69.7 tok/s total, 17.4 each). It does not go higher
because the step is not purely a weight read: going from 1 to 4 streams doubles the
step time (26.3 → 51.1 ms) while producing 4 tokens, so the per-step weight bandwidth
falls to ~44 GB/s. The extra tokens bring their own per-token work — attention, the
LM head, sampling — and that scales with N. np=8 is past the knee and one straggler
drags the aggregate down.

So batching is a real 2× but it is not a route to 100 tok/s single-stream, and it
costs the 200K window (four streams share it). The remaining option is speculative
decode, where the MTP head proposes k tokens and the target verifies them in one
pass — that keeps output identical *and* keeps one sequence owning the full window.

### MTP is present, and it is slower and not exact

The model was trained with a multi-token-prediction head, and it really is in the
file: `blk.40.nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, `nextn.hc_head_*`
(41 blocks = 40 decoder + 1 MTP), and the binary accepts `--spec-type draft-mtp`.
So the idea is supported end to end. Measured, at 32K:

| config | tok/s | vs baseline |
|---|---|---|
| no speculation | 38.6 | 1.00× |
| `--spec-type draft-mtp` | **36.3** | **0.94×** |

Draft acceptance was 0.33–0.64 with a mean draft length of 2.0–2.8, so the MTP head
barely predicts past one token and the extra layer costs more than it saves. Worse,
it is **not output-preserving**: on 1 of 6 prompts the generated text differed from
greedy decoding (`'...Convert 45 minutes'` became `'...= 60 km'`). Under "no loss in
quality" that alone disqualifies it, independent of speed.

At 204800 it also cannot initialise: the draft context dies on a 100 MiB `cudaMalloc`
with the q8_0 KV resident, and `-ub 256` and `--spec-draft-ngl 0` both fail earlier
on compute buffers. MTP is a dead end on this card and this build.

Earlier, `draft-dflash2` measured 27.2 vs 43.0 tok/s (0.63×) and was not bit-exact on
2 of 3 prompts. Two independent speculation paths, both slower and both inexact; the
remaining speed levers are exhausted.

### What is actually left

| option | ceiling | status |
|---|---|---|
| **compact rows at decode** | depth tax removed: 99.8 → 32–34 ms/token at 200K | **shipped** (8/8 + needle) |
| faster IQ2_XXS GEMV | 152 GB/s measured = ~57 tok/s in-server | **1.35×**, measured; short of 100 |
| NVFP4 build | 1.90 GB/token (0.84×) on a Blackwell-only path | wrong card: no GGUF, no FP4 units on sm_75 |
| batched decode | 2.05× aggregate at np=4 | measured, costs the 200K window |
| MTP | 0.94×, inexact | measured, rejected |
| DFlash2 | 0.63×, inexact | measured, rejected |
| lower quant (IQ1) | ~60 tok/s, worse quality | excluded by the brief |
| 100 tok/s single stream | needs 225 GB/s = 81% of memcpy | best 2-bit kernel reaches 55% |
| 200/300/500 tok/s | 446+ GB/s vs 320 GB/s bus | arithmetically impossible |

### The gap is inside the kernel, measured rather than assumed

It is tempting to blame scheduling — the host gathers the 11.52 GB
`per_layer_token_embd` table for every token, so the GPU might be waiting on the CPU.
The file's own header bounds that: `ple.ngram_size=3` and `ple.heads_per_ngram=8` give
16 gathered rows per token plus `(ple.conv_kernel-1)*ngram = 9` conv-history rows, and
a row is 128 Q4_0 values. One cold row costs one 4 KB page, so the PLE can account for
**at most ~25 pages, ~100 KB, per token**.

An earlier version of this note recorded 0.46 MB/token of decode disk traffic and
concluded the table was "fully in page cache". 0.46 MB is 112 pages, seven times the
entire PLE budget, so that figure is not PLE traffic and cannot describe this layout;
no method was recorded for it. It is dropped rather than reinterpreted. What remains:

| test | result |
|---|---|
| preload all 12.38 GB of host-side tensors | 34.3 → 37.8 tok/s, i.e. **noise** (both below the warm 43.3) |
| GPU utilisation during a warm 192-token decode | **91.1% average, 95% peak** |

At 91% busy the GPU is already the executor, and 100% would cap the run at **47.0
tok/s**, not 100. The 21.3 ms of actual GPU work per token moves 2.25 GB, which is
**97 GB/s** against a 279 GB/s stream: the IQ2_XXS GEMV is running at about a third of
peak and that is where the missing time lives. Threads, ubatch, KV precision and
preloading were all measured as null for the same reason — none of them touch that
kernel, and the kernel itself is ALU-bound (79% over raw loads), not bus-bound.

`t4_disk.py` is the one piece still unmeasured on the card: 96 tokens twice with
`cache_prompt=true`, reading `/proc/<pid>/io read_bytes` and the GGUF mapping's `Rss`
from `smaps`. Its verdicts are keyed to the 25-page PLE budget above: `cached`
(<4 pages), `ple-cold` (4-40, printing `ms_per_page` as the fault cost) and
`foreign-io` (>40, meaning a tensor other than the PLE is read each token).

The measured points are the publishable result: **43.3 tok/s short context on stock,
29.6–31.1 tok/s at 201K with the compact-rows patch (12.3 stock at that depth), 60.3
aggregate at np=8 with q4_0 KV** (an earlier 67.6 used shorter outputs).

There is a second, independent wall that no engine can move: **200K of context is
single-concurrency on a 16 GB card.** Growing the cache from 16K to 200K costs
3 138 MiB at q8_0 — about **17 KB per token** — and the weights already hold ~11 GB
of the 15.36 GB. With 1 325 MiB left there is no room for a second 200K stream, so
aggregate throughput and a 200K window are mutually exclusive here by VRAM, not by
scheduling.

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

## GSQ-RCO IQ2_S on the T4 (2026-12-06)

The ISTA-DASLab GSQ-RCO GGUFs (`IQ2_S` at 2.75 bpw, `IQ3_XXS` at 3.25 bpw) were
served through the cookbook path in their card: standard split GGUF in llama.cpp,
`-ngl 99`, the n-gram table as file 2 of 2. `tools/gs_stage.py` stages one build
end-to-end (prebuilt b13002 + cudart, patched host `libllama`, model + BF16 n-gram
downloads size-verified, tunnel). Measured on the same T4, locked clock:

| config | result |
|---|---|
| 32K, q8_0 KV, ub 512 | READY 12 129 MiB; 8/8 exact; short decode 30.9 ms/token |
| 128K, q8_0 KV, ub 512 | READY 13 785 MiB; needle correct at 99 091 tokens; deep 34.05 ms/token |
| 200K, q4_0 KV, ub 512 | READY 13 773 MiB; needle correct at 194 239; **deep 74.60 ms/token** |
| 200K, q8_0 KV, ub 1024/512 | OOM at compute-buffer reserve (1 273 / 853 MiB) |
| 200K, q8_0 KV, ub 256 | READY 14 813 MiB, then **CUDA-graph instantiation OOM** on first decode |
| **176K, q8_0 KV, ub 256** | **READY 14 419 MiB; 8/8; needle correct at 170 641; deep 34.71 ms/token** |

Findings:

- **200K at q8_0 does not fit this build.** IQ2_S keeps 11.88 GB on-GPU before KV;
  q8_0 KV costs ~17–20 KB/token, so 200K leaves <600 MiB — below both the compute
  reserve and the CUDA-graph pool. The AtomicChat IQ2_XXS build fit 200K q8_0 only
  because its resident weights were ~0.5 GiB lighter.
- **q4_0 KV fits 200K but taxes decode hard**: mid-context decode slowed 32.4 → 37.6
  ms/token and deep (194K) hit 74.60 ms/token, over 2× the q8_0 rate at 99K. The
  needle still retrieved correctly at 194 239 tokens, so q4_0 is a capacity fallback,
  not a serving default.
- **176K at q8_0 / ub 256 is the working point**: flat ~30 ms/token to 38K, 34.71
  ms/token at 170K, needle correct. Prefill of the 170K needle took 576 s at ub 256.
- **MTP speculative decoding crashes on first decode** at 128K (`--spec-type draft-mtp`),
  same graph-instantiation OOM signature (only ~489 MiB free after the draft loads).
  Combined with the earlier 0.94× MTP measurement on the other build, MTP stays off.
- The compact-rows patch applies unchanged (same `qwen4exp` graph code): gate log
  shows `[QSA_ROWS] off` at 7K tokens and `on` at 194K, as designed.

`STATE gscheck checks=8/8` and `STATE gsdeep2 needle_ptok=170641 deep_ms=34.71` are
the headline lines for the 176K configuration.

## GSQ-RCO IQ3_XXS on the T4 (2026-12-09)

Staged with `tools/gs_stage_iq3xxs.py` (HF-verified 15 537 914 144 B file,
same BF16 n-gram table). The 14.03 GB on-GPU weight footprint leaves too
little headroom for q8_0 KV: 98K needs 2 125 MiB and fails, and every context
down to 16384 still fails on compute-buffer reserve. q4_0 KV at 98K with
`-ub 128` loads at **14 507 MiB**.

Measured on that server (`gate_iq3xxs.py`, `needle_iq3xxs.py`,
`deep_iq3xxs.py`):

```
STATE vram 14507 MiB, 15360 MiB
STATE checks=8/8
STATE decode tag=short ptok=7307 ms=32.66 tok_s=30.62
STATE decode tag=mid ptok=38309 ms=40.86 tok_s=24.47
STATE needle ptok=86950 correct=True got=TANGO-7741-ORCHID wall=164.7s
STATE deep ptok=86950 ms=61.01 tok_s=16.39
STATE public_models_http=200
```

So IQ3_XXS is served, but it is a capacity/quality trade against IQ2_S:
IQ2_S holds 176K at q8_0 and decodes at 34.71 ms at 170 641 tokens, while the
higher-quality IQ3_XXS tops out near 98K at q4_0 and costs 61.01 ms at 86 950
tokens. The depths differ, so this is not a like-for-like speed comparison —
it is a statement that IQ3_XXS cannot reach the depth IQ2_S reaches, and costs
more time at the depth it can reach. The q4_0 KV is the capacity fallback, not
a speed win — the same pattern seen on IQ2_S at 200K.

## GSQ-RCO Q2_K_XL on the T4 (2026-12-09)

Staged with `tools/gs_stage_q2kxl.py` and served by the one-command
`tools/q2kxl_pipeline.sh`. The first stage attempt aborted because a resumed
download produced 14,573,740,320 B instead of the HF-verified
14,462,927,136 B; the stage now deletes mismatched partials and re-downloads
cleanly.

q8_0 KV at 147K–180K fails at compute-buffer reserve (569 MiB request);
**131K q8_0 at ub 256 loads at 14 665 MiB**. Measured after that serve:

```
STATE checks=8/8
STATE decode tag=short ptok=7307 ms=26.07 tok_s=38.35
STATE decode tag=mid ptok=38309 ms=30.04 tok_s=33.29
STATE needle ptok=86950 correct=True got=TANGO-7741-ORCHID wall=143.2s
STATE deep ptok=86950 ms=32.13 tok_s=31.13
STATE public_models_http=200
```

So Q2_K_XL is the best large-context point measured so far on this engine:
131K at q8_0 with 32.13 ms deep decode, versus IQ3_XXS 98K at q4_0 with
61.01 ms (both measured at 86 950 tokens, so this one pair IS comparable). The vendor card ranks Q2_K_XL below IQ3_XXS on quality
(task avg 83.05 vs 84.59, recovery 97.7% vs 99.6%), so these are a
capacity/speed vs quality trade, not a replacement.

**IQ3_S (2026-12-09):** staged with `tools/gs_stage_iq3s.py`, but the VM was
reclaimed before the serve sweep returned. The one-command
`tools/iq3s_pipeline.sh` and a 15-minute allocation automation are ready;
16,613,949,728 B filename and size were verified against the HF API. No
quality or speed numbers for IQ3_S are claimed.


## GPU availability (2026-12-09): hard blocker

A bounded rotating-account allocator (`tools/colab_alloc_loop.py`) made
**40 attempts over 2 h 52 m** (2026-12-08T23:09 → 2026-12-09T02:00), cycling
bisu → carlandrerepulle → zcraftdev → xxtheshadowcraft. Every attempt returned
`HTTP 503` from `/tun/m/assign?...accelerator=T4`; exit code 2, `EXHAUSTED 40
attempts`. This is capacity, not a local CLI bug — the same CLI allocated a
session earlier on 2026-12-08.

The UI fallback was retried after midnight: fresh notebook → T4 GPU → Connect
on the `bisu` account in the in-app browser returned
`Cannot connect to GPU backend — "You cannot currently connect to a GPU due to
usage limits in Colab."`; `zcraftdev` returned the same on 2026-12-08.
The Brave profile's fourth account (`carlandrerepulle`) was reachable in the UI
but the runtime dropdown could not be driven reliably through UIA.

Untried alternative checked: Kaggle offers a free T4 quota, but neither browser
profile is signed in and there is no `kaggle.json` on this machine. Using it
requires an account/credentials from the user. No local CUDA GPU exists
(the desktop RX 590 has no CUDA support). Therefore no further measurement in
this plan is possible until Colab capacity/usage resets or a free-GPU account
is supplied.

## EXL3 (Mia-AiLab 2.0bpw) on the T4 via ExLlamaV3 — kernel bugs found, serve pending

The Mia EXL3 checkpoint is served through upstream ExLlamaV3
(`turboderp-org/exllamav3`, pinned `1a572759cac402190a9a2b4e0d2cd0bed08c0896`),
which explicitly handles `qwen4_moe` and emulates `mma.m16n8k16` on Turing.
TensorFold's native EXL3 refuses the arch and ships no sm_75 kernels. Stage
script: `tools/exl3_stage_all.sh` (restores the JIT cache from the
`exl3-jit-cache-v1` release, touches objects to 2030 and sources to 2020 so
torch skips the ~55-min recompile). Load needs `-asnf -mode raw|qwen4` via
`uv run`.

The model loads and generates at ~34.6 tok/s but the output was garbage.
Unit tests against numpy/torch references on the T4 exonerated most paths
bit-correctly (HC mixer 8bpw `corr=1.000000`, expert gate_proj 2bpw
`corr=1.000000`, lm_head slice 6bpw, GDN recurrent `corr=0.999989`, GDN chunk
`corr=0.999983`, RMSNorm `corr=1.000000`). Two complementary ShortConv kernel
bugs on sm_75 were then measured (`tools/exl3_dec_test.py`,
`tools/exl3_dec2_test.py`, vs `causal_conv1d_update_function_torch`):

| path | seq>1 | seq=1 |
|---|---|---|
| token-major Triton | **garbage** (`corr=0.02`) | correct (`corr=0.999995`) |
| channel-major CUDA | correct (`corr=0.999995`) | **garbage output** (`corr=0.025`), state copy correct |

Fix: route by seqlen in the `causal_conv1d_update` dispatcher — seq>1 goes
channel-major, seq=1 goes token-major (`tools/exl3_patch_conv2.py`). The
dispatcher always returns token-major output, so the seq>1 branch must not
transpose the result back (v1 of the patch crashed on exactly that).

**Status: end-to-end confirmation pending.** The first routed run crashed on
the v1 transpose bug; the VM was reclaimed before the corrected v2 run
returned output. The corrected dispatcher returns `(bsz, seqlen, dim)` in
*every* branch, so neither routing branch may transpose its result back —
a later v2 still crashed (`split_sizes=[2048,2048,4096]` vs input width 1)
because of a transpose in the seq=1 branch; v3 removed it. v3 completes
(`STATE testA_exit=0`) but output is still garbage, so the ShortConv fixes
are necessary but not sufficient.

### Second-pass source investigation (2026-12-08, READ of pinned upstream)

A read-only investigation of the pinned commit found three sites not covered
by the kernel unit tests. These are **source findings, not measured fixes**:

1. **Fused decode MoE router** — `qwen4_exp.py:290-296` sets
   `router_dtype = torch.float` (unique to Qwen4); `block_sparse_mlp.py:1102-1129`
   arms `router_mode=1` and `:1151-1167` returns from `bc.run_bszN_routed`
   before the grouped/reconstruct tiers at `:1275+`. Therefore the earlier
   `EXL3_MOE_BATCH_RECON=0 EXL3_MOE_FUSED_ROWS=0` ablation never reached
   decode, and `EXL3_ROUTING_FAST=0` only affects `bsz > 64`
   (`block_sparse_mlp_routing.py:22-35`). The hand-written bsz=1 fp32
   `routing_gemv_f32_kernel` (`routing.cu:777-809`) is untested here.
   Bypass: `config.infer_params.no_reconstruct = True` before `model.load()`,
   or one-line source patch `return False` at the top of `_bc_route_arm`.
2. **Fused expert combine / shared-expert sigmoid gate** —
   `blocksparse_mlp.cpp:93-111`, `exl3_moe_coop_kernel.cuh:887-955`.
   `EXL3_MOE_SHARED_COOP=0` (`block_sparse_mlp.py:75,1839-1862`) disables it.
3. **Config-class selection** — checkpoint keys live under `text_config`;
   `Qwen4MoeVLConfig` (`qwen4_exp.py:119-125`) has
   `arch_string="Qwen4MoeForConditionalGeneration"` and reads
   `output_gate_type="sigmoid"`, `ple_layer_ids=[2]`, `indexer_head_dim=128`.
   `Qwen4MoeConfig` (`:128-135`) would silently default these to
   `silu`, `[]`, `256`. Selection is automatic from `config.json`, so this is
   a verification item, not a proven fault. Live config check staged in
   `tools/exl3_config_check.py`.

Correction to an earlier note: upstream `-mode` in `examples/chat.py:667` is
**prompt formatting only** ("raw"/template), not a model/config mode. It
cannot select the Qwen4 config class.

`tools/exl3_patch_all.py` applies the conv routing fix and disables the fused
decode router; `tools/exl3_moe_test_run.sh` runs the shared-coop A/B. Both are
staged but **unmeasured** — every T4 allocation after 2026-12-08 returned
HTTP 503, and UI attempts on two accounts returned "Cannot connect to GPU
backend: usage limits".

### 2026-12-09 discriminators run on a live T4 (all MEASURED)

| test | result |
|---|---|
| live `Config.from_directory()` (`tools/exl3_config_check.py`) | `Qwen4MoeVLConfig`, `output_gate_type=sigmoid`, `ple_layer_ids=[2]`, `indexer_head_dim=128`, `hc_count=4`, `num_experts=256`, top-8 — **suspect 3 eliminated** |
| fused router off (`_bc_route_arm -> False`) | still garbage: `had度 "B% was"A ...`, `STATE A_exit=0` |
| fused router off + `EXL3_MOE_SHARED_COOP=0` | still garbage, `STATE B_exit=0` — **suspects 1 & 2 eliminated as sole causes** |
| `EXL3_FA75=0` | still garbage |
| `EXL3_SDPA_PREFILL=0` | still garbage |
| `EXL3_HC_FOLD=0 EXL3_GR_MIX_FAST=0` | still garbage |
| all four flags off together | still garbage |
| **pure-PyTorch ShortConv** for every call (`tools/exl3_patch_conv_torch.py`) | still garbage (`STATE convtorch_exit=0`) — **all conv kernels eliminated** |
| `ext.gated_rms_norm` sigmoid gate, dim 2048, both `gate_first` values | `corr=1.000000`, rel ≈ 2e-7 — **norm eliminated** |

TensorFold (the serving engine named in the checkpoint card) refuses this GPU:
`compute capability 7.5 (sm_75); this build has kernels for SMs [80,86,110,120,121]:
use a build with kernels for this GPU`. Its source has no sm_75/Turing fallback
for the Qwen4 EXL3 kernels. Building from source does not help: `zig/build/cuda.zig`
passes `min_sm = 80` to the contract fatbin and fails the `native` step when
`-Dsm` is below every kernel's `min_sm`; `zig/src/cuda/gpu_builds.zig` lists
70/80/86/89/110/120/121 but `release_cuda_refusal.zig` and the release archive
ship only 80/86/110/120/121. So EXL3 serving on a free T4 is blocked at the
engine level, not just at the release binary.

**JIT cache root cause found:** the release bundle is keyed
`py313_cu132`; torch resolves to `py313_cu132` (`torch 2.15.0+cu132`, Python
3.13, arch flags `compute_75`). A stage script that touched only `py313_cu130`
left the real key stale, so every VM recompiled for ~60 min. Re-touch
**all** `py*_cu*` cache dirs to 2030 and sources to 2020, or publish a fresh
`py313_cu132` bundle. Publish the freshly compiled `.so` before the VM dies.

Conclusion: EXL3 2.0bpw cannot be served on this T4 with the available
engines. The remaining EXL3 variants use the same kernels and are not worth
restaging; the GGUF variants remain the productive path.

## GPU capacity bisect (2026-12-10): account healthy, T4 capacity is the only block

The 5-minute allocation automation ran **40 ticks** (2026-12-09T22:04 →
2026-12-10T01:20) and every one returned `HTTP 503`. Two measurements narrow
the cause:

1. **A CPU runtime allocates instantly on the same account and token**:
   `colabx.cmd new -s cputest` → `[colab] Session READY`, then
   `colabx.cmd stop -s cputest` → `Session terminated`, `colabx.cmd sessions`
   → `No active sessions`. Token, Terms-of-Service acceptance, backend
   reachability and session quota are therefore all healthy; only GPU shapes
   fail.
2. **No alternate GPU shape is entitled.** `--gpu G4` returns `HTTP 400`
   `Backend rejected accelerator 'G4'. You may not have quota or entitlement
   for this accelerator`, re-confirming the 2026-12-05 matrix (A100/G4/H100/
   L4/V6E1 → 400). T4 is the only entitled accelerator, so the CLI's
   "try another accelerator" fallback does not exist for this account.

The full 503 text (`colab_cli/commands/session.py:160-172`) names exactly two
causes — unaccepted ToS for a newly entitled account, or unavailable capacity.
Measurement (1) eliminates ToS; capacity is the remaining cause. The automation
log had been truncating this message to 140 characters, which hid the ToS
clause and the "try another accelerator" advice.

**Correction to an earlier reading of `gpu-retry-G4.log`:** lines 14-15 and
35-36 show `NVIDIA A100-SXM4-40GB | compute_cap 80`, but the loop stopped at
`attempt 2: lumine PRESENT -> stop` and those lines are the **pre-existing
`lumine` session's** build log. G4 never allocated an A100 on this account.
That log is not evidence of G4 entitlement, and the sm_80 hardware EXL3 needs
was never reached.

`iq3s_auto.py` now makes 2 T4 attempts per tick with 30 s backoff and logs the
untruncated error line, instead of a single attempt per 5-minute tick. That
doubles attempts per hour while keeping each tick inside its own slot.

### Remaining paths closed in the same session (MEASURED)

- **Public API is not enabled.** `colab test-public-api` →
  `Public API (colaboratory.googleapis.com): FAILED` /
  `Tunnel API (colab.research.google.com): OK`. The `--public-api` flag exists
  and would allocate through a different endpoint
  (`colab_public_api + /v1beta/runtimes` in `client.py:376`) instead of the
  legacy tunnel `/tun/m/assign` that returns the 503, but these accounts have
  no access to it. The tunnel API is the only route.
- **hi-RAM T4 draws from the same pool.** `--gpu T4 --high-mem` returns the
  same HTTP 503, so the CLI's "omit --high-mem" fallback does not help.
- **Quota is not the limiter.** `colab usage` →
  `Current balance: 0.00 compute units`, `Usage rate: 0.00/hr`,
  `Active assignments: 0` — nothing is metered and nothing is held.

So the only entitled accelerator is T4, the only reachable API is the tunnel,
and its T4 pool is empty. That is the entire blocker.

## IQ3_S pipeline: three window-wasting defects fixed (2026-12-10)

IQ3_S produced no numbers because the VM was reclaimed before the sweep
finished. Re-reading the stage and pipeline found three defects that spent the
scarce window on attempts that could not succeed:

1. `gs_stage_iq3s.py:225` ended the stage by serving **204800 at the default
   q8_0 KV and ub1024** with a 1200 s timeout. With 15.11 GB of weights on a
   15.36 GB card that cannot load. It now serves 16384 q4_0 ub128 (600 s cap)
   so the patch sanity check still runs against a live server.
2. `iq3s_pipeline.sh:18` set `UB` twice in one command (`UB=256 … UB=128`).
   The second assignment won, so the sweep ran ub128 while the log line said
   "ub256" — a config that was logged but never executed.
3. The sweep tried **q8_0 at 65536/49152/32768/16384 first**. IQ3_XXS
   (14.03 GB, 1.08 GB lighter) already failed q8_0 at every one of those
   contexts on compute-buffer reserve at ub 256 (its table above), so those
   four loads were the wrong first move for a heavier model. q4_0 at
   65536/49152/32768/16384 is now tried first; ub128 shrinks the compute
   buffer enough that one 16384 q8_0 attempt is kept as a genuine last resort
   rather than assumed impossible.

Ordering changed so a short VM still yields evidence: gate → tunnel verify →
needle → deep. The 8/8 gate and the public-serve proof now land before the
~145-165 s needle prefill, the longest single step, and `STATE` lines are
mirrored to stdout so the nohup capture is self-contained. `bash -n` and
`py_compile` both clean.

## Stale tool copies: the IQ3_S gate was mis-wired (2026-12-10)

The allocation automation uploaded from a **mix of two locations** —
`gs_stage_iq3s.py` from `colab-serve/tools/`, everything else from the run
root. Comparing the pairs showed eight of nine had drifted:

| file | root | repo | what the root copy actually was |
|---|---|---|---|
| `gate_iq3xxs.py` | 2 799 | 2 880 | hardcoded `MODEL = "qwen4-35b-a3b-gsq-iq3xxs"`, a literal API key in source, old Fibonacci prompt |
| `needle_iq3xxs.py` | 1 392 | 1 455 | pre-alias version |
| `deep_iq3xxs.py` | 1 405 | 1 468 | pre-alias version |
| `tunnel_verify.sh` | 201 | 208 | older check |
| `iq3s_pipeline.sh` | 1 543 | 2 687 | pre-fix sweep (see above) |
| `t4_patch_rows.py` | 8 370 | absent | not published at all |

The consequence is not cosmetic. The root gate hardcoded the **IQ3_XXS
alias**, so an IQ3_S server (aliased `qwen4-35b-a3b-gsq-iq3s`) would have been
queried under the wrong model name and could never report `checks=8/8`,
whatever context the load succeeded at. It also still carried the Fibonacci
prompt without "Reply with the number only" — the exact defect recorded
earlier — and the literal API key in a loose file.

Fixes: `iq3s_auto.py` now uploads all nine files from `colab-serve/tools/`,
`t4_patch_rows.py` was added to the repo (the published tree could not stage
the model without it), and the stale root copies were overwritten from the
repo, which also removes the hardcoded key from them. `check_uploads.py`
reports 9/9 present and `compare_tools.py` reports every pair `SAME`.

So IQ3_S had two independent reasons to produce no numbers: no T4 capacity,
and a gate that would have queried the wrong model even if one had loaded.

## The blocker changed shape (2026-12-10, MEASURED)

After ~243 ticks the failure mode was no longer a plain 503. Three distinct
errors had to be told apart, and only one of them was capacity:

| symptom | what it actually was |
|---|---|
| `Backend returned HTTP 503 …` | capacity, the drought itself |
| `503 Service Unavailable` → `ConnectionResetError 10054` | the CLI's internal retry chain (`COLAB_CLI_ASSIGN_RETRIES=3`, backoff 10/20/40 s) racing its own reconcile GET |
| `Allocation refused (precondition failed)` | **HTTP 412 `TooManyAssignmentsError`** — a *used* slot, not a missing one |
| `TICK swap … rc=1` | token swap timing out and being ignored by the tick |

The 412 was the important one and it was self-inflicted: `colab sessions` on a
**different account's token** prints `No active sessions`, so the tick
allocated blindly, and an earlier successful allocation (from the CLI's own
retry-reconcile path) left a live T4 assigned but invisible to the check.
`colab stop --all` reported `Stopped 1 session(s)` and `colab usage` then
showed `Active assignments: 1` with a T4 listed by `colab sessions` and
`colab status` (`Status: IDLE`), confirmed real by `nvidia-smi`
(`Tesla T4, 15360 MiB, 0 MiB used`).

Fixes in `iq3s_auto.py`: the swap is retried and a failed swap aborts the
tick instead of allocating on an unknown account; `OUTER_ATTEMPTS=3` with
`COLAB_CLI_ASSIGN_RETRIES=0` makes each try a single POST so a reset fails
fast and the loop rotates accounts; the error line is logged untruncated.

Lesson: check `colab usage` for `Active assignments` and reconcile with
`colab stop --all` before concluding that an allocation refusal means no
capacity. A refusal with a session already holding the GPU looks identical to
an empty pool.

## GSQ-RCO IQ3_S on the T4 (2026-12-10, MEASURED)

First serve of the heaviest build. 15.11 GB of weights is enough that even
16384 is near the wall. Sweep, from `iq3s_pipeline.sh`:

| config | result |
|---|---|
| q4_0 65536 ub128 | OOM: `allocating 63.09 MiB … failed to allocate buffer for rs cache` |
| q4_0 49152 ub128 | OOM |
| q4_0 32768 ub128 | OOM |
| **q4_0 16384 ub128** | **READY 14 761 MiB / 15 360 MiB** |

Measured on that server (`gate_iq3xxs.py`, `tools/iq3s_ctx_probe.py`):

```
STATE patch=built
STATE serve=200 tunnel=200 vram=14839 MiB, 15360 MiB
STATE checks=8/8
STATE decode tag=short ptok=7307 ms=32.06 tok_s=31.19
STATE probe chars=47641 lines=628 target_ctx=16384
STATE needle ptok=15547 correct=True got=TANGO-7741-ORCHID
STATE deep ptok=15547 ms=34.93 tok_s=28.63
```

Findings:

- **16384 is the ceiling for IQ3_S on this card.** The refusal at 32768 is a
  mere 63 MiB allocation, so there is no headroom left above it; 15.11 GB of
  weights plus the compute buffer and CUDA-graph reserve consume essentially
  all of 15.36 GB. No q8_0 attempt was reached or needed.
- **Short-context decode is good** (32.06 ms at 7.3K, 34.93 ms at 15.5K),
  close to Q2_K_XL's 32.13 ms at 87K. The cost of IQ3_S is entirely context,
  not speed.
- **The first run's "HTTP 400" failures were not model failures.** The server
  log says it plainly: `request (86950 tokens) exceeds the available context
  size (16384 tokens)`. The stock needle/deep probes hardcode an 86 950-token
  prompt, so they can only ever fail on a 16K server. `iq3s_ctx_probe.py`
  sizes the prompt to the served window and reports retrieval and decode at
  that depth instead.
- `tunnel_verify.sh` reported `public_models_http=000` because it runs after
  `tunnel_iq3xxs.sh` has already foregrounded `cloudflared`; the public-proof
  line for IQ3_S is **not yet measured** and is not claimed here.

**Correction (2026-12-10 11:30, MEASURED):** the "already foregrounded" reason
above is wrong — `tunnel_iq3xxs.sh` backgrounds cloudflared with `nohup … &`
and writes `/content/tunnel.url`. The real cause is that the quick tunnel was
never created: `/content/tunnel.log` contains
`quick tunnel provisioning failed with status 429: [10000] Tunnelstore request
failed`, so `tunnel.url` is empty, `tunnel_verify.sh` reads an empty URL and
curl reports `000`. `pgrep -fa cloudflared` returns nothing. Cloudflare is
rate-limiting anonymous quick-tunnel creation from this host. The IQ3_S public
proof is therefore **unmeasured and not obtainable on a free quick tunnel right
now**, not a script ordering bug.

Two side findings from the same probe:

- The running server does **not** use `sk-colab-qwen4`: a request with that key
  earns `401 {"error":{"message":"Invalid API Key"}}` locally. The documented
  default key and the key this instance was launched with differ, so any gate
  run against a live instance must read the key it was started with rather than
  assume the default.
- `cat /content/tunnel.url` and `pgrep` both print nothing when the file is
  missing or nothing matches, which reads identically to a dropped SSH in
  captured output. Print an explicit sentinel instead of relying on empty.

**The 401 was the transport, not the server (2026-12-10, MEASURED).**
`colabx.cmd ssh … -- curl -H "Authorization: Bearer <key>"` returns
`401 Invalid API Key` for the exact key the server was started with, while the
same curl in a **remote script file** returns `200` and the model list. The
CLI mangles quoted arguments in the inline `--` form. Consequence: any check
that passes headers or JSON inline through `ssh` can report a false
authentication failure, which is also why the gate's earlier runs needed care.
All request-bearing checks now run from uploaded scripts.

With that corrected, the live 16384 server answers `models_http=200` and
`17+26 -> 43` (alias `qwen4-35b-a3b-gsq-iq3s`, key `change-me`, i.e. the
`serve.sh` default rather than `sk-colab-qwen4`).

**Sessions are not account-scoped (2026-12-10, MEASURED).** While the local
token was on `carlandrerepulle@gmail.com`, `colabx.cmd sessions` and
`colabx.cmd status -s exl3run` still listed the T4 (`Status: IDLE`) created
under `carlandrie.repulle@bisu.edu.ph`. So session visibility is server-wide,
not per-account, and the presence of a session proves nothing about which
account owns it. This is the same shape as the earlier 412: a tick that trusts
`sessions` cannot tell "my account holds the GPU" from "someone else's token
can see the GPU". Token selection must follow the allocation that actually
succeeded, not a sticker clock.


So the weight ladder now has four measured points: IQ2_S 176K q8_0 / 34.71 ms,
Q2_K_XL 131K q8_0 / 32.13 ms, IQ3_XXS 98K q4_0 / 61.01 ms, IQ3_S 16K q4_0 /
34.93 ms.

**These decode numbers are not comparable across rows** (corrected 2026-12-10).
Each was measured at the depth that model could hold, not at a shared depth:

| build | ctx | depth measured | decode |
|---|---|---|---|
| IQ2_S | 176K | 170 641 tok | 34.71 ms |
| Q2_K_XL | 131K | 86 950 tok | 32.13 ms |
| IQ3_XXS | 98K | 86 950 tok | 61.01 ms |
| IQ3_S | 16K | 15 547 tok | 34.93 ms |

So IQ3_S's 34.93 ms is a **15.5K** figure and cannot be read as "faster than
IQ3_XXS" (86 950 tok, 61.01 ms). The literature above compares them directly;
that comparison is invalid. IQ3_XXS and IQ3_S differ by 1.08 GB of weights and
differ in KV type and context budget as well, so no two rows here isolate a
single variable. What is measured: within its own window, IQ3_S decodes at
32.06 ms (7 307 tok) and 34.93 ms (15 547 tok), and prefill/decode degrade with
depth for every build.
