# Models & quants used

Every checkpoint served or attempted in this repo, with its source link, exact
file sizes, the config it ran under, and its benchmarks.

Provenance labels:

- **MEASURED** — run on the free Colab T4 (15,360 MiB, sm_75, locked 1590 MHz)
  in this repo's sessions, 2026-12-06. Numbers are from the gate/check scripts
  in `tools/` and the STATE lines quoted in `NOTES.md`.
- **READ** — read from the vendor's model card or the HF API on 2026-12-06.
  Not rerun here; treat as the author's claim, with their stated error bars.

Base model for all three: [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
(35B total / 3B active, 40 layers, 256 routed experts top-8, 1M train context).

---

## 1. AtomicChat uncensored AD-IQ2_XXS (GGUF) — the original serve

- **Repo:** https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF
- **File:** `Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf`, single file,
  **23,139,428,640 B (21.55 GiB)** — size-verified on download (exact byte count
  enforced in `tools/t4_stage_patch.py`). Includes the 11.52 GB PLE table.
- **Engine:** llama.cpp b13002 (CUDA 12.8 prebuilt) with the
  `QSA_COMPACT_ROWS_V2` patched `libllama` (see `patch-qsa-rows.py`).
- **Config:** `-ngl 99 --lazy-mode on -lm mmap -fa on -ctk q8_0 -ctv q8_0
  -c 204800 --kv-unified -np 1 --no-warmup -t 4 -b 2048 -ub 1024
  --no-mmproj --reasoning off`, alias `qwen4-35b-a3b-abliterated`,
  SM clock locked to 1590 MHz. (ub 1024 was the measured prefill winner;
  ub 2048 will not start at 200K.)

**Benchmarks (MEASURED, T4):**

| test | result |
|---|---|
| Full gate, 200K q8_0 KV, ub 1024 | `STATE v2 chat=200 checks=8/8 needle=correct rows=off,on short=30.8 mid=31.9 deep=33.9 info=yes` |
| Needle `TANGO-7741-ORCHID` | correct at 194,239 prompt tokens (526 s prefill at ub 1024; 587 s at ub 512) |
| Decode deep (194K) | **33.85 ms/token (29.5 tok/s)** patched vs 99.79 stock (V1 session) |
| Patched vs stock, 40K | 33.13 vs 43.10 ms/token (−23.1%) |
| Patched vs stock, 925 tokens steady | 24.68 vs 29.86 ms/token (−17%) |
| Warm short decode, 200K allocated | 43.3 tok/s (23.1 ms/token) |
| Disk probe at 925 tokens | 0 B/token read from storage — PLE fully page-cached, floor is GPU-side |

## 2. ISTA-DASLab GSQ-RCO GGUFs — the card-cookbook serve

- **Repo:** https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
- Papers: [GSQ arXiv:2604.18556](https://arxiv.org/abs/2604.18556) ·
  [RCO arXiv:2605.00649](https://arxiv.org/abs/2605.00649) ·
  code: [GSQ](https://github.com/IST-DASLab/GSQ),
  [RCO](https://github.com/IST-DASLab/RCO),
  [eval guide](https://github.com/IST-DASLab/GSQ-RCO-eval)
- Split GGUFs: file 1 is the build, file 2 is the shared n-gram table.
  Per-tensor mixed precision (experts mostly IQ2/IQ3 ladder, dense path
  IQ4_XS→Q8_0), assigned by the RCO search under a size budget.

**Files (sizes MEASURED via HF API, 2026-12-06):**

| file | bpw | bytes | on-GPU (READ, card) | served here |
|---|---|---|---|---|
| `…-IQ2_S-00001-of-00002.gguf` | 2.75 | 13,386,391,840 | 11.88 GB | **yes** |
| `…-Q2_K_XL-00001-of-00002.gguf` | 3.00 | 14,462,927,136 | 12.96 GB | **yes** |
| `…-IQ3_XXS-00001-of-00002.gguf` | 3.25 | 15,537,914,144 | 14.03 GB | **yes** |
| `…-IQ3_S-00001-of-00002.gguf` | 3.50 | 16,613,949,728 | 15.11 GB | **yes** |
| `ngram/…-ngram-BF16.gguf` | — | 40,960,917,696 | CPU (mmap) | **yes** |
| `ngram/…-ngram-Q8_0.gguf` | — | 21,760,487,616 | CPU (mmap) | no |

bpw is averaged over 34.53B weights excluding token embedding (1.02 GB BF16,
kept on CPU), the n-gram table, and the MTP layer (0.49 GB).

**Config used (IQ2_S):** same engine/patch as §1; file 2 downloaded under its
`00002-of-00002` name next to file 1; `-c 180224 -ctk q8_0 -ctv q8_0
-b 2048 -ub 256`, alias `qwen4-35b-a3b-gsq-rco`. Staged by `tools/gs_stage.py`.

**Config used (IQ3_XXS):** `tools/gs_stage_iq3xxs.py`, alias
`qwen4-35b-a3b-gsq-iq3xxs`; `-c 98304 -ctk q4_0 -ctv q4_0 -ub 128`. q8_0 KV
fails at every context down to 16384 (compute-buffer OOM); q4_0 KV at 98304
loads at 14 507 MiB.

**Benchmarks (MEASURED, T4, IQ3_XXS, 2026-12-09):**

| config | result |
|---|---|
| 98K, q8_0 KV, ub 256 | OOM at KV reserve (2 125 MiB) |
| 16K–65K, q8_0 KV | OOM at compute-buffer reserve |
| **98K, q4_0 KV, ub 128** | **READY 14 507 MiB; 8/8 exact; needle correct @86 950 (164.7 s prefill); short 32.66 ms/tok, mid@38K 40.86 ms/tok, deep 61.01 ms/tok** |
| public tunnel | `/v1/models` HTTP 200 (URL withheld) |

**Config used (IQ3_S):** `tools/iq3s_pipeline.sh` → `tools/gs_stage_iq3s.py`, alias
`qwen4-35b-a3b-gsq-iq3s`; `-c 16384 -ctk q4_0 -ctv q4_0 -ub 128`. 15.11 GB of
weights leaves no room for a larger window: 32768 fails on a 63 MiB `rs cache`
allocation, so 16384 is the ceiling on this card.

**Benchmarks (MEASURED, T4, IQ3_S, 2026-12-10):**

| config | result |
|---|---|
| 65 536 / 49 152 / 32 768, q4_0 KV, ub 128 | OOM: `failed to allocate buffer for rs cache` (63.09 MiB) |
| **16 384, q4_0 KV, ub 128** | **READY 14 761 MiB; 8/8 exact; short 32.06 ms/tok @7 307; needle correct @15 547; deep 34.93 ms/tok (28.63 tok/s) — measured at 15.5K, NOT comparable to the 86 950-token rows above** |
| public tunnel | unmeasured — Cloudflare quick tunnel refused with `429 Tunnelstore request failed` (see NOTES.md) |

The first run's mid/needle/deep all returned HTTP 400; the server log named the
cause: `request (86950 tokens) exceeds the available context size (16384
tokens)`. The stock probes hardcode an 86 950-token prompt, so
`tools/iq3s_ctx_probe.py` sizes the prompt to the served window instead.

**Config used (Q2_K_XL):** `tools/gs_stage_q2kxl.py`, alias
`qwen4-35b-a3b-gsq-q2kxl`; `-c 131072 -ctk q8_0 -ctv q8_0 -ub 256`. Larger
q8_0 contexts (147K–180K) fail at compute-buffer reserve; q4_0 was not needed.

**Benchmarks (MEASURED, T4, Q2_K_XL, 2026-12-09):**

| config | result |
|---|---|
| 147K–180K, q8_0 KV | OOM at compute-buffer reserve (569 MiB request) |
| **131K, q8_0 KV, ub 256** | **READY 14 665 MiB; 8/8 exact; needle correct @86 950 (143.2 s prefill); short 26.07 ms/tok, mid@38K 30.04 ms/tok, deep 32.13 ms/tok** |
| public tunnel | `/v1/models` HTTP 200 (URL withheld) |

A corrupt resumed download made the first stage abort at 14,573,740,320 B;
the stage script now deletes mismatched partials and downloads fresh.

**Benchmarks (MEASURED, T4, IQ2_S):**

| config | result |
|---|---|
| 32K q8_0 ub512 | READY 12,129 MiB; exact checks 8/8; short decode 30.9 ms/token |
| 128K q8_0 ub512 | READY 13,785 MiB; needle correct @99,091; deep 34.05 ms/token |
| 200K q4_0 ub512 | READY 13,773 MiB; needle correct @194,239; deep **74.60 ms/token** |
| 200K q8_0 ub1024/512 | OOM at compute-buffer reserve |
| 200K q8_0 ub256 | READY 14,813 MiB, then CUDA-graph instantiation OOM on first decode |
| **176K q8_0 ub256 (final)** | **READY 14,419 MiB; 8/8; needle correct @170,641 (576 s prefill); deep 34.71 ms/token; mid@38K 30.42 ms/token** |
| + MTP speculative @128K | READY 14,871 MiB, crashed on first decode (graph OOM) — MTP stays off |

200K at q8_0 does not fit this build (11.88 GB weights + ~17–20 KB/token KV
leaves <600 MiB). q4_0 KV fits 200K but taxes decode >2× at depth.

**Benchmarks (READ, vendor card — AIME25 ×10 runs, GPQA-Diamond ×3, LiveCodeBench v6 ×3, reasoning effort xhigh; standard errors ~2 points):**

| variant | bpw | AIME25 | GPQA-D | LCB v6 | task avg | recovery |
|---|---|---|---|---|---|---|
| Base BF16 | 16 | 95.33 | 88.72 | 70.86 | 84.97 | 100.0% |
| GSQ-RCO IQ2_S | 2.75 | 92.33 | 86.03 | 68.38 | 82.25 | 96.8% |
| GSQ-RCO Q2_K_XL | 3.00 | 92.67 | 87.54 | 68.95 | 83.05 | 97.7% |
| GSQ-RCO IQ3_XXS | 3.25 | 95.00 | 87.54 | 71.24 | 84.59 | 99.6% |
| GSQ-RCO IQ3_S | 3.50 | 94.33 | 86.20 | 72.19 | 84.24 | 99.1% |

Note the tweet's "under 12 GB" is IQ2_S's on-GPU figure (11.88 GB, 96.8%);
the 99.6% build is 14.03 GB on-GPU. Total download for IQ2_S with the BF16
n-gram table is 54.3 GB.

## 3. Mia-AiLab EXL3 2.0bpw (safetensors, not GGUF) — attempted, not serving

- **Repo:** https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw
- **Files:** 12 safetensors shards, **53,231,157,812 B total** (HF API,
  2026-12-06). Downloaded tree measured 53,258,218,874 B on the VM
  (shards + configs/tokenizer). GPU-resident weights 11.23 GB (10.46 GiB)
  per the card (READ); 40.96 GB n-gram table streamed from disk.
- **Engine:** ExLlamaV3 upstream master, built from source for sm_75
  (prebuilt wheels target newer archs; the Turing `mma.m16n8k16` emulation
  is in `ptx.cuh`). Required two local fixes: dequantizing EXL3-stored
  hyper-connection mixers at load (upstream asks for plain `.weight`), and
  `-asnf` to skip the autosplit dummy-forward probe, which asserts with a
  scatter-gather index error on this arch/checkpoint.
- **Config used:** `examples/chat.py -m <dir> -mode qwen4 -asnf -cs 16384`.

**Benchmarks (MEASURED, T4):**

| test | result |
|---|---|
| Load | succeeds after the two fixes above |
| Generation (`Say hello…`, 48 tok) | **garbage output** (CJK/quote soup) — not usable; root cause not isolated (template vs sm_75 kernel path vs PLE streaming vs dequant) |
| Generation speed during that run | 34.59 tok/s (speed only; output invalid) |
| Autosplit probe without `-asnf` | CUDA device-side assert (scatter-gather OOB) in `block_sparse_mlp` dummy forward |

**Quality (READ, vendor card):** vs exact BF16 on a 128,266-token held-out set
(11 domains): overall KL 0.07526, top-1 agreement 91.79%, assistant PPL
2.2999 → 2.3070 (+0.31%).

Status: abandoned for serving until the garbage-output cause is isolated.
The TensorFold native engine named on the card also refuses this checkpoint
class today (its Qwen4 adapter refuses MoE/MTP/vision configs; CUDA EXL3
serving exists only for `qwen3_5`/GLM families, and its images ship no
sm_75 kernels).
