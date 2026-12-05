# colab-qwen4-serve

Serving **Qwen4-35B-A3B (uncensored, 23.1 GB)** on a **free Colab T4 (15.36 GB VRAM)**
at **200K context**, with an OpenAI-compatible endpoint.

No pay-per-hour GPU. No A100. A T4 that Google gives away.

---

## The machine

| | |
|---|---|
| Host | Google Colab, free tier |
| Session | `colab new -s t4run --gpu T4` |
| GPU | Tesla T4, **15 360 MiB** VRAM, compute capability 7.5 |
| Driver / CUDA | 580.82.07 / CUDA 13.0 |
| CPU / RAM | 2 vCPU / 12.9 GB |
| Disk | 113 GB |
| Cost | 0 CU while it runs (free-tier T4 is not metered) |

Entitlement note: on a Workspace-for-Education account only **T4** allocates.
`--gpu A100|H100|L4|G4` → *"may not have quota or entitlement"*. Workspace accounts
cannot buy Google AI plans, so Premium GPU is unreachable at any price.

---

## The engine

**llama.cpp b13002**, prebuilt CUDA 12.8 x64:

```
llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz
cudart-llama-bin-win-cuda-12.8.2-x64.tar.gz   # runtime .so files
```

Unpacked to `/content/llama`.

Why llama.cpp and not vLLM: vLLM cannot page part of a model out to SSD on demand.
llama.cpp's `--lazy-mode on` + `-lm mmap` keeps the **PLE table**
(`per_layer_token_embd`) mmap'd on disk and only pulls the non-PLE weights onto the
GPU. That is the whole trick that makes a 23.1 GB model fit in 10.9 GB of VRAM.

---

## The model

`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`

| | |
|---|---|
| file | `Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf` |
| bytes | 23 139 428 640 (exact) |
| arch | `Qwen4MoeForConditionalGeneration`, 40 layers, MoE |
| attention | hybrid — `linear_attention` ×3, `full_attention` ×1 (`full_attention_interval: 4`) |
| full-attn KV | 2 KV heads × 256 head_dim × 10 layers → ~20 KB/token at f16 |
| context | **204 800 tokens** |

---

## The serve command

```bash
LD_LIBRARY_PATH=/content/llama:/usr/lib64-nvidia \
/content/llama/llama-server \
  -m /content/ad-iq2xxs.gguf \
  --alias qwen4-35b-a3b-abliterated \
  --host 127.0.0.1 --port 8095 \
  --api-key "$API_KEY" \
  --jinja \
  -ngl 99 \
  --lazy-mode on \
  -lm mmap \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  -c 204800 \
  -np 1 \
  --no-warmup \
  -t 4 \
  --no-mmproj \
  --reasoning off
```

> On b13002 the `--chat-template-kwargs '{"enable_thinking":false}'` form is now
> rejected: *"Conflicting thinking settings: enable_thinking=true with
> reasoning_effort=off"*. `--reasoning off` is the supported switch.

Before starting the server, lock the SM clock — it is accepted on this instance and
is worth about 12% at short context:

```bash
nvidia-smi -lgc 1590,1590
```

The card is limited by a **70 W** power envelope, so it will settle around
1245–1440 MHz rather than the 1590 MHz ceiling. The lock still raises the average;
`nvidia-smi -rgc` undoes it.

| flag | why |
|---|---|
| `--lazy-mode on` + `-lm mmap` | keeps the PLE table on SSD — the 16 GB fit |
| `-ngl 99` | every layer that can live on the GPU does |
| `-fa on` | flash attention, required for the 200K KV |
| `-ctk q8_0 -ctv q8_0` | 200K KV in ~4.3 GB instead of ~8.4 GB at BF16 |
| `--alias` | otherwise `/v1/models` reports the file path as the model id |
| `--jinja` + `--reasoning off` | Qwen4's template defaults to thinking; without this `content` is empty and the whole answer lands in `reasoning_content` |
| `-np 1` | one slot, the full 200K belongs to it |
| `-t 4` | measured null at 2 / 4 / 8 (43.1 – 43.3 tok/s); the PLE gather is not CPU-bound |
| `--no-mmproj` | this is a text GGUF, no vision tower |

---

## Measured

| metric | value |
|---|---|
| VRAM, 200K ctx, q8_0 KV | **14 073 / 15 360 MiB** |
| decode, warm, 200K ctx allocated, clock locked | **43.3 tok/s** (23.1 ms/token, 192 tokens, temp 0) |
| GPU utilisation during that decode | **91.1% average, 95% peak** |
| prefill @2.7K | 705 tok/s |
| first request after cold load | 364 s of SSD page-in (0.21 tok/s) |
| request after warm-up | 0.5–1.9 s |
| model load | ~6 s (55 s to first token with the 200K slot) |

All decode figures come from the server's own `eval time = X ms / N tokens` line,
not from wall clock, and are taken after three warmups — the first request after a
cold start always pays SSD page-in for the PLE table.

### Quality

Speed is only half the claim; both of these were run against the shipped endpoint.

| check | result |
|---|---|
| 8 exact-answer questions, temp 0, greedy | **8/8** (391, 29, desserts, Canberra, 1024, 13, 1024, K) |
| passphrase buried at **130 784** prompt tokens | **CORRECT** (`TANGO-7741-ORCHID`) |
| passphrase buried at **193 360** prompt tokens | **CORRECT** — 94% of the 204 800 window, 559 s prefill |

The 193K run is the one that matters: it proves the window is not merely configured
but usable, and that retrieval survives 193K tokens of filler.

### Decode falls off with depth

Attention has to read the whole cache, so throughput is a function of how much of the
window is actually filled. Measured on the same engine and model:

| context | decode |
|---|---|
| 9 628 | 34.5 tok/s |
| 41 367 | 27.0 tok/s |
| 93 388 | 18.1 tok/s |
| 112 237 | 16.2 tok/s |
| 152 136 | 12.2 tok/s |
| 170 750 | 12.3 tok/s |

The 200K window is real and retrieves correctly, but the last 30K of it costs about as
much as the first 100K. `NOTES.md` has the arithmetic and why no engine on this card
escapes it.

### Unquantized KV

`-ctk f16 -ctv f16` is exact BF16, but 200K of it is ~5.3 GB — more than the card
has left once the weights are on it. Two ways out, both measured:

| config | where the KV lives | VRAM | decode |
|---|---|---|---|
| `f16` KV, 200 000 ctx, `-nkvo` | host RAM | 11 435 MiB | **1.58 tok/s** |
| `f16` KV, 150 000 ctx | GPU | 14 515 MiB | loads and prefills (~800 tok/s) |

So "200K, unquantized KV, on the card" is not a setting that exists on a 15.36 GB
T4 — see `NOTES.md` for the arithmetic. q8_0 KV at 200K is 21× faster than exact
KV in host RAM and is what the endpoint ships with.

---

## Three traps that cost real time

**1. CUDA invisible.** `llama-cli --list-devices` prints `(none)` because the driver
stub `libcuda.so.1` lives in `/usr/lib64-nvidia`, which is not on the loader path.
Export `LD_LIBRARY_PATH=/content/llama:/usr/lib64-nvidia`.

**2. Thinking eats the answer.** Qwen4's chat template defaults to reasoning, so
`message.content` comes back empty and everything is in `reasoning_content`. Pass
`--reasoning off`. On b13002 the older
`--chat-template-kwargs '{"enable_thinking":false}'` spelling is rejected outright
(*"Conflicting thinking settings: enable_thinking=true with reasoning_effort=off"*).

**3. `--spec-type draft-mtp` makes it slower.** The GGUF carries the MTP block and
llama.cpp will happily build it, but on this 4.5 bpw draft head acceptance is
**0.50**, so every second draft step is pure cost: 32.57 tok/s → 23.95 (n=3) →
16.98 (n=5). `ngram-cache` speculation loses too (23.60 / 28.25). Leave both off.
See `NOTES.md` for why every speculation scheme loses on this shape.

---

## Endpoint

OpenAI-compatible on `127.0.0.1:8095`, exposed through a `cloudflared` quick tunnel:

```
GET  /v1/models            -> ["qwen4-35b-a3b-abliterated"]
POST /v1/chat/completions  -> OpenAI schema
Authorization: Bearer $API_KEY
```

`GET /v1/models` without the bearer token returns 401.

---

## Files

| file | what |
|---|---|
| `setup.sh` | download llama.cpp + the GGUF, resumable |
| `serve.sh` | the exact launch command above |
| `watchdog.py` | health check; restarts `llama-server` / `cloudflared` and rewrites the tunnel URL |
| `NOTES.md` | measured runs, what was tried, what did not fit |
