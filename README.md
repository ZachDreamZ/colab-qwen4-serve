# colab-qwen4-serve

Serving **Qwen4-35B-A3B (uncensored, 23.1 GB)** on a **free Colab T4 (15.36 GB VRAM)**
at **200K context**, with an OpenAI-compatible endpoint.

No pay-per-hour GPU. No A100. A T4 that Google gives away.

**Explainer video** (4:14, 1920×1080, H.264/AAC):
[release asset](https://github.com/ZachDreamZ/colab-qwen4-serve/releases/tag/qwen4-t4-explainer-v1).
Reproducible Remotion project and narration builder: [`video/`](video/),
with locally generated `edge-tts` narration (no cloud TTS key needed).

---

## Models served/tested in this repo

Full inventory — links, exact sizes, configs, benchmarks with provenance
(measured here vs vendor-reported): **[MODELS.md](MODELS.md)**.

| model | format | status on the T4 |
|---|---|---|
| [AtomicChat Qwen4-35B-A3B-Uncensored AD-IQ2_XXS](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) | GGUF, 23.1 GB | **serving** — 200K ctx, gate 8/8, needle @194K, deep 33.9 ms/tok |
| [ISTA-DASLab GSQ-RCO IQ2_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (+ BF16 n-gram table) | GGUF split, 2.75 bpw | **served** — 176K q8_0 working point, needle @170,641, deep 34.7 ms/tok (`tools/gs_stage.py`) |
| [ISTA-DASLab GSQ-RCO Q2_K_XL](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (+ BF16 n-gram table) | GGUF split, 3.00 bpw | **served** — 131K q8_0 working point, 8/8, needle @86,950, 32.1 ms/tok deep |
| [ISTA-DASLab GSQ-RCO IQ3_XXS](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (+ BF16 n-gram table) | GGUF split, 3.25 bpw | **served** — 98K q4_0 working point, 8/8, needle @86,950, 61.0 ms/tok deep |
| [ISTA-DASLab GSQ-RCO IQ3_S](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) (+ BF16 n-gram table) | GGUF split, 3.50 bpw | **served** — 16K q4_0 ceiling (15.11 GB weights), 8/8, needle @15,547, 34.9 ms/tok deep **at 15.5K only** |
| [Mia-AiLab Qwen4-35B-A3B-EXL3-2.0bpw](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw) | EXL3 safetensors, 53.2 GB | attempted via ExLlamaV3 — loads/generates but output garbage on sm_75; root-cause hunt documented in MODELS.md |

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
  --kv-unified \
  --no-warmup \
  -t 4 \
  -b 2048 -ub 1024 \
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
| decode at **201 421** prompt tokens, patched | **31.1 tok/s** (32.2 ms/token) |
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
| passphrase at **194 239** prompt tokens, patched build | **CORRECT** — 31.7–36.0 ms/token decode |
| passphrase at **201 421** prompt tokens, patched build | **CORRECT** — 616 s prefill, 32.2 ms/token decode |

The 193K run is the one that matters: it proves the window is not merely configured
but usable, and that retrieval survives 193K tokens of filler.

### Decode is flat with depth (patched)

Stock decode falls off with depth because the QSA graph handed flash attention the whole
cache plus a dense mask at every token:

| context | stock decode |
|---|---|
| 9 628 | 34.5 tok/s |
| 41 367 | 27.0 tok/s |
| 93 388 | 18.1 tok/s |
| 112 237 | 16.2 tok/s |
| 152 136 | 12.2 tok/s |
| 170 750 | 12.3 tok/s |

`patch-qsa-rows.py` passes the already-selected cells as `kv_rows` with a compact f16
mask instead, so a token attends 2 048 cells rather than scanning 200K:

| context | patched decode |
|---|---|
| 38 309 | 31.0 tok/s |
| 194 239 | 27.8–31.6 tok/s |
| 201 421 | 29.6–31.1 tok/s |

Three independent 201K samples: 33.75, 36.03 and 32.20 ms/token. The 200K window now
costs the same as a short prompt. The 8K point measured 34.1 ms/token on the ungated V1
build; the shipped V2 gate keeps anything below 16K on the dense path, which is cheaper
there. Quality is unchanged by the checks that matter: 8/8 exact answers and the
passphrase correct at 194 239 and 201 421 prompt tokens (below).

### Building the patch

The patch only touches the QSA graph, which lives in `libllama.so`, so CUDA never has to
be compiled:

```bash
cmake -B build-host -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON \
      -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF
make -C build-host -j2 llama            # ~5 min on 2 vCPU
cp build-host/bin/libllama.so.1.1.1 /content/llama/
```

Keep the stock `libllama.so.1.1.1` as `.stock` — restoring it is the rollback. The
prebuilt `libggml*.so` from the release stay in place. Run `patch-qsa-rows.py` against a
clean b13002 tree; it is idempotent and stops unless every anchor matches exactly once.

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
| `patch-qsa-rows.py` | the decode patch: compact `kv_rows` + mask for the QSA graph, host-only rebuild |
| `watchdog.py` | health check; restarts `llama-server` / `cloudflared` and rewrites the tunnel URL |
| `NOTES.md` | measured runs, what was tried, what did not fit |
| `MODELS.md` | every checkpoint used: links, exact sizes, serve configs, benchmarks (measured here vs vendor-reported) |
| `tools/t4_stage_patch.py` | full stage on a fresh VM: download, apply `patch-qsa-rows.py`, build, serve, tunnel |
| `tools/t4_gate_v2.py` | correctness + depth gate (8/8, needle at ~194K, rows on/off evidence) |
| `tools/t4_disk.py` | is the decode floor disk or GPU? (`/proc/<pid>/io` around steady decode) |
| `tools/t4_prefill_tune.py` | sweep `-ub` 512/1024/2048 at 40K, persist the winner to `/content/ub` |
| `tools/t4_cross.py` | patched vs stock decode at 1K/8K/20K/40K in one session |
| `tools/gs_stage.py` | GSQ-RCO IQ2_S stage: split GGUF + BF16 n-gram table, patched libllama, serve at 176K q8_0 |
| `tools/exl3_stage_all.sh` | Mia EXL3 2.0bpw stage: ExLlamaV3 (pinned commit) + JIT build + download + HC patch |
| `tools/exl3_patch_hc.py` | dequantize EXL3-stored hyper-connection mixers at load (upstream loader gap) |
| `tools/exl3_ref_decode.py` | numpy reference EXL3 dequantizer from the format spec (kernel verification) |
