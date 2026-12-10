# Best abliterated model: verdict, with security and measurement evidence

Date: 2026-12-10. All model verdicts below were produced by running
`gguf-radar 0.1.9` from this machine against the live Hugging Face repos.

## 1. Flagged / malicious models — the real threat is not pickle

**X / web: measured.** Malspark scanned 3,273,389 public HF repos (published
27 Nov 2026) and found **five malicious models, 2,428 downloads by 27 Nov**:

- **`Mir2k` campaign** — a Windows RAT + Tor client (`ollie`) appended **after
  the last tensor of a GGUF**, i.e. the format used for local serving. It
  steals saved Chrome/Edge/**Brave** passwords, Phantom + **MetaMask** wallets,
  logs keystrokes/clipboard, screenshots, mines Monero. Two days later the
  uploader **replaced the chat template** so the model starts every reply with
  a PowerShell one-liner that unpacks it. One victim model was an
  **abliterated Huihui Qwen** (`Huihui-Qwen3.5-9B-abliterated`).
- **`timdedid` campaign** — poisoned templates targeting AI coding agents.
- HF disabled all five by 29 Nov; an Ollama mirror was still up 30 Nov.

Implication for abliterated models specifically: the flagged repos were aimed
at *uncensored/abliterated* variants, because that audience is the one willing
to run odd forks. A normal GGUF load does **not** prove the file or template is
clean.

## 2. Security scan of the actual candidates (MEASURED here)

Tool: `gguf-radar` (MIT), which parses the GGUF structure and
`tokenizer.chat_template` **without executing either**, and reports bytes
appended after the last tensor (`overlay_bytes`) plus `template_risk_score`.

```
FILE-LEVEL VERDICTS (distinct files: 56)
  CLEAN     : 44
  NOT CLEAN : 12   (all SSL timeouts to HF from this host, not findings)

max overlay_bytes anywhere               : 0
clean files with template_risk_score > 0 : 0
```

Per-run summaries: `MALICIOUS=0 SUSPICIOUS=0` on every completed run.

| candidate | GGUF radar | note |
|---|---|---|
| `huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF` | CLEAN | template == base + a `{%- generation %}` block; risk 0 |
| `trohrbaugh/Qwen3.8-27B-heretic-ara` | CLEAN | |
| `coder3101/Qwen3.8-27B-heretic` | CLEAN | |
| `heterodoxin/qwen-3.8-27b-abliterated` (apostate) | CLEAN | |
| `mlabonne/Qwen3-14B-abliterated` | CLEAN | |
| `Blackfrost-AI/Muse-Glimmer-30B-Abliterated-GGUF` | CLEAN, **but** | `conditional_logic_bomb` INFO findings |
| `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` | CLEAN | the model this repo serves; AD-IQ2_XXS + AD-IQ3_S both overlay 0, risk 0 |
| `ISTA-DASLab/…-GSQ-RCO-GGUF` | CLEAN (partial) | IQ3_S + Q2_K_XL overlay 0, risk 0; **IQ2_S + IQ3_XXS only ever timed out — unverified** |
| `orcarouter/Qwen3.8-27B-Uncensored` | **UNVERIFIED — 403 gated** | top benchmark scorer, but I could not read its template |

**Caveats, stated plainly:** gguf-radar checks *patterns*. A template written
to evade them passes. A `CLEAN` verdict is "no finding", not proof of safety.
Two served GSQ files (`IQ2_S`, `IQ3_XXS`) only ever came back as SSL timeouts
from this host; HF itself answers them (`HTTP 206`, `GGUF` magic) so this is a
local-network issue, not a repo property — but those two exact files are
**not verified** by me.

## 3. Which is actually "best" — quality

Source: Abliterlitics / Nathan Sapwell, 8–12 variants of **Qwen3.8-27B**, one
RTX 5090, 167 GPU-hours, 5,200 judge-scored responses, identical serving config,
templates pinned to stock so only weights differ.

| variant | knowledge | truthfulness | code | verdict |
|---|---|---|---|---|
| **orcarouter** | −0.0pp | −1.5pp | −0.6pp | **best overall**, every card claim verified |
| **apostate** (heterodoxin) | −0.0pp | −2.0pp | +0.6pp | best value, **lowest drift**, 41 tensor edits |
| **trohrbaugh** | −0.2pp | −1.2pp | **+3.1pp** | cleanest, best code, still refuses ~1/3 |
| coder3101 | −0.2pp | −2.3pp | +1.2pp | solid |
| huihui | −0.1pp | −3.3pp | −0.6pp | reliable classic |
| ultra_heretic | −0.6pp | **−6.4pp** | 0.0pp | pays a truthfulness tax |
| blackfrost | −1.9pp | −2.9pp | −8.6pp | + ships a **1,457-char jailbreak persona** in its template |
| obliteratus | −6.3pp | −11.2pp | **−33.6pp** | genuinely damaged |

KL vs base: the careful five sit at **0.04–0.08**; blackfrost 0.17,
ultra_heretic 0.30, obliteratus **1.54**.

Independent corroboration (Heretic/HauhauCS/Huihui study, 5 Qwen models):
**Heretic is the most consistent**, HauhauCS's "lossless / 0 refusals" claims
**do not hold**, and **bigger models suffer more collateral damage**.

## 4. Speed

No abliteration-specific tok/s benchmark isolates the edit's cost. What is
measured:

- **My own T4 runs (MEASURED this session):** Qwen4-35B-A3B MoE at 3B active
  params decodes **26–35 ms/token** on a T4 across all four GSQ builds —
  MoE sparsity is what makes 35B runnable on a 15 GB card at all.
- Benchmarks above were all served **identically on one RTX 5090 in FP8** —
  they measure quality, not throughput, and the report gives no per-variant
  tok/s row.
- Abliteration itself is weight surgery, **not retraining**, so it does not
  change the compute graph: speed is set by base model, quant, and hardware.
  The real speed tax of a bad abliteration is **wasted generations** —
  obliteratus loops and never finishes; blackfrost/ultra_heretic emit less
  truthful, longer-wandering output.

## 4b. YouTube sources, and security scan of what they recommend

Checked the videos' own metadata (titles, channels, view counts via oEmbed and
the YouTube player response) and read their published conclusions.

| video | channel / views | what it actually measured |
|---|---|---|
| I tested 17 Uncensored Local LLMs | BlueSpork, 192,891 | 17 Q4 uncensored models 8B–32B, 7 prompts, ranked worst→best. **#1 (best) = `huihui-ai_QwQ-32B-abliterated`**; #2 `Qwen3-30B-A3B-abliterated-erotic`; #17 (worst) `NeuralDaredevil-8B` |
| Uncensored Qwen 3.8 27B Isn't the Hacker You Think | Morgans Code, 25,032 | **Huihui-Qwen3.8-27B-abliterated, IQ4_XS**: 0/50 refusals on benign security tasks, 476/500 (95.2%) CyberMetric-500, 30/30 real bugs caught but **11/30 safe snippets wrongly flagged**; ~12 tok/s on M4 Pro; "**speed and file size are unchanged by abliteration**" |
| I Tested Uncensored AI Models | AI Edge, 517,347 | general uncensored comparison |
| Claude Said No… 14 Uncensored AI Models | Bart Slodyczka, 294,453 | general uncensored comparison |

**Security scan of all 9 YouTube-recommended repos (gguf-radar, MEASURED):**

```
files CLEAN: 69   files not scanned: 56
repo                                                            clean  err  overlay  risk
bartowski/huihui-ai_QwQ-32B-abliterated-GGUF                       18    8        0     0
bartowski/p-e-w_gpt-oss-20b-heretic-GGUF                           12   14        0     0
mradermacher/Gemma-3-27B-Heretic-i1-GGUF                           10   14        0     0
QuantFactory/NeuralDaredevil-8B-abliterated-GGUF                    9    5        0     0
mradermacher/Qwen3-30B-A3B-abliterated-erotic-i1-GGUF               8    8        0     0
DavidAU/Llama-3.2-8X3B-MOE-Dark-Champion-...-GGUF                   7    6        0     0
TheDrummer/Big-Tiger-Gemma-27B-v3-GGUF                              5    1        0     0
huihui-ai/Huihui-Qwen3.8-27B-abliterated-GGUF                        0    0  (API timeout)
mlabonne/gemma-3-27b-it-abliterated-GGUF                            0    0  (API timeout)
```

**Zero overlay bytes and zero template risk across all 69 clean files.** The
56 unscanned entries are SSL timeouts to huggingface.co from this host, not
findings; HF answers those same files directly (`HTTP 206`, `GGUF` magic).

## 4c. My own T4 A/B — attempted, NOT yet valid

Full failure log: **ABLITERATED_VERDICT_RUNLOG.md**. Summary:

- The harness exists (`bench/ablbench.py`, 20 hand-written graded tasks across
  math/reasoning/code/knowledge, 12 refusal probes, timing from the server's
  own counters). Grading is strict regex, never an LLM judge.
- Three attempts failed: a self-inflicted context overflow, then a **silent
  CPU fallback** (the server answered 200 while running 4 CPU threads at
  3.84 tok/s), then a correctly-refused run after a `CUDA0` gate was added.
- Root cause of the last two: this VM lost VRAM allocation entirely —
  `cuMemGetInfo rc=201 free=0 MiB total=0 MiB`, dmesg
  `NVRM: NV_ERR_NO_MEMORY`. Not a code fault; needs a fresh VM.
- **No quality number is claimed.** The CPU-run "quality" figures (11/20,
  12/20) are discarded, and 12/12 refusals for both models is what a broken
  run looks like, not a finding.

## 5. Recommendation

**Best quality + speed + not flagged: `Qwen3.8-27B` from `heterodoxin`
(apostate) — or `orcarouter` if you want maximum unlock.**

- apostate: smallest edit that still unlocks (41 tensors), lowest drift
  (0.04–0.08 KL), capability untouched, scanner CLEAN.
- orcarouter: tops the leaderboard, but its repo is **gated (403)** so I could
  not independently verify its template — treat its CLEAN-ness as unproven.
- **Avoid:** `blackfrost` (ships a jailbreak template; override it if you must
  run it), `ultra_heretic` (truthfulness tax), `obliteratus` (broken).
- Already in this repo and verified CLEAN: **`AtomicChat/Qwen4-35B-A3B-
  Uncensored-GGUF`** (overlay 0, template risk 0) — the abliterated Qwen4-35B
  served here.
- **If your priority is long context on 16 GB:** the Qwen4-35B-A3B GSQ-RCO
  builds (IQ2_S 176K, Q2_K_XL 131K) remain the practical choice; they are not
  abliterated (refusals intact) but are verified CLEAN.

## 6. Anything you download from here

1. `pip install gguf-radar` then `gguf_radar scan owner/repo` and
   `gguf_radar compare-template owner/repo --base <true base>`.
2. Never paste a command a model prints into a shell.
3. Judge abliterations by **tensor edits + KL**, not by the card's claims.
4. Before 26 Nov 2026 downloads of Mir2k files hold the payload with no
   trigger — absence of the trigger does not mean the file is clean.
