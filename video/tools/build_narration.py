"""Build the per-paragraph narration clips and exact scene timing data."""
import asyncio
import json
import os
import subprocess

import edge_tts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
PUBLIC = os.path.join(ROOT, "public")
os.makedirs(ASSETS, exist_ok=True)
os.makedirs(PUBLIC, exist_ok=True)

PARAGRAPHS = [
    "A thirty-five-billion-parameter mixture-of-experts model, a 200,000-token context window, and a free T4 GPU with sixteen gigabytes of memory. That is the constraint this project was built around.",
    "The first surprise was not the model. It was the runtime. Colab ships CUDA thirteen, while the prebuilt llama.cpp binary expects CUDA twelve point eight. The CUDA backend fails to load silently, the server still answers with HTTP two hundred, and the model runs on the CPU at one point two tokens per second.",
    "The fix was installing the exact matching runtime, then verifying GPU residency with nvidia-smi after every start instead of trusting the health endpoint.",
    "The weights had to be quantized. At bf16 the model is roughly seventy gigabytes. The chosen build is IQ2_XXS, about two and a quarter gigabytes read per decoded token. Quantization was not needed for the cache: q8 zero KV fits the full 200K window in about two and a half gigabytes, while f16 KV needs over five and only fits to 150K on the card.",
    "Then came the real result. At long context, decode slowed from thirty-five milliseconds per token to nearly a hundred. The assumption was that the KV cache was being streamed. It was not. Halving the KV precision changed nothing at all.",
    "The model uses sparse QSA attention: at most two thousand pooled cells are ever attended. The cost was a dense mask that forced flash attention to scan every key in the cache, even after selection had already picked the winners.",
    "The patch hands flash attention the compact selected-cell list instead of the full cache. Prefill is untouched and short prompts keep the original path. At 201,000 prompt tokens, decode fell from ninety-nine point eight milliseconds to roughly thirty-three: a two point nine times speedup, with the depth curve flat from 8K to 200K.",
    "Quality was not assumed. Eight of eight exact-answer checks passed, and a needle hidden at 194,000 tokens was retrieved correctly. The patched build was measured against stock at every depth and was never slower.",
    "Other levers were tested and rejected with numbers. Native MTP speculation ran at zero point nine four times baseline and changed the answer on one prompt in six. DFlash2 ran at zero point six three times and was not bit-exact. Lower top-k was a predicted null. Batching is worth two times aggregate throughput, but concurrent streams cannot share a 200K window on this card.",
    "A second quantized build, the GSQ-RCO IQ2_S, was served through its own cookbook with a BF16 n-gram table. It fits 176K tokens at q8 zero, retrieves a needle at 170,000, and decodes at thirty-four point seven milliseconds. Full 200K does not fit that build, and q4 zero KV fits but doubles deep decode latency.",
    "The EXL3 path was the hardest. Upstream ExLlamaV3 handles the architecture and emulates the required matrix instruction on Turing. Kernels for the hyperconnection mixer, expert projections and normalization were verified bit-correct against reference decoders, yet generation produced garbage.",
    "Unit tests then isolated two complementary ShortConv kernel faults: the token-major Triton path is wrong beyond one token, and the channel-major CUDA path returns wrong output at exactly one token. A seqlen-based routing fix is staged and awaiting final end-to-end confirmation.",
    "Everything measured is published in the repository, including the patch, the stage scripts, the kernel tests and a cached JIT bundle so a fresh Colab session does not spend an hour recompiling. The endpoint is intentionally described by its session, not by its key or address.",
]

VOICE = "en-US-ChristopherNeural"


async def make_clips():
    for i, text in enumerate(PARAGRAPHS):
        path = os.path.join(ASSETS, "p%02d.mp3" % i)
        await edge_tts.Communicate(text, VOICE).save(path)
    print("generated", len(PARAGRAPHS), "clips")


def build_timeline():
    ffprobe = os.environ.get("FFPROBE", "ffprobe")
    ffmpeg = os.environ.get("FFMPEG", "ffmpeg")
    cursor = 0.0
    scenes = []
    lines = []
    for i, text in enumerate(PARAGRAPHS):
        clip = os.path.join(ASSETS, "p%02d.mp3" % i)
        out = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", clip],
            capture_output=True, text=True, check=True)
        dur = float(out.stdout.strip())
        scenes.append({"index": i, "text": text, "start": round(cursor, 3),
                       "end": round(cursor + dur, 3), "duration": round(dur, 3)})
        lines.append("file '%s'" % clip.replace("\\", "/"))
        cursor += dur

    concat = os.path.join(ASSETS, "concat.txt")
    with open(concat, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    subprocess.run([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0",
                    "-i", concat, "-c:a", "aac", "-b:a", "192k",
                    os.path.join(PUBLIC, "narration.m4a")], check=True)

    timings = {"fps": 30, "durationSeconds": round(cursor, 3),
               "audio": "narration.m4a", "scenes": scenes}
    for name in ("timings.json", os.path.join("src", "timings.json")):
        with open(os.path.join(ROOT, name), "w", encoding="utf-8") as fh:
            json.dump(timings, fh, indent=2)
    print("duration", round(cursor, 3), "s;", len(scenes), "scenes")


if __name__ == "__main__":
    asyncio.run(make_clips())
    build_timeline()
