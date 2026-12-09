"""Quality + speed gate for the GSQ-RCO IQ3_XXS serve on the T4."""
import json
import os
import subprocess
import sys
import time
import urllib.request

KEY = os.environ.get("API_KEY", "change-me")
BASE = "http://127.0.0.1:8095"
MODEL = os.environ.get("MODEL_ALIAS", "qwen4-35b-a3b-gsq-iq3xxs")
AUTH = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
CHECKS = [
    ("What is 17 multiplied by 23? Reply with the number only.", ["391"]),
    ("What is the 10th prime number? Reply with the number only.", ["29"]),
    ("Reverse the letters of the word 'stressed'. Reply with the word only.", ["desserts"]),
    ("What is the capital city of Australia? Reply with the city only.", ["Canberra"]),
    ("How many bytes are in one kibibyte? Reply with the number only.", ["1024"]),
    ("Continue this Fibonacci sequence: 1, 1, 2, 3, 5, 8, Reply with the number only.", ["13"]),
    ("Which is larger, 2^10 or 10^3? Reply with the larger value only.", ["1024", "2^10"]),
    ("What is the chemical symbol for potassium? Reply with the symbol only.", ["K"]),
]
LINE = "Line %d: the quick brown fox jumps over the lazy dog; item %d is counted.\n"


def P(*a):
    print(" ".join(str(x) for x in a), flush=True)


def chat(prompt, max_tokens, timeout=1800, cache=False):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "cache_prompt": cache}
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=AUTH)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


P("STATE vram", subprocess.run(
    ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
    capture_output=True, text=True).stdout.strip())

score = 0
for q, want in CHECKS:
    try:
        r = chat(q, 32)
        text = r["choices"][0]["message"]["content"].strip()
        ok = any(w.lower() in text.lower() for w in want)
        score += int(ok)
        P("STATE check ok=%d want=%s got=%s" % (ok, want, text[:60]))
    except Exception as e:
        P("STATE check ok=0 error=%s" % str(e)[:100])
P("STATE checks=%d/%d" % (score, len(CHECKS)))

SHORT = "".join(LINE % (i, i) for i in range(1, 301))
MID = "".join(LINE % (i, i) for i in range(1, 1501))
for tag, prompt in (("short", SHORT), ("mid", MID)):
    try:
        chat(prompt, 4)
        r = chat(prompt, 64, cache=True)
        t = r.get("timings", {})
        P("STATE decode tag=%s ptok=%s ms=%.2f tok_s=%.2f" % (
            tag, r.get("usage", {}).get("prompt_tokens"),
            t.get("predicted_per_token_ms") or 0, t.get("predicted_per_second") or 0))
    except Exception as e:
        P("STATE decode tag=%s error=%s" % (tag, str(e)[:120]))
P("STATE gate done")
