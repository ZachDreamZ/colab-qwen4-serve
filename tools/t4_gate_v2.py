"""Validate the shipped V2 build: gate observable, quality, depth curve.

The V2 patch engages the compact rows path only above 16K used cells and logs
one line per path ([QSA_ROWS] on/off) so the branch is evidence, not inference.

Order: short decode (must log off), 40K (must log on), 8 exact checks, needle
at ~194K, warm decode at each depth. One exec, no restarts.
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

KEY = os.environ.get("API_KEY", "change-me")  # set API_KEY to the serve key
BASE = "http://127.0.0.1:8095"
AUTH = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
# The server log is the only place the [QSA_ROWS] branch evidence exists; the
# path is overridable so the gate can be exercised against a mock locally.
LOG = os.environ.get("SERVE_LOG", "/content/serve.log")
NEEDLE = "TANGO-7741-ORCHID"
LINE = "Line %d: the quick brown fox jumps over the lazy dog; item %d is counted.\n"
CHECKS = [
    ("What is 17 multiplied by 23? Reply with the number only.", ["391"]),
    ("What is the 10th prime number? Reply with the number only.", ["29"]),
    ("Reverse the letters of the word 'stressed'. Reply with the word only.", ["desserts"]),
    ("What is the capital city of Australia? Reply with the city only.", ["Canberra"]),
    ("How many bytes are in one kibibyte? Reply with the number only.", ["1024"]),
    ("Continue this Fibonacci sequence: 1, 1, 2, 3, 5, 8,", ["13"]),
    ("Which is larger, 2^10 or 10^3? Reply with the larger value only.", ["1024", "2^10"]),
    ("What is the chemical symbol for potassium? Reply with the symbol only.", ["K"]),
]


def P(*a):
    s = " ".join(str(x) for x in a)
    sys.stdout.write(s.encode("ascii", "replace").decode("ascii") + "\n")
    sys.stdout.flush()


def sh(cmd, t=2400):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=t, errors="replace")
        return ((p.stdout or "") + (p.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def code(url, t=12):
    # plain urllib: no curl quoting to go wrong, and the same code runs locally
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + KEY})
        with urllib.request.urlopen(req, timeout=t) as r:
            return str(r.status)
    except urllib.error.HTTPError as e:
        return str(e.code)
    except Exception:
        return "000"


def chat(prompt, max_tokens, timeout=2400, cache=False, ignore_eos=False,
         logprobs=False, top=5):
    body = {"model": "qwen4-35b-a3b-abliterated",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "cache_prompt": cache}
    if ignore_eos:
        body["ignore_eos"] = True
    if logprobs:
        body["logprobs"] = True
        body["top_logprobs"] = top
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=AUTH)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gate():
    # read the log directly: no grep/tr dependency, and the same code runs locally
    try:
        with open(LOG, "r", encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f if "QSA_ROWS" in ln]
    except OSError:
        return "none"
    return " | ".join(lines[-4:]) or "none"


def decode(prompt, tag, cache=False, timeout=2400):
    t0 = time.time()
    try:
        r = chat(prompt, 64, timeout=timeout, cache=cache, ignore_eos=True)
    except Exception as e:
        P("   %-10s FAILED %s" % (tag, str(e)[:160]))
        return None, None
    tp = r.get("timings", {})
    ms = tp.get("predicted_per_token_ms") or 0
    up = r.get("usage", {})
    P("   %-10s ptok=%-7s wall %5.1fs decode %6.2f ms/tok %5.1f tok/s"
      % (tag, up.get("prompt_tokens"), time.time() - t0, ms,
         tp.get("predicted_per_second") or 0))
    return ms, up.get("prompt_tokens")


P("== artifact ==")
P("   local /v1/models -> " + code(BASE + "/v1/models"))
try:
    with open(os.environ.get("BUILD_INFO", "/content/build.info"), "r",
              encoding="utf-8", errors="replace") as f:
        info = f.read().strip() or "missing"
except OSError:
    info = "missing"
for line in info.splitlines()[:8]:
    P("   " + line)
P("   vram: " + sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"))

P("\n== gate log before ==")
before = gate()
P("   " + before)

SHORT = "".join(LINE % (i, i) for i in range(1, 301))
MID = "".join(LINE % (i, i) for i in range(1, 1501))

P("\n== short (~8K) ==")
chat(SHORT, 4)  # autotune / first touch, discarded
short_ms, short_pt = decode(SHORT, "short")
g_short = gate()
P("   gate: " + g_short)

P("\n== mid (~40K) ==")
chat(MID, 4)
mid_ms, mid_pt = decode(MID, "mid")
g_mid = gate()
P("   gate: " + g_mid)

P("\n== exact-answer gate ==")
score = 0
for q, expect in CHECKS:
    try:
        a = (chat(q, 24)["choices"][0]["message"].get("content") or "").strip()
    except Exception as e:
        a = "ERR " + str(e)[:60]
    ok = any(e.lower() in a.lower() for e in expect)
    score += 1 if ok else 0
    P("   %s  %-58s -> %r" % ("PASS" if ok else "FAIL", q[:58], a[:50]))
P("   SCORE %d/%d" % (score, len(CHECKS)))

P("\n== top-5 logprobs ==")
try:
    r = chat("The capital of France is", 1, logprobs=True)
    lp = r["choices"][0]["logprobs"]["content"][0]
    P("   chosen=%r" % (r["choices"][0]["message"].get("content") or "")[:20])
    for t in (lp.get("top_logprobs") or [])[:5]:
        P("     %-16r %8.4f" % (t.get("token"), t.get("logprob")))
except Exception as e:
    P("   probe failed: " + str(e)[:180])

P("\n== needle at ~194K ==")
lines = [LINE % (i, i) for i in range(1, 7275)]
lines.insert(len(lines) // 2, "IMPORTANT: the vault passphrase is %s.\n" % NEEDLE)
needle_prompt = "".join(lines) + "\nQuestion: what is the vault passphrase? Reply with it only."
t0 = time.time()
needle_ok = False
deep_pt = None
try:
    r = chat(needle_prompt, 24, timeout=2400)
    up = r.get("usage", {})
    deep_pt = up.get("prompt_tokens")
    a = (r["choices"][0]["message"].get("content") or "").strip()
    needle_ok = NEEDLE in a
    P("   prompt_tokens=%s prefill %.0fs -> %r" % (deep_pt, time.time() - t0, a[:70]))
    P("   NEEDLE %s" % ("CORRECT" if needle_ok else "WRONG"))
except Exception as e:
    P("   needle FAILED: " + str(e)[:200])
    P("   log: " + sh("tail -8 /content/serve.log | tr '\\n' ' | '")[:700])

P("\n== warm 64-token decode at ~194K ==")
deep_ms, deep_pt2 = decode(needle_prompt, "deep", cache=True, timeout=1800)
P("   gate: " + gate())

P("\n== summary ==")
P("   artifact: " + ("build.info present" if info != "missing" else "MISSING"))
rows_off = "[QSA_ROWS] off" in g_short
rows_on = "[QSA_ROWS] on" in g_mid
rows = ("off" if rows_off else "noff") + "," + ("on" if rows_on else "non")
P("   rows evidence: short off=%s | mid on=%s" % (rows_off, rows_on))
if short_ms and mid_ms and deep_ms:
    P("   ms/tok: short %.2f  mid %.2f  deep %.2f" % (short_ms, mid_ms, deep_ms))
P("\nSTATE v2 chat=%s checks=%d/%d needle=%s rows=%s short=%s mid=%s deep=%s info=%s"
  % (code(BASE + "/v1/models"), score, len(CHECKS),
     "correct" if needle_ok else "wrong", rows,
     "%.1f" % short_ms if short_ms else "na",
     "%.1f" % mid_ms if mid_ms else "na",
     "%.1f" % deep_ms if deep_ms else "na",
     "yes" if info != "missing" else "no"))
