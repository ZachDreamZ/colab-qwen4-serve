"""Where does the V2 gate pay off? Patched vs stock decode at 8K / 20K / 40K.

V1 (ungated) measured 34.10 / 32.21 / 33.75 ms/token at 8K / 40K / 201K, so the
rows path is a flat ~33 ms. Stock scales instead: 23.1 ms at zero context with a
0.380 ms/1K slope, which crosses 33 ms near 26K. V2 gates the rows path above
16K cells, so the 16K-26K band may be running the slower path, and the claim
that V2 "restores short-context speed" has never been measured on a real T4.

This runs the same three depths on both builds, swapping libllama between arms
with the stock copy the stage saved. The stock arm is the control: if patched is
slower at 8K, the gate is not off; if patched is slower at 20K, the threshold is
too low and the crossover is above 20K.

Restarts: 2 (patched -> stock -> patched). The 200K server is restored at the end
even when an arm fails.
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
LIB = os.environ.get("CROSS_LIB", "/content/llama/libllama.so.1.1.1")
PATCHED = os.environ.get("CROSS_PATCHED", "/content/libllama.so.1.1.1.patched")
STOCK = os.environ.get("CROSS_STOCK", "/content/libllama.so.1.1.1.stock")
# the mock test sets this: the arm swap is the only part that needs a real VM
NO_RESTART = os.environ.get("CROSS_NO_RESTART") == "1"
LINE = "Line %d: the quick brown fox jumps over the lazy dog; item %d is counted.\n"
DEPTHS = [(40, "1k"), (380, "8k"), (950, "20k"), (1900, "40k")]


def P(*a):
    s = " ".join(str(x) for x in a)
    sys.stdout.write(s.encode("ascii", "replace").decode("ascii") + "\n")
    sys.stdout.flush()


def sh(cmd, t=900):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=t, errors="replace")
        return ((p.stdout or "") + (p.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def code(url, t=10):
    # urllib, not curl: no shell quoting to go wrong, and the same code runs locally
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + KEY})
        with urllib.request.urlopen(req, timeout=t) as r:
            return str(r.status)
    except urllib.error.HTTPError as e:
        return str(e.code)
    except Exception:
        return "000"


def chat(prompt, max_tokens, timeout=2400, ignore_eos=True):
    body = {"model": "qwen4-35b-a3b-abliterated",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "cache_prompt": False}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=AUTH)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def restart(wait=480):
    if NO_RESTART:
        return code(BASE + "/v1/models") == "200"
    # the old process must not keep a mapping of a file we are about to replace
    sh("pkill -x llama-server 2>/dev/null || true", 60)
    time.sleep(3)
    t0 = time.time()
    out = sh("cd /content && API_KEY=%s bash /content/serve.sh 204800 2>&1 | tail -2" % KEY,
             wait + 60)
    ok = "READY" in out and code(BASE + "/v1/models") == "200"
    P("   restart %3.0fs ok=%-5s %s" % (time.time() - t0, ok, out.replace("\n", " | ")[:110]))
    return ok


def decode(prompt, tag):
    t0 = time.time()
    try:
        r = chat(prompt, 64)
    except Exception as e:
        P("   %-10s FAILED %s" % (tag, str(e)[:120]))
        return None
    tp = r.get("timings", {})
    ms = tp.get("predicted_per_token_ms") or 0
    pm = (tp.get("prompt_ms") or 0) / 1000.0
    P("   %-10s ptok=%-7s prefill %5.1fs  decode %6.2f ms/tok  %5.1f tok/s"
      % (tag, (r.get("usage") or {}).get("prompt_tokens"), pm, ms,
         tp.get("predicted_per_second") or 0))
    return ms


def arm(name):
    out = {}
    # first decode after a restart pays CUDA autotune; discard it, and use a
    # prompt unlike the measured ones so it does not pre-warm their pages
    decode("Say hello.", name + "-warm")
    for n, tag in DEPTHS:
        out[tag] = decode("".join(LINE % (i, i) for i in range(1, n + 1)),
                          name + "-" + tag)
    return out


P("== state ==")
P("   local: " + code(BASE + "/v1/models"))
P("   lib: " + sh("stat -c%s " + LIB))
P("   stock backup: " + sh("stat -c%s " + STOCK + " 2>/dev/null || echo missing"))
P("   ub: " + sh("cat /content/ub 2>/dev/null || echo 1024"))

if not os.path.exists(STOCK):
    P("   stock backup missing: nothing to compare against")
    P("\nSTATE cross=no-stock-backup")
    sys.exit(0)

P("\n== patched arm ==")
sh("cp -f " + LIB + " " + PATCHED)
if not restart():
    P("   patched arm did not start; leaving the VM as it was")
    P("\nSTATE cross=patched-arm-failed")
    sys.exit(0)
pat = arm("patched")

P("\n== stock arm ==")
sh("cp -f " + STOCK + " " + LIB)
if not restart():
    P("   stock arm did not start -> restoring patched")
    sh("cp -f " + PATCHED + " " + LIB)
    ok = restart()
    P("\nSTATE cross=stock-arm-failed restore=%s" % ok)
    sys.exit(0)
sto = arm("stock")

P("\n== restore patched ==")
sh("cp -f " + PATCHED + " " + LIB)
ok = restart()

P("\n== patched vs stock (ms/token, lower is better) ==")
for n, tag in DEPTHS:
    a, b = pat.get(tag), sto.get(tag)
    if a and b:
        P("   %-4s patched %6.2f  stock %6.2f  %+6.1f%%"
          % (tag, a, b, (a - b) / b * 100.0))
    else:
        P("   %-4s patched %s stock %s" % (tag, a, b))

# crossover: patched is flat, stock grows; the band where the gate costs time is
# the one where patched > stock
worse = [tag for n, tag in DEPTHS
         if pat.get(tag) and sto.get(tag) and pat[tag] > sto[tag] * 1.02]
verdict = "gate-too-low" if "20k" in worse else ("flat" if not worse else "check-8k")


def fmt(v):
    return "%.2f" % v if v else "na"


P("\n   slower than stock at: " + (", ".join(worse) or "none") + " (" + verdict + ")")
P("\nSTATE cross p1k=%s s1k=%s p8k=%s s8k=%s p20k=%s s20k=%s p40k=%s s40k=%s slower=%s restore=%s"
  % (fmt(pat.get("1k")), fmt(sto.get("1k")), fmt(pat.get("8k")), fmt(sto.get("8k")),
     fmt(pat.get("20k")), fmt(sto.get("20k")),
     fmt(pat.get("40k")), fmt(sto.get("40k")), ",".join(worse) or "none", ok))
