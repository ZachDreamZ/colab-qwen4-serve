"""Prefill tuning: 40K cold prefill at ub=512, 1024, 2048; keep the winner.

Decode is now flat with depth, so prefill dominates a long prompt (611 s for
201K). Prefill runs one QSA pool update per ubatch, so the ubatch size trades
GEMM efficiency against the number of pool-growth steps. Restart is ~90-160 s;
the tunnel survives it because cloudflared proxies the port, not the process.

Falls back to the best working config, then measures 100K on it.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

KEY = os.environ.get("API_KEY", "change-me")  # set API_KEY to the serve key
PORT = 8095
BASE = "http://127.0.0.1:%d" % PORT
AUTH = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
LINE = "Line %d: the quick brown fox jumps over the lazy dog; item %d is counted.\n"

SERVE = r'''#!/usr/bin/env bash
set -euo pipefail
API_KEY=${API_KEY:-change-me}
CTX=${1:-204800}
PORT=${PORT:-8095}
MODEL=/content/ad-iq2xxs.gguf
ALIAS=qwen4-35b-a3b-abliterated
TYPE_K=${TYPE_K:-q8_0}
TYPE_V=${TYPE_V:-q8_0}
UB=${UB:-$(cat /content/ub 2>/dev/null || echo 1024)}
B=${B:-2048}
pkill -x llama-server 2>/dev/null || true
sleep 3
nvidia-smi -lgc 1590,1590 2>/dev/null || true
LD_LIBRARY_PATH=/content/llama:/usr/local/cuda/lib64:/usr/lib64-nvidia \
setsid nohup /content/llama/llama-server \
  -m "$MODEL" --alias "$ALIAS" \
  --host 127.0.0.1 --port "$PORT" --api-key "$API_KEY" \
  --jinja -ngl 99 --lazy-mode on -lm mmap -fa on \
  -ctk "$TYPE_K" -ctv "$TYPE_V" \
  -c "$CTX" -np 1 --kv-unified --no-warmup -t 4 \
  -b "$B" -ub "$UB" \
  --no-mmproj --reasoning off \
  > /content/serve.log 2>&1 < /dev/null &
for _ in $(seq 1 60); do
  sleep 5
  if curl -s -o /dev/null -w '%{http_code}' -m 5 \
       -H "Authorization: Bearer $API_KEY" \
       "http://127.0.0.1:$PORT/v1/models" | grep -q 200; then
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -dc '0-9')
    if [ "${USED:-0}" -lt 8000 ]; then
      echo "FAILED: only ${USED} MiB resident - CPU fallback"
      exit 1
    fi
    echo "READY ctx=$CTX kv=$TYPE_K ub=$UB vram=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
    exit 0
  fi
done
echo "FAILED, log tail:"
tail -20 /content/serve.log
exit 1
'''


def P(*a):
    s = " ".join(str(x) for x in a)
    sys.stdout.write(s.encode("ascii", "replace").decode("ascii") + "\n")
    sys.stdout.flush()


def sh(cmd, t=600):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=t, errors="replace")
        return ((p.stdout or "") + (p.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def code(url, t=12):
    return sh("curl -s -o /dev/null -w '%%{http_code}' -m %d -H 'Authorization: Bearer %s' %s"
              % (t, KEY, url))


def start(ub, b="2048", wait=420):
    open("/content/serve.sh", "w").write(SERVE)
    sh("chmod +x /content/serve.sh")
    t0 = time.time()
    out = sh("cd /content && API_KEY=%s UB=%s B=%s bash /content/serve.sh 204800 2>&1 | tail -3"
             % (KEY, ub, b), wait + 120)
    ok = ("READY" in out) and code(BASE + "/v1/models") == "200"
    vram = sh("nvidia-smi --query-gpu=memory.used --format=csv,noheader")
    P("   ub=%-4s b=%-4s start %3.0fs ok=%-5s vram=%-6s :: %s"
      % (ub, b, time.time() - t0, ok, vram, out.replace("\n", " | ")[:120]))
    return ok


def prefill(prompt, tag, ub):
    samples, stop = [], threading.Event()

    def poll():
        while not stop.is_set():
            o = sh("nvidia-smi --query-gpu=utilization.gpu,clocks.sm,power.draw,"
                   "temperature.gpu --format=csv,noheader,nounits", 15)
            samples.append(o.replace("\n", " "))
            time.sleep(0.5)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    body = {"model": "qwen4-35b-a3b-abliterated",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1, "temperature": 0, "stream": False,
            "cache_prompt": False}
    t0 = time.time()
    try:
        req = urllib.request.Request(BASE + "/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers=AUTH)
        with urllib.request.urlopen(req, timeout=2400) as r:
            j = json.loads(r.read())
        tp = j.get("timings", {})
        up = j.get("usage", {})
        pms = tp.get("prompt_ms") or (time.time() - t0) * 1000
        pps = tp.get("prompt_per_second") or (up.get("prompt_tokens", 0) / (pms / 1000))
    except Exception as e:
        P("   %-10s FAILED %s" % (tag, str(e)[:150]))
        stop.set()
        return None
    stop.set()
    th.join(timeout=5)
    rows = []
    for s in samples:
        f = [x.strip() for x in s.split(",")]
        if len(f) >= 4:
            try:
                rows.append([float(x) for x in f[:4]])
            except ValueError:
                pass
    extra = ""
    if rows:
        m = len(rows)
        extra = (" gpu %.0f%% clk %.0f MHz %.1f W %.0fC"
                 % (sum(q[0] for q in rows) / m, sum(q[1] for q in rows) / m,
                    sum(q[2] for q in rows) / m, sum(q[3] for q in rows) / m))
    P("   %-10s ptok=%-7s %6.1f s %6.1f tok/s  %5.2f s/ubatch%s"
      % (tag, up.get("prompt_tokens"), pms / 1000.0, pps,
         (pms / 1000.0) / max(1, -(-up.get("prompt_tokens", 0) // ub)), extra))
    return pps, up.get("prompt_tokens")


P("== state ==")
P("   local: " + code(BASE + "/v1/models"))
P("   lib bytes: " + sh("stat -c%s /content/llama/libllama.so.1.1.1"))
P("   rows lines: " + (sh("grep -c 'QSA_ROWS' /content/serve.log 2>/dev/null || echo 0")
                        + " :: " + sh("grep 'QSA_ROWS' /content/serve.log 2>/dev/null | tail -2 | tr '\\n' ' '") or "none"))
P("   n_ctx_train: " + sh("grep -m1 -i 'n_ctx_train' /content/serve.log 2>/dev/null | "
                        "tr -s ' ' | tail -c 120"))
P("   tunnel proc: " + (sh("pgrep -x cloudflared") or "none"))

P40 = "".join(LINE % (i, i) for i in range(1, 1501))
P100 = "".join(LINE % (i, i) for i in range(1, 3751))

results = {}
P("\n== 40K, ub=512 (current) ==")
results[512] = prefill(P40, "ub512", 512)
running = 512

for ub in (1024, 2048):
    P("\n== 40K, ub=%d ==" % ub)
    if start(ub):
        results[ub] = prefill(P40, "ub%d" % ub, ub)
        running = ub
    else:
        results[ub] = None
        running = None

usable = {k: v[0] for k, v in results.items() if v}
if not usable:
    P("\n   no config worked -> restoring ub=512")
    start(512)
    P("STATE tune=failed")
    sys.exit(1)
best = max(usable, key=usable.get)
P("\n== winner ub=%d (%.1f tok/s) ==" % (best, usable[best]))
if running != best or code(BASE + "/v1/models") != "200":
    if not (start(best) and code(BASE + "/v1/models") == "200"):
        P("   winner failed to restart -> back to 512")
        start(512)
        best = 512
# persist the winner so serve.sh restarts (watchdog/healer) keep it
open("/content/ub", "w").write("%d\n" % best)
open("/content/serve.sh", "w").write(SERVE)
sh("chmod +x /content/serve.sh")
P("   /content/ub now %d (restart templates read it)" % best)

P("\n== 100K on the winner ==")
if code(BASE + "/v1/models") != "200":
    start(best)
prefill(P100, "100K", best)

url = ""
try:
    url = open("/content/tunnel.url").read().strip()
except OSError:
    m = __import__("re").findall(r"https://[a-z0-9-]+\.trycloudflare\.com",
                                 sh("cat /content/tunnel.log 2>/dev/null") or "")
    url = m[-1] if m else ""
P("\n   tunnel: " + (url or "none") + " -> " + (code(url + "/v1/models", 20) if url else "none"))
P("\nSTATE best_ub=%s p512=%s p1024=%s p2048=%s"
  % (best,
     "%.1f" % results[512][0] if results.get(512) else "na",
     "%.1f" % results[1024][0] if results.get(1024) else "na",
     "%.1f" % results[2048][0] if results.get(2048) else "na"))
