"""Stage GSQ-RCO IQ3_S (3.50 bpw, 15.11 GB on-GPU) on the T4 and ship the kv_rows decode patch in one exec.

GSQ-RCO GGUF (ISTA-DASLab) is a split GGUF: file 1 is the model, file 2 is
the n-gram table (same for every build). We download the BF16 table (the
measured configuration) unless free disk is tight, then link it in under
the 00002 name llama.cpp expects.

The patch file is uploaded by the caller to /content/t4_patch_rows.py.
"""
import os
import re
import subprocess
import sys
import time

MODEL = "/content/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
EXPECT = 16613949728
NGRAM_DST = "/content/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
NGRAM_BF16_URL = ("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/"
                  "ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
NGRAM_BF16_EXPECT = 40960917696
NGRAM_Q8_URL = ("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/"
                "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")
NGRAM_Q8_EXPECT = 21760487616
MODEL_URL = ("https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/"
             "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf")
KEY = os.environ.get("API_KEY", "change-me")  # set API_KEY to the serve key
PORT = 8095
ENV = "LD_LIBRARY_PATH=/content/llama:/usr/local/cuda/lib64:/usr/lib64-nvidia"
BASE = "https://github.com/ggml-org/llama.cpp/releases/download/b13002"
TAG = "b13002"
SRC = "/content/llama.cpp-" + TAG
PATCH = "/content/t4_patch_rows.py"
DST = "/content/llama/libllama.so.1.1.1"
SRC_LIB = SRC + "/build-host/bin/libllama.so.1.1.1"
BAK = "/content/libllama.so.1.1.1.stock"

SERVE = r'''#!/usr/bin/env bash
set -euo pipefail
API_KEY=${API_KEY:-change-me}
CTX=${1:-16384}
PORT=${PORT:-8095}
MODEL=/content/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
ALIAS=qwen4-35b-a3b-gsq-iq3s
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
    echo "READY ctx=$CTX kv=$TYPE_K vram=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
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


def sh(cmd, t=1800):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=t, errors="replace")
        return ((p.stdout or "") + (p.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return -1


def code(url, t=12):
    return sh("curl -s -o /dev/null -w '%%{http_code}' -m %d -H 'Authorization: Bearer %s' %s"
              % (t, KEY, url))


def free_gb():
    out = sh("df -BG /content | tail -1 | awk '{print $4}'").rstrip("G")
    try:
        return int(out)
    except ValueError:
        return 0


P("== device ==")
P("   " + sh("nvidia-smi --query-gpu=name,memory.used,memory.total,power.limit --format=csv,noheader"))
P("   " + sh("nproc") + " cpus | " + sh("free -g | awk 'NR==2{print $2\" GB ram\"}'"))
P("   disk free: %d GB" % free_gb())
P("   clock: " + sh("nvidia-smi -lgc 1590,1590 >/dev/null 2>&1; "
                     "nvidia-smi --query-gpu=clocks.sm --format=csv,noheader"))

P("\n== llama.cpp b13002 prebuilt + cuda 12.8 runtime ==")
if not os.access("/content/llama/llama-server", os.X_OK):
    P("   " + sh("curl -sL --retry 5 -o /tmp/lb.tar.gz '" + BASE +
                  "/llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz' && ls -l /tmp/lb.tar.gz", 1800))
    sh("mkdir -p /content/llama")
    P("   untar " + sh("tar -xzf /tmp/lb.tar.gz -C /content/llama --strip-components=1 && echo ok", 900))
    sh("chmod +x /content/llama/llama-server")
if not os.path.exists("/content/llama/libcudart.so.12"):
    P("   " + sh("curl -sL --retry 5 -o /tmp/lc.tar.gz '" + BASE +
                  "/cudart-llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz' && stat -c%s /tmp/lc.tar.gz", 1800))
    P("   untar " + sh("tar -xzf /tmp/lc.tar.gz -C /content/llama --strip-components=1 && echo ok", 900))
if not os.path.exists("/content/llama/libcudart.so.12"):
    P("   ABORT: libcudart.so.12 missing -> CUDA would silently fall back to CPU")
    sys.exit(1)
P("   version: " + sh("/content/llama/llama-server --version 2>&1 | head -2").replace("\n", " | ")[:170])

P("\n== model file 1 (IQ3_S) ==")
sz = size(MODEL)
if sz != EXPECT:
    t0 = time.time()
    P("   have %d -> fresh download" % sz)
    sh("rm -f " + MODEL + " " + MODEL + ".part")
    sh("curl -sL --retry 8 -o " + MODEL + " '" + MODEL_URL + "'", 2400)
    sz = size(MODEL)
    P("   done %.0fs size=%d" % (time.time() - t0, sz))
else:
    P("   exact %d bytes" % sz)
if sz != EXPECT:
    P("   ABORT: model %d != %d" % (sz, EXPECT))
    sys.exit(1)

P("\n== n-gram table (file 2) ==")
if free_gb() >= 75:
    n_url, n_expect, n_name = NGRAM_BF16_URL, NGRAM_BF16_EXPECT, "BF16"
else:
    n_url, n_expect, n_name = NGRAM_Q8_URL, NGRAM_Q8_EXPECT, "Q8_0"
P("   table=%s expect=%d free=%dGB" % (n_name, n_expect, free_gb()))
sz = size(NGRAM_DST)
if sz != n_expect:
    t0 = time.time()
    P("   have %d -> download" % sz)
    sh("curl -sL -C - --retry 8 -o " + NGRAM_DST + " '" + n_url + "'", 3600)
    sz = size(NGRAM_DST)
    P("   done %.0fs size=%d" % (time.time() - t0, sz))
else:
    P("   exact %d bytes" % sz)
if sz != n_expect:
    P("   ABORT: ngram %d != %d" % (sz, n_expect))
    sys.exit(1)

P("\n== cloudflared ==")
if not os.access("/content/cloudflared", os.X_OK):
    P("   " + sh("curl -sL --retry 5 -o /content/cloudflared "
                 "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
                 "&& chmod +x /content/cloudflared && echo ok", 900))

P("\n== source ==")
if not os.path.isdir(SRC + "/src"):
    P("   fetch: " + sh("cd /content && curl -sL -o ll.tar.gz "
                         "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/" + TAG +
                         " && tar xzf ll.tar.gz && rm -f ll.tar.gz && ls -d llama.cpp-*", 900))
if not os.path.isdir(SRC + "/src"):
    P("   ABORT: source tree missing")
    sys.exit(1)
P("   tree ok")

if not os.path.exists(SRC + "/build-host/CMakeCache.txt"):
    cfg = sh("cd %s && cmake -B build-host -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF "
             "-DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF "
             "-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF 2>&1 | tail -3" % SRC, 900)
    for line in cfg.splitlines():
        P("   " + line)

P("\n== patch + host build (libllama only) ==")
if not os.path.exists(PATCH):
    P("   ABORT: %s not uploaded" % PATCH)
    sys.exit(1)
t0 = time.time()
p = subprocess.run("python3 " + PATCH, shell=True, capture_output=True, text=True,
                   timeout=2700, errors="replace")
out = ((p.stdout or "") + (p.stderr or "")).strip()
for line in out.splitlines():
    P("   " + line)
P("   patch+make %.0fs rc=%d" % (time.time() - t0, p.returncode))
if p.returncode != 0 or not os.path.exists(SRC_LIB):
    P("   ABORT: patched libllama missing")
    sys.exit(1)

P("\n== install patched libllama ==")
if not os.path.exists(BAK):
    P("   " + sh("cp -a %s %s && echo stock-saved" % (DST, BAK)))
P("   " + sh("cp -f %s %s && ls -l %s | awk '{print $5}'" % (SRC_LIB, DST, DST)))
open("/content/build.info", "w").write(sh(
    "date -u; echo patched; stat -c '%%s %%n' %s; sha256sum %s; echo stock; "
    "stat -c '%%s %%n' %s; sha256sum %s; echo tag; grep -c QSA_COMPACT_ROWS %s"
    % (DST, DST, BAK, BAK, SRC + "/src/models/qwen4exp.cpp")))
P("   build.info: " + open("/content/build.info").read().replace("\n", " | ")[:220])
open("/content/serve.sh", "w").write(SERVE)
sh("chmod +x /content/serve.sh")

P("\n== server ==")
# 204800 at the default q8_0/ub1024 cannot load with 15.11 GB of weights on a
# 15.36 GB card; it only spent window time before OOM. Serve the tightest
# realistic point instead so the patch sanity check below still runs against
# a live server, and let the pipeline own the upward sweep.
P("   " + sh("cd /content && API_KEY=%s UB=128 TYPE_K=q4_0 TYPE_V=q4_0 bash /content/serve.sh 16384 2>&1 | tail -3" % KEY, 600))
P("   vram: " + sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader"))

P("\n== chat sanity through the patched server ==")
try:
    import json
    import urllib.request
    body = json.dumps({"model": "qwen4-35b-a3b-gsq-rco",
                       "messages": [{"role": "user", "content": "What is the capital of France? Reply with the city name only."}],
                       "max_tokens": 16, "temperature": 0.0, "stream": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=body,
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        j = json.loads(r.read())
    P("   reply=%r" % (j["choices"][0]["message"]["content"].strip()[:60]))
except Exception as e:
    P("   chat FAILED: " + str(e)[:200])
    P("   log: " + sh("tail -10 /content/serve.log | tr '\\n' ' | '")[:700])
P("   gate log: " + (sh("grep -m2 'QSA_ROWS' /content/serve.log | tr '\\n' ' | '") or "none"))

P("\n== tunnel ==")
sh("pkill -x cloudflared 2>/dev/null; sleep 1")
sh("rm -f /content/tunnel.log")


def tunnel(extra):
    sh("nohup /content/cloudflared tunnel --url http://127.0.0.1:%d --no-autoupdate %s "
       "> /content/tunnel.log 2>&1 & echo go" % (PORT, extra))
    url = ""
    for _ in range(50):
        time.sleep(2)
        m = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", sh("cat /content/tunnel.log") or "")
        if m:
            url = m[-1]
            break
    return url


url = tunnel("")
P("   url=" + (url or "NONE"))
if not url:
    P("   log: " + sh("grep -i -E 'error|fail|warn' /content/tunnel.log | tail -4 | tr '\\n' ' | '")[:500])
ok = False
if url:
    for _ in range(40):
        c = code(url + "/v1/models", 25)
        if c == "200":
            ok = True
            break
        time.sleep(6)
    P("   probe -> " + c)
if url and not ok:
    P("   retry with --protocol http2")
    sh("pkill -x cloudflared 2>/dev/null; sleep 2")
    sh("rm -f /content/tunnel.log")
    url = tunnel("--protocol http2")
    P("   url=" + (url or "NONE"))
    if url:
        for _ in range(20):
            c = code(url + "/v1/models", 25)
            if c == "200":
                ok = True
                break
            time.sleep(5)
        P("   probe -> " + c)
if url:
    open("/content/tunnel.url", "w").write(url + "\n")
P("   tunnel ok=%s" % ok)

P("\nSTATE serve=%s tunnel=%s url=%s vram=%s"
  % ("200" if code("http://127.0.0.1:%d/v1/models" % PORT) == "200" else "down",
     "200" if ok else "fail", url or "none",
     sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")))
