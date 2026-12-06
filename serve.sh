#!/usr/bin/env bash
# Launch the Qwen4-35B-A3B Uncensored serve on a 15.36 GB T4 at 200K context.
# Usage: API_KEY=sk-... ./serve.sh [ctx]
set -euo pipefail

API_KEY=${API_KEY:-change-me}
CTX=${1:-204800}
PORT=${PORT:-8095}
MODEL=/content/ad-iq2xxs.gguf
ALIAS=qwen4-35b-a3b-abliterated

pkill -x llama-server 2>/dev/null || true
sleep 2

# The T4 is power-limited to 70 W; the clock floor is worth ~12% and is accepted
# on the free tier. -rgc undoes it. Harmless if the driver refuses.
nvidia-smi -lgc 1590,1590 2>/dev/null || true

# libcuda.so.1 lives in /usr/lib64-nvidia on Colab; libcudart.so.12 comes from the
# release's cudart tarball in /content/llama. Missing either = silent CPU fallback.
LD_LIBRARY_PATH=/content/llama:/usr/local/cuda/lib64:/usr/lib64-nvidia \
setsid nohup /content/llama/llama-server \
  -m "$MODEL" \
  --alias "$ALIAS" \
  --host 127.0.0.1 --port "$PORT" \
  --api-key "$API_KEY" \
  --jinja \
  -ngl 99 \
  --lazy-mode on \
  -lm mmap \
  -fa on \
  -ctk q8_0 -ctv q8_0 \
  -c "$CTX" \
  -np 1 \
  --kv-unified \
  --no-warmup \
  -t 4 \
  -b 2048 -ub 1024 \
  --no-mmproj \
  --reasoning off \
  > /content/serve.log 2>&1 < /dev/null &

for _ in $(seq 1 60); do
  sleep 5
  if curl -s -o /dev/null -w '%{http_code}' -m 5 \
       -H "Authorization: Bearer $API_KEY" \
       "http://127.0.0.1:$PORT/v1/models" | grep -q 200; then
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader | tr -dc '0-9')
    # A CPU fallback also answers 200, at ~1.2 tok/s. Refuse to call it READY.
    if [ "${USED:-0}" -lt 8000 ]; then
      echo "FAILED: server answers but holds only ${USED} MiB - it is on the CPU"
      LD_LIBRARY_PATH=/content/llama ldd /content/llama/libggml-cuda.so | grep 'not found' || true
      exit 1
    fi
    echo "READY ctx=$CTX vram=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader)"
    exit 0
  fi
done

echo "FAILED, serve.log tail:"
tail -20 /content/serve.log
exit 1
