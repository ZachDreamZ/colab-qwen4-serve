#!/usr/bin/env bash
# Fetch everything the serve needs. Resumable: re-run it after a session dies.
set -euo pipefail

cd /content

# ---- llama.cpp b13002, CUDA 12.8 x64 ---------------------------------------
if [ ! -x /content/llama/llama-server ]; then
  BASE=https://github.com/ggml-org/llama.cpp/releases/download/b13002
  curl -L --retry 5 -o /tmp/llama-bin.tar.gz \
    "$BASE/llama-b13002-bin-ubuntu-cuda-12.8-x64.tar.gz"
  curl -L --retry 5 -o /tmp/llama-cudart.tar.gz \
    "$BASE/cudart-llama-bin-win-cuda-12.8.2-x64.tar.gz"
  mkdir -p /content/llama
  tar -xzf /tmp/llama-bin.tar.gz -C /content/llama --strip-components=1
  tar -xzf /tmp/llama-cudart.tar.gz -C /content/llama
  chmod +x /content/llama/llama-server
fi

# ---- the model, 23 139 428 640 bytes ---------------------------------------
MODEL=/content/ad-iq2xxs.gguf
EXPECT=23139428640
if [ ! -f "$MODEL" ] || [ "$(stat -c%s "$MODEL")" != "$EXPECT" ]; then
  curl -L -C - --retry 8 -o "$MODEL" \
    "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS.gguf"
fi
[ "$(stat -c%s "$MODEL")" = "$EXPECT" ] || { echo "model size mismatch"; exit 1; }

# ---- cloudflared -----------------------------------------------------------
if [ ! -x /content/cloudflared ]; then
  curl -L --retry 5 -o /content/cloudflared \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x /content/cloudflared
fi

# ---- sanity: the GPU must be visible to llama.cpp --------------------------
LD_LIBRARY_PATH=/content/llama:/usr/lib64-nvidia \
  /content/llama/llama-cli --list-devices
