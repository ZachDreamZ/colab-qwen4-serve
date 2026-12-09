#!/usr/bin/env bash
set -x
SHA=1a572759cac402190a9a2b4e0d2cd0bed08c0896
cd /content && rm -rf exllamav3 models
git clone --depth 1 https://github.com/turboderp-org/exllamav3.git || echo STAGE_FAIL
cd exllamav3
git fetch --depth 1 origin $SHA && git checkout $SHA || echo STAGE_FAIL
MAX_JOBS=4 uv sync --extra cu130 --extra examples || echo STAGE_FAIL
uv pip install -q huggingface_hub

# Restore the prebuilt JIT bundle AFTER uv sync so the installed torch version is known.
CACHE=/content/drive/exl3jit/$SHA.tar.gz
if [ -f "$CACHE" ]; then
  mkdir -p /root/.cache
  tar xzf "$CACHE" -C /root/.cache && echo JIT_CACHE_RESTORED
elif curl -sL --fail -o /tmp/exl3jit.tar.gz "https://github.com/ZachDreamZ/colab-qwen4-serve/releases/download/exl3-jit-cache-v1/exl3jit.tar.gz"; then
  mkdir -p /root/.cache
  tar xzf /tmp/exl3jit.tar.gz -C /root/.cache && echo JIT_CACHE_RESTORED_GH
fi

# torch 2.15 resolves py313_cu132 on this image; touch every possible key.
for d in /root/.cache/torch_extensions/py*_cu*; do
  [ -d "$d" ] && find "$d" -exec touch -d "2030-01-01" {} +
done
find exllamav3/exllamav3_ext -exec touch -d "2020-01-01" {} +

uv run python examples/chat.py -m /nonexistent -modes || true
mkdir -p /content/drive/exl3jit && tar czf "$CACHE" -C /root/.cache torch_extensions || true
echo JIT_CACHE_SAVED
cd /content/exllamav3 && .venv/bin/python /content/exl3_download.py || echo STAGE_FAIL
python3 /content/exl3_patch_hc.py || echo STAGE_FAIL
echo STAGE_DONE
