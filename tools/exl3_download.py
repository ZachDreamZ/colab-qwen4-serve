"""Download Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw to /content/models and report size."""
import os

from huggingface_hub import snapshot_download

DEST = "/content/models/Qwen4-35B-A3B-EXL3-2.0bpw"
p = snapshot_download("Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw", local_dir=DEST)
total = 0
for root, _dirs, files in os.walk(p):
    for f in files:
        total += os.path.getsize(os.path.join(root, f))
print("STATE download done path=%s bytes=%d" % (p, total), flush=True)
