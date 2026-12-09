"""Deep decode timing at the ~87K needle prompt for IQ3_XXS."""
import json
import os
import time
import urllib.request

KEY = os.environ.get("API_KEY", "change-me")
BASE = "http://127.0.0.1:8095"
MODEL = os.environ.get("MODEL_ALIAS", "qwen4-35b-a3b-gsq-iq3xxs")
NEEDLE = "TANGO-7741-ORCHID"
FILLER = "Line %d: the quick brown fox jumps over the lazy dog; item %d is counted.\n"

parts = []
for i in range(1, 3301):
    if i == 2600:
        parts.append("Line %d: the passphrase is %s. Remember it exactly.\n" % (i, NEEDLE))
    parts.append(FILLER % (i, i))
parts.append("\nQuestion: What is the passphrase? Reply with the code only.\n")
prompt = "".join(parts)

body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 64, "temperature": 0, "stream": False,
        "cache_prompt": True, "ignore_eos": True}
req = urllib.request.Request(BASE + "/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Authorization": "Bearer " + KEY,
                                      "Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=3600) as r:
    out = json.loads(r.read())
t = out.get("timings", {})
print("STATE deep ptok=%s ms=%.2f tok_s=%.2f wall=%.1fs" % (
    out.get("usage", {}).get("prompt_tokens"),
    t.get("predicted_per_token_ms") or 0,
    t.get("predicted_per_second") or 0, time.time() - t0), flush=True)
