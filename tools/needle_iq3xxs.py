"""Needle retrieval at ~90K prompt tokens for GSQ-RCO IQ3_XXS."""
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
print("STATE prompt_chars", len(prompt), flush=True)

body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16, "temperature": 0, "stream": False}
req = urllib.request.Request(BASE + "/v1/chat/completions",
                             data=json.dumps(body).encode(),
                             headers={"Authorization": "Bearer " + KEY,
                                      "Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=3600) as r:
    out = json.loads(r.read())
text = out["choices"][0]["message"]["content"].strip()
pt = out.get("usage", {}).get("prompt_tokens")
print("STATE needle ptok=%s correct=%s got=%s wall=%.1fs" % (
    pt, NEEDLE in text, text[:80], time.time() - t0), flush=True)
