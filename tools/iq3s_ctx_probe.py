"""Needle + deep decode sized to the served context window.

The stock needle/deep probes hardcode an 86,950-token prompt, so against a
16,384-token server they earn a correct HTTP 400 ("request exceeds the
available context size") and report nothing about the model. This builds the
prompt from a target token count, places the passphrase near the end of the
filled region, and measures retrieval plus decode at that depth.

usage: iq3s_ctx_probe.py <server_ctx> [lines]
"""
import json
import os
import sys
import time
import urllib.request

KEY = os.environ.get("API_KEY", "change-me")
BASE = "http://127.0.0.1:8095"
MODEL = os.environ.get("MODEL_ALIAS", "qwen4-35b-a3b-gsq-iq3s")
NEEDLE = "TANGO-7741-ORCHID"
FILLER = "Line %d: the quick brown fox jumps over the lazy dog; item %d is counted.\n"

CTX = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
# Keep the prompt inside the window with room for the answer.
target = int(CTX * 0.92)
# The filler line averages ~24 tokens, measured from the 3300-line probe.
lines = int(target / 24.0)
if len(sys.argv) > 2:
    lines = int(sys.argv[2])

parts = []
for i in range(1, lines + 1):
    if i == max(1, lines - 40):
        parts.append("Line %d: the passphrase is %s. Remember it exactly.\n"
                     % (i, NEEDLE))
    parts.append(FILLER % (i, i))
parts.append("\nQuestion: What is the passphrase? Reply with the code only.\n")
prompt = "".join(parts)
print("STATE probe chars=%d lines=%d target_ctx=%d" % (len(prompt), lines, CTX),
      flush=True)


def post(max_tokens, ignore_eos):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "cache_prompt": True}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


try:
    out = post(32, False)
except urllib.error.HTTPError as e:
    detail = e.read().decode()[:300]
    print("STATE needle error=%s %s" % (e.code, detail.replace("\n", " ")),
          flush=True)
    raise SystemExit(1)

ans = out["choices"][0]["message"]["content"]
usage = out.get("usage", {})
t = out.get("timings", {})
print("STATE needle ptok=%s correct=%s got=%s"
      % (usage.get("prompt_tokens"), NEEDLE in ans, ans.strip()[:40]), flush=True)

deep = post(64, True)
td = deep.get("timings", {})
print("STATE deep ptok=%s ms=%.2f tok_s=%.2f"
      % (deep.get("usage", {}).get("prompt_tokens"),
         td.get("predicted_per_token_ms") or 0,
         td.get("predicted_per_second") or 0), flush=True)
