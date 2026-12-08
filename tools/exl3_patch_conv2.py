"""Correct the conv routing patch: dispatcher always returns token-major output,
so the seq>1 branch must NOT transpose the result back."""
import os
import shutil
import sys

PATH = "/content/exllamav3/exllamav3/modules/gated_delta_net_fn/conv1d.py"
if not os.path.exists(PATH + ".orig"):
    shutil.copy(PATH, PATH + ".orig")
shutil.copy(PATH + ".orig", PATH)
src = open(PATH, encoding="utf-8").read()
anchor = "    if token_major:\n        bsz, seqlen, dim = mixed_qkv.shape\n"
assert src.count(anchor) == 1, "anchor count=%d" % src.count(anchor)
ins = (
    "    _seq = mixed_qkv.shape[1] if token_major else mixed_qkv.shape[2]\n"
    "    if token_major and _seq > 1:\n"
    "        return causal_conv1d_update(mixed_qkv.transpose(1, 2).contiguous(), conv_state, recurrent_slots, conv1d_weight, conv1d_bias, history, params, token_major=False, incremental=incremental)\n"
    "    if not token_major and _seq == 1 and not incremental:\n"
    "        return causal_conv1d_update(mixed_qkv.transpose(1, 2).contiguous(), conv_state, recurrent_slots, conv1d_weight, conv1d_bias, history, params, token_major=True, incremental=False)\n"
)
src = src.replace(anchor, ins + anchor)
open(PATH, "w", encoding="utf-8", newline="\n").write(src)
print("STATE conv_routing v2 patched=True")
sys.exit(0)
