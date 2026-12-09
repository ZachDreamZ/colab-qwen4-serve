"""Force the pure-PyTorch ShortConv reference on sm_75 (removes all conv kernel bugs)."""
import os
import shutil

ROOT = "/content/exllamav3/exllamav3/modules"
conv = ROOT + "/gated_delta_net_fn/conv1d.py"
moe = ROOT + "/block_sparse_mlp.py"

if os.path.exists(moe + ".orig"):
    shutil.copy(moe + ".orig", moe)
if os.path.exists(conv + ".orig"):
    shutil.copy(conv + ".orig", conv)

src = open(conv, encoding="utf-8").read()
anchor = "    if token_major:\n        bsz, seqlen, dim = mixed_qkv.shape\n"
assert src.count(anchor) == 1, "anchor count=%d" % src.count(anchor)
ins = (
    "    _x = mixed_qkv.transpose(1, 2).contiguous() if token_major else mixed_qkv\n"
    "    _y = causal_conv1d_update_function_torch(_x, conv_state, conv1d_weight,\n"
    "                                             conv1d_bias, history)\n"
    "    return _y.transpose(1, 2).contiguous()\n"
)
open(conv, "w", encoding="utf-8", newline="\n").write(src.replace(anchor, ins + anchor))
print("STATE conv_torch_forced=True")
