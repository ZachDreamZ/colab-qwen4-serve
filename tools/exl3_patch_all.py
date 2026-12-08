"""Idempotently apply both measured/bypass patches to the pinned ExLlamaV3 source.

1. ShortConv seqlen routing (unit-tested on sm_75): seq>1 channel-major, seq=1 token-major.
2. Disable the fused decode MoE router (_bc_route_arm -> False) so decode uses the
   torch routing path at block_sparse_mlp.py:1177+, which the kernel tests actually cover.
"""
import os
import shutil

ROOT = "/content/exllamav3/exllamav3/modules"

conv = ROOT + "/gated_delta_net_fn/conv1d.py"
moe = ROOT + "/block_sparse_mlp.py"

if not os.path.exists(conv + ".orig"):
    shutil.copy(conv, conv + ".orig")
shutil.copy(conv + ".orig", conv)
src = open(conv, encoding="utf-8").read()
anchor = "    if token_major:\n        bsz, seqlen, dim = mixed_qkv.shape\n"
assert src.count(anchor) == 1, "conv anchor count=%d" % src.count(anchor)
ins = (
    "    _seq = mixed_qkv.shape[1] if token_major else mixed_qkv.shape[2]\n"
    "    if token_major and _seq > 1:\n"
    "        return causal_conv1d_update(mixed_qkv.transpose(1, 2).contiguous(), conv_state, recurrent_slots, conv1d_weight, conv1d_bias, history, params, token_major=False, incremental=incremental)\n"
    "    if not token_major and _seq == 1 and not incremental:\n"
    "        return causal_conv1d_update(mixed_qkv.transpose(1, 2).contiguous(), conv_state, recurrent_slots, conv1d_weight, conv1d_bias, history, params, token_major=True, incremental=False)\n"
)
open(conv, "w", encoding="utf-8", newline="\n").write(src.replace(anchor, ins + anchor))

if not os.path.exists(moe + ".orig"):
    shutil.copy(moe, moe + ".orig")
shutil.copy(moe + ".orig", moe)
src = open(moe, encoding="utf-8").read()
anchor = "    def _bc_route_arm(self) -> bool:\n"
assert src.count(anchor) == 1, "moe anchor count=%d" % src.count(anchor)
ins = "        return False  # EXL3_DEBUG: bypass fused decode router\n"
open(moe, "w", encoding="utf-8", newline="\n").write(src.replace(anchor, anchor + ins))

print("STATE patch_all conv_routing=True moe_fused_router_off=True")
