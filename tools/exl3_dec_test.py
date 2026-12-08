"""Incremental decode-step tests: conv1d state carryover + recurrent kernel seq=1 loop."""
import sys

sys.path.insert(0, "/content/exllamav3")

import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.gated_delta_net_fn.conv1d import (
    causal_conv1d_update,
    causal_conv1d_update_function_torch,
)
from exllamav3.modules.gated_delta_net_fn.gated_delta_rule import (
    torch_recurrent_gated_delta_rule,
)


def relcorr(ref, got):
    a = ref.float().cpu().reshape(-1).double()
    b = got.float().cpu().reshape(-1).double()
    rel = float(((a - b).abs().max() / (a.abs().max() + 1e-12)).item())
    corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1].item())
    return corr, rel


torch.manual_seed(11)
DIM, K, SEQ = 64, 4, 16
weight = (torch.randn(DIM, K, device="cuda") * 0.3).to(torch.bfloat16)
bias = (torch.randn(DIM, device="cuda") * 0.1).to(torch.bfloat16)
slots = torch.tensor([0], dtype=torch.int32, device="cuda")
x_cm = torch.randn(1, DIM, SEQ, device="cuda").to(torch.bfloat16)

# reference single-shot
st_ref = torch.zeros((1, DIM, K), dtype=torch.bfloat16, device="cuda")
ref = causal_conv1d_update_function_torch(x_cm.clone(), st_ref, weight, bias, False)

# incremental token-by-token (channel-major CUDA path)
st_inc = torch.zeros((1, DIM, K), dtype=torch.bfloat16, device="cuda")
outs = []
for t in range(SEQ):
    o = causal_conv1d_update(
        x_cm[:, :, t:t + 1].contiguous(), st_inc, slots, weight, bias,
        True, {}, token_major=False, incremental=True)
    outs.append(o)
inc = torch.cat(outs, dim=2)
c, r = relcorr(ref, inc)
print("STATE conv_incremental corr=%.6f rel=%.6g" % (c, r), flush=True)

# recurrent kernel seq=1 loop vs reference
B, HK, HV, DK, DV = 1, 2, 2, 64, 64
q = torch.randn(B, SEQ, HK, DK, device="cuda", dtype=torch.bfloat16)
k = torch.randn(B, SEQ, HK, DK, device="cuda", dtype=torch.bfloat16)
v = torch.randn(B, SEQ, HV, DV, device="cuda", dtype=torch.bfloat16)
g = (-torch.rand(B, SEQ, HV, device="cuda") * 1.5).float()
beta = torch.sigmoid(torch.randn(B, SEQ, HV, device="cuda")).to(torch.bfloat16)
mixed = torch.cat([q.reshape(B, SEQ, -1), k.reshape(B, SEQ, -1), v.reshape(B, SEQ, -1)], dim=-1).contiguous()
state = torch.zeros((1, 1, HV, DK, DV), dtype=torch.float, device="cuda")
slots_r = torch.tensor([0], dtype=torch.int32, device="cuda")
outs = []
for t in range(SEQ):
    core_out = torch.empty((B, 1, HV, DV), dtype=torch.bfloat16, device="cuda")
    ext.cuda_recurrent_gated_delta_rule(
        mixed[:, t:t + 1].contiguous(), g[:, t:t + 1].contiguous(),
        beta[:, t:t + 1].contiguous(), state, core_out,
        HK, HV, DK, DV, slots_r, False, None)
    outs.append(core_out)
inc_r = torch.cat(outs, dim=1)
torch.cuda.synchronize()
ref_r, ref_st = torch_recurrent_gated_delta_rule(
    q, k, v, g, beta, initial_state=torch.zeros((B, HV, DK, DV), dtype=torch.float, device="cuda"),
    output_final_state=True, use_qk_l2norm_in_kernel=True)
c2, r2 = relcorr(ref_r, inc_r)
cs2, rs2 = relcorr(ref_st, state[0, 0])
print("STATE gdn_recurrent_incr corr=%.6f rel=%.6g state_corr=%.6f state_rel=%.6g" % (c2, r2, cs2, rs2), flush=True)
print("STATE dec_test done", flush=True)
