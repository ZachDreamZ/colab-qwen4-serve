"""GDN recurrent kernel at the model's real head dimensions on sm_75."""
import sys

sys.path.insert(0, "/content/exllamav3")

import torch

from exllamav3.ext import exllamav3_ext as ext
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
B, HK, HV, DK, DV, SEQ = 1, 16, 32, 128, 128, 8
q = torch.randn(B, SEQ, HK, DK, device="cuda", dtype=torch.bfloat16) * 0.1
k = torch.randn(B, SEQ, HK, DK, device="cuda", dtype=torch.bfloat16) * 0.1
v = torch.randn(B, SEQ, HV, DV, device="cuda", dtype=torch.bfloat16) * 0.1
g = (-torch.rand(B, SEQ, HV, device="cuda") * 1.5).float()
beta = torch.sigmoid(torch.randn(B, SEQ, HV, device="cuda")).to(torch.bfloat16)
mixed = torch.cat(
    [q.reshape(B, SEQ, -1), k.reshape(B, SEQ, -1), v.reshape(B, SEQ, -1)], dim=-1
).contiguous()
print("STATE mixed_width", mixed.shape[-1], flush=True)

state = torch.zeros((B, 1, HV, DK, DV), dtype=torch.float, device="cuda")
slots = torch.arange(B, dtype=torch.int32, device="cuda")
outs = []
for t in range(SEQ):
    out = torch.empty((B, 1, HV, DV), dtype=torch.bfloat16, device="cuda")
    ext.cuda_recurrent_gated_delta_rule(
        mixed[:, t:t + 1].contiguous(), g[:, t:t + 1].contiguous(),
        beta[:, t:t + 1].contiguous(), state, out,
        HK, HV, DK, DV, slots, False, None)
    outs.append(out)
torch.cuda.synchronize()
got = torch.cat(outs, dim=1)

ref, ref_state = torch_recurrent_gated_delta_rule(
    q, k, v, g, beta,
    initial_state=torch.zeros((B, HV, DK, DV), dtype=torch.float, device="cuda"),
    output_final_state=True, use_qk_l2norm_in_kernel=True)
c, r = relcorr(ref, got)
cs, rs = relcorr(ref_state, state[0, 0])
print("STATE gdn_real corr=%.6f rel=%.6g state_corr=%.6f state_rel=%.6g" % (c, r, cs, rs), flush=True)
print("STATE gdn_real done", flush=True)
