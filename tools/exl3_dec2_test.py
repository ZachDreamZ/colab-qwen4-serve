"""Conv decode variants: seq=1 loops (non-incremental) vs single-shot reference."""
import sys

sys.path.insert(0, "/content/exllamav3")

import torch

from exllamav3.modules.gated_delta_net_fn.conv1d import (
    causal_conv1d_update,
    causal_conv1d_update_function_torch,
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
x_tm = x_cm.transpose(1, 2).contiguous()

st_ref = torch.zeros((1, DIM, K), dtype=torch.bfloat16, device="cuda")
ref = causal_conv1d_update_function_torch(x_cm.clone(), st_ref, weight, bias, False)

# A: channel-major seq=1 loop, incremental=False (CUDA kernel)
st_a = torch.zeros((1, DIM, K), dtype=torch.bfloat16, device="cuda")
outs = []
for t in range(SEQ):
    outs.append(causal_conv1d_update(
        x_cm[:, :, t:t + 1].contiguous(), st_a, slots, weight, bias,
        False, {}, token_major=False, incremental=False))
c, r = relcorr(ref, torch.cat(outs, dim=2))
cs, rs = relcorr(st_ref, st_a)
print("STATE conv_cm_seq1 corr=%.6f rel=%.6g state_corr=%.6f state_rel=%.6g" % (c, r, cs, rs), flush=True)

# B: token-major seq=1 loop (Triton tm kernel)
st_b = torch.zeros((1, DIM, K), dtype=torch.bfloat16, device="cuda")
outs = []
for t in range(SEQ):
    outs.append(causal_conv1d_update(
        x_tm[:, t:t + 1].contiguous(), st_b, slots, weight, bias,
        False, {}, token_major=True, incremental=False))
c2, r2 = relcorr(ref.transpose(1, 2), torch.cat(outs, dim=1))
print("STATE conv_tm_seq1 corr=%.6f rel=%.6g" % (c2, r2), flush=True)
print("STATE dec2 done", flush=True)
