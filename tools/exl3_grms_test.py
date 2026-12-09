"""Check ext.gated_rms_norm sigmoid gate (output_gate_type='sigmoid') on sm_75."""
import sys

sys.path.insert(0, "/content/exllamav3")

import torch
import torch.nn.functional as F

from exllamav3.ext import exllamav3_ext as ext

torch.manual_seed(7)
DIM, R = 2048, 8
for gate_first in (False, True):
    x = torch.randn(R, DIM, device="cuda", dtype=torch.bfloat16)
    gate = torch.randn(R, DIM, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(DIM, device="cuda", dtype=torch.float32)
    y = torch.empty(R, DIM, device="cuda", dtype=torch.float32)
    ext.gated_rms_norm(x, w, y, gate, 1e-6, 0.0, 1, gate_first, 1)

    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
    h = w.float() * h
    ref = h * torch.sigmoid(gate.float())
    if gate_first:
        h2 = x.float() * torch.sigmoid(gate.float())
        h2 = h2 * torch.rsqrt(h2.pow(2).mean(-1, keepdim=True) + 1e-6)
        ref = w.float() * h2

    a, b = ref.cpu().double().reshape(-1), y.float().cpu().double().reshape(-1)
    corr = float(torch.corrcoef(torch.stack([a, b]))[0, 1].item())
    rel = float(((a - b).abs().max() / (a.abs().max() + 1e-12)).item())
    print("STATE grms gate_first=%d corr=%.6f rel=%.6g" % (gate_first, corr, rel), flush=True)
print("STATE grms done", flush=True)
