"""Reference EXL3 dequantizer from the published format spec, vs GPU LinearEXL3.

Decodes one trellis group in numpy (circular bitstream tiles, mcg/mul1
codebook, tile placement, Hadamard rotations, suh/svh scales) and compares
against exllamav3's GPU LinearEXL3 via the identity trick (forward(I) = W^T).

Usage: python3 exl3_ref_decode.py <group_key> <bits>
Prints: STATE refcheck corr=<f> relmaxdiff=<f> shape=<KxN>
"""
import json
import os
import sys

import numpy as np

MODEL = "/content/models/Qwen4-35B-A3B-EXL3-2.0bpw"


def hadamard128():
    h = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64) / np.sqrt(2.0)
    m = h
    while m.shape[0] < 128:
        m = np.kron(h, m)
    return m


H128 = hadamard128()


def apply_hadamard(mat, axis):
    mat = np.moveaxis(mat, axis, 0)
    K = mat.shape[0]
    assert K % 128 == 0, "axis len %d not multiple of 128" % K
    blocks = mat.reshape(K // 128, 128, *mat.shape[1:])
    out = np.einsum("ab,kbc->kac", H128, blocks)
    return np.moveaxis(out.reshape(mat.shape), 0, axis)


def fp16_bits_to_f32(words_u16):
    return words_u16.view(np.float16).astype(np.float32)


def decode_values(trellis_u16, bits, codebook):
    """trellis (kt, nt, 16*bits) int16 -> Wq (K, N) float32, rotated domain."""
    kt, nt, w = trellis_u16.shape
    n_tiles = kt * nt
    words = trellis_u16.reshape(n_tiles, w).astype(np.uint16)
    lo = words[:, 0::2].astype(np.uint32)
    hi = words[:, 1::2].astype(np.uint32)
    u32 = lo | (hi << 16)                                     # (n_tiles, 8*bits)
    R = 256 * bits
    be = u32.byteswap().view(np.uint8).reshape(n_tiles, R // 8)
    bits_arr = np.unpackbits(be, axis=1)[:, :R]               # (n_tiles, R)
    p = np.arange(256, dtype=np.int64)
    ends = (p + 1) * bits
    idx = (ends[:, None] - 16 + np.arange(16)[None, :]) % R   # (256, 16)
    win = bits_arr[:, idx]                                    # (n_tiles, 256, 16)
    weights = (1 << np.arange(15, -1, -1)).astype(np.int64)
    s = (win.astype(np.int64) * weights).sum(axis=2).astype(np.uint32)  # (n_tiles, 256)

    if codebook == "mcg":
        x = (s * np.uint32(0xCBAC1FED)).astype(np.uint32)
    elif codebook == "mul1":
        x = (s * np.uint32(0x83DCD12D)).astype(np.uint32)
    else:  # 3inst
        x = (s * np.uint32(89226354) + np.uint32(64248484)).astype(np.uint32)
    if codebook == "mul1":
        byte_sum = ((x >> 24) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 8) & 0xFF) + (x & 0xFF)
        h = (1024 + byte_sum).astype(np.float32)
        lo_f = np.full(x.shape, np.float16(0xC931).view(np.float16).astype(np.float32) if False else -10.39, dtype=np.float32)
        vals = h * np.float32(1.0 / 147.7) + lo_f
    else:
        x = (x & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
        lo_f = fp16_bits_to_f32((x & 0xFFFF).astype(np.uint16))
        hi_f = fp16_bits_to_f32(((x >> 16) & 0xFFFF).astype(np.uint16))
        vals = lo_f + hi_f

    # tile placement -> Wq (K, N)
    l = (p // 8)
    j = (p % 8)
    row = 2 * (l % 4) + (j & 1) + 8 * ((j >> 1) & 1)
    col = l // 4 + 8 * (j >> 2)
    vals = vals.reshape(kt, nt, 256)
    Wq = np.zeros((kt * 16, nt * 16), dtype=np.float32)
    for ti in range(kt):
        for tj in range(nt):
            Wq[ti * 16 + row, tj * 16 + col] = vals[ti, tj]
    return Wq


def load_group(key):
    idx = json.load(open(os.path.join(MODEL, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    shard = wm[key + ".trellis"]
    from safetensors import safe_open
    out = {}
    with safe_open(os.path.join(MODEL, shard), framework="np") as f:
        for sub in ("trellis", "suh", "svh", "su", "sv", "bias"):
            k = key + "." + sub
            if k in wm and wm[k] == shard:
                out[sub] = f.get_tensor(k)
        out["codebook"] = "mcg" if key + ".mcg" in wm else ("mul1" if key + ".mul1" in wm else "3inst")
    return out


def main():
    key = sys.argv[1]
    bits = int(sys.argv[2])
    g = load_group(key)
    print("group=%s bits=%d codebook=%s subs=%s" % (key, bits, g["codebook"], sorted(g.keys())), flush=True)
    trellis = np.asarray(g["trellis"])
    print("trellis shape=%s dtype=%s" % (trellis.shape, trellis.dtype), flush=True)
    Wq = decode_values(trellis.astype(np.int16), bits, g["codebook"])
    suh = np.asarray(g["suh"]).astype(np.float32).reshape(-1)
    svh = np.asarray(g["svh"]).astype(np.float32).reshape(-1)
    W = apply_hadamard(Wq, axis=1)
    W = apply_hadamard(W, axis=0)
    W = W * suh[:, None] * svh[None, :]
    print("ref W shape=%s std=%.6f max=%.4f finite=%s" % (
        W.shape, float(W.std()), float(np.abs(W).max()), bool(np.isfinite(W).all())), flush=True)

    # GPU side via exllamav3 LinearEXL3 identity trick
    sys.path.insert(0, "/content/exllamav3")
    import torch
    from exllamav3 import Config
    from exllamav3.modules.linear import Linear

    config = Config.from_directory(MODEL)
    K, N = W.shape
    lin = Linear(config, key, K, N, out_dtype=torch.float16)
    lin.load("cuda")
    eye = torch.eye(K, dtype=torch.float16, device="cuda")
    wt = lin.forward(eye, {}).float().cpu().numpy()           # (K, N) = W^T transposed already? forward(I)=W^T of (out,in) layout
    # GPU forward returns (in_rows, out) = W (K,N) directly in exllamav3 convention x@W
    a = W.reshape(-1).astype(np.float64)
    b = np.asarray(wt, dtype=np.float64).reshape(-1)
    if a.shape != b.shape:
        print("SHAPE MISMATCH ref=%s gpu=%s" % (W.shape, wt.shape), flush=True)
        return
    corr = float(np.corrcoef(a, b)[0, 1])
    rel = float(np.abs(a - b).max() / (np.abs(a).max() + 1e-12))
    print("STATE refcheck corr=%.6f relmaxdiff=%.6f shape=%dx%d" % (corr, rel, K, N), flush=True)


if __name__ == "__main__":
    main()
