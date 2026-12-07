"""Patch exllamav3's GatedResidual.load to accept EXL3-stored HC mixers.

Mia-AiLab's EXL3 checkpoint stores per-layer input_mix_weight_down/up as
trellis groups (mcg/suh/svh/trellis), while upstream's GatedResidual.load
asks stc for plain `.weight` tensors. The patch dequantizes the group to a
dense fp16 weight at load time via a throwaway LinearEXL3 (identity trick):
W = forward(I)^T. Plain-weight checkpoints take the original path.
"""
import sys

PATH = "/content/exllamav3/exllamav3/modules/hyperconnections.py"
src = open(PATH, encoding="utf-8").read()

OLD_DOWN = '        down = stc.get_tensor(f"{self.key}.input_mix_weight_down.weight", device, no_defer = True, arena = False)'
OLD_UP = '        up = stc.get_tensor(f"{self.key}.input_mix_weight_up.weight", device, no_defer = True, arena = False)'
NEW_DOWN = '        down = self._mix_weight(f"{self.key}.input_mix_weight_down", device)'
NEW_UP = '        up = self._mix_weight(f"{self.key}.input_mix_weight_up", device)'

assert src.count(OLD_DOWN) == 1 and src.count(OLD_UP) == 1, "anchors not unique"

ANCHOR = "    @override\n    def load(self, device: torch.device, keep_source_weights: bool = False, **kwargs):"
assert src.count(ANCHOR) == 1, "load anchor not unique"

HELPER = '''    def _mix_weight(self, key, device):
        stc = self.config.stc
        wkey = key + ".weight"
        if stc.has_tensor(wkey):
            return stc.get_tensor(wkey, device, no_defer = True, arena = False)
        # EXL3-stored mixer (trellis group): dequantize to dense fp16 via a
        # throwaway EXL3 linear, W = forward(I)^T
        from .linear import Linear
        suh = stc.get_tensor(key + ".suh", device)
        svh = stc.get_tensor(key + ".svh", device)
        kin, kout = int(suh.numel()), int(svh.numel())
        lin = Linear(self.config, key, kin, kout, out_dtype = torch.float16)
        lin.load(device)
        eye = torch.eye(kin, dtype = torch.float16, device = device)
        wt = lin.forward(eye, {})
        return wt.t().contiguous()

'''
src = src.replace(OLD_DOWN, NEW_DOWN).replace(OLD_UP, NEW_UP)
src = src.replace(ANCHOR, HELPER + ANCHOR)
open(PATH, "w", encoding="utf-8", newline="\n").write(src)
print("STATE patched hyperconnections.py helper_inserted=True")
sys.exit(0)
