#!/usr/bin/env bash
cd /content/exllamav3 || exit 1
python3 /content/exl3_patch_conv_torch.py || exit 1
MODEL=/content/models/Qwen4-35B-A3B-EXL3-2.0bpw
echo "=== PURE TORCH CONV ===" > /content/exl3_conv_torch.log
uv run python examples/chat.py -m "$MODEL" -mode raw -asnf -prompt "The capital of France is" -maxr 48 -basic -cs 4096 >> /content/exl3_conv_torch.log 2>&1
echo "STATE convtorch_exit=$?" >> /content/exl3_conv_torch.log
