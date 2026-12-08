#!/usr/bin/env bash
# Two discriminating runs on one staged VM. Every chat.py stdout goes to the log.
cd /content/exllamav3 || exit 1
python3 /content/exl3_patch_all.py || exit 1
MODEL=/content/models/Qwen4-35B-A3B-EXL3-2.0bpw
ARGS=(-m "$MODEL" -mode raw -asnf -prompt "The capital of France is" -maxr 48 -basic -cs 4096)

echo "=== A: fused router off, shared coop default ===" > /content/exl3_moe_test.log
uv run python examples/chat.py "${ARGS[@]}" >> /content/exl3_moe_test.log 2>&1
echo "STATE A_exit=$?" >> /content/exl3_moe_test.log

echo "=== B: fused router off + shared coop off ===" >> /content/exl3_moe_test.log
env EXL3_MOE_SHARED_COOP=0 uv run python examples/chat.py "${ARGS[@]}" >> /content/exl3_moe_test.log 2>&1
echo "STATE B_exit=$?" >> /content/exl3_moe_test.log
echo "STATE moe_test done" >> /content/exl3_moe_test.log
