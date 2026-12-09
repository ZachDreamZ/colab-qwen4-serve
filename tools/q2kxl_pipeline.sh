#!/usr/bin/env bash
# Full Q2_K_XL stage + serve + gate pipeline, run on a fresh T4.
set -x
cd /content || exit 1
export API_KEY=${API_KEY:-change-me}
export MODEL_ALIAS=qwen4-35b-a3b-gsq-q2kxl
LOG=/content/q2kxl_pipeline.log
: > "$LOG"

echo "=== STAGE ===" >> "$LOG"
python3 /content/gs_stage_q2kxl.py >> "$LOG" 2>&1
echo "STATE stage_rc=$?" >> "$LOG"

# stage script serves at 180224 q8_0; if it failed, sweep for a working point.
OK=0
for CTX in 180224 176128 163840 147456 131072 98304 65536; do
  echo "=== q8_0 CTX=$CTX ub256 ===" >> "$LOG"
  CTX=$CTX UB=256 TYPE_K=q8_0 TYPE_V=q8_0 API_KEY=$API_KEY bash /content/serve.sh $CTX >> "$LOG" 2>&1
  RC=$?
  echo "STATE q8 ctx=$CTX rc=$RC" >> "$LOG"
  if [ "$RC" -eq 0 ]; then OK=$CTX; break; fi
done
if [ "$OK" = 0 ]; then
  for CTX in 180224 147456 98304 65536; do
    echo "=== q4_0 CTX=$CTX ub128 ===" >> "$LOG"
    CTX=$CTX UB=128 TYPE_K=q4_0 TYPE_V=q4_0 API_KEY=$API_KEY bash /content/serve.sh $CTX >> "$LOG" 2>&1
    RC=$?
    echo "STATE q4 ctx=$CTX rc=$RC" >> "$LOG"
    if [ "$RC" -eq 0 ]; then OK=$CTX; break; fi
  done
fi
echo "STATE working_ctx=$OK" >> "$LOG"

if [ "$OK" != 0 ]; then
  echo "=== GATE ===" >> "$LOG"
  python3 /content/gate_iq3xxs.py >> "$LOG" 2>&1
  echo "=== NEEDLE ===" >> "$LOG"
  python3 /content/needle_iq3xxs.py >> "$LOG" 2>&1
  echo "=== DEEP ===" >> "$LOG"
  python3 /content/deep_iq3xxs.py >> "$LOG" 2>&1
  echo "=== TUNNEL ===" >> "$LOG"
  bash /content/tunnel_iq3xxs.sh >> "$LOG" 2>&1
  bash /content/tunnel_verify.sh >> "$LOG" 2>&1
fi
echo "STATE pipeline done" >> "$LOG"
