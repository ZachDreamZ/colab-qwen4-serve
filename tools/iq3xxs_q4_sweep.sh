#!/usr/bin/env bash
LOG=/content/iq3xxs_q4_sweep.log
: > "$LOG"
for CTX in 98304 65536 49152 32768 16384 8192; do
  echo "=== CTX=$CTX q4_0 ub128 ===" >> "$LOG"
  CTX=$CTX TYPE_K=q4_0 TYPE_V=q4_0 UB=128 bash /content/serve.sh >> "$LOG" 2>&1
  RC=$?
  echo "STATE ctx=$CTX rc=$RC" >> "$LOG"
  if [ "$RC" -eq 0 ]; then break; fi
done
echo "STATE q4_sweep done" >> "$LOG"
