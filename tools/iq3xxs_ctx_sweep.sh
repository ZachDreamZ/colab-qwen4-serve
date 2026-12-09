#!/usr/bin/env bash
LOG=/content/iq3xxs_ctx_sweep.log
: > "$LOG"
for CTX in 65536 49152 32768 16384; do
  echo "=== CTX=$CTX q8_0 ub256 ===" >> "$LOG"
  CTX=$CTX UB=256 bash /content/serve.sh >> "$LOG" 2>&1
  RC=$?
  echo "STATE ctx=$CTX rc=$RC" >> "$LOG"
  if [ "$RC" -eq 0 ]; then break; fi
done
echo "STATE sweep done" >> "$LOG"
