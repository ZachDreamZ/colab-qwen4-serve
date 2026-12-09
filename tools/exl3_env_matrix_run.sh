#!/usr/bin/env bash
# Env-flag discriminator matrix on the staged EXL3 model.
cd /content/exllamav3 || exit 1
MODEL=/content/models/Qwen4-35B-A3B-EXL3-2.0bpw
ARGS=(-m "$MODEL" -mode raw -asnf -prompt "The capital of France is" -maxr 48 -basic -cs 4096)
LOG=/content/exl3_env_matrix.log
: > "$LOG"

run_case () {
  local name="$1"; shift
  echo "=== $name ===" >> "$LOG"
  env "$@" uv run python examples/chat.py "${ARGS[@]}" >> "$LOG" 2>&1
  echo "STATE ${name}_exit=$?" >> "$LOG"
}

run_case FA75_OFF EXL3_FA75=0
run_case SDPA_OFF EXL3_SDPA_PREFILL=0
run_case HC_NOFOLD EXL3_HC_FOLD=0 EXL3_GR_MIX_FAST=0
run_case ALL_OFF EXL3_FA75=0 EXL3_SDPA_PREFILL=0 EXL3_HC_FOLD=0 EXL3_GR_MIX_FAST=0
echo "STATE env_matrix done" >> "$LOG"
