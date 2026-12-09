#!/usr/bin/env bash
# IQ3_S stage + serve + measure, ordered so a short VM still yields numbers.
#
# Why this order: IQ3_S keeps 15.11 GB of weights on-GPU, 1.08 GB more than
# IQ3_XXS (14.03 GB), which already OOM'd on q8_0 at every context down to
# 16384 at ub 256 (MODELS.md). A q8_0-first sweep therefore spends the window
# on four likely OOMs before the q4_0 point that can fit, and this VM has
# been reclaimed mid-sweep before. So: q4_0 first, gate and tunnel as soon as
# a load succeeds, needle/deep last because prefill is the longest single
# step (~145-165 s).
set -x
cd /content || exit 1
export API_KEY=${API_KEY:-change-me}
export MODEL_ALIAS=qwen4-35b-a3b-gsq-iq3s
LOG=/content/iq3s_pipeline.log
: > "$LOG"

echo "=== STAGE ===" >> "$LOG"
python3 /content/gs_stage_iq3s.py >> "$LOG" 2>&1
echo "STATE stage_rc=$?" >> "$LOG"

# Try a load and remember the first context that stays up. The stage script
# already served 16384 q4_0 for its patch sanity check, so a failure here is
# expected and cheap.
try_ctx() {
  local ctx="$1" ub="$2" tk="$3" tv="$4"
  echo "=== $tk CTX=$ctx ub$ub ===" >> "$LOG"
  CTX="$ctx" UB="$ub" TYPE_K="$tk" TYPE_V="$tv" API_KEY="$API_KEY" \
    bash /content/serve.sh "$ctx" >> "$LOG" 2>&1
  local rc=$?
  echo "STATE $tk ctx=$ctx ub=$ub rc=$rc" >> "$LOG"
  return "$rc"
}

OK=0
# q4_0 is the only realistic KV type at these weights. 65536 first: IQ3_XXS
# fit q4_0 at 98304, but the extra 1.08 GB of IQ3_S weights makes 98304
# unlikely. Nothing above 65536 is probed after a smaller point fails: a
# failure at 16384 is the ctx-independent compute-buffer reserve, so a larger
# context cannot succeed once that happens.
for CTX in 65536 49152 32768 16384; do
  if try_ctx "$CTX" 128 q4_0 q4_0; then OK=$CTX; break; fi
done

# Last resort only: one small q8_0 attempt, not four.
if [ "$OK" = 0 ]; then
  if try_ctx 16384 128 q8_0 q8_0; then OK=16384; fi
fi

echo "STATE working_ctx=$OK" >> "$LOG"

if [ "$OK" != 0 ]; then
  # Quality gate first: it is the primary signal and costs seconds.
  echo "=== GATE ===" >> "$LOG"
  python3 /content/gate_iq3xxs.py >> "$LOG" 2>&1

  # Then prove the public serve, before the long prefill work.
  echo "=== TUNNEL ===" >> "$LOG"
  bash /content/tunnel_iq3xxs.sh >> "$LOG" 2>&1
  bash /content/tunnel_verify.sh >> "$LOG" 2>&1

  # Long-context evidence last: prefill dominates the remaining window.
  echo "=== NEEDLE ===" >> "$LOG"
  python3 /content/needle_iq3xxs.py >> "$LOG" 2>&1
  echo "=== DEEP ===" >> "$LOG"
  python3 /content/deep_iq3xxs.py >> "$LOG" 2>&1
fi

echo "STATE pipeline done" >> "$LOG"
# Mirror every STATE line to stdout so the nohup capture is self-contained.
grep '^STATE' "$LOG"
