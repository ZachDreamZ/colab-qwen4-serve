#!/usr/bin/env bash
for i in $(seq 1 180); do
  if grep -q "STATE serve=" /content/gs_iq3xxs.log; then
    echo "=== GSQ DONE ==="
    tail -c 1200 /content/gs_iq3xxs.log
    exit 0
  fi
  if grep -q "ABORT\|Traceback" /content/gs_iq3xxs.log; then
    echo "=== GSQ FAIL ==="
    tail -c 2000 /content/gs_iq3xxs.log
    exit 1
  fi
  sleep 10
done
echo "=== GSQ TIMEOUT ==="
tail -c 1500 /content/gs_iq3xxs.log
exit 2
