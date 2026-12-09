#!/usr/bin/env bash
cd /content || exit 1
nohup bash /content/q2kxl_pipeline.sh > /content/q2kxl_pipeline_stdout.log 2>&1 &
echo started pid=$!
