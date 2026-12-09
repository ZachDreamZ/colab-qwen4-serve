#!/usr/bin/env bash
cd /content || exit 1
nohup bash /content/iq3s_pipeline.sh > /content/iq3s_pipeline_stdout.log 2>&1 &
echo started pid=$!
