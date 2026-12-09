#!/usr/bin/env bash
export UB=128 TYPE_K=q4_0 TYPE_V=q4_0 API_KEY=${API_KEY:-change-me}
bash /content/serve.sh 98304
