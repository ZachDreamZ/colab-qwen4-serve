#!/usr/bin/env bash
URL=$(cat /content/tunnel.url)
CODE=$(curl -s -o /dev/null -w '%{http_code}' -m 20 -H "Authorization: Bearer ${API_KEY:-change-me}" "$URL/v1/models")
echo "STATE public_models_http=$CODE"
