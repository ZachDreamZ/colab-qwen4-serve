#!/usr/bin/env bash
# Prove the public endpoint answers, through a Cloudflare quick tunnel.
#
# An empty tunnel.url used to be passed straight to curl, which reported 000 --
# indistinguishable from an unreachable host. Treat a missing URL as its own
# outcome so "no tunnel" never gets recorded as a network measurement.
if [ ! -s /content/tunnel.url ]; then
  echo "STATE public_models_http=none tunnel_url=missing"
  exit 1
fi
URL=$(cat /content/tunnel.url)
if [ -z "${API_KEY:-}" ]; then
  echo "STATE public_models_http=none api_key=unset"
  exit 1
fi
CODE=$(curl -s -o /dev/null -w '%{http_code}' -m 25 -H "Authorization: Bearer $API_KEY" "$URL/v1/models")
echo "STATE public_models_http=$CODE"
[ "$CODE" = "200" ] || exit 1
