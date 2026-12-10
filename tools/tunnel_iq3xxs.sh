#!/usr/bin/env bash
# Start a Cloudflare quick tunnel to the local llama-server and record its URL.
#
# Anonymous quick tunnels are rate limited ("429 Tunnelstore request failed"),
# so a missing URL is a real failure and must be reported as one: the caller
# previously got an empty tunnel.url and curl replied 000, which reads like a
# network fault rather than "no tunnel was ever created".
cd /content || exit 1
if [ ! -x /content/cloudflared ]; then
  curl -sL -o /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x /content/cloudflared
fi
pkill -f 'cloudflared tunnel' 2>/dev/null || true
rm -f /content/tunnel.url
: > /content/tunnel.log
nohup /content/cloudflared tunnel --url http://127.0.0.1:8095 --no-autoupdate --protocol http2 > /content/tunnel.log 2>&1 &
echo "started pid=$!"

# Poll for the URL instead of a fixed 20 s sleep: provisioning varies and a
# fixed sleep either overshoots or reports a tunnel that is still coming up.
URL=""
for _ in $(seq 1 15); do
  URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /content/tunnel.log | tail -1)
  [ -n "$URL" ] && break
  sleep 4
done

if [ -z "$URL" ]; then
  echo "STATE tunnel_error=no-url"
  grep -m1 -oE 'quick tunnel provisioning failed[^\n]*' /content/tunnel.log \
    || tail -n 3 /content/tunnel.log
  exit 1
fi
printf '%s\n' "$URL" > /content/tunnel.url
echo "STATE tunnel_url=$URL"
