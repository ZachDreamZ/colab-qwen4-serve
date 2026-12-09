#!/usr/bin/env bash
cd /content || exit 1
if [ ! -x /content/cloudflared ]; then
  curl -sL -o /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod +x /content/cloudflared
fi
pkill -f 'cloudflared tunnel' 2>/dev/null || true
nohup /content/cloudflared tunnel --url http://127.0.0.1:8095 --no-autoupdate --protocol http2 > /content/tunnel.log 2>&1 &
echo started pid=$!
sleep 20
grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' /content/tunnel.log | tail -1 > /content/tunnel.url
echo "STATE tunnel_url=$(cat /content/tunnel.url)"
