#!/usr/bin/env python3
"""Health check + self heal for the Colab Qwen4 serve.

Checks the local API, restarts llama-server if it is down, checks the cloudflared
quick tunnel, restarts it and rewrites /content/tunnel.url if it is dead.

Prints one machine-readable line:

    STATE serve=200 tunnel=200 url=https://xxx.trycloudflare.com vram=10935/15360 notes=ok

Run it from outside the VM (`colab exec -s t4run -f watchdog.py`) and parse the
STATE line; a change in `url` is the signal to repoint the client.
"""
import os
import re
import subprocess
import time

KEY = os.environ.get("API_KEY", "change-me")
PORT = int(os.environ.get("PORT", 8095))
MODEL = os.environ.get("MODEL", "/content/ad-iq2xxs.gguf")
CTX = os.environ.get("CTX", "204800")
LLAMA = "/content/llama"
ENV = "LD_LIBRARY_PATH=%s:/usr/lib64-nvidia" % LLAMA

SERVE_CMD = (
    "cd /content && setsid nohup env " + ENV + " ./llama/llama-server "
    "-m " + MODEL + " --alias qwen4-35b-a3b-abliterated "
    "--host 127.0.0.1 --port " + str(PORT) + " --api-key " + KEY + " "
    "--jinja -ngl 99 --lazy-mode on -lm mmap -fa on -ctk q8_0 -ctv q8_0 "
    "-c " + CTX + " -np 1 --no-warmup -t 4 --no-mmproj "
    "--chat-template-kwargs '{\"reasoning_effort\":\"off\",\"enable_thinking\":false}' "
    "> /content/serve.log 2>&1 < /dev/null & echo started"
)


def sh(cmd, t=200):
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=t, errors="replace")
    return ((p.stdout or "") + (p.stderr or "")).strip()


def http_code(url, t=15):
    return sh("curl -s -o /dev/null -w '%%{http_code}' -m %d "
              "-H 'Authorization: Bearer %s' %s" % (t, KEY, url))


def serve_up():
    return http_code("http://127.0.0.1:%d/v1/models" % PORT, 10) == "200"


def start_serve():
    sh("pkill -f 'llama-server' 2>/dev/null; sleep 2")
    sh(SERVE_CMD)
    for _ in range(36):
        time.sleep(10)
        if serve_up():
            return True
        log = sh("tail -6 /content/serve.log")
        if re.search(r"error|failed|abort|out of memory", log, re.I):
            break
    return serve_up()


def tunnel_url():
    try:
        u = open("/content/tunnel.url").read().strip()
        return u if u.startswith("https://") else ""
    except OSError:
        return ""


def start_tunnel():
    sh("pkill -f 'cloudflared tunnel' 2>/dev/null; sleep 1")
    sh("rm -f /content/tunnel.log")
    sh("nohup /content/cloudflared tunnel --url http://127.0.0.1:%d "
       "--no-autoupdate > /content/tunnel.log 2>&1 & echo started" % PORT)
    for _ in range(40):
        time.sleep(2)
        u = sh("grep -oE 'https://[a-z0-9-]+\\.trycloudflare\\.com' "
               "/content/tunnel.log | tail -1")
        if u:
            open("/content/tunnel.url", "w").write(u + "\n")
            return u
    return ""


def main():
    notes = []
    ok = serve_up()
    if not ok:
        notes.append("serve-restart")
        ok = start_serve()

    url, tun = tunnel_url(), "none"
    if ok and url:
        tun = http_code(url + "/v1/models", 20)
        if tun != "200":
            notes.append("tunnel-restart")
            url = start_tunnel() or url
            tun = http_code(url + "/v1/models", 20) if url else "none"
    elif ok:
        notes.append("tunnel-create")
        url = start_tunnel()
        tun = http_code(url + "/v1/models", 20) if url else "none"

    vram = sh("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader")
    print("STATE serve=%s tunnel=%s url=%s vram=%s notes=%s" % (
        "200" if ok else "down", tun, url or "none",
        vram.replace(",", "/"), ",".join(notes) or "ok"))
    if notes:
        print(sh("tail -10 /content/serve.log")[-1500:])


if __name__ == "__main__":
    main()
