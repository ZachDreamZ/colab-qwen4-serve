"""Rotate Colab accounts until a T4 session allocates. Bounded and quiet."""
import subprocess
import sys
import time
from datetime import datetime

ROOT = r"C:\Users\Vendex\AppData\Local\Temp\opencode"
TOKENS = [
    "colab-token-bisu.json",
    "colab-token-carlandrerepulle.json",
    "colab-token-zcraftdev.json",
    "colab-token-xxtheshadowcraft.json",
]


def run(args):
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def log(msg):
    line = "%s %s" % (datetime.now().isoformat(timespec="seconds"), msg)
    print(line, flush=True)
    with open(ROOT + "\\exl3_alloc_loop.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


attempts = int(sys.argv[1]) if len(sys.argv) > 1 else 40
pause = int(sys.argv[2]) if len(sys.argv) > 2 else 180

for i in range(attempts):
    tok = TOKENS[i % len(TOKENS)]
    sw = run([sys.executable, "colab_swap.py", "swap", tok])
    log("attempt %d/%d token=%s swap_rc=%d" % (i + 1, attempts, tok, sw.returncode))
    r = run(["cmd", "/c", "colabx.cmd", "new", "-s", "exl3run", "--gpu", "T4"])
    out = (r.stdout or "") + (r.stderr or "")
    if "READY" in out:
        log("ALLOCATED on %s" % tok)
        print(out[-1000:], flush=True)
        sys.exit(0)
    log("fail rc=%d %s" % (r.returncode, out.strip().splitlines()[-1][:160] if out.strip() else "no output"))
    if i + 1 < attempts:
        time.sleep(pause)

log("EXHAUSTED %d attempts" % attempts)
sys.exit(2)
