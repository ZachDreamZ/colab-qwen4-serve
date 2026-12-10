"""One idempotent IQ3_S allocation+pipeline tick for the 15-minute automation."""
import os
import subprocess
import time

ROOT = r"C:\Users\Vendex\AppData\Local\Temp\opencode"
PY = r"C:\Python314\python.exe"
TOKENS = [
    "colab-token-bisu.json",
    "colab-token-carlandrerepulle.json",
    "colab-token-zcraftdev.json",
    "colab-token-xxtheshadowcraft.json",
]


def run(args, timeout=900, env=None):
    try:
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True,
                              timeout=timeout, env=env,
                              encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return None


def log(msg):
    print(time.strftime("%Y-%m-%dT%H:%M:%S") + " " + msg, flush=True)


s = run(["cmd", "/c", "colabx.cmd", "sessions"], 120)
out = (s.stdout or "") + (s.stderr or "") if s else ""
if s and s.returncode == 0 and "No active sessions" not in out:
    log("TICK skip: session already active")
    raise SystemExit(0)

tok = TOKENS[(int(time.time()) // 900) % len(TOKENS)]
# The swap shells out to Google for the account email, so it needs a network
# timeout and a retry of its own; a transient failure here used to be logged
# and then ignored, leaving the previous account's token in place.
swapped = False
for s_attempt in range(1, 3):
    r = run([PY, "colab_swap.py", "swap", tok], 180)
    rc = r.returncode if r else "timeout"
    log("TICK swap %s rc=%s attempt=%d" % (tok, rc, s_attempt))
    if rc == 0:
        swapped = True
        break
    time.sleep(15)
if not swapped:
    # Never allocate on an unknown account: the whole point of rotating is to
    # spread attempts, so a silent fallback would keep hammering one account.
    log("TICK abort: token swap failed; not allocating")
    raise SystemExit(1)

# Capacity opens and closes within seconds, so one attempt per 5-minute tick
# wastes the window. Retry inside the tick and log the full error line: the
# 503 text names two causes (unaccepted ToS vs capacity) and truncating it
# hides which one applies. Two attempts with a 30 s pause take ~3 minutes, so
# the tick still finishes inside its own 5-minute slot.
#
# The CLI retries a 503 internally (COLAB_CLI_ASSIGN_RETRIES=3, backoff 10s,
# doubling). Measured on 2026-12-10, that retry chain can end in
# "Service Unavailable" followed by ConnectionResetError 10054 during the
# reconcile GET. OUTER_ATTEMPTS=1 makes each attempt a single POST, so a reset
# fails fast and the outer loop rotates account and retries instead of racing
# the same broken connection four times.
env = dict(os.environ, COLAB_CLI_ASSIGN_RETRIES="0")
OUTER_ATTEMPTS = 3
aout = ""
for attempt in range(1, OUTER_ATTEMPTS + 1):
    a = run(["cmd", "/c", "colabx.cmd", "new", "-s", "exl3run", "--gpu", "T4"],
            300, env=env)
    aout = ((a.stdout or "") + (a.stderr or "")) if a else "timeout"
    if "READY" in aout:
        break
    lines = [ln.strip() for ln in aout.splitlines() if ln.strip()]
    log("TICK attempt %d/%d no T4: %s"
        % (attempt, OUTER_ATTEMPTS, lines[-1] if lines else "no output"))
    if attempt < OUTER_ATTEMPTS:
        time.sleep(20)
        nxt = TOKENS[(int(time.time()) // 900) % len(TOKENS)]
        if nxt != tok:
            tok = nxt
            run([PY, "colab_swap.py", "swap", tok], 180)
            log("TICK rotated to %s" % tok)
if "READY" not in aout:
    raise SystemExit(1)
log("TICK ALLOCATED")

# Upload from colab-serve\tools, the git-tracked source of truth. The loose
# copies in the run root drifted once already: the root gate hardcoded the
# IQ3_XXS alias and the old Fibonacci prompt, so an IQ3_S run would have
# queried the wrong model and failed its gate no matter how it loaded.
TOOLS = [
    "gs_stage_iq3s.py", "t4_patch_rows.py", "gate_iq3xxs.py",
    "needle_iq3xxs.py", "deep_iq3xxs.py", "tunnel_iq3xxs.sh",
    "tunnel_verify.sh", "iq3s_pipeline.sh", "iq3s_launch.sh",
]
files = [(os.path.join("colab-serve", "tools", n), "/content/" + n) for n in TOOLS]
for src, dst in files:
    if not os.path.exists(os.path.join(ROOT, src)):
        log("TICK missing local file " + src)
        raise SystemExit(2)
    u = run(["cmd", "/c", "colabx.cmd", "upload", "-s", "exl3run", src, dst], 300)
    log("TICK upload %s rc=%s" % (src, u.returncode if u else "timeout"))
    if not u or u.returncode != 0:
        raise SystemExit(3)

g = run(["cmd", "/c", "colabx.cmd", "ssh", "-s", "exl3run", "--", "bash", "/content/iq3s_launch.sh"], 300)
log("TICK launched rc=%s" % (g.returncode if g else "timeout"))
