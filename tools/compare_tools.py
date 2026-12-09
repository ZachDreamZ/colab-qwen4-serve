"""Compare the loose tool copies in the run root with the git-tracked ones.

The automation uploads a mix of both locations, so a fix committed to
colab-serve/tools/ can be silently ignored if a stale copy sits in the root.
Prints one line per pair: name, sizes, and whether the bytes match.
"""
import hashlib
import os

ROOT = r"C:\Users\Vendex\AppData\Local\Temp\opencode"
REPO = os.path.join(ROOT, "colab-serve", "tools")

NAMES = [
    "gs_stage_iq3s.py", "t4_patch_rows.py", "gate_iq3xxs.py",
    "needle_iq3xxs.py", "deep_iq3xxs.py", "tunnel_iq3xxs.sh",
    "tunnel_verify.sh", "iq3s_pipeline.sh", "iq3s_launch.sh",
]


def digest(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:12]


print("%-22s %10s %10s  %s" % ("file", "root", "repo", "state"))
for name in NAMES:
    a, b = os.path.join(ROOT, name), os.path.join(REPO, name)
    ok_a, ok_b = os.path.exists(a), os.path.exists(b)
    sa = os.path.getsize(a) if ok_a else None
    sb = os.path.getsize(b) if ok_b else None
    if ok_a and ok_b:
        state = "SAME" if digest(a) == digest(b) else "DIVERGED"
    elif ok_b:
        state = "repo only"
    else:
        state = "root only"
    print("%-22s %10s %10s  %s" % (name, sa, sb, state))
