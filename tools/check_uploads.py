"""Prove every file the automation will upload exists, before a T4 appears.

iq3s_auto.py only reaches its upload loop after a successful allocation, so a
typo in the list would stay invisible during the capacity drought and surface
at the worst moment.
"""
import os

ROOT = r"C:\Users\Vendex\AppData\Local\Temp\opencode"
TOOLS = [
    "gs_stage_iq3s.py", "t4_patch_rows.py", "gate_iq3xxs.py",
    "needle_iq3xxs.py", "deep_iq3xxs.py", "tunnel_iq3xxs.sh",
    "tunnel_verify.sh", "iq3s_pipeline.sh", "iq3s_launch.sh",
]

bad = 0
for name in TOOLS:
    src = os.path.join(ROOT, "colab-serve", "tools", name)
    exists = os.path.exists(src)
    bad += not exists
    print("%-9s %-22s %s" % ("OK" if exists else "MISSING", name,
                             os.path.getsize(src) if exists else "-"))
print("\n%d/%d present" % (len(TOOLS) - bad, len(TOOLS)))
raise SystemExit(1 if bad else 0)
