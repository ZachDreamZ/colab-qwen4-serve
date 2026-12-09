import glob
import os
import time

base = "/root/.cache/torch_extensions"
now = time.time()
for d in sorted(glob.glob(base + "/*/exllamav3_ext")):
    fs = glob.glob(d + "/*")
    recent = [f for f in fs if 0 <= now - os.path.getmtime(f) < 1200]
    so = [f for f in fs if f.endswith(".so")]
    print(d, "files", len(fs), "recent", len(recent), "so", [os.path.basename(x) for x in so])
    for f in so:
        print("  ", os.path.basename(f), "age_s", round(now - os.path.getmtime(f), 1))
