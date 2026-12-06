"""Is the 23 ms/token floor GPU work, or host page faults on the PLE mmap?

The 21.55 GiB model is mapped with --lazy-mode on / -lm mmap, and the 10.99 GiB
per-layer-token-embedding table is the part that lives on the host (lazy tensors
take lazy_read::buft(), see llama-model-loader.cpp). Every generated token
gathers PLE rows from that table; if those rows are not in the page cache the
gather turns into storage reads, and no amount of GPU tuning can fix it.

The instrument is per-process, not per-device: /proc/<pid>/io read_bytes counts
bytes fetched from storage, including page-fault-driven reads, and it is exact.
/proc/diskstats would miss a FUSE/network mount, so it is not used.

Protocol, no restart, no prefill:
  decode 96 tokens with cache_prompt=true twice.
  sample /proc/<pid>/io and VmRSS around each decode.
The second sample is the headline: the first can still be warming.

The PLE budget is fixed by the GGUF header, not by guesswork:
  ple.ngram_size=3, ple.heads_per_ngram=8 -> 16 gathered rows per token
  ple.conv_kernel=4                       -> 9 conv-history rows
  a row is 128 Q4_0 values (72 B), so one cold row costs one 4 KB page
=> at most 25 cold pages, ~100 KB, per token. More than that is not PLE.

Interpretation:
  pages < 4        -> the table is cached; the floor is GPU-side
  4..40 pages      -> the PLE rows are cold; ms_per_page is the fault cost
  > 40 pages       -> another tensor is read from the file every token

Exits 0 even when /proc is unavailable: this must never break the chain.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

KEY = os.environ.get("API_KEY", "change-me")  # set API_KEY to the serve key
BASE = "http://127.0.0.1:8095"
AUTH = {"Authorization": "Bearer " + KEY, "Content-Type": "application/json"}
LINE = "Line %d: the quick brown fox jumps over the lazy dog; item %d is counted.\n"
# overridable so the /proc parsers can be exercised against a synthetic tree
PROC = os.environ.get("PROC_ROOT", "/proc")

# from the GGUF header: ple.ngram_size=3, ple.heads_per_ngram=8, ple.conv_kernel=4
PLE_ROWS = (3 - 1) * 8
PLE_CONV_ROWS = (4 - 1) * 3
PLE_PAGE_BUDGET = PLE_ROWS + PLE_CONV_ROWS
PAGE = 4096


def classify(bytes_per_tok, kb_per_tok, ms_per_tok):
    pages = max(bytes_per_tok // PAGE, max(0, kb_per_tok) // 4)
    per_page = (ms_per_tok / pages) if pages else 0.0
    if pages < 4:
        verdict = "cached"
    elif pages <= PLE_PAGE_BUDGET + 15:
        verdict = "ple-cold"
    else:
        verdict = "foreign-io"
    return verdict, pages, per_page


def P(*a):
    s = " ".join(str(x) for x in a)
    sys.stdout.write(s.encode("ascii", "replace").decode("ascii") + "\n")
    sys.stdout.flush()


def sh(cmd, t=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=t, errors="replace")
        return ((p.stdout or "") + (p.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def chat(prompt, max_tokens, cache=True, timeout=900, ignore_eos=True):
    body = {"model": "qwen4-35b-a3b-abliterated",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": False,
            "cache_prompt": cache}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=AUTH)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        j = json.loads(r.read())
    tp = j.get("timings", {})
    return {
        "wall": time.time() - t0,
        "ms": tp.get("predicted_per_token_ms") or 0.0,
        "n": tp.get("predicted_n") or max_tokens,
        "ptok": (j.get("usage") or {}).get("prompt_tokens") or 0,
    }


def read_int(path, key):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def meminfo(key):
    return read_int(os.path.join(PROC, "meminfo"), key)


def gguf_rss_kb(pid):
    """Resident pages of the mmap'd GGUF. Mount-independent: Rss counts pages,
    so it proves paging even where a FUSE mount hides reads from read_bytes."""
    tot = 0
    cur = False
    try:
        with open(os.path.join(PROC, str(pid), "smaps"), "r",
                  encoding="utf-8", errors="replace") as f:
            for line in f:
                if line[:1].isalnum() and "-" in line[:20]:
                    cur = ".gguf" in line
                elif cur and line.startswith("Rss:"):
                    tot += int(line.split()[1])
    except OSError:
        return None
    return tot


def sample(pid):
    return {
        "read_bytes": read_int(os.path.join(PROC, str(pid), "io"), "read_bytes"),
        "rchar": read_int(os.path.join(PROC, str(pid), "io"), "rchar"),
        "rss_kb": read_int(os.path.join(PROC, str(pid), "status"), "VmRSS"),
        "cached_kb": meminfo("Cached"),
        "gguf_kb": gguf_rss_kb(pid),
        "t": time.time(),
    }


def main():
    pid = (sh("pgrep -x llama-server").split() or [""])[0]
    if not pid:
        P("no llama-server process, nothing to measure")
        return 0
    a0 = sample(pid)
    if a0["read_bytes"] is None:
        P("pid %s: /proc io unreadable, nothing to measure" % pid)
        return 0
    P("pid=%s rss=%.2f GiB cached=%.2f GiB read_bytes=%d"
      % (pid, (a0["rss_kb"] or 0) / 1048576.0, (a0["cached_kb"] or 0) / 1048576.0,
         a0["read_bytes"]))

    prompt = "".join(LINE % (i, i) for i in range(1, 41))
    try:
        w = chat(prompt, 8)      # establish the prefix in the KV cache
    except Exception as e:
        P("warm failed: " + str(e)[:160])
        return 0
    P("warm ptok=%d" % w["ptok"])

    P("\n== steady decode, cache_prompt=true (no prefill) ==")
    best = None
    for i in (1, 2):
        a = sample(pid)
        try:
            r = chat(prompt, 96)
        except Exception as e:
            P("   round %d failed: %s" % (i, str(e)[:160]))
            continue
        b = sample(pid)
        n = max(1, r["n"])
        dbytes = (b["read_bytes"] or 0) - (a["read_bytes"] or 0)
        drchar = (b["rchar"] or 0) - (a["rchar"] or 0)
        drss = (b["rss_kb"] or 0) - (a["rss_kb"] or 0)
        dgg = ((b["gguf_kb"] or 0) - (a["gguf_kb"] or 0)) if a["gguf_kb"] is not None else 0
        P("   round %d: %d tok in %.1fs  %.2f ms/tok  read %d B/tok  rchar %d B/tok"
          % (i, n, r["wall"], r["ms"], dbytes // n, drchar // n))
        P("            gguf rss %+.0f KiB (%+.2f KB/tok)  total rss %+.0f MiB  ptok=%d"
          % (dgg, dgg / float(n), drss / 1024.0, r["ptok"]))
        if i == 2:
            best = (dbytes // n, dgg // n, r["ms"], n)

    if best is None:
        P("no successful round")
        return 0
    bpt, kbt, ms, _ = best
    verdict, pages, per_page = classify(bpt, kbt, ms)
    why = {"cached": "PLE is cached; the floor is GPU-side",
           "ple-cold": "PLE rows are cold; compare ms/page with disk latency",
           "foreign-io": "not PLE: another tensor is read every token"}[verdict]
    P("\n   %d B/tok from storage, %d KB/tok of new gguf pages, at %.2f ms/token"
      % (bpt, kbt, ms))
    P("   %d pages/tok against a PLE budget of %d, %.2f ms per cold page"
      % (pages, PLE_PAGE_BUDGET, per_page))
    P("   -> " + why)
    P("\nSTATE disk bytes_per_tok=%d gguf_kb_per_tok=%d pages_per_tok=%d ms_per_tok=%.2f ms_per_page=%.2f verdict=%s"
      % (bpt, kbt, pages, ms, per_page, verdict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
