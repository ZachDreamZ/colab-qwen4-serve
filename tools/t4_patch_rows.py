"""Patch qwen4exp QSA to read only the selected cells at decode.

Why this is the right lever
---------------------------
At decode n_tokens == 1, yet build_attn_qsa hands flash attention the whole
n_kv cache plus a dense f16 mask, so every token scans 200K keys x 10 layers.
ggml_flash_attn_ext_rows already exists and the CUDA kernels honour it:

  fattn.cu:275     n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1]
  fattn-common.cuh:1376  "with kv_rows the kernel reads only the listed rows
                          and row 0 (for padding), so convert only those"

kv_rows is per q-slice (kv_rows->ne[1] == q->ne[3]), so it is only valid when
one token owns the list: decode. Prefill (n_tokens > 1) each token selects
different pools and keeps the dense mask, unchanged.

Dead slots carry an n_kv sentinel; an out-of-range gather cannot be masked
away, so they are folded onto cell 0 and masked with a large negative.

The rows path costs a few extra small ops, and a dense mask is cheaper while the
cache is short, so it only engages above 16K used cells. That makes it a strict
win: stock behaviour below, no depth tax above.

Idempotent: refuses to double-apply.
"""
import os
import subprocess
import sys

SRC = os.environ.get("QSA_SRC", "/content/llama.cpp-b13002/src/models/qwen4exp.cpp")
TAG = "QSA_COMPACT_ROWS_V2"

ROWS_BLOCK = r'''
    // ---- %s: decode reads only the selected cells -------------------------
    // One token selects one list, so the per-slice kv_rows contract holds.
    // Below 16K the dense mask is cheaper than the gather bookkeeping.
    if (n_tokens == 1 && cparams.flash_attn && n_pool*kpool > 16384) {
        ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
                ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens));
        sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
        sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
        GGML_ASSERT(sel_idx->ne[0] == inp_kpool->n_sel);
        ggml_build_forward_expand(gf, sel_idx);

        // a picked pool is live when visible, a tail cell unless it is the sentinel
        ggml_tensor * top_score = ggml_get_rows(ctx0,
                ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k);
        ggml_tensor * live_pool = ggml_clamp(ctx0,
                ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
        live_pool = ggml_reshape_2d(ctx0,
                ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1),
                kpool*n_top_pool, n_tokens);
        ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
        live_tail = ggml_clamp(ctx0,
                ggml_scale_bias(ctx0, live_tail, -1.0f, (float) inp_kpool->n_kv), 0.0f, 1.0f);
        ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0);

        // fold dead slots onto cell 0: an index past n_kv cannot be masked away
        ggml_tensor * rows_f = ggml_mul(ctx0, ggml_cast(ctx0, sel_idx, GGML_TYPE_F32), live);
        ggml_tensor * rows   = ggml_cont(ctx0, ggml_cast(ctx0, rows_f, GGML_TYPE_I32));
        cb(rows, "indexer_rows", il);

        // compact f16 mask, one column per token: 0 live, large negative dead
        ggml_tensor * dead  = ggml_scale_bias(ctx0, live, -1.0f, 1.0f);
        ggml_tensor * cmask = ggml_scale_bias(ctx0, dead, -32768.0f, 0.0f);
        cmask = ggml_cast(ctx0, cmask, type_mask);
        cb(cmask, "indexer_cmask", il);

        static bool logged_rows = false;
        if (!logged_rows) {
            logged_rows = true;
            fprintf(stderr, "[QSA_ROWS] on  n_pool=%%lld kpool=%%lld n_sel=%%lld\n",
                    (long long) n_pool, (long long) kpool, (long long) inp_kpool->n_sel);
        }

        g_qsa_rows = rows;
        return cmask;
    }
    {
        static bool logged_dense = false;
        if (!logged_dense && n_tokens == 1) {
            logged_dense = true;
            fprintf(stderr, "[QSA_ROWS] off n_pool=%%lld kpool=%%lld\n",
                    (long long) n_pool, (long long) kpool);
        }
    }
    // ---- end %s ----------------------------------------------------------
''' % (TAG, TAG)

DENSE_OLD = """    const int64_t n_stream = k->ne[3];
    GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
    sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
    cb(sel, "kq_mask_qsa", il);

    ggml_tensor * cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);"""

DENSE_NEW = """    const int64_t n_stream = k->ne[3];
    ggml_tensor * cur = nullptr;
    if (g_qsa_rows && n_stream == 1) {
        // decode: one row list for one token, no n_kv mask
        GGML_ASSERT(sel->ne[0] == n_sel && sel->ne[1] == q->ne[2]);
        cur = build_attn_mha(q, k, v, sel, g_qsa_rows, nullptr, nullptr, nullptr,
                             nullptr, n_sel, kq_scale, il);
        g_qsa_rows = nullptr;
    } else {
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);
        cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr,
                             nullptr, n_sel, kq_scale, il);
    }"""

ANCHOR = """    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;"""

DECL = """// per-graph row list produced by the QSA selection for the current layer.
// The graph is built serially, so a thread-local is enough and no header changes.
static thread_local ggml_tensor * g_qsa_rows = nullptr;

"""

FUNC = "ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel("


def P(*a):
    s = " ".join(str(x) for x in a)
    sys.stdout.write(s.encode("ascii", "replace").decode("ascii") + "\n")
    sys.stdout.flush()


src = open(SRC).read()

if TAG in src:
    P("already patched, nothing to do")
    sys.exit(0)

# fprintf is used for the one-time [QSA_ROWS] gate line; make the header explicit
if "#include <cstdio>" not in src and "#include <stdio.h>" not in src:
    src = "#include <cstdio>\n" + src
    P("   prepended #include <cstdio>")

for name, needle in [("anchor", ANCHOR), ("dense call", DENSE_OLD), ("function", FUNC)]:
    n = src.count(needle)
    P("   %-11s occurrences=%d" % (name, n))
    if n != 1:
        P("ABORT: expected exactly one %s" % name)
        sys.exit(1)

src = src.replace(DENSE_OLD, DENSE_NEW, 1)
src = src.replace(ANCHOR, ANCHOR + "\n" + ROWS_BLOCK, 1)
src = src.replace(FUNC, DECL + FUNC, 1)

open(SRC, "w").write(src)
P("\n== patch applied ==")
P("   bytes: %d" % len(src))
P("   sanity: g_qsa_rows refs=%d, tag=%d"
  % (src.count("g_qsa_rows"), src.count(TAG)))

P("\n== rebuild libllama only (host build dir, no CUDA templates) ==")
# libllama.so.1 is the only artefact that changes: the graph lives there. The
# prebuilt libggml.so.1 / libggml-cuda.so stay in use, so CUDA is not needed to
# build this target — same commit means the ggml C ABI matches.
subprocess.run("pkill -KILL -f 'make -C build' ; pkill -KILL -f nvcc ; "
               "pkill -KILL -f cc1plus", shell=True)
cfg = subprocess.run(
    "cd /content/llama.cpp-b13002 && cmake -B build-host -DCMAKE_BUILD_TYPE=Release "
    "-DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF "
    "-DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF 2>&1 | tail -4",
    shell=True, capture_output=True, text=True, timeout=900, errors="replace")
for line in ((cfg.stdout or "") + (cfg.stderr or "")).strip().splitlines():
    P("   " + line)

p = subprocess.run("cd /content/llama.cpp-b13002 && make -C build-host -j2 llama 2>&1 | tail -25",
                   shell=True, capture_output=True, text=True, timeout=3600, errors="replace")
out = (p.stdout or "") + (p.stderr or "")
for line in out.strip().splitlines()[-25:]:
    P("   " + line)
P("   returncode=%d" % p.returncode)
if p.returncode != 0:
    P("STATE patch=build-failed")
    sys.exit(1)

P("\n== products ==")
P(subprocess.run("ls -la /content/llama.cpp-b13002/build-host/bin/libllama* "
                 "/content/llama.cpp-b13002/build-host/bin/libggml* 2>&1 | awk '{print $5, $9}'",
                 shell=True, capture_output=True, text=True).stdout.strip())
P("STATE patch=built")
