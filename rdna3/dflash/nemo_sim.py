#!/usr/bin/env python3
"""NemoChonk's DFlash2 drafters replayed offline over answers the engine wrote: tokens a verify step for chains and trees.

    # 1. the answers and the drafter's inputs (engine command `dftaps`, see ncx_main.cu), then every position's draft:
    PYTHONPATH=../llama.cpp-v1.1.1/gguf-py python rdna3/dflash/nemo_sim.py dump --taps DIR --dflash DIR --gguf FILE --out DIR
    # 2. policies, seconds:
    python rdna3/dflash/nemo_sim.py sim --taps DIR --out DIR

A draft counts only if it is the token the answer has at that place (the engine samples first and compares), so the answers
written at temperature 1 give the acceptance at temperature 1.  Same drafter layout as sim.py (Qwen4), other sizes.
"""
import argparse, heapq, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

H, NQ, NKV, HD, WIN, B, G, EPS, MASK = 3072, 16, 2, 128, 2048, 16, 192, 1e-6, 999
FREQ = 1e4 ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)


def bf(u):
    return (u.astype(np.uint32) << 16).view(np.float32)


def load_st(path):
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    n = int(raw[:8].view(np.uint64)[0])
    head = json.loads(bytes(raw[8:8 + n]))
    return {k: bf(np.frombuffer(raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]], np.uint16)).reshape(v["shape"])
            for k, v in head.items() if k != "__metadata__"}


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


def rope(x, pos):
    a = pos[:, None] * FREQ[None]
    c, s = np.cos(a).astype(np.float32)[:, None], np.sin(a).astype(np.float32)[:, None]
    p, q = x[..., :64], x[..., 64:]
    return np.concatenate([p * c - q * s, q * c + p * s], -1)


def conv(x, proj, base, side):
    d = [np.repeat(proj[:, (2 * side + t) * G:(2 * side + t + 1) * G], 16, 1) for t in (0, 1)]
    y = (base[side, 0] + d[0]) * x
    y[1:] += (base[side, 1] + d[1][1:]) * x[:-1]
    return y


W = CTX = EMB = TOK = None


def block_rows(F):
    """the block's 16 final rows with the anchor at position F (positions < F are context)"""
    x = np.concatenate([EMB[TOK[F]][None], np.repeat(EMB[MASK][None], B - 1, 0)]).astype(np.float32)
    pos, c0 = F + np.arange(B), max(0, F - (WIN - 1))
    for li in range(5):
        g = lambda k: W[f"layers.{li}.{k}"]
        n = rms(x, g("input_layernorm.weight"))
        proj = n @ g("attention_conv.kernel_projection.weight").T
        ci = conv(n, proj, g("attention_conv.base_kernel"), 0)
        q = rope(rms((ci @ g("self_attn.q_proj.weight").T).reshape(B, NQ, HD), g("self_attn.q_norm.weight")), pos)
        k = rope(rms((ci @ g("self_attn.k_proj.weight").T).reshape(B, NKV, HD), g("self_attn.k_norm.weight")), pos)
        v = (ci @ g("self_attn.v_proj.weight").T).reshape(B, NKV, HD)
        K, V = np.concatenate([CTX[li][0][c0:F], k]), np.concatenate([CTX[li][1][c0:F], v])
        kp = c0 + np.arange(len(K))
        ok = (kp[None] <= pos[:, None]) & (kp[None] > pos[:, None] - WIN)
        att = np.empty((B, NQ, HD), np.float32)
        for h in range(NKV):
            s = np.einsum("bhd,kd->hbk", q[:, h * 8:h * 8 + 8], K[:, h], optimize=True) * HD ** -0.5
            s = np.where(ok[None], s, -np.inf)
            s = np.exp(s - s.max(-1, keepdims=True))
            att[:, h * 8:h * 8 + 8] = ((s / s.sum(-1, keepdims=True)) @ V[:, h]).transpose(1, 0, 2)
        x = x + conv(att.reshape(B, NQ * HD) @ g("self_attn.o_proj.weight").T, proj, g("attention_conv.base_kernel"), 1)
        n = rms(x, g("post_attention_layernorm.weight"))
        proj = n @ g("mlp_conv.kernel_projection.weight").T
        ci = conv(n, proj, g("mlp_conv.base_kernel"), 0)
        a = ci @ g("mlp.gate_proj.weight").T
        x = x + conv((a / (1 + np.exp(-a)) * (ci @ g("mlp.up_proj.weight").T)) @ g("mlp.down_proj.weight").T, proj, g("mlp_conv.base_kernel"), 1)
    return rms(x, W["norm.weight"])[1:]


def one_thread():
    """a worker's matrix products on one core (the pool already uses the cores)"""
    import ctypes, glob
    for f in glob.glob(str(Path(np.__file__).parent.parent / "numpy.libs" / "libscipy_openblas*")):
        ctypes.CDLL(f).scipy_openblas_set_num_threads64_(1)


def answers(taps):
    for f in sorted(Path(taps).glob("*.tok")):
        yield f.stem, np.fromfile(f, np.int32)


def dump(a):
    global W, CTX, EMB, TOK
    import gguf
    from gguf import quants
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    W = load_st(Path(a.dflash) / "model.safetensors")
    ten = {t.name: t for t in gguf.GGUFReader(a.gguf).tensors if t.name in ("token_embd.weight", "output.weight")}
    get = lambda n: quants.dequantize(np.asarray(ten[n].data), ten[n].tensor_type).reshape(-1, H).astype(np.float32)
    EMB, lm = get("token_embd.weight"), get("output.weight")[:a.rows]
    K = W["candidate_selector.hidden_projection.weight"].T
    np.savez(out / "books.npz", pred=W["candidate_selector.predecessor_codebook"].astype(np.float16), succ=W["candidate_selector.successor_codebook"].astype(np.float16))
    for name, tok in answers(a.taps):
        if (out / f"{name}.npz").exists():
            continue
        t0, P = time.time(), int(json.loads((Path(a.taps) / "prompts.json").read_text())[name])
        taps = bf(np.fromfile(Path(a.taps) / f"{name}.taps", np.uint16)).reshape(len(tok), 5 * H)
        TOK, CTX = tok, []
        c = rms(taps @ W["fc.weight"].T, W["hidden_norm.weight"])
        for li in range(5):
            g = lambda k: W[f"layers.{li}.self_attn.{k}.weight"]
            CTX.append((rope(rms((c @ g("k_proj").T).reshape(-1, NKV, HD), g("k_norm")), np.arange(len(tok))), (c @ g("v_proj").T).reshape(-1, NKV, HD)))
        Fs = list(range(P, len(tok) - 1))
        with ProcessPoolExecutor(a.procs, initializer=one_thread) as ex:
            rows = np.stack(list(ex.map(block_rows, Fs, chunksize=4)))
        flat = rows.reshape(-1, H)
        ids, val = [], []
        for o in range(0, len(flat), 512):
            l = flat[o:o + 512] @ lm.T
            i = np.argpartition(-l, 32, 1)[:, :32]
            v = np.take_along_axis(l, i, 1)
            od = np.argsort(-v, 1)
            ids.append(np.take_along_axis(i, od, 1)), val.append(np.take_along_axis(v, od, 1))
        sh = (len(Fs), B - 1, 32)
        np.savez(out / f"{name}.npz", F=Fs, ids=np.concatenate(ids).reshape(sh), val=np.concatenate(val).reshape(sh), gp=(flat @ K).reshape(len(Fs), B - 1, 256))
        first = np.concatenate(ids).reshape(sh)[:, 0, 0]
        print(f"{name}: {len(Fs)} positions, first draft right {np.mean(first == tok[P + 1:]):.3f}, {time.time() - t0:.0f}s", flush=True)


def sim(a):
    bk = np.load(Path(a.out) / "books.npz")
    pred, succ = bk["pred"].astype(np.float32), bk["succ"].astype(np.float32)
    # policy: (name, max nodes, children per node, least path probability); step cost = base + per-row x rows
    pol = [(f"{k} {n} p>{t}", n, w, t) for k, w in (("chain", 1), ("tree", 32)) for n in (3, 5, 7, 11, 15) for t in (0.0, 0.1, 0.2, 0.35)]
    tot = {}
    for name, tok in answers(a.taps):
        if not (Path(a.out) / f"{name}.npz").exists():
            continue
        z = np.load(Path(a.out) / f"{name}.npz")
        ids, val, gp, P = z["ids"], z["val"], z["gp"], int(z["F"][0])
        kind = name.split("-")[-1]
        memo = {}

        def kids(i, d, p):
            if (i, d, p) not in memo:
                s = val[i, d] + (pred[p] * gp[i, d]) @ succ[ids[i, d]].T
                s = np.exp(s - s.max())
                s /= s.sum()
                o = np.argsort(-s)[:15]
                memo[i, d, p] = [(float(s[c]), int(ids[i, d, c])) for c in o]
            return memo[i, d, p]

        for pn, N, w, thr in pol:
            F, rounds, rows = P, 0, 0
            while F + 1 < len(tok):
                i, heap, n, tree = F - P, [], 0, set()
                push = lambda pr, path: [heapq.heappush(heap, (-pr * q, path + (t,))) for q, t in kids(i, len(path), path[-1] if path else int(tok[F]))[:w] if pr * q >= thr]
                push(1.0, ())
                while heap and n < N:
                    pr, path = heapq.heappop(heap)
                    tree.add(path)
                    n += 1
                    if len(path) < B - 1:
                        push(-pr, path)
                acc = 0
                while F + 2 + acc <= len(tok) - 1 and tuple(int(t) for t in tok[F + 1:F + 2 + acc]) in tree:
                    acc += 1
                rounds, rows, F = rounds + 1, rows + n + 1, F + acc + 1
            r = tot.setdefault((kind, pn), [0, 0, 0])
            r[0] += len(tok) - 1 - P; r[1] += rounds; r[2] += rows
    kinds = sorted({k for k, _ in tot})
    print(f"{'policy':18}" + "".join(f"{k + ' tok/step rows':>26}{'tok/s':>7}" for k in kinds))
    for pn, *_ in pol:
        print(f"{pn:18}" + "".join("{:>20.2f}{:>6.1f}{:>7.0f}".format(t / r, w / r, 1000 * t / (r * (a.base + a.draft) + w * a.row)) for t, r, w in (tot[k, pn] for k in kinds)))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["dump", "sim"])
for o in ("--taps", "--dflash", "--gguf", "--out"):
    ap.add_argument(o)
ap.add_argument("--procs", type=int, default=14)
ap.add_argument("--rows", type=int, default=262144, help="rows of the output head the drafter searches")
ap.add_argument("--base", type=float, default=6.6, help="ms a verify step costs besides its rows")
ap.add_argument("--row", type=float, default=1.28, help="ms a verified row costs")
ap.add_argument("--draft", type=float, default=2.0, help="ms a draft costs")
if __name__ == "__main__":
    a = ap.parse_args()
    dump(a) if a.cmd == "dump" else sim(a)
