#!/usr/bin/env python3
"""DFlash2 acceptance study, part 3: the drafter in numpy (FP32), replayed over the dumped greedy answers.

    PYTHONPATH=../llama.cpp-v1.1.1/gguf-py .venv/bin/python rdna3/dflash/sim.py \
        --taps ../bench/dflash/taps --dflash ../data/models/Qwen4-35B-A3B/dflash2 \
        --gguf ../data/models/Qwen4-35B-A3B/UD-IQ4_XS/<shard 1>.gguf --out ../bench/dflash/result.json

The drafter follows qwengine's kernels (src/kernels/dflash/dflash.cu, src/model/forward.cpp dflash_*), full-vocabulary
head (its --dflash-full-head mode): context rows = fc(5 taps) -> hidden_norm -> per layer k/v (k_norm, NeoX RoPE 1e7);
block = embed(anchor), embed(<|MASK|>) x 7 at positions F..F+7; per layer: input norm, dynamic 2-tap grouped conv
(side 0), q/k/v (q_norm/k_norm, RoPE), causal sliding-window GQA over context + block, o_proj, conv side 1 + residual,
post-attention norm, the same conv around a SwiGLU MLP; final norm; the target's lm_head (output.weight); top-16 per
slot and the candidate-selector walk (greedy).  Embedding and lm_head come from the GGUF the answers were made with.

A round at frontier F: the target has processed positions < F, the anchor (the target's token at F) is known, the
drafter proposes F+1..F+7; accepted = the longest prefix equal to the greedy answer; the round yields accepted + 1
tokens (the target's own next token).  Repeated over each answer.  Also reported with the window capped at k drafts
(k = 3 is this engine's --spec 3).
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

H, NQ, NKV, HD, WIN, B = 2048, 16, 2, 128, 2048, 8
EPS = 1e-6
MASK = 248077


def load_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
        base = 8 + n
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        assert v["dtype"] == "BF16"
        u = np.frombuffer(raw[base + a: base + b], dtype=np.uint16).astype(np.uint32) << 16
        out[k] = u.view(np.float32).reshape(v["shape"])
    return out


def gguf_tensor(path, name, cache):
    c = Path(cache) / (name + ".f16.npy")
    if c.exists():
        return np.load(c).astype(np.float32)
    import gguf
    from gguf import quants
    r = gguf.GGUFReader(path)
    t = next(t for t in r.tensors if t.name == name)
    v = quants.dequantize(np.asarray(t.data), t.tensor_type).reshape(-1, int(t.shape[0]))
    c.parent.mkdir(parents=True, exist_ok=True)
    np.save(c, v.astype(np.float16))
    return v.astype(np.float32)


def rms(x, w):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w


INV_FREQ = 1e7 ** (-np.arange(0, HD, 2, dtype=np.float64) / HD)   # 64 pairs


def rope(x, pos):
    """x (n, heads, 128) at positions pos (n,): NeoX halves (pair i = dims i and i + 64)."""
    ang = pos[:, None].astype(np.float64) * INV_FREQ[None, :]
    c, s = np.cos(ang).astype(np.float32)[:, None, :], np.sin(ang).astype(np.float32)[:, None, :]
    a, b = x[..., :64], x[..., 64:]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


class Drafter:
    def __init__(self, W, embed, lm_head):
        self.W, self.embed, self.lm = W, embed, lm_head
        self.L = []
        for l in range(5):
            p = f"layers.{l}."
            g = lambda k: W[p + k]
            self.L.append({
                "ln1": g("input_layernorm.weight"), "ln2": g("post_attention_layernorm.weight"),
                "qn": g("self_attn.q_norm.weight"), "kn": g("self_attn.k_norm.weight"),
                "qkv": np.concatenate([g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight"),
                                       g("self_attn.v_proj.weight")]).T.copy(),
                "kv": np.concatenate([g("self_attn.k_proj.weight"), g("self_attn.v_proj.weight")]).T.copy(),
                "o": g("self_attn.o_proj.weight").T.copy(),
                "gu": np.concatenate([g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")]).T.copy(),
                "down": g("mlp.down_proj.weight").T.copy(),
                "ac_b": g("attention_conv.base_kernel"), "ac_p": g("attention_conv.kernel_projection.weight").T.copy(),
                "mc_b": g("mlp_conv.base_kernel"), "mc_p": g("mlp_conv.kernel_projection.weight").T.copy(),
            })
        self.fc = W["fc.weight"].T.copy()
        self.hn, self.norm = W["hidden_norm.weight"], W["norm.weight"]
        self.sel = W["candidate_selector.hidden_projection.weight"].T.copy()
        self.pred_cb = W["candidate_selector.predecessor_codebook"]
        self.succ_cb = W["candidate_selector.successor_codebook"]

    def context(self, taps):
        """taps (T, 5, 2048) -> per layer (K (T,2,128) roped at 0..T-1, V (T,2,128))."""
        T = taps.shape[0]
        ctx = rms(taps.reshape(T, 5 * H).astype(np.float32) @ self.fc, self.hn)
        pos = np.arange(T)
        out = []
        for L in self.L:
            kv = ctx @ L["kv"]
            k = rms(kv[:, :NKV * HD].reshape(T, NKV, HD), L["kn"])
            out.append((rope(k, pos), kv[:, NKV * HD:].reshape(T, NKV, HD)))
        return out

    @staticmethod
    def conv(x, proj, base, side):
        """dynamic grouped 2-tap conv along the block rows: (base[side][tap] + proj[side][tap][group]) * x[t - tap]."""
        d0 = np.repeat(proj[:, (2 * side) * 128:(2 * side + 1) * 128], 16, axis=1)
        d1 = np.repeat(proj[:, (2 * side + 1) * 128:(2 * side + 2) * 128], 16, axis=1)
        y = (base[side, 0][None] + d0) * x
        y[1:] += (base[side, 1][None] + d1[1:]) * x[:-1]
        return y

    def draft(self, ctxkv, F, anchor):
        x = self.embed[[anchor] + [MASK] * (B - 1)].copy()
        n = rms(x, self.L[0]["ln1"])
        posb = F + np.arange(B)
        c0 = max(0, F - (WIN - 1))
        for li, L in enumerate(self.L):
            proj = n @ L["ac_p"]
            ci = self.conv(n, proj, L["ac_b"], 0)
            qkv = ci @ L["qkv"]
            q = rope(rms(qkv[:, :H].reshape(B, NQ, HD), L["qn"]), posb)
            k = rope(rms(qkv[:, H:H + NKV * HD].reshape(B, NKV, HD), L["kn"]), posb)
            v = qkv[:, H + NKV * HD:].reshape(B, NKV, HD)
            Kc, Vc = ctxkv[li]
            K = np.concatenate([Kc[c0:F], k])                     # (C + 8, 2, 128)
            V = np.concatenate([Vc[c0:F], v])
            C = F - c0
            att = np.empty((B, NQ, HD), np.float32)
            for t in range(B):
                lo = max(0, (F + t) - (WIN - 1)) - c0              # sliding window of this query
                keys = slice(lo, C + t + 1)                        # context in window + block rows 0..t (causal)
                for kh in range(NKV):
                    qh = q[t, kh * 8:(kh + 1) * 8]                 # (8, 128)
                    s = qh @ K[keys, kh].T * (HD ** -0.5)
                    s = np.exp(s - s.max(-1, keepdims=True))
                    s /= s.sum(-1, keepdims=True)
                    att[t, kh * 8:(kh + 1) * 8] = s @ V[keys, kh]
            sub = att.reshape(B, H) @ L["o"]
            x = x + self.conv(sub, proj, L["ac_b"], 1)
            n = rms(x, L["ln2"])
            proj = n @ L["mc_p"]
            ci = self.conv(n, proj, L["mc_b"], 0)
            gu = ci @ L["gu"]
            g, u = gu[:, :6144], gu[:, 6144:]
            h = g / (1 + np.exp(-g)) * u
            x = x + self.conv(h @ L["down"], proj, L["mc_b"], 1)
            n = rms(x, self.L[li + 1]["ln1"] if li < 4 else self.norm)
        self.last_rows = n                                         # the 8 final normalized rows (the parity case's reference)
        hn = n[1:]                                                 # 7 mask rows
        logits = hn @ self.lm.T
        top = np.argpartition(-logits, 16, axis=1)[:, :16]
        topv = np.take_along_axis(logits, top, 1)
        order = np.argsort(-topv, axis=1, kind="stable")
        top, topv = np.take_along_axis(top, order, 1), np.take_along_axis(topv, order, 1)
        vmap = getattr(self, "vmap", None)                         # a head over a vocabulary subset: column -> token id
        if vmap is not None:
            top = vmap[top]
        gp = hn @ self.sel                                         # (7, 256)
        pred, drafts, plain, probs = anchor, [], [int(t) for t in top[:, 0]], []
        for i in range(B - 1):
            sc = topv[i] + (self.pred_cb[pred] * gp[i]) @ self.succ_cb[top[i]].T
            j = int(np.argmax(sc))
            e = np.exp(sc - sc.max())
            probs.append(float(e[j] / e.sum()))
            pred = int(top[i][j])
            drafts.append(pred)
        self.last_probs = probs
        return drafts, plain


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taps", required=True)
    ap.add_argument("--dflash", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cache = a.cache or str(Path(a.taps).parent / "cache")
    W = load_st(Path(a.dflash) / "model.safetensors")
    embed = gguf_tensor(a.gguf, "token_embd.weight", cache)
    lm = gguf_tensor(a.gguf, "output.weight", cache)
    D = Drafter(W, embed, lm)
    index = json.loads((Path(a.taps) / "index.json").read_text())["segments"]
    caps = [3, 5, 7]
    results = []
    for seg in index:
        if a.only and a.only not in seg["name"]:
            continue
        toks = np.fromfile(Path(a.taps) / (seg["name"] + ".tok"), dtype=np.int32)
        T, P = len(toks), seg["n_prompt"]
        taps = np.fromfile(Path(a.taps) / (seg["name"] + ".taps"), dtype=np.float16).reshape(T, 5, H)
        ctxkv = D.context(taps)
        cache_d = {}

        def drafts_at(F):
            if F not in cache_d:
                cache_d[F] = D.draft(ctxkv, F, int(toks[F]))
            return cache_d[F]

        seg_res = {"name": seg["name"], "kind": seg["kind"], "n_prompt": P, "n_answer": T - P}
        for cap in caps:
            for mode in ("selector", "plain"):
                F, rounds, gained, hist = P, 0, 0, [0] * 8
                while F + 1 < T:
                    d = drafts_at(F)[0 if mode == "selector" else 1][:cap]
                    acc = 0
                    while acc < len(d) and F + 1 + acc < T and d[acc] == toks[F + 1 + acc]:
                        acc += 1
                    rounds += 1
                    hist[acc] += 1
                    gained += acc + 1
                    F += acc + 1
                seg_res[f"{mode}_k{cap}"] = {"rounds": rounds, "tokens": gained, "tok_per_round": gained / rounds,
                                            "accept_hist": hist}
        results.append(seg_res)
        s = seg_res
        print(f"{s['name']:26} {s['kind']:8} tok/round k3 {s['selector_k3']['tok_per_round']:.2f}  "
              f"k5 {s['selector_k5']['tok_per_round']:.2f}  k7 {s['selector_k7']['tok_per_round']:.2f}  "
              f"(no selector k7 {s['plain_k7']['tok_per_round']:.2f})", flush=True)
    summary = {}
    for kind in ("english", "code", "all"):
        for group, pref in (("xbench", "xbench"), ("chat", "chat"), ("all", "")):
            rs = [r for r in results if (kind == "all" or r["kind"] == kind) and r["name"].startswith(pref)]
            if not rs:
                continue
            summary[f"{group}/{kind}"] = {f"{m}_k{c}": sum(r[f"{m}_k{c}"]["tokens"] for r in rs) /
                                          sum(r[f"{m}_k{c}"]["rounds"] for r in rs)
                                          for c in caps for m in ("selector", "plain")}
    print("\ntokens per round (summed over the group)")
    for k, v in summary.items():
        print(f"  {k:18} k3 {v['selector_k3']:.2f}  k5 {v['selector_k5']:.2f}  k7 {v['selector_k7']:.2f}"
              f"   no-selector k7 {v['plain_k7']:.2f}")
    Path(a.out).write_text(json.dumps({"segments": results, "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
