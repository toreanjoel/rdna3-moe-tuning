#!/usr/bin/env python3
"""A parity case for the engine's Qwen4 DFlash2 drafter (src/core/dflash2_parity.cpp) from the acceptance study's real data:
2048 tap rows of a dumped answer (bench/dflash/taps), the anchor at the frontier, the embedding rows of the anchor and <|MASK|>,
the output head restricted to the 65K draft vocabulary as Q8_0 rows, and sim.py's answer computed with that same Q8_0 head.

    .venv/bin/python rdna3/dflash/mk_parity_case.py --taps ../bench/dflash/taps --seg xbench-code-4096-r0 --at 300 \\
        --dflash ../data/models/Qwen4-35B-A3B/dflash2 --vocab ../data/mtp/qwen4-35b/rt-q8_0/draft_vocab.bin --out case.bin

Format (int32 / f32 little endian): n_ctx, anchor, n_vocab, H; taps [n_ctx][5][H]; emb [2][H]; vocab ids; head rows (Q8_0, 34 bytes
per 32); 7 draft tokens; 7 probabilities; the 8 final normalized rows [8][H].
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def q8_0(w):
    rows, cols = w.shape
    b = w.reshape(rows, cols // 32, 32)
    d = (np.abs(b).max(-1) / 127.0).astype(np.float16)
    df = d.astype(np.float32)
    q = np.rint(b / np.where(df == 0, 1, df)[..., None]).clip(-127, 127).astype(np.int8)
    raw = np.empty((rows, cols // 32, 34), np.uint8)
    raw[..., :2] = d.view(np.uint8).reshape(rows, cols // 32, 2)
    raw[..., 2:] = q.view(np.uint8)
    return raw.tobytes(), (q.astype(np.float32) * df[..., None]).reshape(rows, cols)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--taps", required=True)
    ap.add_argument("--seg", required=True)
    ap.add_argument("--at", type=int, default=300, help="answer token index of the frontier (F = n_prompt + at)")
    ap.add_argument("--dflash", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--cache", default=str(ROOT.parent / "bench/dflash/cache"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seg = next(s for s in json.loads((Path(a.taps) / "index.json").read_text())["segments"] if s["name"] == a.seg)
    toks = np.fromfile(Path(a.taps) / (a.seg + ".tok"), dtype=np.int32)
    T, H = len(toks), sim.H
    taps = np.fromfile(Path(a.taps) / (a.seg + ".taps"), dtype=np.float16).reshape(T, 5, H).astype(np.float32)
    F = seg["n_prompt"] + a.at
    n_ctx = min(2048, F)
    embed = np.load(Path(a.cache) / "token_embd.weight.f16.npy").astype(np.float32)
    lm = np.load(Path(a.cache) / "output.weight.f16.npy")
    vocab = np.fromfile(a.vocab, dtype=np.int32)
    head_raw, head_deq = q8_0(lm[vocab].astype(np.float32))
    D = sim.Drafter(sim.load_st(Path(a.dflash) / "model.safetensors"), embed, head_deq)
    D.vmap = vocab
    drafts, _ = D.draft(D.context(taps[:F]), F, int(toks[F]))
    print("frontier %d (prompt %d), anchor %d, drafts %s, truth %s" % (F, seg["n_prompt"], toks[F], drafts, toks[F + 1:F + 8].tolist()))
    with open(a.out, "wb") as f:
        f.write(np.array([n_ctx, toks[F], len(vocab), H], np.int32).tobytes())
        f.write(taps[F - n_ctx:F].astype(np.float32).tobytes())
        f.write(embed[[int(toks[F]), sim.MASK]].astype(np.float32).tobytes())
        f.write(vocab.astype(np.int32).tobytes())
        f.write(head_raw)
        f.write(np.array(drafts, np.int32).tobytes())
        f.write(np.array(D.last_probs, np.float32).tobytes())
        f.write(D.last_rows.astype(np.float32).tobytes())


if __name__ == "__main__":
    main()
