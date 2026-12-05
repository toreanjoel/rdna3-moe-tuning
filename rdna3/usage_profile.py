#!/usr/bin/env python3
"""Qwen4-35B-A3B expert-cache profile from routing traces: every (layer, expert) pair ranked by how often the traces
routed it, then the unused pairs interleaved across the layers.  `--expert-cache auto` fills the VRAM it can afford
in this order, so on a model that does not fit (UD-Q5_K_M: 8,320 of 10,240 experts) the most used ones start resident.

    .venv/bin/python rdna3/usage_profile.py TRACE.bin [TRACE2.bin ...] --out rdna3/profiles/NAME.bin
Traces: a CLI run with --dump-routing FILE (rdna3/q4quick.sh NAME "" "--dump-routing FILE").
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import make_profile as M   # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("traces", nargs="+")
ap.add_argument("--out", required=True)
ap.add_argument("--layers", type=int, default=40)
ap.add_argument("--experts", type=int, default=256)
a = ap.parse_args()
M.N_LAYER = a.layers
f = Counter()
for p in a.traces:
    f.update(M.read_trace(p, n_expert=a.experts))
ranked = [pe for pe, _ in sorted(f.items(), key=lambda x: (-x[1], x[0]))]
seen = set(ranked)
ranked += [(l, e) for e in range(a.experts) for l in range(a.layers) if (l, e) not in seen]
M.write_profile(a.out, ranked, n_expert=a.experts)
print(f"{len(f)} pairs seen in {len(a.traces)} trace(s); {len(ranked)} ranked -> {a.out}")
