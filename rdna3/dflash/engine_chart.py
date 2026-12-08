#!/usr/bin/env python3
"""The DFlash2 drafter in the engine (docs/rdna3-log/DFLASH.md), in the record's style: Qwen4-35B-A3B IQ4_XS with the MTP
drafting against DFlash2 drafting, llama.cpp + MTP for scale. Values: docs/rdna3-log/results.jsonl (xbench, 5 runs a cell).
    .venv/bin/python rdna3/dflash/engine_chart.py      -> docs/rdna3-log/img/dflash2-engine-{light,dark}.png"""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "docs" / "rdna3-log"
sys.path.insert(0, str(LOG))
from chartstyle import grouped_bars   # noqa: E402

RUNS = [("llama.cpp v1.1.1 + MTP", "llama.cpp v1.1.1 + MTP"),
        ("MTP baseline (same session)", "this engine, MTP drafts (before)"),
        ("DFlash2 default (5 reps)", "this engine, DFlash2 drafts (now)")]
CELLS = [("english", 4096), ("english", 32768), ("code", 4096), ("code", 32768)]
G = ["English, 4K prompt", "English, 32K prompt", "Code, 4K prompt", "Code, 32K prompt"]
rows = [json.loads(l) for l in (LOG / "results.jsonl").read_text().splitlines() if l.strip()]
last = {}
for r in rows:
    if r["model"] == "qwen4-35b-a3b" and r["quant"] == "UD-IQ4_XS":
        last[(r["label"], r["kind"], r["length"])] = r
panels = [(title, [(name, [last[(lab, k, n)][m] for k, n in CELLS]) for lab, name in RUNS])
          for m, title in (("decode_tps", "Decode (writing the answer), tok/s"), ("prefill_tps", "Prompt processing, tok/s"))]
grouped_bars(str(LOG / "img" / "dflash2-engine"), "Qwen4-35B-A3B IQ4_XS: DFlash2 drafting in the engine",
             "One RX 7900 XTX  ·  the same verifier, only the drafter changes  ·  higher is better",
             "Median of 5 runs, 256 output tokens, temperature 0, thinking off  ·  2,300 MHz core, 294 W  ·  2026-12-05  ·  "
             "source: docs/rdna3-log/results.jsonl",
             G, panels, hero=[RUNS[2][1], RUNS[1][1]], fmt="{:,.0f}", width=12)
print("ok")
