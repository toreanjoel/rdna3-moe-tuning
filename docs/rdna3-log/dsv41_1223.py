"""docs/rdna3-log/dsv41_1223.py - img/dsv41-*: DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_S (stock Strata 0.2.39, strata-dsv41
0.1.91) beside Qwen3.8-Flash-Next IQ3_S (2026-12-05) on the same RX 7900 XTX (LOG.md "DeepSeek-V4.1-Flash-1214").
Rows: results.jsonl (rdna3/xbench.py, greedy)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(x) for x in open(os.path.join(here, "results.jsonl")) if x.strip()]
cells = [("english", 4096), ("english", 32768), ("code", 4096), ("code", 32768)]


def series(label):
    return [[r["decode_tps"] for r in rows if r.get("label") == label and r["kind"] == k and r["length"] == n][-1] for k, n in cells]


F = "Qwen3.8-Flash-Next IQ3_S, this engine"
names = [(F, "strata-rdna3 (prod)"), ("DeepSeek 1214, this repo's build, DSpark off", "rdna3-moe-tuning dsv41, recent-use placement, DSpark off"),
         ("DeepSeek 1214, stock Strata, DSpark on", "strata 0.2.39 dsv41, DSpark on"),
         ("DeepSeek 1214, stock Strata, DSpark off", "strata 0.2.39 dsv41, DSpark off")]
grouped_bars(os.path.join(here, "img/dsv41"), "DeepSeek-V4.1-Flash-1214 vs Qwen3.8-Flash-Next on one RX 7900 XTX",
             "server, tokens per second while answering, one request at a time",
             "One RX 7900 XTX + 92 GB RAM, core <= 2,300 MHz, 294 W cap. DeepSeek: 1.5 bpw, Strata 0.2.39, thinking off, 2 repeats, "
             "2026-12-23. Flash-Next: 3 repeats, 2026-12-05, on the tune of that day. rdna3/xbench.py, 256 tokens.",
             groups=["English, 4K prompt", "English, 32K prompt", "code, 4K prompt", "code, 32K prompt"],
             panels=[("greedy, tok/s", [(n, series(l)) for n, l in names])], hero=F, width=12.0)
print("wrote img/dsv41-*")
