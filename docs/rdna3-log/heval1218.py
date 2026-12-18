"""docs/rdna3-log/heval1218.py - img/heval-*: writing speed by kind of prompt, 2026-12-18 (LOG.md "Short coding prompts").
HumanEval: rdna3/heval_speed.py, 20 prompts (HumanEval/0, /8, ... /152), thinking off, median of per-request decode.
The 4K rows: results.jsonl "Strata-rdna3 q4_lite 12-17" (xbench, 5 repeats)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(x) for x in open(os.path.join(here, "results.jsonl")) if x.strip()]


def rec(kind, mode):
    return [r["decode_tps"] for r in rows if r.get("label") == f"Strata-rdna3 q4_lite 12-17, UD-Q4_K_M ({mode})"
            and r["kind"] == kind and r["length"] == 4096][0]


G, T = "greedy", "temperature 1"
grouped_bars(os.path.join(here, "img/heval"), "Qwen4-35B-A3B on one RX 7900 XTX: speed depends on the prompt",
             "server, tokens per second while answering, one request at a time",
             "One RX 7900 XTX, core <= 2,300 MHz, 294 W cap, 2026-12-17/18. HumanEval: 20 short prompts (94-309 tokens), "
             "thinking off, median per request (rdna3/heval_speed.py). 4K rows: rdna3/xbench.py, 5 repeats.",
             groups=["HumanEval, short code prompts", "code, 4K prompt", "English, 4K prompt"],
             panels=[("tok/s", [(G, [469.3, rec("code", "greedy"), rec("english", "greedy")]),
                                (T, [459.1, rec("code", "temp 1"), rec("english", "temp 1")])])],
             hero=G, width=11.0)
print("wrote img/heval-*")
