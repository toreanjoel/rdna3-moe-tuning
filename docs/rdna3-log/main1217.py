"""docs/rdna3-log/main1217.py - (headline charts superseded by main1218.py on 2026-12-18: run that one for img/main-decode and
img/main-prompt) the README's headline charts of 2026-12-17 (img/main-decode-*, img/main-prompt-*) and the
day's A/B (img/main1217-ab-*). Replaces main1212.py's decode and prompt charts; img/main-context-* stays as main1212.py drew it.
Numbers: results.jsonl "Strata-rdna3 q4_lite 12-17, UD-Q4_K_M (greedy)" (one 5-repeat run; the unrecorded pair matched it
within 0.2 tok/s), the old/new server pairs in upstream1217-pairs.json (LOG.md, 2026-12-17), and the llama.cpp + MTP and
earlier-engine rows as in main1212.py."""
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(x) for x in open(os.path.join(here, "results.jsonl")) if x.strip()]
pairs = json.load(open(os.path.join(here, "upstream1217-pairs.json")))["runs"]
LABEL = "Strata-rdna3 q4_lite 12-17, UD-Q4_K_M (greedy)"


def rec(kind, length, key="decode_tps"):
    v = [r[key] for r in rows if r.get("label") == LABEL and r["kind"] == kind and r["length"] == length]
    return round(st.mean(v), 1)


def run(side, mode, cell, key="decode"):
    v = [p["cells"][cell][key] for p in pairs if p["side"] == side and p["mode"] == mode]
    return round(st.mean(v), 1)


L, E, M = "llama.cpp v1.1.1 + MTP (UD-IQ4_XS)", "earlier engine, branch main-pre-upstream (UD-IQ4_XS)", "main: Strata-rdna3 q4_lite (UD-Q4_K_M)"
note = ("One RX 7900 XTX at core <= 2,300 MHz, 294 W cap, stock voltage. rdna3/xbench.py, 5 repeats (main: 2026-12-17), "
        "256 output tokens, greedy. llama.cpp was measured 2026-12-05 on the earlier GPU tune and on the smaller quant.")
grouped_bars(os.path.join(here, "img/main-decode"), "Qwen4-35B-A3B on one RX 7900 XTX: writing speed",
             "server benchmark, tokens per second while answering", note,
             groups=["English, 4K prompt", "English, 32K prompt", "code, 4K prompt", "code, 32K prompt"],
             panels=[("Decode, tok/s", [(L, [97, 90, 113, 99]), (E, [218, 218, 278, 245]),
                                        (M, [rec("english", 4096), rec("english", 32768), rec("code", 4096), rec("code", 32768)])])],
             hero=M, width=11.0)
grouped_bars(os.path.join(here, "img/main-prompt"), "Qwen4-35B-A3B on one RX 7900 XTX: prompt reading",
             "server benchmark, tokens per second before the first word of the answer", note,
             groups=["English, 4K prompt", "English, 32K prompt"],
             panels=[("Prompt reading, tok/s", [(L, [2703, 2307]), (E, [3891, 5029]),
                                                (M, [rec("english", 4096, "prefill_tps"), rec("english", 32768, "prefill_tps")])])],
             hero=M, width=11.0)

O = "before: main of 2026-12-12, n-gram table read from the SSD"
N = "now: Strata-rdna3 of 2026-12-16 + the n-gram table in RAM"
cells = ["english 4096", "english 32768", "code 4096", "code 32768"]
groups = ["English, 4K prompt", "English, 32K prompt", "code, 4K prompt", "code, 32K prompt"]
grouped_bars(os.path.join(here, "img/main1217-ab"), "Qwen4-35B-A3B on one RX 7900 XTX: the n-gram table in RAM (2026-12-17)",
             "server benchmark, tokens per second while answering, same answers",
             "One RX 7900 XTX, 294 W cap, core <= 2,300 MHz. Fresh server per run, alternating, 5 repeats, 256 output tokens; "
             "each bar the mean of two runs. Temperature 1 = 1.0 / top-p 0.95 / top-k 20.",
             groups=groups,
             panels=[("Greedy, tok/s", [(O, [run("old", "greedy", c) for c in cells]), (N, [run("new", "greedy", c) for c in cells])]),
                     ("Temperature 1, tok/s", [(O, [run("old", "temp1", c) for c in cells]), (N, [run("new", "temp1", c) for c in cells])])],
             hero=N, width=11.0)
print("wrote img/main-decode-*, img/main-prompt-*, img/main1217-ab-*")
print("decode", [rec(k, n) for k in ("english", "code") for n in (4096, 32768)], "prompt",
      [rec(k, n, "prefill_tps") for k in ("english", "code") for n in (4096, 32768)])
for mode in ("greedy", "temp1"):
    print(mode, "old", [run("old", mode, c) for c in cells], "new", [run("new", mode, c) for c in cells],
          "prompt old", [run("old", mode, c, "prompt") for c in cells], "new", [run("new", mode, c, "prompt") for c in cells])
