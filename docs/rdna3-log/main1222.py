"""docs/rdna3-log/main1222.py - the README's headline charts since 2026-12-22 (img/main-decode-*, img/main-prompt-*): main
with Strata-rdna3 73d90312 merged. Replaces main1218.py's two headline charts; img/main-context-* stays as main1212.py drew
it. Also img/merge1222-*: the A/B of 2026-12-22, main before and after the merge, greedy and temperature 1.
Numbers: results.jsonl "Strata-rdna3 q4_lite 12-22 (73d90312 merged), UD-Q4_K_M (...)" and "... 12-18 main, A/B baseline of
12-22 ..." (each the mean of 3 fresh-server runs of 5 repeats, alternating), and the llama.cpp + MTP and earlier-engine
rows as in main1212.py."""
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(x) for x in open(os.path.join(here, "results.jsonl")) if x.strip()]
LABEL = "Strata-rdna3 q4_lite 12-22 (73d90312 merged), UD-Q4_K_M (greedy)"
BASE = "Strata-rdna3 q4_lite 12-18 main, A/B baseline of 12-22, UD-Q4_K_M ({})"
NEWL = "Strata-rdna3 q4_lite 12-22 (73d90312 merged), UD-Q4_K_M ({})"


def rec(kind, length, key="decode_tps", label=LABEL):
    v = [r[key] for r in rows if r.get("label") == label and r["kind"] == kind and r["length"] == length]
    return round(st.mean(v), 1)


L, E, M = "llama.cpp v1.1.1 + MTP (UD-IQ4_XS)", "earlier engine, branch main-pre-upstream (UD-IQ4_XS)", "main: Strata-rdna3 q4_lite (UD-Q4_K_M)"
note = ("One RX 7900 XTX at core <= 2,300 MHz, 294 W cap, stock voltage. rdna3/xbench.py (main: 2026-12-22, mean of 3 fresh-server runs of 5 repeats, agent drafter), "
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
cells = [("english", 4096), ("english", 32768), ("code", 4096), ("code", 32768)]
B, N = "main before (Strata-rdna3 of 12-16)", "main after (Strata-rdna3 of 12-21 merged)"
grouped_bars(os.path.join(here, "img/merge1222"), "Strata-rdna3 of 2026-12-21 merged: Qwen4-35B-A3B writing speed",
             "server, tokens per second while answering, 3 alternating fresh-server runs per build",
             "One RX 7900 XTX at core <= 2,300 MHz, 294 W cap, stock voltage. UD-Q4_K_M, agent drafter, rdna3/xbench.py, 5 repeats "
             "a run, 256 output tokens, 2026-12-22 (bench/up1222-ab). Every one of the 24 pairs was faster after the merge.",
             groups=["English, 4K prompt", "English, 32K prompt", "code, 4K prompt", "code, 32K prompt"],
             panels=[(f"{m}, tok/s", [(B, [rec(k, n, label=BASE.format(m)) for k, n in cells]),
                                      (N, [rec(k, n, label=NEWL.format(m)) for k, n in cells])]) for m in ("greedy", "temp 1")],
             hero=N, fmt="{:,.1f}", width=12.0)
print("wrote img/main-decode-*, img/main-prompt-*, img/merge1222-*")
print("decode", [rec(k, n) for k in ("english", "code") for n in (4096, 32768)], "prompt",
      [rec(k, n, "prefill_tps") for k in ("english", "code") for n in (4096, 32768)])
