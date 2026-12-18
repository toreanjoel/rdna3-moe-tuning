"""docs/rdna3-log/main1218.py - the README's headline charts since 2026-12-18 (img/main-decode-*, img/main-prompt-*): main
with the agent drafter. Replaces main1217.py's two headline charts; img/main-context-* stays as main1212.py drew it.
Numbers: results.jsonl "Strata-rdna3 q4_lite 12-18 agent drafter, UD-Q4_K_M (greedy)" (one 5-repeat run; the unrecorded
A/B run of the same drafter matched it within 0.6 tok/s, drafters1218.json), and the llama.cpp + MTP and earlier-engine
rows as in main1212.py."""
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(x) for x in open(os.path.join(here, "results.jsonl")) if x.strip()]
LABEL = "Strata-rdna3 q4_lite 12-18 agent drafter, UD-Q4_K_M (greedy)"


def rec(kind, length, key="decode_tps"):
    v = [r[key] for r in rows if r.get("label") == LABEL and r["kind"] == kind and r["length"] == length]
    return round(st.mean(v), 1)


L, E, M = "llama.cpp v1.1.1 + MTP (UD-IQ4_XS)", "earlier engine, branch main-pre-upstream (UD-IQ4_XS)", "main: Strata-rdna3 q4_lite (UD-Q4_K_M)"
note = ("One RX 7900 XTX at core <= 2,300 MHz, 294 W cap, stock voltage. rdna3/xbench.py, 5 repeats (main: 2026-12-18, agent drafter), "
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
print("wrote img/main-decode-*, img/main-prompt-*")
print("decode", [rec(k, n) for k in ("english", "code") for n in (4096, 32768)], "prompt",
      [rec(k, n, "prefill_tps") for k in ("english", "code") for n in (4096, 32768)])
