"""docs/rdna3-log/main1208.py - the README's headline charts for main from 2026-12-08 to 2026-12-12 (superseded by main1212.py) (img/main-decode-*, img/main-prompt-*).
Numbers: results.jsonl ("Strata-rdna3 q4_lite, UD-Q4_K_M (greedy)", "safe tune, stock voltage (greedy)") and the llama.cpp
+ MTP rows of the README table (UD-IQ4_XS, measured 2026-12-05 on the earlier GPU tune)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
L, E, M = "llama.cpp v1.1.1 + MTP (UD-IQ4_XS)", "earlier engine, branch main-pre-upstream (UD-IQ4_XS)", "main: Strata-rdna3 q4_lite (UD-Q4_K_M)"
note = ("One RX 7900 XTX at core <= 2,300 MHz, 294 W cap, stock voltage. rdna3/xbench.py, 5 repeats, 256 output tokens, greedy. "
        "llama.cpp was measured 2026-12-05 on the earlier GPU tune and on the smaller quant; main runs a 64K window.")
grouped_bars(os.path.join(here, "img/main-decode"), "Qwen4-35B-A3B on one RX 7900 XTX: writing speed",
             "server benchmark, tokens per second while answering", note,
             groups=["English, 4K prompt", "English, 32K prompt", "code, 4K prompt", "code, 32K prompt"],
             panels=[("Decode, tok/s", [(L, [97, 90, 113, 99]), (E, [218, 218, 278, 245]), (M, [218.3, 201.1, 253.8, 282.6])])],
             hero=M, width=11.0)
grouped_bars(os.path.join(here, "img/main-prompt"), "Qwen4-35B-A3B on one RX 7900 XTX: prompt reading",
             "server benchmark, tokens per second before the first word of the answer", note,
             groups=["English, 4K prompt", "English, 32K prompt"],
             panels=[("Prompt reading, tok/s", [(L, [2703, 2307]), (E, [3891, 5029]), (M, [5976.9, 6471.9])])],
             hero=M, width=11.0)
print("wrote img/main-decode-*, img/main-prompt-*")
