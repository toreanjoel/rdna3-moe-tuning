"""docs/rdna3-log/main1212.py - superseded for img/main-decode-* and img/main-prompt-* by main1217.py (2026-12-17); still draws img/main-context-*. Was: the README's headline charts since 2026-12-12 (img/main-decode-*, img/main-prompt-*,
img/main-context-*). Replaces main1208.py's numbers for main.
Numbers: results.jsonl "Strata-rdna3 q4_lite 12-12, UD-Q4_K_M (greedy)" (two 5-repeat runs, mean), the long-prompt runs
and the 12-08 build's runs in upstream1212-pairs.json (LOG.md, 2026-12-12), and the llama.cpp + MTP rows of the README
table (UD-IQ4_XS, measured 2026-12-05 on the earlier GPU tune)."""
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(x) for x in open(os.path.join(here, "results.jsonl")) if x.strip()]
pairs = json.load(open(os.path.join(here, "upstream1212-pairs.json")))["runs"]


def rec(kind, length, key="decode_tps"):
    v = [r[key] for r in rows if r.get("label") == "Strata-rdna3 q4_lite 12-12, UD-Q4_K_M (greedy)"
         and r["kind"] == kind and r["length"] == length]
    return round(st.mean(v), 1)


def run(prefix, side, cell, key="decode"):
    v = [p["cells"][cell][key] for p in pairs if p["run"].startswith(prefix) and p["side"] == side and cell in p["cells"]]
    return round(st.mean(v), 1) if v else None


L, E, M = "llama.cpp v1.1.1 + MTP (UD-IQ4_XS)", "earlier engine, branch main-pre-upstream (UD-IQ4_XS)", "main: Strata-rdna3 q4_lite (UD-Q4_K_M)"
note = ("One RX 7900 XTX at core <= 2,300 MHz, 294 W cap, stock voltage. rdna3/xbench.py, 5 repeats (main: mean of two runs, "
        "2026-12-12), 256 output tokens, greedy. llama.cpp was measured 2026-12-05 on the earlier GPU tune and on the smaller quant.")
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

G = "main now: the window grows as needed (--kv-grow), up to 256K"
F = "main on 2026-12-08: a fixed window (64K; 131K for the 128K prompt)"
groups = ["4K prompt", "32K prompt", "128K prompt", "256K prompt"]
eng_g = [rec("english", 4096), rec("english", 32768), run("l131", "new", "english 130560"), run("kvl", "new", "english 262144")]
code_g = [rec("code", 4096), rec("code", 32768), run("l131", "new", "code 130560"), run("kvl", "new", "code 262144")]
eng_f = [run("g", "old", "english 4096"), run("g", "old", "english 32768"), run("l131", "old", "english 130560"), None]
code_f = [run("g", "old", "code 4096"), run("g", "old", "code 32768"), run("l131", "old", "code 130560"), None]
grouped_bars(os.path.join(here, "img/main-context"), "Qwen4-35B-A3B on one RX 7900 XTX: long prompts",
             "server benchmark, tokens per second while answering, by prompt length",
             "One RX 7900 XTX, 294 W cap, greedy, 256 output tokens, 2026-12-12. 4K / 32K: 5 repeats (now: mean of two runs, before: of "
             "three); 128K: 130,560 tokens, 3 repeats; 256K: 3 repeats, window up to 1M. The fixed window cannot take a 256K prompt.",
             groups=groups,
             panels=[("English, tok/s", [(F, eng_f), (G, eng_g)]), ("Code, tok/s", [(F, code_f), (G, code_g)])],
             hero=G, width=11.0)
print("wrote img/main-decode-*, img/main-prompt-*, img/main-context-*")
print("decode", [rec(k, n) for k in ("english", "code") for n in (4096, 32768)], "prompt",
      [rec("english", n, "prefill_tps") for n in (4096, 32768)])
print("context eng", eng_g, eng_f, "code", code_g, code_f)
