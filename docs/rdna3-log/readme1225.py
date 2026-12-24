"""docs/rdna3-log/readme1225.py - the README's two charts since 2026-12-25 (img/readme-speed-*, img/readme-models-*), drawn at the
size GitHub shows them. Numbers from results.jsonl; llama.cpp + MTP and Flash-Next (2026-12-05) as in main1222.py / dsv41_1223.py."""
import json, os, statistics as st, sys   # noqa: E401
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from chartstyle import readme_bars   # noqa: E402
rows = [json.loads(x) for x in open(os.path.join(here, "results.jsonl")) if x.strip()]
Q = "Strata-rdna3 q4_lite 12-22 (73d90312 merged), UD-Q4_K_M (greedy)"
DS = "rdna3-moe-tuning dsv41, recent-use placement, DSpark off"
rec = lambda label, kind, n: st.mean(r["decode_tps"] for r in rows if r.get("label") == label and r["kind"] == kind and r["length"] == n)   # noqa: E731
cells = [("english", 4096), ("english", 32768), ("code", 4096), ("code", 32768)]
q = [rec(Q, k, n) for k, n in cells]
readme_bars(os.path.join(here, "img/readme-speed"), "Qwen4-35B writing speed", "tokens per second, higher is better",
            ["English, 4K prompt", "English, 32K prompt", "Code, 4K prompt", "Code, 32K prompt"],
            [("this repo", q), ("llama.cpp", [97, 90, 113, 99])], hero="this repo")
readme_bars(os.path.join(here, "img/readme-models"), "The models on this card", "tokens per second writing code, 4K prompt, higher is better",
            ["Qwen4-35B", "Flash-Next 125B", "DeepSeek 1214"], [("", [q[2], 158, rec(DS, "code", 4096)])], hero="Qwen4-35B")
print([round(x, 1) for x in q], round(rec(DS, "code", 4096), 1))
