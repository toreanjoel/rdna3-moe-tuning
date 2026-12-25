"""docs/rdna3-log/readme1225.py - the README's two charts since 2026-12-25 (img/readme-models-*, img/readme-speed-*), drawn at the
size GitHub shows them. Numbers from results.jsonl; llama.cpp + MTP and Flash-Next (2026-12-05) as in main1222.py / dsv41_1223.py."""
import json, os, statistics as st, sys   # noqa: E401
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
from chartstyle import readme_bars   # noqa: E402
rows = [json.loads(x) for x in open(os.path.join(here, "results.jsonl")) if x.strip()]
Q = "Strata-rdna3 q4_lite 12-22 (73d90312 merged), UD-Q4_K_M (greedy)"
DS = "rdna3-moe-tuning dsv41, recent-use placement, DSpark off"
rec = lambda label, kind, n: st.mean(r["decode_tps"] for r in rows if r.get("label") == label and r["kind"] == kind and r["length"] == n)   # noqa: E731
NE = "NemoChonk 12-26, Makdok's prompt kernels + our decode, IQ3_S (greedy)"
NS = "Strata 0.2.44 ready-made build, temp 1 drafting on, NemoChonk IQ3_S (greedy)"
both = lambda label: [rec(label, "english", 4096), rec(label, "code", 4096)]   # noqa: E731
q, ne, ns, ds = both(Q), both(NE), both(NS), both(DS)
models = [q, ne, [138, 158], ds]
readme_bars(os.path.join(here, "img/readme-models"), "Four models on one RX 7900 XTX", "writing speed in tokens per second, 4K prompt, higher is better",
            ["Qwen4-35B", "NemoChonk 95B", "Flash-Next 125B", "DeepSeek 1214"], [("code", [m[1] for m in models]), ("English", [m[0] for m in models])], hero="code")
readme_bars(os.path.join(here, "img/readme-speed"), "This repo against the usual engine", "tokens per second writing code, 4K prompt, higher is better",
            ["Qwen4-35B", "NemoChonk 95B"], [("this repo", [q[1], ne[1]]), ("llama.cpp (Qwen4), Strata (NemoChonk)", [113, ns[1]])], hero="this repo")
print([[round(x, 1) for x in m] for m in models + [ns]])
