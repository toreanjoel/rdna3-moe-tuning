"""docs/rdna3-log/drafters1218.py - img/drafters: the DFlash2 drafters on one RX 7900 XTX, 2026-12-18 (LOG.md "The agent
drafter"). Data: drafters1218.json (server medians, temperature 1 unless marked; one fresh server per drafter)."""
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
S = json.load(open(os.path.join(here, "drafters1218.json")))["server"]
rows = [("Tool-call turns, thinking on", "tool-calls temp1 thinking-low"),
        ("Tool-call turns, thinking off", "tool-calls temp1 no-think"),
        ("Chat sessions", "sessions temp1"),
        ("English, 4K prompt", "xbench5 temp1 english 4096"),
        ("English, 32K prompt", "xbench5 temp1 english 32768"),
        ("Code, 4K prompt", "xbench5 temp1 code 4096"),
        ("Code, 32K prompt", "xbench5 temp1 code 32768")]
arms = [("stock (RadixArk)", "stock"), ("omkardamame v1", "omk"), ("omkardamame v3", "omk3"), ("dari-ai agent (new default)", "dari")]


def v(key, arm):
    r = S[key].get(arm)
    return st.mean(x.get("median_tok_s", x.get("tok_s")) for x in r) if r else None


grouped_bars(os.path.join(here, "img/drafters"), "Qwen4-35B-A3B: which DFlash2 drafter on one RX 7900 XTX",
             "server, tokens per second while answering, temperature 1, one request at a time",
             "One RX 7900 XTX, core <= 2,300 MHz, 294 W cap, main f3afcd13, --spec 8 --draft-conf 0.35, 2026-12-18. Tool-call turns "
             "and chat sessions: the owner's own coding-tool transcripts\n(45 / 89 / 50 requests, median per request). English / code: "
             "rdna3/xbench.py, 5 repeats. Same tokens with every drafter (greedy hashes match).",
             groups=[g for g, _ in rows], panels=[("tok/s", [(n, [v(k, a) for _, k in rows]) for n, a in arms])],
             hero="dari-ai agent (new default)", width=11.0)
print("wrote img/drafters-*")
