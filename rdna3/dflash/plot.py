#!/usr/bin/env python3
"""Chart of the DFlash2 acceptance study (docs/rdna3-log/DFLASH.md), in the record's style: tokens per round and the
projected decode speed, DFlash2 at 3 / 5 / 7 drafts a round against this engine's MTP head. Reads
docs/rdna3-log/dflash-acceptance.json, writes docs/rdna3-log/img/dflash-acceptance-{light,dark}.png.
    .venv/bin/python rdna3/dflash/plot.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "docs" / "rdna3-log"))
from chartstyle import grouped_bars   # noqa: E402

S = json.loads((ROOT / "docs/rdna3-log/dflash-acceptance.json").read_text())["summary"]
# this engine's MTP head (--spec 3), 512-token greedy answers to short prompts: rdna3/q4quick.sh 2026-12-05
MTP = {"code": 2.47, "english": 2.15}
MTP_TPS = {"code": 222.9, "english": 195.3}      # measured in the same q4quick runs
# measured round cost (ms): verify of a window of k drafts + 1 (q4quick --spec k --spec-min-p 0: 5 rows 9.9, 8 rows 14.8,
# linear between) + ~1.2 ms of drafting (estimate; the MTP head takes 1.2 ms a round at --spec 3)
ROW = (14.8 - 9.9) / 3
VERIFY = {3: 9.9, 5: 9.9 + ROW, 7: 14.8}           # conservative: 3 drafts costed as today's 5-row window
DRAFT = 1.2
KS = [3, 5, 7]
GROUPS = [("xbench", "code", "Code, 4K prompt"), ("chat", "code", "Code, short chats"),
          ("xbench", "english", "English, 4K prompt"), ("chat", "english", "English, short chats")]

MTP_NAME = "MTP head (now, 3 drafts)"
names = [MTP_NAME] + [f"DFlash2, {k} drafts" for k in KS]
tpr = [(MTP_NAME, [MTP[kind] for _, kind, _ in GROUPS])]
tps = [(MTP_NAME, [MTP_TPS[kind] for _, kind, _ in GROUPS])]
for k in KS:
    v = [S[f"{g}/{kind}"][f"selector_k{k}"] for g, kind, _ in GROUPS]
    tpr.append((f"DFlash2, {k} drafts", v))
    tps.append((f"DFlash2, {k} drafts", [t / (VERIFY[k] + DRAFT) * 1000 for t in v]))
ramp = {"light": dict(zip(names[1:], ["#a9cdf5", "#5d9fe8", "#1f63c4"])),
        "dark": dict(zip(names[1:], ["#1f4f86", "#3b7fd0", "#7db6f5"]))}
grouped_bars(str(ROOT / "docs/rdna3-log/img/dflash-acceptance"), "Qwen4-35B-A3B: DFlash2 drafter against the MTP head",
             "Measured acceptance (greedy replay) and the decode speed it projects on one RX 7900 XTX  ·  higher is better",
             "Tokens a round: numpy replica of DFlash2 with its candidate selector over llama.cpp's 512-token greedy answers "
             "(MTP head: this engine, short prompts)  ·  tok/s: tokens / (measured verify + 1.2 ms estimated drafting)  ·  2026-12-05",
             [g for _, _, g in GROUPS], [("Tokens per round", tpr), ("Projected decode, tok/s", tps)],
             hero=names[1:], fmt=["{:.2f}", "{:,.0f}"], width=12, colors=ramp)
print("ok")
