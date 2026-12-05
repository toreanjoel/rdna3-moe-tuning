#!/usr/bin/env python3
"""Chart of the DFlash2 acceptance study: tokens per round by draft window, against this engine's MTP head, and the
projected decode speed from the measured verify cost.  Reads docs/rdna3-log/dflash-acceptance.json, writes
docs/rdna3-log/img/dflash-acceptance.png.   .venv/bin/python rdna3/dflash/plot.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
S = json.loads((ROOT / "docs/rdna3-log/dflash-acceptance.json").read_text())["summary"]
# this engine's MTP head (--spec 3), same 512-token greedy answers to short prompts: rdna3/q4quick.sh 2026-12-05
MTP = {"code": 2.47, "english": 2.15}
# measured round cost (ms): verify of a window of k drafts + 1 (q4quick --spec k --spec-min-p 0: 5 rows 9.9, 8 rows 14.8,
# linear between) + ~1.2 ms of drafting (estimate; the MTP head takes 1.2 ms a round at --spec 3)
ROW = (14.8 - 9.9) / 3                  # ~1.63 ms a window row (--spec 3 verifies 5 rows, --spec 7 8 rows)
VERIFY = {3: 9.9, 5: 9.9 + ROW, 7: 14.8}  # conservative: 3 drafts costed as today's 5-row window
MTP_TPS = {"code": 222.9, "english": 195.3}      # measured in the same q4quick runs
DRAFT = 1.2

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
ks = [3, 5, 7]
for ax, metric in zip(axes, ("tpr", "tps")):
    for kind, color in (("code", "#2a6fdb"), ("english", "#d9822b")):
        for group, style in (("xbench", "-"), ("chat", "--")):
            v = [S[f"{group}/{kind}"][f"selector_k{k}"] for k in ks]
            y = v if metric == "tpr" else [t / (VERIFY[k] + DRAFT) * 1000 for t, k in zip(v, ks)]
            ax.plot(ks, y, style, marker="o", color=color, label=f"DFlash2, {kind} ({'4K xbench' if group == 'xbench' else 'short chats'})")
        base = MTP[kind] if metric == "tpr" else MTP_TPS[kind]
        ax.axhline(base, color=color, lw=1, ls=":", label=f"MTP head now, {kind}")
    ax.set_xticks(ks, [f"{k} drafts a round" for k in ks])
    ax.grid(alpha=0.3)
axes[0].set_title("Tokens per round (greedy, replayed)")
axes[1].set_title("Projected decode tok/s on one RX 7900 XTX")
axes[0].legend(fontsize=7, loc="upper left")
fig.suptitle("Qwen4-35B-A3B: DFlash2 drafter vs the current MTP head (2026-12-05)")
fig.tight_layout()
out = ROOT / "docs/rdna3-log/img/dflash-acceptance.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print(out)
