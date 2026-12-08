"""docs/rdna3-log/upstream.py - this engine against upstream Strata on the same card (upstream-0.2.28.json -> img/upstream-0.2.28-{light,dark}.png)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(here, "upstream-0.2.28.json")))
rows = d["rows"]
s = "RX 7900 XTX, decode"
grouped_bars(os.path.join(here, "img/upstream-0.2.28"), f"{d['model']}: this engine against upstream Strata 0.2.28",
             "same card, pack and model files; upstream cannot load the Qwen4 DFlash2 drafter",
             f"{d['test']}. {d['note']}. {d['date']}, {d['commit']}.",
             groups=[r["setting"] for r in rows],
             panels=[("Code, tok/s", [(s, [r["code"] for r in rows])]),
                     ("Prose, tok/s", [(s, [r["prose"] for r in rows])])],
             hero=s, fmt=["{:,.1f}", "{:,.1f}"], width=11.0)
print("wrote img/upstream-0.2.28-light.png, img/upstream-0.2.28-dark.png")
