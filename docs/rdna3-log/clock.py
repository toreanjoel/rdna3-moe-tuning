"""docs/rdna3-log/clock.py - the GPU clock sweep chart (clock-sweep.json -> img/clock-sweep-{light,dark}.png)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(here, "clock-sweep.json")))
rows = d["rows"]
groups = [r["setting"] for r in rows]
s = "this engine, RX 7900 XTX"
grouped_bars(os.path.join(here, "img/clock-sweep"), f"{d['model']}: decode by GPU clock setting, cap 294 W",
             "a higher clock setting and a deeper undervolt let the card run faster inside the same 294 W",
             f"{d['test']}. {d['note']}. Real clock, busy: " +
             ", ".join(f"{r['clock']:,} MHz" if r["clock"] else "-" for r in rows) + f". {d['date']}, commit {d['commit']}.",
             groups=groups,
             panels=[("Code, tok/s", [(s, [r["code"] for r in rows])]),
                     ("Prose, tok/s", [(s, [r["prose"] for r in rows])]),
                     ("Busy power, W", [(s, [r["watts"] for r in rows])])],
             hero=s, fmt=["{:,.1f}", "{:,.1f}", "{:,.0f}"], width=12.5)
print("wrote img/clock-sweep-light.png, img/clock-sweep-dark.png")
