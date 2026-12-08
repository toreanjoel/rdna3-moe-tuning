"""docs/rdna3-log/step5.py - step 5's switches, one by one (step5-switches.json -> img/step5-switches-{light,dark}.png)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(here, "step5-switches.json")))
rows = d["rows"]
s = "this engine, RX 7900 XTX"
grouped_bars(os.path.join(here, "img/step5-switches"), f"{d['model']}: step 5, one switch at a time",
             "each switch moves work into a launch that already exists; every row writes the same tokens",
             f"{d['test']}. {d['note']}. {d['date']}, commit {d['commit']}.",
             groups=[r["setting"] for r in rows],
             panels=[("Code, tok/s", [(s, [r["code"] for r in rows])]),
                     ("Prose, tok/s", [(s, [r["prose"] for r in rows])])],
             hero=s, fmt=["{:,.1f}", "{:,.1f}"], width=12.5)
print("wrote img/step5-switches-light.png, img/step5-switches-dark.png")
