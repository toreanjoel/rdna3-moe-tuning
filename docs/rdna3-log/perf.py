"""docs/rdna3-log/perf.py - the perf GPU tune against the daily tune (perf-pairs.json -> img/perf-pairs-{light,dark}.png)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(here, "perf-pairs.json")))
cells = d["cells"]
a, b = "daily tune (2,300 MHz)", "perf tune (3,000 MHz), same 294 W cap"
grouped_bars(os.path.join(here, "img/perf-pairs"), f"{d['model']}: the perf GPU tune",
             f"server benchmark, mean of {d['pairs']} interleaved pairs of 5 repeats each",
             f"{d['test']}. {d['note']}. {d['date']}, commit {d['commit']}.",
             groups=[c["cell"] for c in cells],
             panels=[("Greedy, tok/s", [(a, [c["greedy_daily"] for c in cells]), (b, [c["greedy_perf"] for c in cells])]),
                     ("Temperature 1, tok/s", [(a, [c["temp1_daily"] for c in cells]), (b, [c["temp1_perf"] for c in cells])])],
             hero=b, fmt=["{:,.0f}", "{:,.0f}"], width=12.5)
print("wrote img/perf-pairs-light.png, img/perf-pairs-dark.png")
