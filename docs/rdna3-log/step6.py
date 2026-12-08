"""docs/rdna3-log/step6.py - step 6, the MTP layer's first draft beside DFlash2 (step6-pairs.json -> img/step6-pairs-{light,dark}.png)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chartstyle import grouped_bars   # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(here, "step6-pairs.json")))
cells = d["cells"]
a, b = "step 5 (DFlash2 drafts every token)", "step 6 (the MTP layer drafts the first token when DFlash2 is unsure)"
mean = lambda v: sum(v) / len(v)   # noqa: E731
grouped_bars(os.path.join(here, "img/step6-pairs"), f"{d['model']}: step 6, the MTP layer's first draft",
             f"server benchmark, mean of {d['pairs']} same-session pairs of 5 repeats each",
             f"{d['test']}. {d['note']}. {d['date']}, commit {d['commit']}.",
             groups=[c["cell"] for c in cells],
             panels=[("Greedy, tok/s", [(a, [mean(c["greedy_step5"]) for c in cells]), (b, [mean(c["greedy_step6"]) for c in cells])]),
                     ("Temperature 1, tok/s", [(a, [mean(c["temp1_step5"]) for c in cells]), (b, [mean(c["temp1_step6"]) for c in cells])])],
             hero=b, fmt=["{:,.0f}", "{:,.0f}"], width=12.5)
print("wrote img/step6-pairs-light.png, img/step6-pairs-dark.png")
