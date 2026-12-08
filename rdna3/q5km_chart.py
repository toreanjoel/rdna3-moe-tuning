#!/usr/bin/env python3
"""Charts of the Qwen4-35B-A3B UD-Q5_K_M benchmark (docs/rdna3-log/Q5_K_M.md), in the record's style.
    .venv/bin/python rdna3/q5km_chart.py      -> docs/rdna3-log/img/qwen4-q5km-{light,dark}.png
Values: docs/rdna3-log/results.jsonl, 2026-12-05 (xbench; llama.cpp 3 runs a cell, this engine 5)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs" / "rdna3-log"))
from chartstyle import grouped_bars   # noqa: E402

G = ["English, 4K prompt", "English, 32K prompt", "Code, 4K prompt", "Code, 32K prompt"]
DEC = [("llama.cpp, Q5_K_M", [50.7, 48.1, 50.8, 48.1]),
       ("llama.cpp + MTP, Q5_K_M", [66.2, 62.5, 71.2, 67.1]),
       ("rdna3-moe-tuning, Q5_K_M", [154.7, 143.8, 167.2, 161.7]),
       ("rdna3-moe-tuning, IQ4_XS (fits in VRAM)", [189.7, 184.1, 211.3, 202.1])]
PRE = [("llama.cpp, Q5_K_M", [1697.6, 1623.6, 1692.0, 1627.3]),
       ("llama.cpp + MTP, Q5_K_M", [1632.2, 1545.6, 1627.8, 1539.9]),
       ("rdna3-moe-tuning, Q5_K_M", [3604.0, 4877.0, 3614.1, 4892.2]),
       ("rdna3-moe-tuning, IQ4_XS (fits in VRAM)", [4001.2, 5164.5, 4014.3, 5320.0])]
grouped_bars(str(ROOT / "docs/rdna3-log/img/qwen4-q5km"), "Qwen4-35B-A3B Q5_K_M on one RX 7900 XTX (24 GB)",
             "Unsloth UD-Q5_K_M: 27 GB of weights on a 24 GB card  ·  higher is better",
             "Median of 5 runs (llama.cpp: 3), 256 output tokens, temperature 0, thinking off  ·  llama.cpp --n-cpu-moe 8  ·  "
             "2,300 MHz core, 294 W  ·  2026-12-05",
             G, [("Decode (writing the answer), tok/s", DEC), ("Prompt processing, tok/s", PRE)],
             hero=["rdna3-moe-tuning, Q5_K_M", "rdna3-moe-tuning, IQ4_XS (fits in VRAM)"], fmt="{:,.0f}", width=12)
print("ok")
