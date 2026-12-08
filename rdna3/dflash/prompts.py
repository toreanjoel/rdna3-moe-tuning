#!/usr/bin/env python3
"""DFlash2 acceptance study, part 1: the prompt set as token ids (Qwen4's tokenizer + chat template, thinking off).

    .venv/bin/python rdna3/dflash/prompts.py --out ../bench/dflash/prompts.json

The xbench 4K prompts (English guide and Python module, 2 repeats each: the prompts behind the README's 4K decode
numbers) plus the 8 short chat tasks of rdna3/xconc.py (code and prose).  Output: {"segments": [{"name", "kind", "ids"}]}
in the format rdna3/llama_logpos.cpp reads.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "rdna3"))
sys.path.insert(0, str(ROOT))
import bench as B          # noqa: E402
import xbench as X         # noqa: E402
from xconc import TASKS    # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=str(ROOT.parent / "data" / "packs" / "qwen4-35b-iq4xs" / "tokenizer"))
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=2)
    a = ap.parse_args()
    service = B.encoder({"tokenizer": a.tokenizer})
    from serve.frontend import openai_to_messages
    ids = lambda text: [int(x) for x in service.encode_prompt(*openai_to_messages(B.payload("x", text, 512)))]
    segs = []
    for kind in ("english", "code"):
        for rep in range(a.repeats):
            segs.append({"name": f"xbench-{kind}-{a.length}-r{rep}", "kind": kind,
                         "ids": ids(X.prompt_for(service, a.length, rep, kind))})
    code_words = ("Python", "Rust", "C++", "SQL")
    for i, t in enumerate(TASKS):
        segs.append({"name": f"chat-{i}", "kind": "code" if any(w in t for w in code_words) else "english", "ids": ids(t)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"segments": segs}))
    for s in segs:
        print(f"{s['name']:28} {s['kind']:8} {len(s['ids']):6} tokens")


if __name__ == "__main__":
    main()
