#!/usr/bin/env python3
"""Concurrent-request throughput: N chats at once against an OpenAI-compatible server, total and per-chat decode tok/s.

    .venv/bin/python rdna3/xconc.py --url http://127.0.0.1:8080 --model qwen4-35b-a3b --label "batch 4" --n 1,2,4

Each of N clients sends the same kind of request at the same moment (a different short coding or writing task each, 512
output tokens, temperature 0, thinking off); the round's wall time runs from the first send to the last token. Total tok/s =
all completion tokens / wall; per-chat = each request's own decode speed (server timings). Two rounds per N, the second
recorded. Appends one row per N to docs/rdna3-log/results.jsonl (kind "concurrent", length = N).
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import statistics
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "rdna3-log" / "results.jsonl"
TASKS = ["Write a Python module that implements an LRU cache with get, put, delete and resize, with docstrings.",
         "Explain how TCP congestion control works, with the main algorithms and their trade-offs.",
         "Write a Rust function that merges k sorted vectors using a binary heap, with tests.",
         "Write a detailed guide to auditing a warehouse inventory, with steps and checklists.",
         "Implement a binary search tree in C++ with insert, delete and in-order traversal.",
         "Explain the causes and consequences of the French Revolution in detail.",
         "Write a SQL schema and queries for a library system: books, members, loans, fines.",
         "Describe how a refrigerator works: compressor, condenser, expansion valve, evaporator."]


def one(url, model, task, n_tok):
    body = {"model": model, "messages": [{"role": "user", "content": task}], "max_tokens": n_tok, "temperature": 0,
            "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}, "ignore_eos": True}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.monotonic()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    return {"tokens": (r.get("usage") or {}).get("completion_tokens", 0), "end": time.monotonic(), "start": t0,
            "tps": (r.get("timings") or {}).get("predicted_per_second")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--n", default="1,2,4")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--quant", default="UD-IQ4_XS")
    ap.add_argument("--setup", default="")
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()
    date = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    for n in [int(x) for x in a.n.split(",")]:
        for rnd in range(2):
            t0 = time.monotonic()
            with cf.ThreadPoolExecutor(n) as ex:
                res = list(ex.map(lambda i: one(a.url, a.model, TASKS[i % len(TASKS)], a.tokens), range(n)))
            wall = max(r["end"] for r in res) - t0
            total = sum(r["tokens"] for r in res) / wall
            per = statistics.median([r["tps"] for r in res if r["tps"]] or [0])
        print(f"N={n}: total {total:7.1f} tok/s, per chat {per:6.1f} tok/s (median), wall {wall:5.1f} s", flush=True)
        if not a.no_record:
            with RECORD.open("a") as f:
                f.write(json.dumps({"date": date, "commit": "", "engine": "strata-rdna3", "label": a.label, "model": a.model,
                                    "quant": a.quant, "setup": a.setup, "kind": "concurrent", "length": n, "repeats": 1,
                                    "prefill_tps": None, "decode_tps": total, "accept": None, "retrieval": 1.0,
                                    "out_tokens": [r["tokens"] for r in res], "server_prompt_tokens": [], "timing_source": "client",
                                    "note": f"total over {n} concurrent chats; per-chat median {per:.1f}"}) + "\n")


if __name__ == "__main__":
    main()
