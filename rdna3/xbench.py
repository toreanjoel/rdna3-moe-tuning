#!/usr/bin/env python3
"""Engine-neutral benchmark: the rdna3/bench.py protocol against ANY OpenAI-compatible server already running
(this fork's serve/server.py, llama.cpp's llama-server, ...), appended to the running record.

    .venv/bin/python rdna3/xbench.py --url http://127.0.0.1:18090 --engine llama.cpp-v1.1.1 \
        --model qwen4-35b-a3b --quant UD-IQ4_XS --setup "1gpu fa=on ngl=99" --lengths 4096,32768

Protocol (same as rdna3/bench.py): for every input length, `--repeats` prompts of that many tokens (counted with the
Qwen tokenizer + chat template in --tokenizer; Qwen3.8-Flash-Next and Qwen4-35B-A3B share the 248,320-token vocabulary)
holding three secret codes at the start, middle and end, then a request for a long answer.  Two kinds of answer:
`english` (an inventory-auditing guide) and `code` (a Python inventory-auditing module), because MTP drafting is
accepted more often on code.  256 output tokens, temperature 0 (--temperature/--top-p/--top-k: sampled, seed 42 + repeat), no prompt cache, thinking off.  One warm-up.
Speeds are the server's own timings when it reports them (llama.cpp-style `timings`), else client-side (TTFT for the
prompt, the rest for decode).  A cell is the median of the repeats.  Each request must return the three codes.

Every cell is appended as one JSON line to docs/rdna3-log/results.jsonl (date, git commit, engine, model, quant, setup,
kind, length, prefill / decode tok/s, draft acceptance when reported, retrieval).  docs/rdna3-log/plot.py draws the
charts from that file.
"""
import argparse
import datetime
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rdna3"))
import bench as B   # noqa: E402  (encoder, exact_prompt, CODES, WARMUP)

RECORD = ROOT / "docs" / "rdna3-log" / "results.jsonl"
CODE_ASK = ("\nReturn the three secret codes in order, then write a detailed inventory auditing guide of at "
            "least 1500 words. Do not stop after listing the codes.")
CODE_ASK_PY = ("\nReturn the three secret codes in order, then write a complete Python module that audits this "
               "inventory: dataclasses, parsing, validation, reconciliation and a CLI, with docstrings. Do not stop "
               "after listing the codes.")


def prompt_for(service, target, repeat, kind):
    text = B.exact_prompt(service, "x", target, repeat)
    if kind == "code":
        # same records and padding; swap the request for the code one, then trim padding until it fits again
        text = text.replace(CODE_ASK, CODE_ASK_PY)
        from serve.frontend import openai_to_messages
        count = lambda t: len(service.encode_prompt(*openai_to_messages(B.payload("x", t, 256))))
        while count(text) > target and " x\n" in text:
            text = text.replace(" x\nReturn", "\nReturn", 1)
    return text


def request(url, body):
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    started, first, content, usage, timings, n_chunks = time.monotonic(), None, [], {}, {}, 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            e = json.loads(data)
            if "error" in e:
                raise RuntimeError(e)
            timings, usage = e.get("timings", timings), e.get("usage") or usage
            for choice in e.get("choices", []):
                delta = choice.get("delta", {})
                piece = delta.get("content") or delta.get("reasoning_content")
                if piece:
                    n_chunks += 1
                    if first is None:
                        first = time.monotonic() - started
                content.append(delta.get("content") or "")
    return {"content": "".join(content), "usage": usage, "timings": timings, "ttft_s": first,
            "wall_s": time.monotonic() - started}


def speeds(r, n_prompt):
    t, u = r["timings"] or {}, r["usage"] or {}
    n_out = u.get("completion_tokens") or t.get("predicted_n") or 0
    pre = t.get("prompt_per_second")
    dec = t.get("predicted_per_second")
    src = "server"
    if not pre or not dec:
        src = "client"
        pre = n_prompt / r["ttft_s"] if r["ttft_s"] else None
        dec = (n_out - 1) / (r["wall_s"] - r["ttft_s"]) if r["ttft_s"] and n_out > 1 else None
    acc = None
    if t.get("draft_n"):
        acc = t.get("draft_n_accepted", 0) / t["draft_n"]
    for k in ("draft_acceptance", "spec_acceptance", "mtp_acceptance"):
        if acc is None and isinstance(t.get(k), (int, float)):
            acc = t[k]
    return pre, dec, acc, n_out, src


def git_rev():
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return rev + ("+dirty" if dirty else "")
    except OSError:
        return "?"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", required=True)
    ap.add_argument("--engine", required=True, help="e.g. strata-rdna3, llama.cpp-v1.1.1")
    ap.add_argument("--model", required=True, help="e.g. qwen3.8-flash-next, qwen4-35b-a3b")
    ap.add_argument("--quant", required=True)
    ap.add_argument("--setup", default="", help="free text: GPUs, flags that matter")
    ap.add_argument("--label", default="", help="short name for this run in the charts (default engine)")
    ap.add_argument("--served-model", default="", help="the 'model' field to send (default: whatever the server takes)")
    ap.add_argument("--lengths", default="4096,32768")
    ap.add_argument("--kinds", default="english,code")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--tokenizer", default=str(ROOT.parent / "data" / "packs" / "iq3_s" / "tokenizer"))
    ap.add_argument("--no-record", action="store_true", help="print only, do not append to results.jsonl")
    ap.add_argument("--note", default="")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="0 = greedy (the old protocol); e.g. 1.0 with --top-p 0.95 --top-k 20 (the model card's thinking set)")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42, help="repeat r sends seed + r when sampling (temperature > 0)")
    ap.add_argument("--spec-min-p", type=float, default=None, help="the engine's draft-probability floor for these requests only")
    a = ap.parse_args()

    service = B.encoder({"tokenizer": a.tokenizer})
    from serve.frontend import openai_to_messages
    count = lambda t: len(service.encode_prompt(*openai_to_messages(B.payload("x", t, a.max_tokens))))

    def body(text, rep=0):
        b = B.payload(a.served_model or a.model, text, a.max_tokens)
        b["temperature"] = a.temperature
        if a.temperature > 0:
            b["seed"] = a.seed + rep
            if a.top_p is not None: b["top_p"] = a.top_p
            if a.top_k is not None: b["top_k"] = a.top_k
        if a.spec_min_p is not None: b["strata_tune"] = {"spec_min_p": a.spec_min_p}
        b["n_predict"] = a.max_tokens          # llama-server: hard cap even if max_tokens is mapped differently
        b["ignore_eos"] = True                 # both servers: always 256 tokens, so decode speeds compare
        return b

    print(f"warm-up ({a.engine})", flush=True)
    request(a.url, body(B.WARMUP))
    rev, date = git_rev(), datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    print(f"{'kind':8} {'len':>7} {'prefill':>9} {'decode':>8} {'accept':>7} {'codes':>5}")
    for kind in a.kinds.split(","):
        for n in [int(x) for x in a.lengths.split(",")]:
            rows = []
            for rep in range(a.repeats):
                text = prompt_for(service, n, rep, kind)
                n_prompt = count(text)
                r = request(a.url, body(text, rep))
                pre, dec, acc, n_out, src = speeds(r, n_prompt)
                ok = all(c in r["content"] for c in B.CODES)
                rows.append((pre, dec, acc, ok, n_out, (r["usage"] or {}).get("prompt_tokens"), src))
                h = hashlib.md5((r["content"] or "").encode()).hexdigest()[:8]   # the same output on every run (temperature 0)?
                print(f"  {kind:8} {n:>7} rep{rep}: prefill {pre or 0:8.1f} decode {dec or 0:7.1f} accept {acc or 0:.3f} out {n_out} "
                      f"prompt {(r['usage'] or {}).get('prompt_tokens')} codes {'ok' if ok else 'MISS'} ({src}) output {h}", flush=True)
            med = lambda i: statistics.median([x[i] for x in rows if x[i] is not None]) if any(x[i] is not None for x in rows) else None
            cell = {"date": date, "commit": rev, "engine": a.engine, "label": a.label or a.engine, "model": a.model,
                    "quant": a.quant, "setup": a.setup, "kind": kind, "length": n, "repeats": a.repeats,
                    "prefill_tps": med(0), "decode_tps": med(1), "accept": med(2),
                    "retrieval": sum(x[3] for x in rows) / len(rows), "out_tokens": [x[4] for x in rows],
                    "server_prompt_tokens": [x[5] for x in rows], "timing_source": rows[0][6], "note": a.note,
                    "decode_runs": [x[1] for x in rows], "accept_runs": [x[2] for x in rows],   # per prompt, for paired A/Bs
                    "sampling": ({"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "seed": a.seed}
                                 if a.temperature > 0 else "greedy")}
            if a.spec_min_p is not None: cell["spec_min_p"] = a.spec_min_p
            print(f"{kind:8} {n:>7} {cell['prefill_tps'] or 0:9.1f} {cell['decode_tps'] or 0:8.1f} "
                  f"{(cell['accept'] or 0):7.2f} {cell['retrieval']:5.2f}", flush=True)
            if not a.no_record:
                with RECORD.open("a") as f:
                    f.write(json.dumps(cell) + "\n")


if __name__ == "__main__":
    main()
