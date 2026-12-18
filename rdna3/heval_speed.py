#!/usr/bin/env python3
"""heval_speed.py - decode speed on short HumanEval prompts through the running server, the way the 400-800 tok/s posts
measure it (one request at a time, the median of per-request pure decode tok/s). Speed only: no generated code is run.
  rdna3/heval_speed.py --data HumanEval.jsonl.gz (github.com/openai/human-eval data/HumanEval.jsonl.gz) [--n 20] [--effort none|low|medium|high] [--temperature 0] [--max-tokens 512]
Per request it reads the server's own /metrics entry (engine decode time, tokens, drafts offered / accepted)."""
import argparse, gzip, json, statistics as st, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--url", default="http://127.0.0.1:8080")
ap.add_argument("--n", type=int, default=20); ap.add_argument("--effort", default="none")
ap.add_argument("--temperature", type=float, default=0.0); ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--label", default="")
a = ap.parse_args()
probs = [json.loads(l) for l in gzip.open(a.data, "rt")]
step = max(1, len(probs) // a.n)
pick = probs[::step][:a.n]          # spread over the set: HumanEval/0, /8, /16, ...
url = a.url.rstrip("/")


def post(body):
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=900).read())


rows = []
for p in pick:
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content":
            "Complete this Python function. Reply with the whole function in one ```python block.\n\n```python\n" + p["prompt"] + "```"}],
            "temperature": a.temperature, "max_tokens": a.max_tokens, "reasoning_effort": a.effort}
    if a.temperature > 0:
        body.update({"top_p": 0.95, "top_k": 20, "seed": 42})
    post(body)
    m = json.loads(urllib.request.urlopen(url + "/metrics", timeout=30).read())["requests"][0]
    g, acc, off, ms = m.get("engine_generated"), m.get("drafts_accepted"), m.get("drafts_offered"), m.get("decode_ms")
    rounds = (g - acc) if g and acc is not None else None
    r = {"task": p["task_id"], "prompt_tokens": m.get("prompt_tokens"), "tokens": g, "decode_ms": ms,
         "tok_s": m.get("decode_tok_s") or (g / ms * 1000 if g and ms else None),
         "tokens_per_round": g / rounds if rounds else None, "accept": acc / off if off else None}
    rows.append(r)
    print(f"{r['task']:14} prompt {r['prompt_tokens']:4}  {r['tokens']:4} tokens  {r['tok_s']:6.1f} tok/s  "
          f"{r['tokens_per_round']:.2f} tokens/round  accept {r['accept']:.2f}", flush=True)
ok = [r for r in rows if r["tok_s"]]
pooled = sum(r["tokens"] for r in ok) / sum(r["decode_ms"] for r in ok) * 1000
print(f"SUMMARY {a.label} effort={a.effort} T={a.temperature}: median {st.median(r['tok_s'] for r in ok):.1f} tok/s, "
      f"pooled {pooled:.1f}, min {min(r['tok_s'] for r in ok):.1f}, max {max(r['tok_s'] for r in ok):.1f}, "
      f"median tokens {st.median(r['tokens'] for r in ok):.0f}, tokens/round {st.median(r['tokens_per_round'] for r in ok):.2f}, "
      f"accept {st.median(r['accept'] for r in ok):.2f} ({len(ok)} prompts)", flush=True)
