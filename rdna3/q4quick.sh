#!/usr/bin/env bash
# rdna3/q4quick.sh - the fast inner loop for Qwen4-35B-A3B kernel work: the CLI engine (no server) on two fixed prompts,
# 512 greedy tokens each; prints decode tok/s and whether the tokens equal the reference (exact change or not).
#   rdna3/q4quick.sh [ref|NAME] ["ENV=1 ..."] ["--extra args"]      (the GPU must be free: ./strata-rdna3.sh stop)
#   ref   writes the reference tokens (logs/q4quick/ref-*.txt) with the current binary and settings
# EXE=path overrides the engine binary (default engine/strata-qwen4-35b).
set -uo pipefail
cd "$(dirname "$0")/.."
../strata-rdna3.sh stop >/dev/null 2>&1 || true   # the GPU must be free (a server holds all of it)
NAME=${1:-run}; XE=${2:-}; XA=${3:-}
O=../logs/q4quick; mkdir -p "$O"
EXE=${EXE:-engine/strata-qwen4-35b}
CFG=${CFG:-rdna3/state/qwen4-1gpu-8080.json}
[ -s "$CFG" ] || { echo "no $CFG: serve qwen4 once first"; exit 1; }
if [ ! -s "$O/prompt-code.txt" ]; then
  .venv/bin/python - "$O" <<'PY'
import sys
sys.path[:0] = ["rdna3", ".", "tools"]
import bench as B
from serve.frontend import openai_to_messages
svc = B.encoder({"tokenizer": "../data/packs/qwen4-35b-iq4xs/tokenizer"})
P = {"code": "Write a Python module that implements a small LRU cache class with get, put, delete and a resize method, with docstrings and tests.",
     "prose": "Explain how a refrigerator works: the compressor, condenser, expansion valve and evaporator, and common faults."}
for k, p in P.items():
    ids = svc.encode_prompt(*openai_to_messages(B.payload("x", p, 512)))
    open(f"{sys.argv[1]}/prompt-{k}.txt", "w").write(",".join(map(str, ids)))
PY
fi
read -r -a ARGS < <(.venv/bin/python - "$CFG" <<'PY'
import json, sys, shlex
c = json.load(open(sys.argv[1]))
drop = {"--conversation-cache-mib", "--conversation-cache-slots", "--max-context", "--stats"}
a, out, i = c["args"], [], 0
while i < len(a):
    if a[i] in drop:
        i += 1
        if i < len(a) and not a[i].startswith("--"): i += 1
        continue
    out.append(a[i]); i += 1
print(" ".join(shlex.quote(x) for x in out))
PY
)
ENVS=$(.venv/bin/python -c "import json,shlex; c=json.load(open('$CFG')); print(' '.join(f'{k}={shlex.quote(str(v))}' for k,v in c['env'].items() if k not in ('STRATA_VERIFY_PROFILE','STRATA_DECODE_TIMING','STRATA_SPEC_TRACE')))")   # diagnostics off
for k in code prose; do
  eval env $ENVS $XE "$EXE" "${ARGS[@]}" $XA --max-context 8192 --tokens-file "$O/prompt-$k.txt" --max-new 512 > "$O/$NAME-$k.log" 2>&1
  tok=$(grep '^output' "$O/$NAME-$k.log" | cut -d: -f2)
  tps=$(grep '^decode' "$O/$NAME-$k.log" | grep -oE '[0-9.]+ tok/s')
  rnd=$(grep '^speculation' "$O/$NAME-$k.log" | grep -oE '[0-9.]+ tokens per round')
  if [ "$NAME" = ref ]; then echo "$tok" > "$O/ref-$k.txt"; same="(reference)"
  elif [ -s "$O/ref-$k.txt" ]; then
    same=$(python3 - "$O/ref-$k.txt" "$tok" <<'PY'
import sys
a = open(sys.argv[1]).read().split(); b = sys.argv[2].split()
d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
print("same tokens" if d is None and len(a) == len(b) else f"DIFFERS at token {d}")
PY
)
  else same="(no reference)"; fi
  [ -z "$tok" ] && { echo "$k: FAILED - see $O/$NAME-$k.log"; tail -3 "$O/$NAME-$k.log"; continue; }
  printf '%-28s %-6s %12s  %s  %s\n' "$NAME" "$k" "$tps" "$rnd" "$same"
done
