#!/usr/bin/env bash
# rdna3/q4kseq.sh - which kernels one Qwen4 decode layer launches now: a short rocprofv3 kernel trace of the CLI engine
# (64 greedy tokens), then kernels per window and one steady GDN layer's sequence (between two expert down kernels).
#   rdna3/q4kseq.sh ["ENV=1 ..."] ["--extra args"]          (the GPU must be free)
set -uo pipefail
cd "$(dirname "$0")/.."
../strata-rdna3.sh stop >/dev/null 2>&1 || true   # the GPU must be free (a server holds all of it)
XE=${1:-}; XA=${2:-}
O=../logs/q4kseq; rm -rf "$O"; mkdir -p "$O"
CFG=${CFG:-rdna3/state/qwen4-1gpu-8080.json}
ARGSTR=$(.venv/bin/python - "$CFG" <<'PY'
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
ENVS=$(.venv/bin/python -c "import json,shlex; c=json.load(open('$CFG')); print(' '.join(f'{k}={shlex.quote(str(v))}' for k,v in c['env'].items() if k not in ('STRATA_VERIFY_PROFILE','STRATA_DECODE_TIMING','STRATA_SPEC_TRACE')))")
eval env $ENVS $XE rocprofv3 --kernel-trace -d "$O" -o run -- engine/strata-qwen4-35b $ARGSTR $XA --max-context 8192 \
  --tokens-file ../logs/q4quick/prompt-code.txt --max-new 96 > "$O/out.log" 2>&1
python3 - "$O/run_results.db" "$O/out.log" <<'PY'
import sqlite3, re, sys
c = sqlite3.connect(sys.argv[1])
rows = c.execute("select name, start, end from kernels order by start").fetchall()
log = open(sys.argv[2]).read()
ms = float(re.search(r"decode\s+\d+ tokens in ([0-9.]+) ms", log).group(1))
rounds = int(re.search(r"speculation\s+(\d+) rounds", log).group(1))
end = max(r[2] for r in rows); dec = [r for r in rows if r[1] >= end - ms * 1e6]
nm = lambda n: re.sub(r"<.*", "<>", re.sub(r"^void |strata::(kernels::|prefill::|core::)?|\(anonymous namespace\)::", "", n).split("(")[0])
print(f"{len(dec) / rounds:.0f} kernels per window ({rounds} windows)")
idx = [i for i, r in enumerate(dec) if "native_down_kernel" in r[0]]
from collections import Counter
segs = Counter(tuple(nm(dec[i][0]) for i in range(a + 1, b + 1)) for a, b in zip(idx, idx[1:]))
for seq, n in segs.most_common(2):
    print(f"layer pattern seen {n}x ({len(seq)} kernels): " + ", ".join(seq))
PY
