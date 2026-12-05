#!/usr/bin/env bash
# rdna3/q4ktime.sh - where a Qwen4 decode round's GPU time goes, kernel by kernel, at one fixed window width.
# A rocprofv3 kernel trace of the CLI engine (code prompt, greedy) with every window forced to WIDTH rows
# (STRATA_SPEC_T_CYCLE), then each kernel's time per round, its launches per round, and the idle time between kernels.
#   rdna3/q4ktime.sh WIDTH ["ENV=1 ..."] ["--extra args"]        (stops a running server: the GPU must be free)
# Env: EXE (default engine/strata-qwen4-35b), TOP (rows printed, default 40), ANALYZE_ONLY=1 (the last trace again),
#      FULL=1 (kernel names with their template arguments). rocprofv3 adds ~1 us a kernel to the gaps.
set -uo pipefail
cd "$(dirname "$0")/.."
W=${1:?width}; XE=${2:-}; XA=${3:-}
EXE=${EXE:-engine/strata-qwen4-35b}
O=../logs/q4ktime-$W
if [ -z "${ANALYZE_ONLY:-}" ]; then ../strata-rdna3.sh stop >/dev/null 2>&1 || true; rm -rf "$O"; mkdir -p "$O"; fi
CFG=${CFG:-rdna3/state/qwen4-1gpu-8080.json}
[ -s ../logs/q4quick/prompt-code.txt ] || { echo "run rdna3/q4quick.sh ref once first (it writes the prompts)"; exit 1; }
ARGSTR=$(.venv/bin/python - "$CFG" <<'PY'
import json, sys, shlex
c = json.load(open(sys.argv[1]))
drop = {"--conversation-cache-mib", "--conversation-cache-slots", "--max-context", "--stats", "--spec", "--draft-cap"}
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
SP=$(( W > 6 ? W : 6 ))
[ -n "${ANALYZE_ONLY:-}" ] || eval env $ENVS STRATA_SPEC_T_CYCLE=$W $XE rocprofv3 --kernel-trace -d "$O" -o run -- "$EXE" $ARGSTR --spec $SP --draft-cap $SP $XA \
  --max-context 8192 --tokens-file ../logs/q4quick/prompt-code.txt --max-new 256 > "$O/out.log" 2>&1
DB="$O/run_results.db"; [ -s "$DB" ] || DB=$(find "$O" -name '*results.db' | head -1)
[ -s "$DB" ] || { echo "no trace database in $O (see $O/out.log)"; exit 1; }
python3 - "$DB" "$O/out.log" "${TOP:-40}" "${FULL:-0}" <<'PY'
import sqlite3, re, sys
from collections import defaultdict
c = sqlite3.connect(sys.argv[1])
tabs = [r[0] for r in c.execute("select name from sqlite_master where type in ('table','view')")]
t = "kernels" if "kernels" in tabs else next(x for x in tabs if "kernel" in x.lower() and "dispatch" in x.lower())
cols = [r[1] for r in c.execute(f"pragma table_info({t})")]
nm_col = next(x for x in ("name", "kernel_name", "KernelName") if x in cols)
st_col = next(x for x in ("start", "start_ns", "Start_Timestamp") if x in cols)
en_col = next(x for x in ("end", "end_ns", "End_Timestamp") if x in cols)
rows = c.execute(f"select {nm_col}, {st_col}, {en_col} from {t} order by {st_col}").fetchall()
log = open(sys.argv[2]).read()
ms = float(re.search(r"decode\s+\d+ tokens in ([0-9.]+) ms", log).group(1))
rounds = int(re.search(r"speculation\s+(\d+) rounds", log).group(1))
end = max(r[2] for r in rows)
dec = [r for r in rows if r[1] >= end - ms * 1e6]
full = sys.argv[4] == "1"   # FULL=1: keep the template arguments (which format / width each launch was)
nm = lambda n: (lambda k: k if full else re.sub(r"<.*", "<>", k))(re.sub(r"^void |strata::(kernels::|prefill::|core::)?|\(anonymous namespace\)::", "", n).split("(")[0])
tot, cnt = defaultdict(float), defaultdict(int)
busy = 0.0
for n, s, e in dec:
    k = nm(n); tot[k] += (e - s) / 1e3; cnt[k] += 1; busy += (e - s) / 1e3
span = (dec[-1][2] - dec[0][1]) / 1e3
print(f"{rounds} rounds, {len(dec) / rounds:.0f} kernels a round; per round: GPU busy {busy / rounds / 1e3:.2f} ms, "
      f"span {span / rounds / 1e3:.2f} ms, idle between kernels {(span - busy) / rounds / 1e3:.2f} ms")
print(f"{'kernel':60s} {'us/round':>9s} {'launches':>9s} {'us each':>8s}")
for k, v in sorted(tot.items(), key=lambda kv: -kv[1])[:int(sys.argv[3])]:
    print(f"{k[:(110 if full else 60)]:{110 if full else 60}s} {v / rounds:9.1f} {cnt[k] / rounds:9.1f} {v / cnt[k]:8.2f}")
PY
