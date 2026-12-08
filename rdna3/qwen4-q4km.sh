#!/usr/bin/env bash
# Qwen4-35B-A3B UD-Q4_K_M on one RX 7900 XTX with this repo's q4_lite engine (README "Qwen4-35B-A3B (UD-Q4_K_M)").
#   rdna3/qwen4-q4km.sh serve | stop | config
# Env: D (data folder: models/ packs/), U (converted files, default $D/up1208), EXE, PORT, CTX (default 65536: every expert
# stays on the card), OWN (1 = own-packet dispatch with per-kernel argument copies, 0 = hipGraphLaunch), PY (python with the
# server's packages), TUNER (a script run as `$TUNER tune` before the server starts, e.g. the power-cap launcher).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
D=${D:-$HOME/work/rdna3/data}; U=${U:-$D/up1208}; M=$D/models/Qwen4-35B-A3B
EXE=${EXE:-$HERE/build-q4lite/strata}; PORT=${PORT:-8080}; CTX=${CTX:-65536}; OWN=${OWN:-1}
PY=${PY:-python3}; LOGS=${LOGS:-$HERE/logs}; CFG=$LOGS/qwen4-q4km-$PORT.json
config() {
  mkdir -p "$LOGS"
  "$PY" - "$HERE/docs/qwen4/strata-qwen4-best-1gpu.json" "$CFG" <<PY
import json, sys
c = json.load(open(sys.argv[1]))
s = json.dumps(c)
s = s.replace("/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", "$M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
s = s.replace("/models/qwen4-35b-a3b/expert-profile.bin", "$D/packs/qwen4-35b-iq4xs/expert-profile-all.bin").replace("/models/qwen4-35b-a3b", "$U")
c = json.loads(s)
c["exe"] = "$EXE"; c["port"] = $PORT; c["model_name"] = "qwen4-35b-a3b"
c["env"] = {"STRATA_NO_ARENA_THP": "1", **({"STRATA_OWN_DISPATCH_NOSPAN": "1"} if "$OWN" == "1" else {"STRATA_OWN_DISPATCH": "0"})}
a = c["args"]; a[a.index("--max-context") + 1] = "$CTX"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
  echo "$CFG"
}
stop() { pkill -f "serve.server --engine strata --config $CFG" 2>/dev/null || true; sleep 3; pkill -f "^$EXE" 2>/dev/null || true; }
case "${1:-serve}" in
  config) config ;;
  stop) stop ;;
  serve)
    stop; config >/dev/null
    [ -n "${TUNER:-}" ] && "$TUNER" tune
    cd "$HERE"; nohup "$PY" -m serve.server --engine strata --config "$CFG" --port "$PORT" --no-api-key > "$LOGS/qwen4-q4km-$PORT.log" 2>&1 &
    for _ in $(seq 1 100); do curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -qi 'ok\|ready' && { echo "serving http://127.0.0.1:$PORT/v1 (log $LOGS/qwen4-q4km-$PORT.log)"; exit 0; }; sleep 3; done
    echo "did not start; see $LOGS/qwen4-q4km-$PORT.log"; exit 1 ;;
  *) echo "usage: $0 serve|stop|config"; exit 2 ;;
esac
