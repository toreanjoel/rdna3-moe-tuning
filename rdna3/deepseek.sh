#!/usr/bin/env bash
# rdna3/deepseek.sh serve - DeepSeek-V4.1-Flash-1214 (GSQ-RCO IQ1_S) on this repo's own engine build (dsv41/,
# rdna3/build-dsv41.sh). Normally started by the launcher: ./strata-rdna3.sh deepseek serve|stop|build
# Env: HOST PORT CTX (65536) DSPARK (off|on; off is as fast on 92 GB of RAM) XARGS (engine flags).
# The API server is Strata 0.2.39's own package (CONTROL); this repo's serve/ does not know the 1214 model yet.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); R=${R:-$(cd "$HERE/.." && pwd)}
D=${D:-$R/data}; M=${M:-$D/models/DeepSeek-V4.1-Flash-1214}; N=DeepSeek-V4.1-Flash-1214
W=${W:-$R/bench/dsv41-1223}; CONTROL=${CONTROL:-$W/control-0.1.91}; EXE=${EXE:-$HERE/build-dsv41/strata-dsv41}
HOST=${HOST:-127.0.0.1}; PORT=${PORT:-8080}; CTX=${CTX:-65536}; DSPARK=${DSPARK:-off}; LOGS=${LOGS:-$R/logs}
[ -x "$EXE" ] || { echo "engine not built: $HERE/rdna3/build-dsv41.sh"; exit 1; }
for f in "$M/$N-GSQ-RCO-IQ1_S-00001-of-00005.gguf" "$M/$N-Engram-IQ4_NL.gguf" "$CONTROL/serve/server.py" "$W/tok/tokenizer/vocab.json"; do
  [ -s "$f" ] || { echo "missing: $f"; exit 1; }; done
# placement of the experts VRAM holds (docs/rdna3-log/LOG.md, 2026-12-23): follow the answer's own recent experts
export STRATA_DS4_PROMPT_HEAT=${STRATA_DS4_PROMPT_HEAT:-128} STRATA_DS4_HEAT_HL=${STRATA_DS4_HEAT_HL:-128}
export DS4_CACHE_BONUS=${DS4_CACHE_BONUS:-0.5} DS4_CACHE_INFLIGHT=${DS4_CACHE_INFLIGHT:-32} HIP_VISIBLE_DEVICES=0
PROF=(); [ -s "$W/prof.bin" ] && PROF=(--expert-profile "$W/prof.bin" --profile-readonly)
if [ "$DSPARK" = on ]; then SPEC=(--dspark-gguf "$M/dspark-$N-MXFP4.gguf" --mmap-experts on --ssd-cache 0); else SPEC=(--dspark off); fi
CFG=$LOGS/deepseek-$PORT.json; LOG=$LOGS/deepseek-$PORT.log; mkdir -p "$LOGS"
"$CONTROL/python/bin/python3" - "$CFG" "$EXE" "$W/tok/tokenizer" "$LOG" "$DSPARK" --model "$M/$N-GSQ-RCO-IQ1_S-00001-of-00005.gguf" --max-context "$CTX" \
  --eos 1 --engram "$M/$N-Engram-IQ4_NL.gguf" --vision off "${SPEC[@]}" "${PROF[@]}" ${XARGS:-} <<'PY'
import json, sys, os
cfg, exe, tok, log, ds, *args = sys.argv[1:]
json.dump({"exe": exe, "args": args, "cwd": os.path.dirname(exe), "tokenizer": tok, "model_name": "deepseek-v4.1-flash-1214", "arch": "deepseek41",
  "family": "deepseek41", "backend": "hip", "log": log, "drafting": "auto" if ds == "on" else "off", "ui_vision_enabled": False,
  "open_browser": False, "sampling": {"temperature": 1.0, "top_p": 1.0}}, open(cfg, "w"), indent=1)
PY
cd "$CONTROL"; XDG_CONFIG_HOME=$W/.config XDG_STATE_HOME=$W/.state nohup setsid ./python/bin/python3 -m serve.server --engine strata --config "$CFG" \
  --host "$HOST" --port "$PORT" --no-api-key > "$LOGS/deepseek-$PORT.out" 2>&1 &
pid=$!; echo "loading DeepSeek (~30 s, ~83 GB of RAM) ..."
for _ in $(seq 240); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null && { echo "serving http://$HOST:$PORT/v1 (log $LOG)"; exit 0; }
  kill -0 $pid 2>/dev/null || break; sleep 1; done
tail -5 "$LOGS/deepseek-$PORT.out"; echo "did not start; see $LOG"; exit 1
