#!/usr/bin/env bash
# rdna3/deepseek.sh setup|check|serve - DeepSeek-V4.1-Flash-1214 (GSQ-RCO IQ1_S) on this repo's own engine build (dsv41/,
# rdna3/build-dsv41.sh). Normally started by the launcher: ./strata-rdna3.sh deepseek setup|serve|stop|build
# setup downloads the model (214 GB; DSPARK=on adds the 8.5 GB drafter), resumable, sha256 checked. check: are the files here?
# Env: HOST PORT CTX (65536) DSPARK (off|on; off is as fast on 92 GB of RAM) XARGS (engine flags).
# The API server is Strata 0.2.39's own package (CONTROL); this repo's serve/ does not know the 1214 model yet.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); R=${R:-$(cd "$HERE/.." && pwd)}
D=${D:-$R/data}; M=${M:-$D/models/DeepSeek-V4.1-Flash-1214}; N=DeepSeek-V4.1-Flash-1214
W=${W:-$R/bench/dsv41-1223}; CONTROL=${CONTROL:-$W/control-0.1.91}; EXE=${EXE:-$HERE/build-dsv41/strata-dsv41}
HOST=${HOST:-127.0.0.1}; PORT=${PORT:-8080}; CTX=${CTX:-65536}; DSPARK=${DSPARK:-off}; LOGS=${LOGS:-$R/logs}
CMD=${1:-serve}; HF=https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/resolve/main
files() { cat <<EOF
ff517301221edbf118db71da53ac416d99e2b0de1222eab9d75d633e1b44e3f2 5779749 $N-GSQ-RCO-IQ1_S-00001-of-00005.gguf
57b587cdfea6fcb396cd8935a9accc7d696a062d7cf8c90e1861d28b364a806e 20674880256 $N-GSQ-RCO-IQ1_S-00002-of-00005.gguf
5579211f9f7efe8cbdeac62a7ddf322b614a2600f0dffb8a740be216036e30fe 19119145088 $N-GSQ-RCO-IQ1_S-00003-of-00005.gguf
888a290b3c3462187c3bd5ea44bc19c90c54f9e8decd8ebe8dad27ce1ec2e564 39443632000 $N-GSQ-RCO-IQ1_S-00004-of-00005.gguf
d7b32ac2e780d6fe4ccd9785c41d380df6c7b003d7d737f4f72c301152a15db8 24596993728 $N-GSQ-RCO-IQ1_S-00005-of-00005.gguf
ddac0174e07f396ddf1933e651b6e595681cadee1bb8719179ccae79fd3c214a 110595290720 $N-Engram-IQ4_NL.gguf
EOF
  [ "$DSPARK" != on ] || echo "f8ce47f0f921eadd18993bfbbefb90d8382b47fc18e2379a487473035adb9bdd 8506280032 dspark-$N-MXFP4.gguf"; }
if [ "$CMD" = setup ]; then
  mkdir -p "$M"; need=0
  while read -r _ size f; do [ -s "$M/$f" ] || need=$((need + size - $(stat -c %s "$M/$f.part" 2>/dev/null || echo 0))); done < <(files)
  free=$(df --output=avail -B1 "$M" | tail -1)
  echo "to download: $((need / 1000000000)) GB, free: $((free / 1000000000)) GB"
  [ "$free" -gt $((need + 20000000000)) ] || { echo "not enough disk space"; exit 1; }
  [ "${DRY:-0}" = 1 ] && exit 0
  while read -r sha _ f; do
    [ -s "$M/$f" ] && { echo "have $f"; continue; }
    curl -fL --retry 5 -C - -o "$M/$f.part" "$HF/$f" </dev/null && echo "$sha  $M/$f.part" | sha256sum -c - && mv "$M/$f.part" "$M/$f" || { echo "download failed: $f"; exit 1; }
  done < <(files)
  [ -x "$EXE" ] || "$HERE/rdna3/build-dsv41.sh"
  echo "done: ./strata-rdna3.sh deepseek serve"; exit 0
fi
[ -x "$EXE" ] || { echo "engine not built: $HERE/rdna3/build-dsv41.sh"; exit 1; }
while read -r _ _ f; do [ -s "$M/$f" ] || { echo "DeepSeek is not on this PC (no $f): ./strata-rdna3.sh deepseek setup downloads it"; exit 1; }; done < <(files)
for f in "$CONTROL/serve/server.py" "$W/tok/tokenizer/vocab.json"; do [ -s "$f" ] || { echo "missing: $f"; exit 1; }; done
[ "$CMD" != check ] || exit 0
# placement of the experts VRAM holds (docs/rdna3-log/LOG.md, 2026-12-23): follow the answer's own recent experts
export STRATA_DS4_PROMPT_HEAT=${STRATA_DS4_PROMPT_HEAT:-128} STRATA_DS4_HEAT_HL=${STRATA_DS4_HEAT_HL:-128}
# text already in the chat guessed ahead (code edits, quotes), checked by the model: up to N tokens a round; 0: off
export STRATA_DS4_SUFFIX=${STRATA_DS4_SUFFIX:-5}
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
