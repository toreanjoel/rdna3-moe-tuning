#!/usr/bin/env bash
# rdna3/nemochonk.sh setup|check|serve - NemoChonk-Nano-95B-A7B (GSQ-RCO IQ3_S) on this repo's own engine build (nemochonk/,
# rdna3/build-nemochonk.sh). Normally started by the launcher: ./strata-rdna3.sh nemochonk setup|serve|stop|build
# setup downloads the model (40 GB), the DMTP5 drafter (1.1 GB), the tokenizer and Strata's server package (0.1 GB), all sha256 checked,
# resumable, then builds the engine. check: is everything here?
# Env: HOST PORT CTX (131072) DRAFT (on|off: the DMTP5 drafter) XARGS (engine flags); any NCX_* switch passes through.
# The API server is Strata 0.2.42's own package (CONTROL); this repo's serve/ does not know this model yet.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); R=${R:-$(cd "$HERE/.." && pwd)}
D=${D:-$R/data}; M=${M:-$D/models/NemoChonk-Nano-95B-A7B}
MODEL=${MODEL:-$M/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf}; DRAFTER=${DRAFTER:-$M/NemoChonk-Nano-95B-A7B-DMTP5.strata}
CONTROL=${CONTROL:-$M/server-0.1.94}; EXE=${EXE:-$HERE/build-nemochonk/strata-nemochonk}; TOK=${TOK:-$M/tokenizer}
HOST=${HOST:-127.0.0.1}; PORT=${PORT:-8080}; CTX=${CTX:-131072}; DRAFT=${DRAFT:-on}; LOGS=${LOGS:-$R/logs}; CMD=${1:-serve}
HF=https://huggingface.co; ST=$HF/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main
files() { cat <<EOF
39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409 39965122144 NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf $HF/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf
af6e03223b72cf7533fee38bd378751f35c94bb081b6051ea75d68ab227aa86a 1075544064 NemoChonk-Nano-95B-A7B-DMTP5.strata $ST/NemoChonk-Nano-95B-A7B-DMTP5.strata
e4e23e1b23855c04f60e1b70371cf91e6d1f925e7e720b816a5df4ec5bcbf093 3117 tokenizer/chat_template.jinja $ST/tokenizer/chat_template.jinja
3fd9a94bfee93cfed66adb442b2913a5d5e63e38f86b3abd17476aa395ce4ef6 3408 tokenizer/config.json $ST/tokenizer/config.json
cb53cc295b30798eca63e152db641fd89ef51bc06908fb1d99327d1a90998906 168 tokenizer/generation_config.json $ST/tokenizer/generation_config.json
71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297 3908 tokenizer/params.json $ST/tokenizer/params.json
68d5667bc45bbb31d39b02bd73f6a566e16876c082246c10c9dda89b66da125e 424 tokenizer/preprocessor_config.json $ST/tokenizer/preprocessor_config.json
27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c 33528416 tokenizer/tekken.json $ST/tokenizer/tekken.json
d1a79d6979bfe8037c6ef5cb42812ce9e0740261cdcdcd3e42e6e0d7d81547e3 22176222 tokenizer/tokenizer.json $ST/tokenizer/tokenizer.json
2d171e0b4de9e8064a80bd6a4e3b50e419d32dff0bc2b1a84581bfda941e9347 237 tokenizer/tokenizer_config.json $ST/tokenizer/tokenizer_config.json
EOF
}
SERVER=(15c8e34e5c6078b1f1db532d37328ce89852f4584d8630531012bf18a4c37f06 97181486 strata-control-0.1.94-linux-x86_64.tar.gz https://github.com/Niko1221/Strata/releases/download/v0.2.42/strata-control-0.1.94-linux-x86_64.tar.gz)
get() {   # sha size file url
  [ -s "$M/$3" ] && { echo "have $3"; return; }
  mkdir -p "$(dirname "$M/$3")"
  curl -fL --retry 5 -C - -o "$M/$3.part" "$4" </dev/null && echo "$1  $M/$3.part" | sha256sum -c - && mv "$M/$3.part" "$M/$3" || { echo "download failed: $3"; exit 1; }
}
if [ "$CMD" = setup ]; then
  mkdir -p "$M"; need=0
  while read -r _ size f _; do [ -s "$M/$f" ] || need=$((need + size - $(stat -c %s "$M/$f.part" 2>/dev/null || echo 0))); done < <(files)
  free=$(df --output=avail -B1 "$M" | tail -1)
  echo "to download: $((need / 1000000)) MB, free: $((free / 1000000000)) GB"
  [ "$free" -gt $((need + 5000000000)) ] || { echo "not enough disk space"; exit 1; }
  [ "${DRY:-0}" = 1 ] && exit 0
  while read -r sha size f url; do get "$sha" "$size" "$f" "$url"; done < <(files)
  if [ ! -s "$CONTROL/serve/server.py" ]; then
    get "${SERVER[@]}"; rm -rf "$CONTROL.new"; mkdir -p "$CONTROL.new"
    tar -xzf "$M/${SERVER[2]}" -C "$CONTROL.new" --strip-components="$(tar -tzf "$M/${SERVER[2]}" | awk -F/ '/serve\/server.py$/ && !n {n = NF - 2; print n}')"
    [ -s "$CONTROL.new/serve/server.py" ] && mv "$CONTROL.new" "$CONTROL" && rm -f "$M/${SERVER[2]}" || { echo "server package: unexpected layout"; exit 1; }
  fi
  [ -x "$EXE" ] || "$HERE/rdna3/build-nemochonk.sh"
  echo "done: ./strata-rdna3.sh nemochonk serve"; exit 0
fi
for f in "$MODEL" "$DRAFTER" "$CONTROL/serve/server.py" "$TOK/tekken.json"; do
  [ -s "$f" ] || { echo "NemoChonk is not complete on this PC (no $f): ./strata-rdna3.sh nemochonk setup downloads it"; exit 1; }; done
[ -x "$EXE" ] || { echo "engine not built: ./strata-rdna3.sh nemochonk build"; exit 1; }
[ "$CMD" != check ] || exit 0
export NCX_SPEC_SAMPLED=${NCX_SPEC_SAMPLED:-1}   # draft at temperature > 0 too: every token is still drawn from the model itself
# mixer and routed experts of a layer at the same time (Strata: off on RDNA3, slower on a 20 GB 7900 XT). Here, 2026-12-25, 3 alternating
# pairs: greedy 107.4 -> 111.5, temp 1 104.5 -> 108.1 tok/s
export NCX_OVERLAP=${NCX_OVERLAP:-1}
# shared expert right behind the mixer, and router results written straight into CPU memory. 2026-12-25, 2 alternating pairs, both on top of
# overlap: greedy 111.6 -> 119.5, temp 1 108.2 -> 115.5 tok/s
export NCX_SH_EARLY=${NCX_SH_EARLY:-1} NCX_HOST_WRITE=${NCX_HOST_WRITE:-1}
# our kernel: the six input matrices of a recurrent layer in one launch (bit-identical). 2 alternating pairs: greedy 119.7 -> 124.9, temp 1 115.5 -> 122.5 tok/s
export NCX_GDP_IN6=${NCX_GDP_IN6:-1}
# our kernels read weights ahead: the experts' second matrix and the trunk matrices. 2 alternating pairs: greedy 125.2 -> 129.2, temp 1 122.7 -> 127.1 tok/s,
# the six greedy test answers word for word those of Strata's own settings. (NCX_WSTEP_GGUF=1 gains ~1% more but changes the answers: left off.)
export NCX_X2_UNROLL=${NCX_X2_UNROLL:-4} NCX_IQ_RA=${NCX_IQ_RA:-4}
# the routed-expert side in fewer launches (gate + down, combine + norm; bit-identical, 11 = compare). 2 alternating pairs: greedy 129.2 -> 131.6,
# temp 1 127.2 -> 129.1 tok/s
export NCX_XCHAIN=${NCX_XCHAIN:-3}
# prompt reading: the recurrent layers' scan with each chunk's system in registers (Strata's kernel for RDNA2). 32K prompt 1,678 -> 2,338 tok/s;
# next-token probabilities as close to the old scan's as the old scan's are to its own with another chunk size
export NCX_GDP_SCAN=${NCX_GDP_SCAN:-4}
# Experts that are not on the card are computed by the processor instead of copied over first: ~130 -> ~146 tok/s at temp 1.
# The processor rounds differently, so answers can differ in wording; HumanEval is the same 160/164. NCX_SPEC_CPU=0 NCX_CPU_EXPERTS=0 = off.
export NCX_SPEC_CPU=${NCX_SPEC_CPU:-1} NCX_CPU_EXPERTS=${NCX_CPU_EXPERTS:-16}
# Strata 0.2.44's prompt attention on the matrix units: reads prompts 10-25% faster. Off: HumanEval 157, 156, 157 of 164 with it, 160 and 158 without.
# NCX_IDX_WMMA=1 NCX_MQA_WMMA=1 = on.
export NCX_IDX_WMMA=${NCX_IDX_WMMA:-0} NCX_MQA_WMMA=${NCX_MQA_WMMA:-0}
export HIP_VISIBLE_DEVICES=0
CFG=$LOGS/nemochonk-$PORT.json; LOG=$LOGS/nemochonk-$PORT.log; mkdir -p "$LOGS"
"$CONTROL/python/bin/python3" - "$CFG" "$EXE" "$TOK" "$LOG" "$([ "$DRAFT" = on ] && echo "$DRAFTER")" --model "$MODEL" --ctx "$CTX" ${XARGS:-} <<'PY'
import json, sys, os
cfg, exe, tok, log, drafter, *args = sys.argv[1:]
c = {"exe": exe, "args": args, "cwd": os.path.dirname(exe), "tokenizer": tok, "model_name": "nemochonk-nano-95b-a7b", "arch": "nemochonk",
  "family": "nemochonk", "backend": "hip", "gpu": [0], "log": log, "drafting": "auto" if drafter else "off", "open_browser": False,
  "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}}
if drafter: c["nemochonk_dmtp5"] = drafter
json.dump(c, open(cfg, "w"), indent=1)
PY
cd "$CONTROL"; XDG_CONFIG_HOME=$M/.config XDG_STATE_HOME=$M/.state nohup setsid ./python/bin/python3 -m serve.server --engine strata --config "$CFG" \
  --host "$HOST" --port "$PORT" --no-api-key > "$LOGS/nemochonk-$PORT.out" 2>&1 &
pid=$!; echo "loading NemoChonk ..."
for _ in $(seq 240); do curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null && { echo "serving http://$HOST:$PORT/v1 (pid $pid, log $LOG)"; exit 0; }
  kill -0 $pid 2>/dev/null || break; sleep 1; done
tail -5 "$LOGS/nemochonk-$PORT.out"; echo "did not start; see $LOG"; exit 1
