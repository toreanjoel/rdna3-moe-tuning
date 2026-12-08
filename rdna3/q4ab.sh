#!/usr/bin/env bash
# rdna3/q4ab.sh - one Qwen4-35B-A3B tuning variant: serve it, benchmark it, append it to the running record.
#   rdna3/q4ab.sh LABEL [XENV] [XARGS] [NOTE]
#   e.g. rdna3/q4ab.sh "+kernel pairs" "STRATA_RDNA_PAIR=1 STRATA_GR_TAIL=1" "" "the Flash-Next pair switches"
# Env: LENGTHS (default 4096,32768), REPEATS (3), KINDS (english,code). Serves through ../strata-rdna3.sh (SETUP=qwen4-1gpu).
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
L=${1:?label}; XE=${2:-}; XA=${3:-}; NOTE=${4:-}
cd "$HERE/.."
XENV="$XE" XARGS="$XA" TUNE=${TUNE:-1} ./strata-rdna3.sh qwen4 serve >/dev/null
cd "$HERE"
.venv/bin/python rdna3/xbench.py --url http://127.0.0.1:${PORT:-8080} --engine strata-rdna3 --label "$L" \
  --model qwen4-35b-a3b --quant UD-IQ4_XS --served-model qwen4-35b-a3b \
  --tokenizer ../data/packs/qwen4-35b-iq4xs/tokenizer --lengths "${LENGTHS:-4096,32768}" --repeats "${REPEATS:-3}" \
  --kinds "${KINDS:-english,code}" --setup "qwen4-1gpu XENV=[$XE] XARGS=[$XA]" --note "$NOTE" | grep -vE '^\s+(english|code) .* rep[0-9]'
