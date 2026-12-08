#!/usr/bin/env bash
# rdna3/llamacpp-serve.sh - the llama.cpp baseline that the running record (docs/rdna3-log) compares against.
#   rdna3/llamacpp-serve.sh [plain|mtp] [port]       (foreground; Ctrl-C stops it)
# Env: LLAMA (llama.cpp checkout with build/bin), MODEL (first shard), CTX, GPU (HIP index of the 7900 XTX), NDRAFT,
#      XARGS (extra llama-server flags, e.g. "--n-cpu-moe 8" when the model does not fit in VRAM)
# Settings: every layer on the GPU (-ngl 99), flash attention, f16 KV, the n-gram/PLE table read from disk on demand
# (--lazy-mode auto: on for tensors > 4 GiB), no prompt cache. mtp: the model's own MTP head (--spec-type draft-mtp).
set -euo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd)
LLAMA=${LLAMA:-$R/llama.cpp-v1.1.1}
MODEL=${MODEL:-$R/data/models/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
MODE=${1:-plain}; PORT=${2:-18090}; CTX=${CTX:-40960}; GPU=${GPU:-0}; NDRAFT=${NDRAFT:-3}
SPEC=(); [ "$MODE" = mtp ] && SPEC=(--spec-type draft-mtp --spec-draft-n-max "$NDRAFT")
export HIP_VISIBLE_DEVICES=$GPU
exec "$LLAMA/build/bin/llama-server" -m "$MODEL" -ngl 99 -fa on -c "$CTX" -np 1 --lazy-mode auto \
  --host 127.0.0.1 --port "$PORT" --alias qwen4-35b-a3b --jinja --no-cache-prompt --cache-reuse 0 "${SPEC[@]}" ${XARGS:-}
