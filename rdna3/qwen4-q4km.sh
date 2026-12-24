#!/usr/bin/env bash
# Qwen4-35B-A3B UD-Q4_K_M on one RX 7900 XTX with this repo's q4_lite engine (README.strata-rdna3.md "Qwen4-35B-A3B").
#   rdna3/qwen4-q4km.sh setup | serve | stop | config
# setup, once (24 GB download; the 11.5 GB n-gram table is shared with UD-IQ4_XS when that is already there): the Unsloth
# UD-Q4_K_M GGUF, its 40-layer trunk view (tools/qwen4_split_gguf.py, from Strata), the pack, the all-experts profile,
# the DFlash2 drafter pack and its full draft vocabulary, and the q4_lite engine.  Idempotent.
# Env: D (data folder: models/ packs/), U (converted files, default $D/up1208), EXE, PORT, CTX (the window, default 131072),
# KVGROW (default 1 = --kv-grow: the K/V starts small and grows on demand up to CTX, so every expert stays on the card and
# short prompts run at full speed; measured here to 256K. Strata-rdna3 runs one card to 1048576 but reports a host-memory
# fault on a few one-card prompts over ~500K, so stay at CTX=262144 or below. KVGROW=0 CTX=65536 is the fixed 64K window),
# OWN (1 = own-packet dispatch, 0 = hipGraphLaunch), PLEIO (where the 11.5 GB n-gram table is read from each round: ram (default,
# locks it in RAM: +4-6% decode measured 2026-12-17, same tokens) or direct (the SSD, frees the RAM)), XENV (extra engine env,
# "K=V K2=V2"), DRAFT (the DFlash2 drafter: agent (default, dari-ai's agent-tuned one: +5-9% on tool-call turns, +2% at temperature 1,
# same tokens; 2026-12-18), stock (RadixArk's) or a pack path), PY (python with the
# server's packages and numpy), GGUF_PY (llama.cpp's gguf-py, v1.1.1 or newer), DF2_URL (folder URL holding the Qwen4
# DFlash2 model.safetensors and config.json, when they are not already in $D/models/Qwen4-35B-A3B/dflash2), ROCWMMA
# (rocWMMA's library/include), TUNER (a script run as `$TUNER tune` before the server starts, e.g. the power-cap launcher).
# VISION (off | on (default): read pictures and screenshots on the CPU, text keeps its full speed | gpu: on the card, ~1 s a picture but text at
# about half speed, its 1.4 GB pushes ~1,000 experts out to RAM (2026-12-23); `setup` fetches the 0.9 GB picture file and builds the
# readers), VISION_TOKENS (the most tokens a picture may take: 1024 (default) ~5 s for a 1080p screen, 2048 ~15 s and its full detail).
# PARALLEL (default 1 = one request at a time, the others wait): 2..8 = that many requests decode together (--batch). They share
# the card's speed and run without DFlash2 drafts while they overlap; a request alone keeps full speed. SLOTCTX (default 65536):
# the tokens (prompt + reply) a request may hold to run beside others; a longer one waits and runs alone, up to CTX.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
D=${D:-$HOME/work/rdna3/data}; U=${U:-$D/up1208}; M=$D/models/Qwen4-35B-A3B
EXE=${EXE:-$HERE/build-q4lite/strata}; HOST=${HOST:-127.0.0.1}; PORT=${PORT:-8080}; CTX=${CTX:-131072}; KVGROW=${KVGROW:-1}; OWN=${OWN:-1}
PLEIO=${PLEIO:-ram}; XENV=${XENV:-}; PARALLEL=${PARALLEL:-1}; SLOTCTX=${SLOTCTX:-65536}; DRAFT=${DRAFT:-agent}
VISION_ASKED=${VISION:-}; VISION=${VISION:-on}; VISION_TOKENS=${VISION_TOKENS:-1024}; MMPROJ=$M/mmproj-Qwen4-35B-A3B-BF16.gguf; READER=$HERE/build-vision/bin/strata-vision; READER_HIP=$HERE/build-vision-hip/bin/strata-vision-hip
case "$PARALLEL" in [1-8]) ;; *) echo "PARALLEL is 1 to 8"; exit 2 ;; esac
case "$VISION" in on|gpu|off) ;; *) echo "VISION is on, gpu or off"; exit 2 ;; esac
DF2_AGENT=https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/resolve/3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9   # Apache-2.0
case "$DRAFT" in
  agent) DRAFT=$U/dflash2-pack/qwen4-35b-a3b-dflash2-dari-q8_0.pack ;;
  stock) DRAFT=$U/dflash2-pack/qwen4-35b-a3b-dflash2-q8_0.pack ;;
esac
PY=${PY:-python3}; LOGS=${LOGS:-$HERE/logs}; CFG=$LOGS/qwen4-q4km-$PORT.json
PLE=$M/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf     # the n-gram table: the same bytes in every Unsloth quant
[ -s "$PLE" ] || PLE=$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf
PROFILE=$U/expert-profile.bin
say() { printf '\n== %s\n' "$*"; }

setup() {
  local HF=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main GP=${GGUF_PY:-$HOME/work/rdna3/llama.cpp-v1.1.1/gguf-py}
  [ -d "$GP" ] || { echo "gguf-py not found at $GP (clone llama.cpp v1.1.1 or newer, or set GGUF_PY)"; exit 1; }
  mkdir -p "$M/UD-Q4_K_M" "$M/dflash2" "$M/dflash2-dari" "$U/dflash2-pack" "$LOGS"
  say "download (resumable)"
  [ -s "$U/qwen4-35b-a3b-trunk40.gguf" ] || curl -fL --retry 5 -C - -o "$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" "$HF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
  [ -s "$PLE" ] || curl -fL --retry 5 -C - -o "$PLE" "$HF/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
  local f
  for f in model.safetensors config.json; do
    [ -s "$M/dflash2-dari/$f" ] || curl -fL --retry 5 -C - -o "$M/dflash2-dari/$f" "$DF2_AGENT/$f"
    [ -s "$M/dflash2/$f" ] || [ -z "${DF2_URL:-}" ] || curl -fL --retry 5 -C - -o "$M/dflash2/$f" "$DF2_URL/$f"   # the stock drafter: optional
  done
  cd "$HERE"
  say "trunk view"
  [ -s "$U/qwen4-35b-a3b-trunk40.gguf" ] || STRATA_GGUF_PY="$GP" "$PY" tools/qwen4_split_gguf.py \
    --gguf "$M/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" --out "$U/qwen4-35b-a3b-trunk40.gguf"
  say "pack"
  [ -s "$U/pack-trunk40/index.txt" ] || STRATA_GGUF_PY="$GP" "$PY" tools/iq_pack.py --gguf "$U/qwen4-35b-a3b-trunk40.gguf" --out "$U/pack-trunk40" --compat-bf16
  [ -s "$PROFILE" ] || "$PY" -c 'import sys; sys.path.insert(0, "tools"); import make_profile as M; M.N_LAYER = 40; M.write_profile(sys.argv[1], [(l, e) for l in range(40) for e in range(256)], n_expert=256)' "$PROFILE"
  say "drafter"
  [ -s "$U/dflash2-pack/qwen4-35b-a3b-dflash2-dari-q8_0.pack" ] || "$PY" tools/dflash2_pack.py "$M/dflash2-dari/model.safetensors" "$M/dflash2-dari/config.json" "$U/dflash2-pack/qwen4-35b-a3b-dflash2-dari-q8_0.pack"
  [ -s "$U/dflash2-pack/qwen4-35b-a3b-dflash2-q8_0.pack" ] || [ ! -s "$M/dflash2/model.safetensors" ] || "$PY" tools/dflash2_pack.py "$M/dflash2/model.safetensors" "$M/dflash2/config.json" "$U/dflash2-pack/qwen4-35b-a3b-dflash2-q8_0.pack"
  [ -s "$U/dflash2-pack/draft_vocab_full.bin" ] || "$PY" -c 'import numpy as np, sys; np.arange(248320, dtype=np.int32).tofile(sys.argv[1])' "$U/dflash2-pack/draft_vocab_full.bin"
  say "engine (q4_lite)"
  cmake -S . -B build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_HIP=ON -DSTRATA_PREFILL_MMQ=ON \
    -DSTRATA_MMQ_KQUANTS=ON -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
    -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm "-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/amdgcn/bitcode" \
    ${ROCWMMA:+-DSTRATA_ROCWMMA_INCLUDE_DIR=$ROCWMMA} > "$LOGS/build-q4lite-configure.log" 2>&1 || { tail -20 "$LOGS/build-q4lite-configure.log"; exit 1; }
  nice cmake --build build-q4lite --target strata 2>&1 | tail -2
  [ "$VISION" = off ] || vision_setup
  echo "done: $0 serve"
}

vision_setup() {   # the picture file (checked) and the two readers (CPU, card); from the llama.cpp of GGUF_PY: the engine's own older one does not know the qwen4 tokenizer
  say "pictures"
  [ -s "$MMPROJ" ] || { curl -fL --retry 5 -C - -o "$MMPROJ.part" https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-BF16.gguf
    echo "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e  $MMPROJ.part" | sha256sum -c && mv "$MMPROJ.part" "$MMPROJ"; }
  # STRATA_PORTABLE=ON (AVX2): twice as fast here as the AVX-512 build, whose fast attention the reader turns off
  cmake -S "$HERE/tools/vision" -B "$HERE/build-vision" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON \
    -DLLAMA_DIR="$(cd "$GP/.." && pwd)" > "$LOGS/build-vision-configure.log" 2>&1 || { tail -20 "$LOGS/build-vision-configure.log"; exit 1; }
  nice cmake --build "$HERE/build-vision" --target strata-vision 2>&1 | tail -1
  cmake -S "$HERE/tools/vision" -B "$HERE/build-vision-hip" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF -DLLAMA_DIR="$(cd "$GP/.." && pwd)" \
    -DSTRATA_VISION_HIP=ON -DSTRATA_VISION_HIP_ARCHS=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
    -DCMAKE_PREFIX_PATH=/opt/rocm "-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/amdgcn/bitcode" \
    > "$LOGS/build-vision-hip-configure.log" 2>&1 || { tail -20 "$LOGS/build-vision-hip-configure.log"; exit 1; }
  nice cmake --build "$HERE/build-vision-hip" --target strata-vision 2>&1 | tail -1
}

config() {
  mkdir -p "$LOGS"
  PLE="$PLE" PROFILE="$PROFILE" U="$U" EXE="$EXE" PORT="$PORT" OWN="$OWN" CTX="$CTX" KVGROW="$KVGROW" PLEIO="$PLEIO" XENV="$XENV" DRAFT="$DRAFT" \
  PARALLEL="$PARALLEL" SLOTCTX="$SLOTCTX" VISION="$VISION" VISION_TOKENS="$VISION_TOKENS" MMPROJ="$MMPROJ" READER="$READER" READER_HIP="$READER_HIP" "$PY" - "$HERE/docs/qwen4/strata-qwen4-best-1gpu.json" "$CFG" <<'PYEOF'
import json, os, sys
E = os.environ
s = open(sys.argv[1]).read()
s = s.replace("/models/qwen4-35b-a3b/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", E["PLE"])
s = s.replace("/models/qwen4-35b-a3b/expert-profile.bin", E["PROFILE"]).replace("/models/qwen4-35b-a3b", E["U"])
c = json.loads(s)
c["exe"] = E["EXE"]; c["port"] = int(E["PORT"]); c["model_name"] = "qwen4-35b-a3b"
c["backend"] = "hip"   # AMD card: the monitor's GPU readings come from the amdgpu sysfs files (without it the server looks for NVIDIA's NVML and shows none)
# ROCR_VISIBLE_DEVICES=0: the 7900 XTX only, never the Ryzen's iGPU, however the server is started (it came only from ~/.bashrc)
c["env"] = {"STRATA_NO_ARENA_THP": "1", "ROCR_VISIBLE_DEVICES": "0", **({} if E["OWN"] == "1" else {"STRATA_OWN_DISPATCH": "0"})}
c["env"].update(kv.split("=", 1) for kv in E["XENV"].split() if "=" in kv)
a = c["args"]; a[a.index("--max-context") + 1] = E["CTX"]
if "--ple-io" in a:
    a[a.index("--ple-io") + 1] = E["PLEIO"]
elif E["PLEIO"]:
    a += ["--ple-io", E["PLEIO"]]
if E["DRAFT"]:
    c["dflash2"]["pack"] = E["DRAFT"]
if E["KVGROW"] != "1" and "--kv-grow" in a:
    a.remove("--kv-grow")
elif E["KVGROW"] == "1" and "--kv-grow" not in a:
    a.append("--kv-grow")
if int(E["PARALLEL"]) > 1:
    c["parallel"] = int(E["PARALLEL"])
    a += ["--batch-context", E["SLOTCTX"]]
if E["VISION"] != "off":
    a.append("--vision")
    c["vision"] = {"exe": E["READER"], "mmproj": E["MMPROJ"], "model": E["U"] + "/qwen4-35b-a3b-trunk40.gguf", "gpu": False,
                   "max_tokens": int(E["VISION_TOKENS"]), "threads": 16}
    if E["VISION"] == "gpu":   # the card's reader, with the CPU one to fall back on, and room for the buffers it takes with a picture
        c["vision"].update(exe=E["READER_HIP"], cpu_exe=E["READER"], gpu=True)
        a[a.index("--vram-reserve-mib") + 1] = str(int(a[a.index("--vram-reserve-mib") + 1]) + 700)
json.dump(c, open(sys.argv[2], "w"), indent=1)
PYEOF
  echo "$CFG"
}

stop() { pkill -f "serve.server --engine strata --config $CFG" 2>/dev/null || true; sleep 3; pkill -f "^$EXE" 2>/dev/null || true; }

case "${1:-serve}" in
  setup) setup ;;
  config) config ;;
  stop) stop ;;
  serve)
    if [ "$VISION" != off ] && ! [ -s "$MMPROJ" -a -x "$READER" -a \( "$VISION" = on -o -x "$READER_HIP" \) ]; then
      [ -z "$VISION_ASKED" ] || { echo "no picture reader yet: VISION=$VISION $0 setup"; exit 1; }
      echo "no picture reader yet, starting with text only ($0 setup adds it)"; VISION=off
    fi
    stop; config >/dev/null
    [ -n "${TUNER:-}" ] && "$TUNER" tune
    [ -x "$EXE" ] || { echo "no engine binary at $EXE; build it first: $0 setup"; exit 1; }
    [ -s "$DRAFT" ] || { echo "no drafter pack at $DRAFT: $0 setup makes the agent one (or DRAFT=stock)"; exit 1; }
    cd "$HERE"; nohup "$PY" -m serve.server --engine strata --config "$CFG" --host "$HOST" --port "$PORT" --no-api-key > "$LOGS/qwen4-q4km-$PORT.log" 2>&1 &
    SRV=$!
    for _ in $(seq 1 100); do
      curl -s -m 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -qi 'ok\|ready' && { echo "serving http://$HOST:$PORT/v1 (log $LOGS/qwen4-q4km-$PORT.log)"; exit 0; }
      kill -0 "$SRV" 2>/dev/null || { echo "the server exited while starting; last lines of $LOGS/qwen4-q4km-$PORT.log:"; tail -5 "$LOGS/qwen4-q4km-$PORT.log"; exit 1; }
      sleep 3
    done
    echo "did not start in 5 minutes; see $LOGS/qwen4-q4km-$PORT.log"; exit 1 ;;
  *) echo "usage: $0 setup|serve|stop|config"; exit 2 ;;
esac
