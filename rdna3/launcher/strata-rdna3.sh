#!/usr/bin/env bash
# strata-rdna3.sh — install, run and benchmark the RDNA3 Strata fork (nicejunjie/Strata-rdna3) on one RX 7900 XTX.
# Usage: ./strata-rdna3.sh [setup|serve|perf|stop|status|monitor|tune]   Qwen4-35B-A3B UD-Q4_K_M, the main model (also `qwen4 ...`)
#        ./strata-rdna3.sh nemochonk [setup|serve|stop|build]   NemoChonk-Nano-95B-A7B, the smarter model (41 GB)
#        ./strata-rdna3.sh flashnext install | mtp4 | serve | perf | quality | patch | build | bench [lengths]   Qwen3.8-Flash-Next
#        ./strata-rdna3.sh deepseek [setup|serve|stop|build]   DeepSeek-V4.1-Flash-1214, 1.5-bit (tested 2026-12-23; `setup` downloads its 214 GB again)
#        ./strata-rdna3.sh iq4xs [setup|build|serve|bench]    the earlier QWEN4_35B engine on UD-IQ4_XS (branch main-pre-upstream)
#        ./strata-rdna3.sh qwen4 [setup|build|serve|bench]   Qwen4-35B-A3B (README "Qwen4-35B-A3B"); or SETUP=qwen4-1gpu with any command
# Env: FAST MTP HNORM DVOCAB CUMX CTX HOST PORT SETUP GPUS TUNE SCLK MCLK VO WATTS EPP BOOST, XENV/XARGS (engine overrides), NAME/REPEATS (bench)
set -euo pipefail

REPO=${REPO:-https://github.com/toreanjoel/rdna3-moe-tuning}   # the one project (engine + all local work); upstream: nicejunjie/Strata-rdna3
PIN=${PIN:-}   # optional: a commit to check out after cloning (empty = the repository's main)
R=${R:-$HOME/work/rdna3}                               # everything of the fork lives here
SRC=${SRC:-$R/engine}                  # engine source, build, .venv
D=${D:-$R/data}                        # models/ packs/ mtp/ for the fork
OLD=${OLD:-$HOME/.local/share/strata/Strata-data}      # the stock Strata data folder (models reused, never moved)
SETUP_GIVEN=${SETUP:+1}                                # SETUP from the environment wins over the routing below
SETUP=${SETUP:-iq3-1gpu}                               # rdna3/configs/<SETUP>.json (qwen4-1gpu: Qwen4-35B-A3B)
NEWSRC=${NEWSRC:-$([ -x "$R/engine-main/rdna3/qwen4-q4km.sh" ] && echo "$R/engine-main" || echo "$SRC")}   # a second checkout of main beside an older $SRC, else $SRC
# this repo's main since 2026-12-08: Strata-rdna3's q4_lite engine (UD-Q4_K_M)
# `qwen4 setup|serve|stop` is the q4_lite engine since 2026-12-08; `iq4xs ...` is the earlier QWEN4_35B engine on UD-IQ4_XS
# (branch main-pre-upstream in $SRC: 131K window, steps 5 and 6)
# Qwen4-35B-A3B is the main model since 2026-12-22: plain `setup`, `serve`, `perf` (and no command) start it on the q4_lite
# engine. Qwen3.8-Flash-Next (supported since 2026-11-20) is `flashnext <command>` on the earlier engine in $SRC: `flashnext
# install` downloads its ~82 GB and builds the pack (its files are not kept on the maintainer's PC since 2026-12-22).
FLASHNEXT=0; [ "${1:-}" = flashnext ] && { FLASHNEXT=1; shift; set -- "${@:-serve}"; }
if [ "$FLASHNEXT" = 0 ] && [ -z "$SETUP_GIVEN" ]; then
  case "${1:-serve}" in
    setup|serve) set -- qwen4 "${1:-serve}" ;;
    perf) export SCLK=2945 MCLK=1250 VO=0; set -- qwen4 serve ;;   # opt-in: the card's stock clock limit at the 294 W cap
  esac
fi
case "${1:-} ${2:-serve}" in "qwen4 setup"|"qwen4 serve"|"qwen4 stop") shift; set -- q4km "${@:-serve}" ;; esac
[ "${1:-}" = deepseek ] && { DSCMD=${2:-serve}; set -- deepseek "$DSCMD"; }
[ "${1:-}" = iq4xs ] && { shift; set -- qwen4 "$@"; }
[ "${1:-}" = qwen4 ] && { SETUP=qwen4-1gpu; shift; set -- "${@:-serve}"; }   # `./strata-rdna3.sh qwen4 serve` = SETUP=qwen4-1gpu
QWEN4=0; case "$SETUP" in qwen4*) QWEN4=1 ;; esac    # the Flash-Next tunes below were measured on Flash-Next only
GPUS=${GPUS:-0}                                        # HIP index of the 7900 XTX (the iGPU is 1)
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8080}
LOG=${LOG:-$R/logs/serve.log}
MODEL=Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
mkdir -p "$R/logs"
# engine overrides on top of rdna3/configs/$SETUP.json, e.g. XENV="STRATA_AUX_CPUS=auto" XARGS="--pcie-frac 0.15"
# hipBLASLt table matching ROCm 7.2.x (runtime 100202); the shipped config names 100200, which the engine rejects
# and falls back to untuned GEMMs. Measured 2026-11-21: prompts 2641->2840 (8K), 3266->3553 (32K); decode unchanged.
TABLE=${TABLE:-$SRC/tools/hip/gfx1100-hipblaslt-100202.txt}
# FAST=1: skip a missed expert that every token of a verify window ranks 8th-10th (STRATA_ROUTE_TAIL_SKIP=7).
# Measured 2026-11-22: decode 101->111 (8K), 103->109 (32K); answers change (top-1 agreement 92.6%, KL 0.050,
# perplexity of the reference text 4.064->4.041). On by default; FAST=0 gives the engine's exact answers.
# ./strata-rdna3.sh quality measures FAST against exact on this box.
FAST=${FAST:-$((1 - QWEN4))}; FASTENV=""; [ "$FAST" = 1 ] && FASTENV="STRATA_ROUTE_TAIL_SKIP=7"   # Qwen4: off until measured
CTX=${CTX:-131072}                                     # max context (the fork ships 262144)
# bit-identical kernel choices (+2% decode, sweeps 10-11): the shared expert's gate+up in one GEMV, the hc read's shorter
# serial tail, per-format expert layouts.  GR_TAIL / EXP_AUTO need patches/*.patch (./strata-rdna3.sh build); an
# unpatched engine ignores them.  QSA_KV_PAIR / QSA_GATE_Q8 / QSA_IDX_PAIR (patches/qsa-*.patch): attention key+value,
# gate+quantize and the indexer's key+query each in one launch, -0.03-0.05 ms a window each, same answers (foldbench1)
KERNENV="STRATA_RDNA_PAIR=1 STRATA_GR_TAIL=1 STRATA_EXP_AUTO=1 STRATA_QSA_KV_PAIR=1 STRATA_QSA_GATE_Q8=1 STRATA_QSA_IDX_PAIR=1"
# Qwen4-35B-A3B: its own measured set (docs/rdna3-log; QKERN overrides), empty until each switch is checked on it
[ "$QWEN4" = 1 ] && KERNENV="${QKERN:-}"
# MTP draft head: its 512 experts at q4_0 (data/mtp/rt-q4_0, built by `mtp4`; patches/mtp-native.patch) instead of the
# shipped q2_0 (42% RMS error): varied chats +1.1% (sweep41). MTP=2 = the shipped head.
MTP=${MTP:-ft}; MTPARG=""; [ "$MTP" != 2 ] && [ -s "$D/mtp/rt-q4_0/experts.txt" ] && MTPARG="--mtp $D/mtp/rt-q4_0"
[ "$QWEN4" = 1 ] && { MTP=own; MTPARG=""; }           # Qwen4: rdna3/configs/qwen4-1gpu.json names its own head and draft vocabulary
# MTP=ft: the draft layer retrained on this model's own answers (tools/mtp_pipeline.sh + mtp_train.py -> data/mtp/rt-ft;
# varied chats 136.3 -> 137.2, +0.7%, every round of sweep44). Default once built, else q4_0; MTP=4 forces q4_0.
[ "$MTP" = ft ] && [ -s "$D/mtp/rt-ft/experts.txt" ] && MTPARG="--mtp $D/mtp/rt-ft"
# The draft layer's hidden-input norm per hyper-connection stream (llama.cpp's qwen4exp MTP graph) instead of one RMS
# over all four: varied chats 131.2 -> 136.9 (+4.3%, sweeps 42-43, 4 rounds). Drafts only; HNORM=0 = the fork's pooled norm.
[ "${HNORM:-1}" = 1 ] && [ "$QWEN4" = 0 ] && MTPARG="$MTPARG --mtp-hnorm stream"
# Draft vocabulary: the fork's zh60k subset cannot emit ~5% of the tokens this model writes in English chats and code
# (ordinary mid-frequency words: "replication", "PostgreSQL"), so those drafts always miss. tools/draft_vocab_plus.bin =
# zh60k + the 5,725 other tokens seen in the model's own answers and coding sessions (tools/draft_vocab_plus.py):
# tokens kept per round 2.63 -> 2.70 on varied chats (ab49). DVOCAB=0 = the fork's subset.
HERE_=$(cd "$(dirname "$0")" && pwd)
[ "${DVOCAB:-1}" != 0 ] && [ "$QWEN4" = 0 ] && [ -s "$HERE_/tools/draft_vocab_plus.bin" ] && MTPARG="$MTPARG --mtp-draft-vocab $HERE_/tools/draft_vocab_plus.bin"
# Draft window by a marginal rule instead of --spec-min-p's per-draft floor (patches/spec-cumx.patch): draft row k stays
# while the product of the draft probabilities up to it is at least (tokens per ms now) x (the ms row k adds: 1.1 / 2.0 /
# 2.9 for rows 2-4, measured here with STRATA_SPEC_TRACE). Varied chats +1.1%, 3 of 3 rounds (ab48c). CUMX=0 = min-p.
CUMXENV=""; [ "${CUMX:-$((1 - QWEN4))}" != 0 ] && CUMXENV="STRATA_SPEC_CUMX=${CUMX:-1} STRATA_SPEC_CUMX_ROW_MS=${CUMX_ROW_MS:-1.1,2.0,2.9}"
export STRATA_X_ENV="STRATA_HIPBLASLT_TUNING=$TABLE $KERNENV $FASTENV $CUMXENV ${XENV:-}" STRATA_X_ARGS="--max-context $CTX $MTPARG ${XARGS:-}"

# setup.py moves the models of every Strata install listed in ~/.config/strata; a private config stops that.
export XDG_CONFIG_HOME=$SRC/.config

say() { printf '\n== %s\n' "$*"; }
port_busy() { ss -ltn | grep -q ":$PORT "; }

stop_all() {
  pkill -TERM -f '[r]dna3/run.py' || true
  pkill -TERM -f '[e]ngine/strata --serve' || true
  pkill -TERM -f '[s]erve/server.py --engine strata' || true
  pkill -TERM -f '[s]erve.server --engine strata' || true   # rdna3/qwen4-q4km.sh (python -m serve.server)
  command -v strata >/dev/null && strata launch --stop >/dev/null 2>&1 || true
  ~/.local/bin/strata launch --stop >/dev/null 2>&1 || true
  pkill -TERM -f '[s]trata --serve --pack' || true
  for _ in $(seq 60); do { port_busy || pgrep -f '[s]trata-(nemochonk|dsv41) --serve' >/dev/null; } || return 0; sleep 1; done
  echo "port $PORT still busy"; return 1
}

install() {
  say "system packages (sudo)"
  sudo apt install -y build-essential git cmake ninja-build python3-venv
  [ -d /opt/rocm ] || { echo "ROCm not found in /opt/rocm: install ROCm 7.x first (amdgpu-install --usecase=rocm)"; exit 1; }
  groups | grep -qw render || echo "warning: $USER is not in the render group (sudo usermod -aG render,video $USER, then log in again)"

  say "source: $REPO ${PIN:-main}"
  # a fresh clone starts at PIN; an existing checkout keeps its branch (main carries the local work: patches, Qwen4)
  if [ ! -d "$SRC/.git" ]; then
    git clone "$REPO" "$SRC"
    [ -n "$PIN" ] && git -C "$SRC" checkout -q "$PIN"
  else
    echo "keeping the existing checkout: $(git -C "$SRC" rev-parse --abbrev-ref HEAD) $(git -C "$SRC" rev-parse --short HEAD)"
  fi

  say "model"
  mkdir -p "$D/models"
  if [ -e "$OLD/models/IQ3_S/$MODEL" ] && [ ! -e "$D/models/IQ3_S" ]; then
    ln -sfn "$OLD/models/IQ3_S" "$D/models/IQ3_S"; echo "reusing $OLD/models/IQ3_S (symlink, nothing copied)"
  elif [ ! -e "$D/models/IQ3_S/$MODEL" ]; then
    echo "no IQ3_S found: setup will download it (~82 GB) into $D/models/IQ3_S"
  fi

  say "toolchain + engine build + MTP head (10-20 min)"
  (cd "$SRC" && ./setup.sh --setup --build --backend hip --family qwen --model IQ3_S --vision none \
     --data-dir "$D" --no-start --yes) 2>&1 | tee "$R/logs/setup.log"

  say "expert pack (~47 GB, once)"
  if [ ! -s "$D/packs/iq3_s/experts.bin" ]; then
    (cd "$SRC" && STRATA_GGUF_PY=$SRC/third_party/llama.cpp/gguf-py .venv/bin/python tools/iq_pack.py \
       --gguf "$D/models/IQ3_S/$MODEL" --out "$D/packs/iq3_s" --experts-bin)
  fi

  patch_fork
  say "kernel patches (patches/*.patch) + rebuild"
  (build_engine)
  mtp4
  say "done"; du -sh "$SRC" "$D"/packs "$D"/mtp 2>/dev/null
}

# The MTP head's experts at q4_0 (once, ~5 GB BF16 download of the MTP tensors only, then 1.4 GB runtime): fetch,
# pack, native layout (tools/mtp_rt_native.py). The BF16 tensors stay in data/mtp/bf16 for other formats.
mtp4() {
  local here; here=$(cd "$(dirname "$0")" && pwd)
  [ -s "$D/mtp/rt-q4_0/experts.txt" ] && { echo "MTP q4_0 head already built"; return; }
  say "MTP head experts at q4_0"
  cd "$SRC"
  local py=".venv/bin/python" gp="PYTHONPATH=$SRC/third_party/llama.cpp/gguf-py"
  [ -s "$D/mtp/bf16/mtp-manifest.json" ] && $py tools/mtp_fetch.py verify --out "$D/mtp/bf16" >/dev/null 2>&1 || \
    $py tools/mtp_fetch.py fetch --out "$D/mtp/bf16"
  [ -s "$D/mtp/mtp-q4_0.gguf" ] || env $gp $py tools/mtp_pack.py --src "$D/mtp/bf16" --experts q4_0 --out "$D/mtp/mtp-q4_0.gguf"
  env $gp $py "$here/tools/mtp_rt_native.py" --gguf "$D/mtp/mtp-q4_0.gguf" --base "$D/mtp/rt" --out "$D/mtp/rt-q4_0"
}

# Local patches to the fork (idempotent): bench.py without vision; run.py takes overrides from XENV / XARGS.
patch_fork() {
  sed -i 's/rdna3_run.config(a.setup, a.data, a.gpus, vision=True)/rdna3_run.config(a.setup, a.data, a.gpus, vision=False)/;
          s|"--log", str(out / "engine.log")\]|"--log", str(out / "engine.log"), "--no-vision"]|;
          s|"max_tokens": n, "temperature": 0,|"max_tokens": n, "temperature": float(os.environ.get("BENCH_TEMP", "0")),|' "$SRC/rdna3/bench.py"
  # every rdna3/configs/*.json is a setup (adds iq3xxs-1gpu: the ISTA IQ3_XXS pack, tools/sweep31.sh)
  sed -i 's|^SETUPS = \[f"{q}-{g}gpu" for q in ("iq3", "iq4", "q4") for g in (1, 2)\]$|SETUPS = sorted(p.stem for p in (Path(__file__).resolve().parent / "configs").glob("*.json"))|' "$SRC/rdna3/run.py"
  grep -q '"iq3xxs":' "$SRC/rdna3/run.py" || sed -i 's|^PACKS = {"iq3": (|PACKS = {"iq3xxs": ("iq3_xxs", "IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),\n         "iq3": (|' "$SRC/rdna3/run.py"
  grep -q 'STRATA_X_ENV' "$SRC/rdna3/run.py" && return
  "$SRC/.venv/bin/python" - "$SRC/rdna3/run.py" <<'PY'
import sys, pathlib
p = pathlib.Path(sys.argv[1]); s = p.read_text()
anchor = '    cfg = fill(cfg, {"@STRATA@": str(ROOT), "@DATA@": str(data)})\n'
hook = anchor + '''    # local patch (strata-rdna3.sh): STRATA_X_ENV="K=V ..." sets env; STRATA_X_ARGS="--flag v --switch" sets args
    import shlex
    for kv in shlex.split(os.environ.get("STRATA_X_ENV", "")):
        k, _, v = kv.partition("="); cfg["env"][k] = v
    xa = shlex.split(os.environ.get("STRATA_X_ARGS", "")); i = 0
    while i < len(xa):
        f = xa[i]; v = xa[i + 1] if i + 1 < len(xa) and not xa[i + 1].startswith("--") else None
        if f in cfg["args"]:
            j = cfg["args"].index(f)
            if v is not None and j + 1 < len(cfg["args"]) and not cfg["args"][j + 1].startswith("--"): cfg["args"][j + 1] = v
            elif v is not None: cfg["args"].insert(j + 1, v)
        else:
            cfg["args"] += [f] + ([v] if v is not None else [])
        i += 2 if v is not None else 1
'''
assert anchor in s, "run.py changed upstream; patch by hand"
if "import os" not in s: s = s.replace("import json", "import json\nimport os", 1)
p.write_text(s.replace(anchor, hook, 1))
PY
}

# GPU/CPU tuning: core <=2300 MHz and a 294 W cap (heat, coil whine); VRAM clock and voltage at the card's stock values.
# Until 2026-12-07 the default was VRAM 1400 MHz and -50 mV. After the card dropped off the bus under the 3,000 MHz perf
# mode it failed with those two at 2,300 MHz as well, and ran clean at stock: no undervolt and no VRAM overclock by default.
# The old values are still there by hand: MCLK=1400 VO=-50 ./strata-rdna3.sh qwen4 serve
SCLK=${SCLK:-2300}; MCLK=${MCLK:-1250}; VO=${VO:-0}; WATTS=${WATTS:-294}; EPP=${EPP:-performance}; BOOST=${BOOST:-1}

card() { for c in /sys/class/drm/card*/device; do [ "$(cat "$c/device" 2>/dev/null)" = 0x744c ] && { echo "$c"; return; }; done; }

tune() {
  local dev od hw want have
  dev=$(card); [ -n "$dev" ] || { echo "7900 XTX (0x744c) not found"; return 1; }
  od=$dev/pp_od_clk_voltage; hw=$(ls -d "$dev"/hwmon/hwmon* | head -1)
  [ -e "$od" ] || { echo "no $od: add amdgpu.ppfeaturemask=0xffffffff to GRUB"; return 1; }
  want="$SCLK $MCLK $VO $WATTS $EPP $BOOST"
  # a runtime-suspended card (e.g. after a reboot) answers EBUSY: read as unknown, then the write path wakes it
  have="$(grep -A2 OD_SCLK "$od" 2>/dev/null | sed -n 's/^1: *\([0-9]*\).*/\1/p') $(grep -A2 OD_MCLK "$od" 2>/dev/null | sed -n 's/^1: *\([0-9]*\).*/\1/p') \
$(grep -A1 OD_VDDGFX_OFFSET "$od" 2>/dev/null | tail -1 | tr -dc '0-9-') $(( $(cat "$hw/power1_cap" 2>/dev/null || echo 0) / 1000000 )) \
$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference 2>/dev/null) $(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null)"
  if [ "$(echo $have)" = "$want" ]; then echo "tuning already applied: sclk $SCLK mclk $MCLK vo $VO ${WATTS}W epp $EPP boost $BOOST"; return; fi
  echo "applying sclk $SCLK mclk $MCLK vo $VO ${WATTS}W epp $EPP boost $BOOST (was: $have)"
  # passwordless root helper (tools/strata-oc, install steps in its header) when present
  if [ -x /usr/local/sbin/strata-oc ] && sudo -n /usr/local/sbin/strata-oc "$SCLK" "$MCLK" "$VO" "$WATTS" "$EPP" "$BOOST"; then :
  # else one sudo shell: separate sudo tee calls lose OD writes on this box
  else sudo bash -c "echo on > $dev/power/control; echo r > $od; echo c > $od
    echo 's 1 $SCLK' > $od; echo 'm 1 $MCLK' > $od; [ '$VO' = 0 ] || echo 'vo $VO' > $od; echo c > $od
    echo $(( WATTS * 1000000 )) > $hw/power1_cap
    for f in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do echo $EPP > \$f; done
    [ -e /sys/devices/system/cpu/cpufreq/boost ] && echo $BOOST > /sys/devices/system/cpu/cpufreq/boost; true"; fi
  grep -A2 -E 'OD_SCLK|OD_MCLK|OD_VDDGFX' "$od" | tr '\n' ' '; echo
}

serve() {
  # checked before the running server is stopped
  [ "$SETUP" != qwen4-1gpu ] || [ -s "$D/models/Qwen4-35B-A3B/UD-IQ4_XS-strata/strata-convert.json" ] || {
    echo "UD-IQ4_XS is not on this PC: ./strata-rdna3.sh iq4xs setup downloads (20.5 GB) and converts it"; exit 1; }
  [ "${TUNE:-1}" = 1 ] && tune
  stop_all
  cd "$SRC"
  nohup .venv/bin/python rdna3/run.py "$SETUP" --data "$D" --gpus "$GPUS" --no-vision \
    --host "$HOST" --port "$PORT" --log "$LOG" > "${LOG%.log}.out" 2>&1 &
  for _ in $(seq 180); do port_busy && break; sleep 1; done
  port_busy && echo "serving http://$HOST:$PORT/v1 (log $LOG)" || { echo "did not start; see ${LOG%.log}.out"; exit 1; }
}

status() {
  port_busy && echo "port $PORT: up" || echo "port $PORT: down"
  pgrep -af '[s]trata(-[a-z0-9-]+)? --serve' | cut -c1-120 || true
  rocm-smi --showuse --showpower --showmeminfo vram 2>/dev/null | grep -E 'GPU\[0\]' || true
}

bench() {
  [ "${TUNE:-1}" = 1 ] && tune
  patch_fork   # idempotent; BENCH_TEMP=0.6 benches sampled answers (default 0 = greedy)
  stop_all
  cd "$SRC"
  .venv/bin/python rdna3/bench.py "$SETUP" --data "$D" --gpus "$GPUS" --lengths "${1:-8192,32768}" \
    --repeats "${REPEATS:-3}" --out "$R/bench/${NAME:-default}" 2>&1 | tee "$R/logs/bench-${NAME:-default}.log"
}

# Engine rebuild with this repo's kernel patches (patches/*.patch next to this script, applied on top of PIN; each one
# idempotent and each change behind its own env switch). TARGETS (default strata) and TESTS=ON for the kernel benches.
# A rebuilt strata replaces engine/strata by rename (a running server keeps the old file until its restart).
build_engine() {
  local here; here=$(cd "$(dirname "$0")" && pwd)
  cd "$SRC"
  # the patches are committed on main since 2026-12-05 (commit 6cbc289f): skip them when the checkout already has that
  local have_patches=0
  git -C "$SRC" merge-base --is-ancestor 6cbc289f HEAD 2>/dev/null && have_patches=1
  for p in "$here"/patches/*.patch; do
    [ "$have_patches" = 1 ] && break
    [ -e "$p" ] || continue
    if git apply --reverse --check "$p" 2>/dev/null; then echo "patch already in: $(basename "$p")"
    else git apply "$p" && echo "patch applied: $(basename "$p")" || { echo "patch failed: $p"; exit 1; }; fi
  done
  # the build folder was configured where the source used to live: start it again here (a full rebuild, ~15 min)
  if [ -f build-hip/CMakeCache.txt ] && ! grep -q "^CMAKE_HOME_DIRECTORY:INTERNAL=$SRC\$" build-hip/CMakeCache.txt; then
    rm -rf build-hip/CMakeCache.txt build-hip/CMakeFiles
  fi
  # one source tree, a binary per model shape (engine/README "Qwen4-35B-A3B"): Flash-Next build-hip -> engine/strata,
  # Qwen4-35B-A3B build-hip-qwen4 (-DSTRATA_GEOMETRY=QWEN4_35B) -> engine/strata-qwen4-35b
  local B=build-hip GEOM=FLASH_NEXT EXE=strata
  [ "$QWEN4" = 1 ] && { B=build-hip-qwen4; GEOM=QWEN4_35B; EXE=strata-qwen4-35b; }
  cmake -G Ninja -S . -B "$B" -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF -DSTRATA_GEOMETRY=$GEOM \
    -DSTRATA_BUILD_TESTS="${TESTS:-OFF}" -DSTRATA_PREFILL_MMQ=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_MMQ_KQUANTS=ON \
    -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
    -DCMAKE_PREFIX_PATH=/opt/rocm "-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/amdgcn/bitcode" \
    -DSTRATA_GGML_DIR="$SRC/third_party/llama.cpp" -DSTRATA_ROCWMMA_INCLUDE_DIR="$SRC/third_party/rocwmma/library/include" \
    > "$R/logs/build-configure.log" 2>&1 || { tail -20 "$R/logs/build-configure.log"; exit 1; }
  nice cmake --build "$B" --target ${TARGETS:-strata} 2>&1 | tail -3
  case " ${TARGETS:-strata} " in *" strata "*)
    cp "$B/strata" "engine/$EXE.new" && mv "engine/$EXE.new" "engine/$EXE" && echo "engine/$EXE replaced" ;;
  esac
}

# Qwen4-35B-A3B, everything once (~34 GB download, ~10 min): Unsloth's UD-IQ4_XS GGUF and MTP head, the rewrite into
# Strata's tensor layout, the pack, the MTP runtime folder, the all-experts profile, the engine. Idempotent.
qwen4_setup() {
  local M=$D/models/Qwen4-35B-A3B HF=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
  local GP=${GGUF_PY:-$R/llama.cpp-v1.1.1/gguf-py}   # gguf-py that knows the merged qwen4exp tensors (llama.cpp >= v1.1.1)
  [ -d "$GP" ] || { echo "gguf-py not found at $GP (clone llama.cpp v1.1.1 there, or set GGUF_PY)"; exit 1; }
  say "download (resumable)"
  mkdir -p "$M/UD-IQ4_XS" "$M/MTP"
  # the 11.5 GB n-gram table (00002) is shared with UD-Q4_K_M: kept when the rest of IQ4_XS is removed
  while read -r sha f; do
    [ -s "$M/$f" ] && { echo "have $f"; continue; }
    curl -fL --retry 5 -C - -o "$M/$f.part" "$HF/$f" && echo "$sha  $M/$f.part" | sha256sum -c - && mv "$M/$f.part" "$M/$f" || { echo "download failed: $f"; exit 1; }
  done <<'EOF'
9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832 UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf
09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6 MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf
EOF
  cd "$SRC"
  say "rewrite into Strata's tensor layout"
  [ -s "$M/UD-IQ4_XS-strata/strata-convert.json" ] || \
    PYTHONPATH="$GP" .venv/bin/python tools/qwen4_strata_gguf.py --src "$M/UD-IQ4_XS" --out "$M/UD-IQ4_XS-strata"
  say "pack"
  [ -s "$D/packs/qwen4-35b-iq4xs/index.txt" ] || STRATA_GGUF_PY="$SRC/third_party/llama.cpp/gguf-py" .venv/bin/python \
    tools/iq_pack.py --gguf "$M/UD-IQ4_XS-strata/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" --out "$D/packs/qwen4-35b-iq4xs" --compat-bf16
  .venv/bin/python - "$D/packs/qwen4-35b-iq4xs/expert-profile-all.bin" <<'PY'
import sys; sys.path.insert(0, "tools"); import make_profile as M
M.N_LAYER = 40; M.write_profile(sys.argv[1], [(l, e) for l in range(40) for e in range(256)], n_expert=256)
PY
  say "MTP runtime folder (the tokenizer is Flash-Next's: the same draft vocabulary)"
  [ -s "$D/mtp/qwen4-35b/rt-q8_0/experts.txt" ] || PYTHONPATH="$GP" .venv/bin/python tools/qwen4_mtp_rt.py \
    --gguf "$M/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" --out "$D/mtp/qwen4-35b/rt-q8_0" --draft-vocab "$HERE_/tools/draft_vocab_plus.bin"
  say "engine"
  (build_engine)
  echo "done: ./strata-rdna3.sh qwen4 serve"
}

uninstall() {
  stop_all
  echo "removing $SRC and $D (the stock Strata folder $OLD is not touched)"
  rm -rf "$SRC" "$D"
}

case "${1:-}" in
  deepseek)   # DeepSeek-V4.1-Flash-1214 on this repo's dsv41 engine: ./strata-rdna3.sh deepseek setup|serve|stop|build (DSPARK=on|off)
    case "${2:-serve}" in
      setup) D="$D" R="$R" exec "$NEWSRC/rdna3/deepseek.sh" setup ;;
      serve) D="$D" R="$R" "$NEWSRC/rdna3/deepseek.sh" check || exit 1   # before the running server is stopped
        if [ "${TUNE:-1}" = 1 ]; then tune; fi; stop_all; HOST="$HOST" PORT="$PORT" LOGS="$R/logs" D="$D" R="$R" exec "$NEWSRC/rdna3/deepseek.sh" serve ;;
      stop) stop_all ;;
      build) exec "$NEWSRC/rdna3/build-dsv41.sh" ;;
      *) echo "deepseek setup|serve|stop|build"; exit 1 ;;
    esac ;;
  nemochonk)   # NemoChonk-Nano-95B-A7B on this repo's nemochonk engine: ./strata-rdna3.sh nemochonk setup|serve|stop|build (DRAFT=on|off)
    case "${2:-serve}" in
      setup) D="$D" R="$R" exec "$NEWSRC/rdna3/nemochonk.sh" setup ;;
      serve) D="$D" R="$R" "$NEWSRC/rdna3/nemochonk.sh" check || exit 1   # before the running server is stopped
        if [ "${TUNE:-1}" = 1 ]; then tune; fi; stop_all; HOST="$HOST" PORT="$PORT" LOGS="$R/logs" D="$D" R="$R" exec "$NEWSRC/rdna3/nemochonk.sh" serve ;;
      stop) stop_all ;;
      build) exec "$NEWSRC/rdna3/build-nemochonk.sh" ;;
      *) echo "nemochonk setup|serve|stop|build"; exit 1 ;;
    esac ;;
  q4km)   # Qwen4-35B-A3B UD-Q4_K_M on Strata-rdna3's q4_lite engine: ./strata-rdna3.sh q4km setup|serve|stop
    shift; case "${1:-serve}" in serve) stop_all ;; stop) stop_all; exit ;; esac
    PY="$SRC/.venv/bin/python" TUNER="$0" D="$D" HOST="$HOST" PORT="$PORT" LOGS="$R/logs" exec "$NEWSRC/rdna3/qwen4-q4km.sh" "${1:-serve}" ;;
  install) install ;;
  setup) [ "$QWEN4" = 1 ] && qwen4_setup || { echo "setup is for Qwen4 (./strata-rdna3.sh qwen4 setup); Flash-Next: install"; exit 1; } ;;
  mtp4) mtp4 ;;
  serve) serve ;;
  perf) SCLK=2945; MCLK=1250; VO=0; serve ;;   # opt-in: the card's stock clock limit at the 294 W cap, stock voltage (coil whine); `serve` returns to 2,300 MHz. The old 3,000 MHz / -50 mV perf mode crashed the card on 2026-12-07
  stop) stop_all ;;
  monitor) STRATA_PYTHON="$SRC/.venv/bin/python" exec "$SRC/bin/strata" monitor --url "http://127.0.0.1:$PORT" ;;   # live TUI; q detaches, server keeps running
  speed) tail -n "${N:-10}" -F "$LOG" | grep --line-buffered -oE 'prompt [0-9]+ tokens.*tok/s\)|drafts accepted [0-9]+ of [0-9]+' ;;
  status) status ;;
  tune) tune ;;
  patch) patch_fork ;;
  build) build_engine ;;
  bench) bench "${2:-}" ;;
  quality) R=$R SRC=$SRC D=$D SETUP=$SETUP PORT=$PORT FAST=$FAST LAUNCHER="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")" \
             bash "$(cd "$(dirname "$0")" && pwd)/tools/quality.sh" ;;   # ~1 h: KL + HumanEval, exact vs FAST
  uninstall) uninstall ;;
  *) sed -n 2,3p "$0"; exit 1 ;;
esac
