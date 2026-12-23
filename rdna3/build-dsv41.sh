#!/usr/bin/env bash
# rdna3/build-dsv41.sh - build the DeepSeek-V4.1-Flash-1214 engine (dsv41/, from Strata 0.2.39) for the RX 7900 XTX:
# build-dsv41/strata-dsv41. Separate from Qwen4's build-q4lite; no file is shared. TESTS=ON also builds its unit tests.
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -G Ninja -S dsv41/src/dsv41 -B build-dsv41 -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DSTRATA_BUILD_TESTS="${TESTS:-OFF}" -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm \
  "-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/amdgcn/bitcode" > build-dsv41.configure.log 2>&1 \
  || { tail -30 build-dsv41.configure.log; exit 1; }
nice cmake --build build-dsv41 ${TARGET:+--target "$TARGET"} 2>&1 | tail -"${TAIL:-6}"
