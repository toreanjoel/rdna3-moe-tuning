#!/usr/bin/env bash
# rdna3/build-nemochonk.sh - build the NemoChonk-Nano-95B engine (nemochonk/, from Strata 0.2.42) for the RX 7900 XTX:
# build-nemochonk/strata-nemochonk. Separate from Qwen4's build-q4lite; no file is shared. TARGET=ncx_cpu_expert_test etc. for tests.
set -euo pipefail
cd "$(dirname "$0")/.."
cmake -G Ninja -S nemochonk/src/nemochonk/hip -B build-nemochonk -DCMAKE_BUILD_TYPE=Release -DNC_HIP_ARCH=gfx1100 \
  -DCMAKE_C_COMPILER=/opt/rocm/llvm/bin/clang -DCMAKE_CXX_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm \
  "-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/amdgcn/bitcode" > build-nemochonk.configure.log 2>&1 \
  || { tail -30 build-nemochonk.configure.log; exit 1; }
nice cmake --build build-nemochonk --target "${TARGET:-ncx}" 2>&1 | tail -"${TAIL:-6}"
