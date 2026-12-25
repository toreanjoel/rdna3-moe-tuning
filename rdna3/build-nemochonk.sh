#!/usr/bin/env bash
# rdna3/build-nemochonk.sh - build the NemoChonk-Nano-95B engine for the RX 7900 XTX: build-nemochonk/strata-nemochonk.
# Source: Makdok's Strata branch for this card (prompt kernels) with this repo's writing kernels on top, one pinned commit, fetched into build-nemochonk-src
# (https://github.com/Makdok/strata-c2-lite/pull/2). Until 2026-12-26 the engine was a copy in nemochonk/ (last in commit 0ff76bdf).
# Env: NEMO_REPO, NEMO_COMMIT (another version), JOBS (all cores)
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=${NEMO_REPO:-https://github.com/toreanjoel/strata-c2-lite}; COMMIT=${NEMO_COMMIT:-0ef389ffbdec7c1f012cf276cc50581684885ef7}; S=build-nemochonk-src
[ -d $S/.git ] || git init -q $S
git -C $S cat-file -e "$COMMIT^{commit}" 2>/dev/null || git -C $S fetch -q --depth 1 "$REPO" "$COMMIT"
git -C $S -c advice.detachedHead=false checkout -q "$COMMIT"   # stops if you changed files there
$S/amd/build.sh
mkdir -p build-nemochonk; install -m 755 $S/build-amd/strata-nemochonk build-nemochonk/strata-nemochonk.new
mv build-nemochonk/strata-nemochonk.new build-nemochonk/strata-nemochonk; echo "installed: build-nemochonk/strata-nemochonk"
