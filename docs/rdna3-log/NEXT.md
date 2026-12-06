# Where things stand, how to run and test them, what to try next

Branch `main` of github.com/toreanjoel/rdna3-moe-tuning (one project for every model; upstream Strata parts this box does not use were removed on 2026-12-05). Measured on one RX 7900 XTX at the daily tune (2,300 / 1,400 MHz, -50 mV,
294 W), 5 repeats, 256 output tokens, greedy (temperature 0) unless a row says otherwise - see [LOG.md](LOG.md) for every step, [QUALITY.md](QUALITY.md) for
the correctness checks, [TABLE.md](TABLE.md) and `img/` for every result.

| tok/s | decode English 4K / 32K | decode code 4K / 32K | prompt English 4K / 32K |
|---|---|---|---|
| Qwen3.8-Flash-Next IQ3_S (unchanged, byte-identical to before the port) | 138 / 124 | 158 / 152 | 1,904 / 3,594 |
| Qwen4-35B-A3B UD-IQ4_XS, llama.cpp v1.1.1 + MTP | 97 / 90 | 113 / 99 | 2,703 / 2,307 |
| **Qwen4-35B-A3B UD-IQ4_XS, this engine** (DFlash2 drafts, [DFLASH.md](DFLASH.md)), 2026-12-06 | **206 / 201** | **266 / 236** | 3,992 / 5,009 |
| the same at temperature 1, top-p 0.95, top-k 20 (the server's default since 2026-12-06) | 194 / 194 | 258 / 242 | |
| Qwen4-35B-A3B UD-IQ4_XS, this engine with MTP drafts (until 2026-12-05) | 190 / 184 | 211 / 202 | 3,998 / 5,153 |
| Qwen4-35B-A3B UD-Q5_K_M, llama.cpp v1.1.1 + MTP (`--n-cpu-moe 8`) | 66 / 63 | 71 / 67 | 1,632 / 1,546 |
| **Qwen4-35B-A3B UD-Q5_K_M, this engine** (8,320 of 10,240 experts in VRAM, [Q5_K_M.md](Q5_K_M.md)) | **155 / 144** | **167 / 162** | 3,604 / 4,877 |

Short prompts on IQ4_XS: code ~300-330 tok/s, prose ~220-225 (CLI quick test, DFlash2). Several chats at once (`--batch`,
MTP drafts) reach ~245 tok/s in total.

## Where we stopped, 2026-12-06 (pick up here)

**State: clean.** Everything is committed and pushed (`dea86d98` on `main`). No code is half-written.

- Installed engine: `engine/strata-qwen4-35b`, built from the same engine code as `HEAD` (only a bench tool changed
  since). `build-hip-qwen4/strata` is the same code.
- Server: `cd ~/work/rdna3 && ./strata-rdna3.sh qwen4 serve` (port 8080, daily tune). Config
  `rdna3/configs/qwen4-1gpu.json`: `STRATA_RDNA_KQ_V=1` and `STRATA_DF_PLE=1` on; requests default to temperature 1.0,
  top-p 0.95, top-k 20.
- Speed: the table above. CLI reference (greedy, same tokens every run): `rdna3/q4quick.sh ref` gives code ~306 and
  prose ~182 tok/s, outputs hash **34e4c977**.

**Check nothing is broken before starting** (from `~/work/rdna3/engine`):

```sh
git status -sb                      # main...origin/main, only .config/ and .rocprofv3/ untracked (never add them)
curl -s http://127.0.0.1:8080/props | python3 -m json.tool | grep -A4 '"params"'   # temperature 1.0 ...
rdna3/q4quick.sh ref                # stops the server; expect ~306 / ~182 tok/s and hash 34e4c977
cd .. && ./strata-rdna3.sh qwen4 serve   # always restart the server after a CLI test
```

The hash is `cat <(grep '^output' ../logs/q4quick/NAME-code.log) <(grep '^output' ../logs/q4quick/NAME-prose.log) | md5sum`.

**Next, in order** (each one opt-in until the CLI shows the same tokens and the 5-repeat server run confirms it):

1. **Merge the GDN conv into the step kernel** (task 15, planned, no code yet; ~1.5%). `gdn_conv_ab` (30 launches a
   round, 8.7 us each, tiny work) runs right before `gdn_step_norm_multi` (`verify_kernels.cu`). Add a prologue to the
   step kernel: warps 0-1 compute this head's alpha and beta rows with the same lane-strided dot as `gdn_ab_body`;
   warps 2-15 do the conv + L2 norm for each (row, q / k / v block), 4 channels a lane, with four separate xor
   reductions that equal the old `part[0..3]`. Write `h`, `gate`, `beta` to global as before (the commit reads them),
   `__syncthreads()`, then the unchanged step body. Switch `STRATA_GDN_FUSE=1`; use it in `verify.cpp` (the
   `gdn_conv_ab_multi` call near line 1668 and the `gdn_step_norm_multi` call near 1727) only when `fuse_ab && !br &&
   !sidem && !batch_rec_ && tb == 0 && !self_commit`. Prove it with a new section in `src/kernels/gdn_parity.cpp`
   (both shapes: h_v 48 / n_embd 2560 and h_v 32 / n_embd 2048; T 1-8; memcmp of h, gate, beta, y and the q8_1 image).
2. **Shared expert: SwiGLU + quantize inside its down GEMV** (40 launches a round, ~0.8%).
3. **Q4_K expert down kernel**: ~670 GB/s now, gate/up already ~820 (~1.6%).
4. **Q8_0 GEMVs** (`ssm_out`, `attn_output`, ~560 GB/s; ~1.5%).
5. **Router GEMV + top-k in one launch** (~1%).
6. **Drafter: fewer launches** (its small GEMMs are bound by load latency and launch cost, not arithmetic).
7. **Acceptance**: small draft trees, lookup arbitration (research; window rules are done, see LOG.md step 4).
8. Open questions: why `STRATA_EXP_MODE=9` is not deterministic; the ~4% prompt slowdown after the first request.

**Waiting on the owner:** the clock tune. 3,200 MHz at -100 mV under the same 294 W cap measured +13.6% in the CLI
(LOG.md, clock sweep). The tool's permission check blocks applying an overclock, so only the owner can start it:
`SCLK=3200 VO=-100 ./strata-rdna3.sh qwen4 serve`, then the xbench command in LOG.md step 4. Plain
`./strata-rdna3.sh qwen4 serve` returns to the daily tune.

**Traps:**

- `q4quick.sh`, `q4ktime.sh` and `q4ab.sh` stop the server. Restart it afterwards.
- Server text drifts between runs by design (LOG.md step 3). Kernel A/B belongs in the CLI. At temperature 1 the CLI
  replays a seed exactly, but a different window rule still changes the text.
- Install a new binary with the server stopped: `cp` to `engine/strata-qwen4-35b.new`, then `mv` over the old one.
- `STRATA_DF2_ATTN_CHUNK=32` crashes the engine. `STRATA_EXP_MODE=9` gives different text on each fresh server.
- Tried and dropped on 2026-12-06: LOG.md step 4, "Tried, not adopted".

## Start a model

The launcher is `~/work/rdna3/strata-rdna3.sh` (a snapshot is kept in [`rdna3/launcher/`](../../rdna3/launcher/); the
copy in `~/work/rdna3` is the one that runs). Both models serve at `http://127.0.0.1:8080/v1`; starting one stops the other.

```sh
cd ~/work/rdna3
./strata-rdna3.sh serve            # Qwen3.8-Flash-Next   (model "qwen-flash-iq3")
./strata-rdna3.sh qwen4 serve      # Qwen4-35B-A3B         (model "qwen4-35b-a3b")
./strata-rdna3.sh stop | status | monitor

# first time on a new box only
./strata-rdna3.sh install          # Flash-Next
./strata-rdna3.sh qwen4 setup      # Qwen4: ~34 GB download, convert, pack, MTP head, build (resumable)

# after changing engine code
./strata-rdna3.sh build            # engine/strata              (Flash-Next shape)
./strata-rdna3.sh qwen4 build      # engine/strata-qwen4-35b    (Qwen4 shape)
```

Qwen4's settings are in `rdna3/configs/qwen4-1gpu.json`. IQ4_XS drafts with DFlash2 when
`data/dflash2/qwen4-35b-dflash2.q8.pack` exists (make it: [DFLASH.md](DFLASH.md#step-2-in-the-engine-2026-12-05));
without it, or with `XARGS="--draft mtp --spec 3"`, the MTP drafts. One-off overrides: `XENV="STRATA_X=1" XARGS="--flag v"`, for
example `XARGS="--ple-io direct"` (prompts +3.5%, decode -1%, frees the 11.5 GB of RAM the n-gram table locks) or
`XARGS="--max-context 262144"` (256K context; it fits, not yet benchmarked).

## Test a change

From `~/work/rdna3/engine` (each script stops a running server first where it needs the GPU):

| what | command | time |
|---|---|---|
| quick: speed + "are the tokens identical?" | `rdna3/q4quick.sh ref "<env>" "<args>"`, then `rdna3/q4quick.sh NAME "<env>" "<args>"` | ~2 min |
| kernels per window / per layer | `rdna3/q4kseq.sh "<env>" "<args>"` | ~1 min |
| **the record** (5 repeats, appended to results.jsonl) | `REPEATS=5 rdna3/q4ab.sh "label" "<env>" "<args>" "note"` | ~10 min |
| concurrent chats | `.venv/bin/python rdna3/xconc.py --model qwen4-35b-a3b --label L --n 1,2,4` | ~2 min |
| quality vs llama.cpp (needs the GPU free) | `.venv/bin/python tools/quant_quality.py run --config rdna3/state/qwen4-1gpu-8080.json --out X.tsv --gpu-experts auto`, then `tools/quant_quality.py compare ../bench/qcheck-qwen4/llama.tsv X.tsv` | ~5 min |
| llama.cpp baseline | `rdna3/llamacpp-serve.sh plain\|mtp 18090`, then `rdna3/xbench.py --url http://127.0.0.1:18090 ...` | ~5 min |
| redraw the charts | `.venv/bin/python docs/rdna3-log/plot.py` | seconds |
| a round's GPU time kernel by kernel, at one window width | `rdna3/q4ktime.sh WIDTH "<env>" "<args>"` | ~2 min |
| round cost and distinct experts by width (1-8) | `rdna3/q4quick.sh NAME "STRATA_SPEC_T_CYCLE=1,2,3,4,5,6,7,8 STRATA_VERIFY_PROFILE=1 STRATA_ROUTE_STATS=1" "--spec 8 --draft-cap 8"` | ~3 min |
| the decode GEMVs alone at widths 1-8 (server stopped) | `build-hip-qwen4/claude_bench q4 0` | ~1 min |

Rules that held up: adopt only what the 5-repeat benchmark confirms (the quick loop misled at the ~3% scale twice);
an output-changing step needs the llama.cpp quality check; a change to shared code needs the Flash-Next identity check
(teacher-forced log-probabilities byte-identical to `../logs/strata.pre-qwen4`, and the same tokens on an 8K prompt - the
commands are in the session that made QUALITY.md: `quant_quality.py run` with the iq3-1gpu config and both binaries).

## Done 2026-12-05: the repository holds what this project uses

Removed (still in git history): `apps/`, `sycl/`, `metal/`, `packaging/`, `docker/`, `integrations/`, `Dockerfile`,
`flake.*`, the `*.bat` files, Windows launchers in `bin/`, `bench/results/` (upstream's community results),
`tests/desktop`, `tests/sycl`, and the docs for other platforms, the desktop app and the terminal app. Kept:
`strata_cli/` and `strata_control/` (the server imports both), `setup.py` / `setup.sh` (the launcher's `install`).
Checked: clean builds of both engines; Qwen4 `q4quick.sh` gives the same tokens as the reference; Flash-Next
teacher-forced log-probabilities byte-identical before and after (4,995 positions); both models serve.
On a `git merge upstream/main`, the removed files come back as modify/delete conflicts: keep them deleted.

Charts: `plot.py` now groups runs by model AND quant (the Q5_K_M llama.cpp runs reuse the IQ4_XS labels, and the old
compare chart had mixed them) and draws in the record style (`chartstyle.py`, light + dark).

## Done 2026-12-05: DFlash2 drafts on Qwen4 IQ4_XS (the default)

Upstream's DFlash2 drafter now takes Qwen4's drafter (2048 wide, 16 / 2 heads, causal block attention, taps at the
attention mix of layers 20-36) and runs in the server, one conversation at a time. The window comes from the
cost-aware rule. 5-run result: code 255 / 228, English 196 / 193 (MTP: 211 / 202, 190 / 184); prompts ~4% slower
(below). Checked:
- the drafter against `sim.py` on real taps (7 of 7);
- Qwen4 with the drafter off gives the same tokens;
- Flash-Next's log-probabilities are byte-identical.

Details in [LOG.md](LOG.md) and [DFLASH.md](DFLASH.md).

## What to try next, most promising first

0. **DFlash2 follow-ups** (each measured with `q4ab.sh`):
   - **The ~4% prompt loss after the first request.** The read's GPU time was the same in a traced pair, and the
     first prompt after a start is not slower. Look at what runs between the request and the read with the drafter
     on: parking the previous conversation, and the waits before the read (`STRATA_TRACE=1`, `STRATA_PREFILL_TIMING=1`).
   - **The drafter's own round, 1.45 ms:**
     - gate / up GEMM at ~470 GB/s and the 65K draft head at ~520 GB/s, of ~900;
     - ~90 launches with ~0.35 ms of gaps between them (fuse the small kernels, the five ring writes into one);
     - profile with `rocprofv3 --kernel-trace` on `dflash2_parity`.
   - **Several chats at once:** DFlash2 is off with `--batch` (one ring); MTP drafts there.
   - **Q5_K_M with DFlash2:** the drafter takes ~730 MB that the expert cache uses now (8,320 slots, 99.6% hits). Measure
     whether the faster drafts beat the lower hit rate.

The measured budget of a Qwen4 decode round (2.43 tokens): **~10.8 ms** = ~6.7 ms of kernels running + ~2.7 ms for the
~900 kernel-to-kernel steps (~2.8 us each, measured in the engine with empty kernels) + ~1.4 ms of drafting. 300 tok/s
would need ~8 ms. Per kernel in a GDN layer (~180 us): qkv GEMV 22 us (data floor ~12), z 12 (~6), out 13 (~9),
hyper-connection read 2 x 15 (~4.4), top-k + plan 11, expert gate/up 28 (~25), expert down 24 (~13.5).

1. **Higher clocks** (no code): `./strata-rdna3.sh perf` (3,000 MHz core, 294 W cap) gave Flash-Next ~+7%. Measure
   Qwen4 under it with `q4ab.sh`. It changes the daily tune (coil whine noted), so it is a choice, not a default.
2. **Q5_K GEMVs (qkv / z, ~1.8x their floor):** a dedicated RDNA kernel for Q5_K at 1-4 columns (the existing
   `rdna_kq` path is slower below 4 columns), or a re-pack to a format the fast kernels serve (Q8_0 measured +-0 on the
   full benchmark, but its GEMVs were faster in isolation - worth revisiting together with the megakernel, which needs it).
3. **Hyper-connection read (2 x 15 us a layer, ~3.5x its data):** the down / barrier / up phases are latency-bound at
   136 blocks; a split of the down pass into more column slices (rounding-level, needs the quality check) or a warp-level
   redesign for n_embd 2048. `STRATA_GR_TRACE` cannot run inside a graph - time it with `native_expert_bench`-style
   standalone launches first.
4. **Top-k + plan (11 us a layer):** the exact top-k does its softmax in FP64, which RDNA3 runs slowly; a float version
   measured -1..-3% (not exact) - an exact float-with-FP64-fallback bracket, as the fast kernel already does for the sum,
   could keep the bits and lose most of the FP64 work.
5. **Small fusions, ~1% each:** SwiGLU into the expert down kernel's prologue, the combine into the next layer's
   hyper-connection staging, GDN conv + recurrence in one kernel, the draft step's separate hyper-connection reads.
6. **A better draft: DFlash2.** Done 2026-12-05, the IQ4_XS default (above). What is left is item 0.
7. **The structural step past ~250:** one persistent decode kernel per window (the GDN megakernel is the seed: it is
   exact and works on Qwen4 with Q8_0 GDN weights, but gained nothing alone - grid barriers cost about what launches do).
   Weeks of work; the only route I see toward 300.

Already tried and not worth repeating (details in LOG.md): fused expert gate/up + SwiGLU, Q8_0 GDN weights alone, the
megakernel alone, `STRATA_SH_STREAM`, `RDNA_KQ_ALL`, every `STRATA_EXP_MODE`, HIP graph queue / batch / kernarg knobs,
`GR_WPE`, an up-pass prefetch, more rows a warp in expert down, MTP tier-B switches, draft-all, a smaller draft
vocabulary, `--mtp-q4`, CUMX, spec 5, float routing.
