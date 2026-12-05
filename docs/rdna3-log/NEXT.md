# Where things stand, how to run and test them, what to try next

Branch `main` of github.com/toreanjoel/rdna3-moe-tuning (one project for every model; upstream Strata parts this box does not use were removed on 2026-12-05). Measured on one RX 7900 XTX at the daily tune (2,300 / 1,400 MHz, -50 mV,
294 W), 5 repeats, 256 output tokens, temperature 0 - see [LOG.md](LOG.md) for every step, [QUALITY.md](QUALITY.md) for
the correctness checks, [TABLE.md](TABLE.md) and `img/` for every result.

| tok/s | decode English 4K / 32K | decode code 4K / 32K | prompt English 4K / 32K |
|---|---|---|---|
| Qwen3.8-Flash-Next IQ3_S (unchanged, byte-identical to before the port) | 138 / 124 | 158 / 152 | 1,904 / 3,594 |
| Qwen4-35B-A3B UD-IQ4_XS, llama.cpp v1.1.1 + MTP | 97 / 90 | 113 / 99 | 2,703 / 2,307 |
| **Qwen4-35B-A3B UD-IQ4_XS, this engine** | **190 / 184** | **211 / 202** | 4,001 / 5,164 |
| Qwen4-35B-A3B UD-Q5_K_M, llama.cpp v1.1.1 + MTP (`--n-cpu-moe 8`) | 66 / 63 | 71 / 67 | 1,632 / 1,546 |
| **Qwen4-35B-A3B UD-Q5_K_M, this engine** (8,320 of 10,240 experts in VRAM, [Q5_K_M.md](Q5_K_M.md)) | **155 / 144** | **167 / 162** | 3,604 / 4,877 |

Short prompts decode at ~225-230 tok/s; several chats at once (`--batch`) reach ~245 tok/s in total.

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

Qwen4's settings are in `rdna3/configs/qwen4-1gpu.json`. One-off overrides: `XENV="STRATA_X=1" XARGS="--flag v"`, for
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

## Next up: DFlash2 in the engine (step 2)

Step 1 (2026-12-05, [DFLASH.md](DFLASH.md)) measured the public DFlash2 drafter on Qwen4. It projects code at ~275-315 tok/s
(now 211-223) and English at ~205 (now 190-195). The weights are already in `data/models/Qwen4-35B-A3B/dflash2/`. The
reference implementation is satellitedown/qwengine (`src/kernels/dflash/dflash.cu`, `src/model/forward.cpp` `dflash_*`,
Apache-2.0: keep its notice on adapted code). `rdna3/dflash/sim.py` is a working numpy reference to check the HIP kernels
against, row for row.

The plan, in order:

1. **Loader + converter.** Write a `tools/dflash_rt.py` that turns `model.safetensors` into a runtime folder. The
   projections go to Q8_0 (~0.28 GB); the norms, conv kernels and selector stay BF16. The selector codebooks are 2 x 127
   MB, and only gathered rows are read, so they can stay in RAM or VRAM. Add a `--dflash DIR` flag that replaces `--mtp`.
2. **Tap capture in verify.** After the attention hyper-connection read of layers 20 / 24 / 28 / 32 / 36, copy the
   mixed 2048-vector of each window row into a `[rows][5][2048]` buffer. That is 5 small copy kernels per window. Only
   the accepted rows enter the context.
3. **Context ring.** For each accepted row: `fc` (10240 -> 2048), `hidden_norm`, then per drafter layer k/v, `k_norm` and
   RoPE (theta 1e7). These are written into a 2048-slot ring per layer (5 x 2 x 2048 x 256 x 2 B = 10 MB).
4. **Drafter pass.** This is 8 rows (the anchor + 7 `<|MASK|>`).
   - Per layer: the norm, the dynamic 2-tap grouped conv, qkv, causal sliding-window GQA over ring + block, o_proj, the
     conv + residual, then the same around the SwiGLU MLP.
   - The existing Q8_0 GEMV kernels serve all of it; only the conv, the attention and the selector are new.
   - Head: the final norm, then the **existing 65K draft head** (`--mtp` already loads it), then top-16 and the selector
     walk (1 block).
   - Capture it all in the HIP graph.
5. **Adaptive window.** Choose 3-7 drafts per round from the drafter's top-1 probabilities, like `--spec-min-p`: stop
   where the cumulative probability falls below a threshold. Tune the threshold on q4quick (code + prose), because the
   target is the best of both columns in DFLASH.md.
6. **Check and record.**
   - Same tokens as without the drafter (greedy is exact by construction; compare with `q4quick.sh ref`).
   - Draft acceptance against sim.py's numbers.
   - `REPEATS=5 rdna3/q4ab.sh "dflash2" ...` into the running record.
   - Then the 32K lengths and the VRAM at 128K / 256K context.

Watch: the drafter's real cost per round (budget ~1.2 ms; if it is much more, start with fewer kernels: fuse the conv
into the GEMV prologue). The ~1.6 ms per extra verify row is now worth more to cut, because DFlash2 uses wider windows.

## What to try next, most promising first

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
6. **A better draft: DFlash2 (measured, [DFLASH.md](DFLASH.md)).** The public 5-layer DFlash2 drafter yields 3.0-4.5 tokens a
   round on code, against 2.47 for the MTP head; on English it yields 2.3-2.6, against 2.15. With the measured verify
   cost (~1.6 ms a window row), that projects to code ~275-315 tok/s and English ~205. Build it in HIP:
   - the five taps captured in verify;
   - the context K/V ring;
   - the drafter's 5 layers with Q8_0 weights;
   - the existing 65K draft head;
   - a per-round window length chosen from the drafter's confidence.
   It is days of work. Retraining the MTP head instead gave Flash-Next only +0.7%.
7. **The structural step past ~250:** one persistent decode kernel per window (the GDN megakernel is the seed: it is
   exact and works on Qwen4 with Q8_0 GDN weights, but gained nothing alone - grid barriers cost about what launches do).
   Weeks of work; the only route I see toward 300.

Already tried and not worth repeating (details in LOG.md): fused expert gate/up + SwiGLU, Q8_0 GDN weights alone, the
megakernel alone, `STRATA_SH_STREAM`, `RDNA_KQ_ALL`, every `STRATA_EXP_MODE`, HIP graph queue / batch / kernarg knobs,
`GR_WPE`, an up-pass prefetch, more rows a warp in expert down, MTP tier-B switches, draft-all, a smaller draft
vocabulary, `--mtp-q4`, CUMX, spec 5, float routing.
