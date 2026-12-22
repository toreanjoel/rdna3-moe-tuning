# Where things stand, how to run and test them, what to try next

Branch `main` of github.com/toreanjoel/rdna3-moe-tuning (one project for every model; upstream Strata parts this box does not use were removed on 2026-12-05). Measured on one RX 7900 XTX at the daily tune (2,300 / 1,400 MHz, -50 mV,
294 W), 5 repeats, 256 output tokens, greedy (temperature 0) unless a row says otherwise - see [LOG.md](LOG.md) for every step, [QUALITY.md](QUALITY.md) for
the correctness checks, [TABLE.md](TABLE.md) and `img/` for every result.

| tok/s | decode English 4K / 32K | decode code 4K / 32K | prompt English 4K / 32K |
|---|---|---|---|
| Qwen3.8-Flash-Next IQ3_S (earlier engine, last measured 2026-12-05; files not on this PC since 2026-12-22) | 138 / 124 | 158 / 152 | 1,904 / 3,594 |
| Qwen4-35B-A3B UD-IQ4_XS, llama.cpp v1.1.1 + MTP | 97 / 90 | 113 / 99 | 2,703 / 2,307 |
| **Qwen4-35B-A3B UD-IQ4_XS, this engine** (DFlash2 drafts, [DFLASH.md](DFLASH.md)), 2026-12-06, step 6 (mean of five 5-repeat runs) | **224 / 224** | **292 / 264** | 3,959 / 5,036 |
| the same at temperature 1, top-p 0.95, top-k 20 (the server's default since 2026-12-06) | 213 / 217 | 278 / 264 | |
| Qwen4-35B-A3B UD-IQ4_XS, this engine with MTP drafts (until 2026-12-05) | 190 / 184 | 211 / 202 | 3,998 / 5,153 |
| Qwen4-35B-A3B UD-Q5_K_M, llama.cpp v1.1.1 + MTP (`--n-cpu-moe 8`) | 66 / 63 | 71 / 67 | 1,632 / 1,546 |
| **Qwen4-35B-A3B UD-Q5_K_M, this engine** (8,320 of 10,240 experts in VRAM, [Q5_K_M.md](Q5_K_M.md)) | **155 / 144** | **167 / 162** | 3,604 / 4,877 |

Short prompts on IQ4_XS: code ~300-330 tok/s, prose ~220-225 (CLI quick test, DFlash2). Several chats at once (`--batch`,
MTP drafts) reach ~245 tok/s in total.

## Where we stopped, 2026-12-22 (pick up here)

`main` = Strata-rdna3 73d90312 (2026-12-21) merged on top of the 12-18 state (LOG.md "Strata-rdna3 of 2026-12-21
merged ..."). Server, greedy: 229 / 214 English, 263 / 287 code; temperature 1: 220 / 217, 268 / 237 (+0.3-0.8% over
before; the CLI's fixed 8-row rounds gain 4-8%). Qwen4 is the main model: `./strata-rdna3.sh serve` starts it.
Flash-Next is `./strata-rdna3.sh flashnext install|serve`; its files are no longer on this PC.

What we will try next:
1. **Re-measure the server's frozen cost shape** (`STRATA_SPEC_SHAPE`, `STRATA_SPEC_COST_LOG=1` prints the measured
   table). The shape was measured before the 8-column fix, so the window rule may now undervalue 8-row rounds. A/B as
   on 12-22 (`~/work/rdna3/bench/up1222-ab/ab.sh`).
2. **HumanEval speed before/after the merge** (`rdna3/heval_speed.py`): short code prompts run long rounds, so they
   should show more of the CLI's gain than xbench did.
3. The earlier list below (cheaper verify rows first).

## Where we stopped, 2026-12-18

`main` as on 2026-12-17, plus the agent drafter as the default (dari-ai's DFlash2-Agent, Apache-2.0; LOG.md "The agent
drafter ..."): +5-9% on tool-call turns, +2-4% on chat at temperature 1, the same answers. Server, greedy: 228 / 212
English, 261 / 285 code; temperature 1: 219 / 216, 266 / 235; HumanEval (short code prompts) 472 greedy. Start:
`./strata-rdna3.sh qwen4 serve` (`DRAFT=stock` for RadixArk's drafter). New speed tests: `rdna3/heval_speed.py`, and
the tool-call / session replays in `~/work/rdna3/bench/fast1216/` (they read the owner's transcripts; not in git).

The numbers others post (400-850 tok/s) are short HumanEval prompts on NVIDIA cards; on that test this card does 472.
On ordinary prompts a round here costs ~5 ms plus ~1.25 ms per row checked; Basalt on an RTX 5070 Ti (similar memory
speed) runs ~7 ms rounds at 2.2 tokens a round. The gap is the round cost, so the next items cut it.

Profiling the same day (LOG.md "Where a round's time goes"): a round is ~80% kernel time at the clock cap, no opt-in
switch helps, and rocprofv3 cannot time the graph's kernels.

We will try these next:
1. A per-kernel profile that can be trusted: a debug build that launches the verify window's kernels one by one (no
   graph), or GPU timestamps written by the kernels; then the biggest kernels at 4, 5 and 8 rows.
2. Drafter time: lixius/Strata-rdna3's 3-tier draft head and fused drafter kernels (drafting 1.92 -> 1.60 ms on a
   gfx1100); `STRATA_DF2_TIMING=1` first, to see how much of the 1.7 ms is host time.
3. Strata-rdna3 #35 (a crash saving a parked conversation past 65,536 cells, `--kv-grow`): reproduce it.
4. Thinking volume for agent work: a server-wide thinking budget (16-32K), effort "high" not "xhigh", the loop stop.
5. omkardamame v3 at `--draft-conf 0.5` on the server (it wants a higher cut-off; v1 had no licence terms).
6. A longer run at the default tune (stability is not proven by benchmarks).
7. The long one: exact int8 verify rows on gfx11 (one weight read for all rows; ~+9-13% estimated).

## Where we stopped, 2026-12-17

`main` is Strata-rdna3 `main` b69cf817 (2026-12-16) with this repo's parts on top, the n-gram table in RAM by default
(`--ple-io ram`: +3-5% server decode, the same answers) and the code-fence fix for empty replies (LOG.md "The n-gram
table back in RAM ..."). Server, greedy: 227 / 212 English, 264 / 290 code; temperature 1: 213 / 212, 256 / 236.
Start: `./strata-rdna3.sh qwen4 serve` (`PLEIO=direct` frees the 11.5 GB of RAM). After pulling, rebuild:
`cmake --build build-q4lite --target strata`. Plans and their evidence: `~/work/rdna3/reports/Qwen4 whole setup tuned
for 7900 XTX.md` (outside the repo).

We will try these next:
1. Strata-rdna3 #35 (a crash saving a parked conversation past 65,536 cells, one gfx1100, `--kv-grow`): reproduce it
   with a long chat then a short side request; until it is fixed, keep the conversation cache at its default.
2. Thinking volume for agent work: a server-wide thinking budget (16-32K), effort "high" not "xhigh", the loop stop.
3. Drafter: lixius/Strata-rdna3's 3-tier draft head and fused drafter kernels (drafting 1.92 -> 1.60 ms on a gfx1100);
   `STRATA_DF2_TIMING=1` first, to see how much of the 1.7 ms is host time.
4. The 4 -> 5 row step (+1.7 ms, the others ~1.1): `GRP_NC = 4` in the grouped expert kernels, a per-stage profile
   (`STRATA_VERIFY_PROFILE=1`) at 4 and 5 rows.
5. The dari-ai agent drafter (more tokens a round on tool turns), replayed at greedy and temperature 1.
6. A longer run at the default tune (stability is not proven by benchmarks).

## Where we stopped, 2026-12-12

`main` is Strata-rdna3 `main` bb078137 (2026-12-12) with this repo's parts on top (LOG.md "Strata-rdna3 `main` of
2026-12-12 merged"). Speed and answers are the same as the 12-08 build; the default window is now 256K with `--kv-grow`
(short prompts at full speed, 128K prompts 21-35% faster than the old fixed window), and the own-dispatch workaround is
gone. Start: `./strata-rdna3.sh qwen4 serve`. After pulling, rebuild: `cmake --build build-q4lite --target strata`.

We will try these next:
1. Strata 0.2.29's server fix for answers hidden in the thinking (a code fence right after the end of the thinking):
   take it when Strata-rdna3 merges 0.2.29, or pick it from Niko1221/Strata.
2. Prompts over 256K once Strata-rdna3 closes its one-card `Bad page state` report (their README, 2026-12-11).
3. The Qwen4 DFlash2 checkpoint's download link for `qwen4 setup` (today it must already be in `data/models`).
4. Re-measure the README's other rows on this base.
5. A longer run at the default tune (stability is not proven by benchmarks).

## Where we stopped, 2026-12-08 (branch `on-upstream`)

The base is now Strata-rdna3 `main` (5a2a4d30) with this repo's setup, tools, log and tables on top (LOG.md "The base
moves to Strata-rdna3's q4_lite engine"). Start: `./strata-rdna3.sh q4km setup`, then `./strata-rdna3.sh q4km serve`.
Branch `main` still holds the earlier QWEN4_35B engine (UD-IQ4_XS, steps 5 and 6) and is what the installed server runs.

Measured and dropped on this base: step 6 (`STRATA_DF_MTP1`), because loading the MTP layer pushes experts off the
card with UD-Q4_K_M (LOG.md).

We will try these next:
2. Whether a 131K window can keep every expert on the card (it costs about 22% today): a smaller quant on q4_lite
   (its kernels take Q4_K only today), or fewer K/V bytes.
3. The Qwen4 DFlash2 checkpoint's download link for `q4km setup` (today it must already be in `data/models`).
4. Re-measure the README's other rows on this base, then make this branch `main`.
5. A longer run at the default tune (stability is not proven by benchmarks).

## Where we stopped, 2026-12-06 night (steps 5 and 6 in use - pick up here)

**State: steps 5 and 6 are running.** Nothing is committed until the owner says so; until then HEAD is `3eb7bef8` and
the working tree holds both steps (`git status`). Their switches are on in `rdna3/configs/qwen4-1gpu.json`
(step 5's six, and `STRATA_DF_MTP1` for step 6), and the installed `engine/strata-qwen4-35b` is built from this tree.
The server runs it at the daily tune (2,300 / 1,400 MHz, -50 mV, 294 W). To go back to before step 6 only: start with
`XENV="STRATA_DF_MTP1=0"`. To go back to before step 5: copy `~/work/rdna3/bench/strata-qwen4-35b.pre-step5` over the
binary and `~/work/rdna3/bench/step5-20261206/qwen4-1gpu.json.before` over the config.

**Step 6 (LOG.md):** when DFlash2's first draft comes with probability below 0.7, the MTP layer drafts that token and
DFlash2 picks the rest of its block again to follow it. Server decode +2.5% on average over five same-session pairs
(33 of 40 cells faster); prompts 0.9% slower at 4K, equal at 32K.

**Checked:** with `STRATA_DF_MTP1=0` the same tokens as before on both `q4quick` prompts (hash `34e4c977`); with it on
the text differs after the first changed window (hash `548c750b`: drafts change the windows, the windows change the
rounding). The Flash-Next identity check is byte-identical to `lut.tsv` (`bench/fn-identity/s6.tsv`). Paired 5-repeat
server runs, greedy and temperature 1, are in `results.jsonl`; charts regenerated (`plot.py`, `step5.py`, `step6.py`).

| tok/s | before step 5 | step 5 | step 6 |
|---|---|---|---|
| CLI greedy, code / prose (step 6 writes different text) | 306.9 / 182.5 | 327.4 / 194.6 | 318.2 / 221.4 |
| server greedy, English 4K / 32K | 206 / 201 | 222 / 217 | 224 / 224 |
| server greedy, code 4K / 32K | 266 / 236 | 287 / 257 | 292 / 264 |
| server temperature 1, English 4K / 32K | 194 / 194 | 209 / 208 | 213 / 217 |
| server temperature 1, code 4K / 32K | 258 / 242 | 273 / 257 | 278 / 264 |

The step 5 and step 6 columns are the means of the five same-session pairs of step 6 (a single 5-repeat run moves by
about 3%; step 5's own first record read 216 / 222, 279 / 262, 211 / 207, 284 / 246).

Step 5's switches, all bitwise: `STRATA_GDN_FUSE`, `STRATA_ROUTER_THRESH`, `STRATA_ROUTE_SHPAIR`, `STRATA_SH_SWQ`,
`STRATA_SH_DOWN_DEFER`, `STRATA_ROUTE_RR` (LOG.md step 5 has each one's numbers).

**The "chain" idea is dead.** Barrier-free dependent launches (kernels waiting on a flag instead of the AQL barrier)
were built and hung the engine: spin-waiting between kernels with many blocks deadlocks on this card. LOG.md step 5
has the test table. The patch and the test are in `~/work/rdna3/bench/step6-chain/`. Do not retry it without a way to
keep a waiting kernel's blocks from taking room before the kernel it waits for has placed all of its own.

**The owner's perf tune crashed the machine once** (3,200 MHz / -100 mV / 294 W; "data fabric sync flood", the card
dropped off PCIe). Before that it measured +7-19% in the server. Numbers in LOG.md step 5.
**GPU tune, read this first (2026-12-07).** The 3,000 MHz / -50 mV `perf` mode measured +9.1% and then dropped the
card off PCIe after 51 minutes of use. After that the card failed on the old daily tune too (2,300 / 1,400 MHz,
-50 mV), and ran clean at stock. The default is now 2,300 MHz, 294 W, stock VRAM clock (1,250 MHz), stock voltage:
218 / 218 English, 278 / 245 code greedy (one 5-repeat run), 3-8% below the old tune. Open: a soak of hours on the new
default; which old setting failed (undervolt or VRAM clock), added back one at a time; any clock above 2,300 MHz only
at stock voltage and only after a soak. After a GPU crash a restart is not enough: power the machine off fully.

**Where 500 tok/s stands:** the best case (CLI, code, greedy) is 327. A round is ~13.5 ms; the graph's per-node cost
(~3 us x ~560 nodes) is about 1.7 ms of it and the chain was the one idea that attacked it directly. What is left
is ~1-3% each, plus the perf tune if it can be made stable. Work on a second stream does hide in that per-node time:
the MTP layer's K/V pass of step 6 costs almost nothing when it runs behind the next window.

**Next, in order:**

1. Profile the current build kernel by kernel (`rdna3/q4ktime.sh 6`): done after step 5 (659 kernels and 11.1 ms of
   GPU time a round at width 6; the K-quant GEMVs 1.8 ms, the hyper-connection read 1.7 ms, the experts' gate/up 1.5 ms,
   their down 1.1 ms, the drafter 1.65 ms).
2. The hyper-connection read (`rdna_gr_fused_tail`): 1.65 ms a round at 21.5 us a call in the last profile, against
   ~4.4 us of data. The biggest single item left.
3. The experts' SwiGLU in their gate/up launch, the way `STRATA_SH_SWQ` did it for the shared expert (+1.2% there):
   the last block of an expert group does the group's SwiGLU. The shared expert's deferred down then needs another
   host launch (the experts' down).
4. The RTX 3090 leads below.
5. Commit only when the owner says so.
6. **Upstream Strata 0.2.28 was measured on this card (LOG.md, last section): 144.6 / 124.8 tok/s against 327.7 /
   194.8 here. Do not rebase onto it for speed.** What is worth taking from it, one at a time and measured:
   the hyper-connection switches `GR_Q32_G` / `GR_Q8_PFS` (they touch the same read as item 2), `SMALL_UNR`,
   `DFLASH_WMMA`. The source and build are in `~/work/rdna3/bench/upstream/Strata-0.2.28/` (`build-hip-q4lite/strata`).
7. **English on the server, MTP against DFlash2: answered in step 6.** DFlash2 still wins or ties everywhere
   (MTP alone: greedy English 212 / 204, code 238 / 226). What MTP has is the better FIRST draft; step 6 uses that.
8. **More from the drafters.** Tried and dropped in step 6: drafts picked with the sampler's own random draw at
   temperature 1 (no gain for DFlash2 or the MTP layer, with one shared uniform or with per-token noise). Not tried:
   Also dropped (2026-12-07, traces only): the MTP layer drafting the SECOND token too. Given a right first token its
   second draft is right less often than DFlash2's (English 0.46 against 0.58, code 0.58 against 0.84, greedy), and
   every rule tried costs 0 to 5% (`STRATA_DF_MTP1=2 STRATA_DF_MTP1_DEPTH=2` logs both). Not tried:
   the step 6 threshold by prompt type (offline, code liked 0.5 and English 0.7-0.9); a 4-bit DFlash2 drafter.
9. **A different base engine.** The owner asked about Radiance (`codeberg.org/StillDeadcode/radiance`), an AMD-first
   engine that serves Qwen4-35B-A3B with DFlash2 and MTP. Its docs give 215 tok/s on one R9700 with MTP drafts and no
   RX 7900 XTX figure; its gfx110x kernels are a port of its Strix Halo ones. Nothing was measured here. A fair answer
   needs the same test as item 6: build it for gfx1100, one container that fits 24 GB (a 20-40 GB download: ask the
   owner first), `rdna3/xbench.py --url` against its port.

**Before committing:**
- Never add `.config/` or `.rocprofv3/`.
- `docs/rdna3-log/results.jsonl` holds 64 uncommitted rows: 16 for the perf-tune server runs, 16 for step 5, 32 for
  step 6's two recorded pairs. Keep them; they are real measurements.

**A/B tool:** `BASE="<env>" ~/work/rdna3/bench/step5-20261206/ab.sh TAG "<env B>" 3` runs alternating q4quick pairs
and prints tok/s, drafter ms and the output hash. Current base:
`STRATA_GDN_FUSE=1 STRATA_ROUTER_THRESH=1 STRATA_ROUTE_SHPAIR=1 STRATA_SH_SWQ=1 STRATA_SH_DOWN_DEFER=1 STRATA_ROUTE_RR=1`
(now also in the config, so an empty `BASE` gives the same).

**Leads from the RTX 3090 recipe** (github.com/bonellisystems/Qwen4-35B-A3B-1x-RTX3090, CUDA Strata v0.2.27 + PRs,
282 prose / 343 code greedy on short prompts, 380 W):
- Their `STRATA_Q8_INPLACE=1` repacks dense Q8_0 matrices into aligned qs / d planes (same values) and gained +21-25
  tok/s there. **Measured here 2026-12-07: no gain on this card.** The engine's own planar copy (`STRATA_Q8_PACKED=1`,
  50 matrices, +510 MiB) gives the same tokens and 317.6 -> 316.3 code / 220.7 -> 220.7 prose (2 CLI pairs): its
  kernel takes 19.5 us a call where this fork's two-row kernel takes 12.4 us. Reading the 34-byte blocks with one
  4-byte load in place of two 2-byte loads (a build experiment, same tokens): 317.8 -> 318.4 code, 221.1 -> 221.3
  prose (3 pairs), inside the noise. The Q8_0 kernels read ~510 MiB in ~1.6 ms a round; the loads are not what
  limits them.
- A Q4_0 DFlash2 drafter: ours is Q8 (514 MiB) and its GEMMs take ~0.85 ms a round. **Measured 2026-12-07: not worth
  building.** The drafter's matrices rounded to 4 bits per 32-value block and stored again as Q8_0 (so the 8-bit
  kernels read them: `~/work/rdna3/bench/q4draft/sim4.py`), six prompts, greedy, CLI: tokens a round 2.47 -> 2.36
  English, 3.64 -> 3.50 code (-4%). A 4-bit kernel could give back at most ~3% (half of 0.85 ms in a ~12.5 ms round).
  5 and 6 bits: English 2.36 and 2.39.
- Their `--draft-conf 0.35 --spec 8`: **retested 2026-12-07, no gain.** CLI, six prompts, greedy: `--spec 7
  --draft-cap 7 --draft-conf 0.25` gave code 286 -> 306, English 213 -> 212. On the server (the rule was added to the
  serve loop, off unless `--draft-conf` is passed) five interleaved 5-repeat pairs, greedy and temperature 1: +0.1% on
  average, 19 of 36 cells faster. The same rule at window 6: -0.3% (2 pairs). The extra accepted tokens are paid for
  by the extra rows (`~/work/rdna3/bench/step6/win.out`, `win2.out`).
- Their selector-codebook Q4 ("q4sel") does not transfer: our `select_kernel` is ~16 us a round.
- Their `bench/eval_qwen4.py` (41-item server-level code / tool / JSON / long-context check) could serve as an
  end-to-end quality check here.

## Where we stopped, 2026-12-06 (earlier)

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
