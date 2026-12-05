# Tuning log (running record)

Every change measured with `rdna3/xbench.py` (4K and 32K prompts, English prose and Python code, median of 3 or 5,
256 output tokens, temperature 0, the three secret codes checked) and appended to `results.jsonl`; charts and the full
table come from `plot.py` (`img/`, `TABLE.md`). Run-to-run noise on this box: about +-1-2% per cell.

## Qwen4-35B-A3B (UD-IQ4_XS), RX 7900 XTX, 2026-12-05

| step | English 4K / 32K | code 4K / 32K | prefill 32K | decision |
|---|---|---|---|---|
| llama.cpp v1.1.1 (no MTP) | 74 / 69 | 74 / 69 | 2,492 | baseline |
| llama.cpp v1.1.1 + MTP (`draft-mtp`, 3 drafts) | 97 / 90 | 113 / 99 | 2,307 | baseline |
| **Strata port, untuned** (all 10,240 experts in VRAM, MTP Q8_0 head, spec 4) | 168 / 168 | 178 / 167 | 5,346 | - |
| + Flash-Next kernel pair switches (`RDNA_PAIR GR_TAIL EXP_AUTO QSA_*`) | 164 / 167 | 178 / 170 | 5,355 | not adopted (noise) |
| **+ batched router** (verify window: one router GEMV + one top-k for 256 x 8, was per token) | 174 / 172 | 191 / 180 | 5,354 | **adopted**: same tokens as a per-token run, and deterministic run to run (the per-token loop was not) |
| + `--ple-io ram` (n-gram table locked in RAM) | 174 / 173 | 192 / 183 | 5,163 | rejected: decode +-0, prompt -3.5%, 11.5 GB of RAM |
| `--spec-min-p 0.35` | 176 / 171 | 191 / 179 | 5,352 | rejected (noise, acceptance 0.75 -> 0.64) |
| `--spec 5 --spec-min-p 0.35` | 169 / 167 | 188 / 181 | 5,352 | rejected |
| + `--mtp-q4 all` (Q4_0 draft head) | 181 / 170 | 189 / 177 | 5,352 | rejected (net +-0) |
| + CUMX, row ms 1.29 / 1.32 / 1.40 (measured on Qwen4 with STRATA_SPEC_TRACE) | 175 / 173 | 193 / 184 | 5,355 | not adopted |
| batched router, 5 repeats | 174 / 171 | 193 / 183 | 5,515 | **current** |
| + CUMX, Flash-Next row ms, 5 repeats | 177 / 173 | 190 / 183 | 5,517 | not adopted (+0.4% mean) |

Where a Qwen4 verify window's time goes now (STRATA_VERIFY_PROFILE, ms per window, before the batched router):
expert compute 2.5, GDN projections + recurrence 2.7, hyper-connection mixing 2.4, router + plan 1.9 (now batched),
QSA attention 1.9, shared expert + quantize 1.1, LM head 0.6. Next candidates: the expert kernels for n_embd 2048
(the tuned fast paths are Flash-Next's 2560 / 640), the shared expert's S26 fused path, and a native F32 / Q8_0 read
of the router and hyper-connection weights (quality, QUALITY.md).

## Qwen3.8-Flash-Next (IQ3_S), production server, 2026-12-05

English 138 / 124, code 158 / 152, prefill 1,904 / 3,594 (4K / 32K) - the baseline for future Flash-Next tunes.
