# AGENTS.md

rdna3-moe-tuning runs big mixture-of-experts models on **one AMD RX 7900 XTX** (24 GB, gfx1100, ROCm, Linux):
Qwen4-35B-A3B (UD-IQ4_XS and UD-Q5_K_M) and Qwen3.8-Flash-Next (IQ3_S). It is built on the Strata engine and its
RDNA3 port, trimmed to what this box uses. Parts:

- **The engine** (`src/`, `include/`; RDNA3 kernels in `src/kernels/cuda/`, built as HIP). One source tree, two
  binaries: `engine/strata` (Flash-Next shape) and `engine/strata-qwen4-35b` (Qwen4 shape, `STRATA_GEOMETRY`).
- **The server** (`serve/`): OpenAI- and Anthropic-compatible API. It imports `strata_control/` and `strata_cli/`,
  so those stay.
- **This project's scripts** (`rdna3/`): model configs, run / benchmark / quality scripts, the launcher snapshot.
- **Tools** (`tools/`): model conversion, packing, MTP head, quality comparison.
- `setup.py` / `setup.sh`: the from-source installer that `strata-rdna3.sh install` calls (HIP backend only here).

## Running it

From `~/work/rdna3` (the launcher sits next to `engine/`, `data/` and `logs/`; see [README.md](README.md)):

```sh
./strata-rdna3.sh qwen4 serve                  # Qwen4-35B-A3B IQ4_XS
SETUP=qwen4q5-1gpu ./strata-rdna3.sh serve     # Qwen4-35B-A3B Q5_K_M
./strata-rdna3.sh serve                        # Qwen3.8-Flash-Next
./strata-rdna3.sh stop | status | monitor
```

All serve `http://127.0.0.1:8080/v1`; only one model fits on the card at a time. Keep the server on `127.0.0.1`.
The default GPU tune is core <= 2,300 MHz, 294 W cap, stock VRAM clock (1,250 MHz) and stock voltage. Do not add an
undervolt or a VRAM overclock by default: the old -50 mV / 1,400 MHz tune failed on 2026-12-07 (LOG.md).

## Changing this project

- Every speed claim is measured: `REPEATS=5 rdna3/q4ab.sh` (or `rdna3/xbench.py`), recorded in
  `docs/rdna3-log/results.jsonl` and written up in `docs/rdna3-log/LOG.md`. Adopt only what the 5-run benchmark confirms.
- A change that alters outputs needs the llama.cpp quality check; a change to shared code needs the Flash-Next
  byte-identity check. Both are described in [docs/rdna3-log/NEXT.md](docs/rdna3-log/NEXT.md).
- Charts use `docs/rdna3-log/chartstyle.py` (this engine blue, baselines grey, light + dark PNGs).
- Keep the docs' style: plain words, short sentences, measured numbers with what they were measured on.
- Work goes on `main`; one project serves every model. The upstream Windows / Mac / Intel / app / packaging parts
  were removed on 2026-12-05 and stay in git history; on a merge from upstream, keep them deleted.
  Since 2026-12-08 `main` is Strata-rdna3's tree with this repo's parts on top; removed again from it: `apps/`,
  `sycl/`, `metal/`, `packaging/`, `docker/`, `integrations/`, `bench/results/`, `.github/workflows`,
  `.github/scripts`, the `.bat` files, `Dockerfile`, `.dockerignore` and the translated READMEs. A merge from
  upstream that changes one of them reports a modify/delete conflict: resolve it with `git rm` on that path.
