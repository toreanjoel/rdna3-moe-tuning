# AGENTS.md

rdna3-moe-tuning runs **Qwen4-35B-A3B** (Unsloth UD-Q4_K_M) on **one AMD RX 7900 XTX** (24 GB, gfx1100, ROCm 7.2,
Linux). Since 2026-12-08 `main` is [Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3)'s tree (its `q4_lite`
engine) with this repo's setup, launcher and measured log on top, trimmed to what this box uses. Parts:

- **The engine** (`src/`, `include/`; RDNA3 kernels in `src/kernels/cuda/`, built as HIP): `build-q4lite/strata`
  (`-DSTRATA_GEOMETRY=q4_lite`, built by `rdna3/qwen4-q4km.sh setup`).
- **The server** (`serve/`): OpenAI- and Anthropic-compatible API. It imports `strata_control/` and `strata_cli/`,
  so those stay.
- **NemoChonk's engine** is not in this repo: `rdna3/build-nemochonk.sh` fetches one pinned commit of Makdok's Strata branch with this project's writing
  kernels (branch `rdna3-decode` of the fork, sent to them as a pull request) and builds `build-nemochonk/strata-nemochonk`, served by `rdna3/nemochonk.sh`.
  Change the engine there, then the pinned commit here. Its best switches are set in `ncx_main.cu` (`r3_decode_defaults`). `NCX_GDP_IN6=2
  NCX_IQ_RA_GEMV=0` compares the combined input kernel with the original bit by bit.
- **This project's scripts** (`rdna3/`): `qwen4-q4km.sh` (setup and serve), benchmark and quality scripts, the
  launcher snapshot (`rdna3/launcher/`).
- **Tools** (`tools/`): model conversion, packing, drafter packs, quality comparison.
- `setup.py` / `setup.sh`: the from-source installer that `strata-rdna3.sh flashnext install` calls (HIP backend only here).

**Qwen3.8-Flash-Next** was this project's first model, supported since 2026-11-20. Qwen4-35B-A3B has been the main model
since 2026-12-05. Flash-Next runs on the earlier engine (branch `main-pre-upstream`, checked out at
`~/work/rdna3/engine`; its `.venv` is the Python both engines use). Its files are not kept on the maintainer's PC since
2026-12-22: `./strata-rdna3.sh flashnext install` downloads them (~82 GB) and builds the pack. The Flash-Next code in
`main` comes from Strata-rdna3 and stays, so merges from upstream stay clean.

## Running it

From `~/work/rdna3` (the launcher sits next to `engine/`, `engine-main/`, `data/` and `logs/`; see [README.md](README.md)):

```sh
./strata-rdna3.sh setup                        # once: Qwen4-35B-A3B UD-Q4_K_M (download, convert, pack, build)
./strata-rdna3.sh serve                        # the GPU tune, then the server (the same as `qwen4 serve`)
./strata-rdna3.sh stop | status | monitor
./strata-rdna3.sh iq4xs setup | serve          # the earlier engine on UD-IQ4_XS (131K context, main-pre-upstream)
./strata-rdna3.sh nemochonk setup | serve      # NemoChonk-Nano-95B-A7B, the smarter model, 41 GB
./strata-rdna3.sh deepseek setup | serve       # DeepSeek-V4.1-Flash-1214, 1.5-bit (dsv41/), 214 GB
./strata-rdna3.sh flashnext install | serve    # Qwen3.8-Flash-Next on the earlier engine
```

The IQ4_XS and DeepSeek files are not kept on the maintainer's PC since 2026-12-25 (`setup` downloads them; the numbers stay in
LOG.md). Do not delete `data/models/Qwen4-35B-A3B/UD-IQ4_XS/...00002-of-00002.gguf`: it is the n-gram table UD-Q4_K_M reads.

All serve `http://127.0.0.1:8080/v1`; only one model fits on the card at a time. Keep the server on `127.0.0.1`
(`HOST=0.0.0.0` only when the owner asks for the LAN).
The default GPU tune is core <= 2,300 MHz, 294 W cap, stock VRAM clock (1,250 MHz) and stock voltage. Do not add an
undervolt or a VRAM overclock by default: the old -50 mV / 1,400 MHz tune failed on 2026-12-07 (LOG.md).

## Changing this project

- Every speed claim is measured: `rdna3/xbench.py` (5 repeats) against fresh servers in alternating A/B pairs, at
  greedy and at temperature 1, recorded in `docs/rdna3-log/results.jsonl` and written up in `docs/rdna3-log/LOG.md`.
  Adopt only what the benchmark confirms. A kernel A/B belongs in the CLI, which replays the same tokens.
- A change that alters outputs needs the llama.cpp quality check ([docs/rdna3-log/NEXT.md](docs/rdna3-log/NEXT.md)).
  The Flash-Next byte-identity check applies to `main-pre-upstream` only: on `main` the Flash-Next build is
  Strata-rdna3's and has not been checked here since 2026-12-08.
- Charts use `docs/rdna3-log/chartstyle.py` (this engine blue, baselines grey, light + dark PNGs).
- Keep the docs' style: plain words, short sentences, measured numbers with what they were measured on.
- Work goes on `main`; one project serves every model. The upstream Windows / Mac / Intel / app / packaging parts
  were removed on 2026-12-05 and stay in git history; on a merge from upstream, keep them deleted.
  Since 2026-12-08 `main` is Strata-rdna3's tree with this repo's parts on top; removed again from it: `apps/`,
  `sycl/`, `metal/`, `packaging/`, `docker/`, `integrations/`, `bench/results/`, `.github/workflows`,
  `.github/scripts`, the `.bat` files, `Dockerfile`, `.dockerignore` and the translated READMEs. A merge from
  upstream that changes one of them reports a modify/delete conflict: resolve it with `git rm` on that path.
