# rdna3-moe-tuning

Fast local inference of big mixture-of-experts models on **one AMD RX 7900 XTX** (24 GB, gfx1100), tuned kernel by
kernel and measured at every step. One source tree runs two models, each at the quant that suits it, and the engine
is built so more can be added. When a model is bigger than the card, the most used experts stay in VRAM and the rest
come from system RAM.

> **Since 2026-12-08 `main` is Strata-rdna3's engine with this repo's setup, tools and log on top.** Qwen4-35B-A3B
> runs on its `q4_lite` build (UD-Q4_K_M, first table row). The Flash-Next, UD-Q5_K_M and UD-IQ4_XS rows, and the
> sections below that describe kernels and steps, were measured on this repo's earlier engine, which is kept on the
> branch [`main-pre-upstream`](../../tree/main-pre-upstream); they have not been re-measured on the new base.
>
> **Built on [Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3) by nicejunjie**, the RX 7900 port of
> [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors. The engine, the server and the Qwen4
> kernels are theirs; follow and star those projects for the engine work. This repo adds a one-command setup, a GPU
> tune for the card, and a measured log of every change. Their own page is kept unchanged in
> [README.strata-rdna3.md](README.strata-rdna3.md), and Strata's in [UPSTREAM_README.md](UPSTREAM_README.md).

| tok/s, one RX 7900 XTX, greedy | file size vs 24 GB VRAM | decode English 4K / 32K | decode code 4K / 32K | prompt reading, English 4K / 32K |
|---|---|---|---|---|
| **Qwen4-35B-A3B UD-Q4_K_M**, Strata-rdna3's `q4_lite` engine (this branch), 64K window | 23.7 GB, fits to 64K | **218 / 201** | **254 / 283** | **5,977 / 6,472** |
| the same at temperature 1 (top-p 0.95, top-k 20) | | 207 / 205 | 249 / 227 | |
| **Qwen4-35B-A3B UD-IQ4_XS**, the earlier QWEN4_35B engine (branch `main`), default tune since 2026-12-07 (stock voltage) | 20.5 GB, fits | **218 / 218** | **278 / 245** | **3,891 / 5,029** |
| the same at temperature 1 (top-p 0.95, top-k 20) | | 203 / 203 | 264 / 229 | |
| the same on the tune used until 2026-12-07 (VRAM 1,400 MHz, -50 mV), greedy | | 224 / 224 | 292 / 264 | 3,959 / 5,036 |
| **Qwen4-35B-A3B UD-Q5_K_M**, this engine | 27 GB, 81% of experts in VRAM | **155 / 144** | **167 / 162** | **3,604 / 4,877** |
| **Qwen3.8-Flash-Next IQ3_S** (125B), this engine | 82 GB, 3-4x the VRAM | **138 / 124** | **158 / 152** | 1,904 / 3,594 |
| *For comparison, llama.cpp v1.1.1 + MTP (same files, same card):* | | | | |
| Qwen4-35B-A3B UD-IQ4_XS | | 97 / 90 | 113 / 99 | 2,703 / 2,307 |
| Qwen4-35B-A3B UD-Q5_K_M (`--n-cpu-moe 8`) | | 66 / 63 | 71 / 67 | 1,632 / 1,546 |

Measured at the daily tune below (Qwen4 IQ4_XS 2026-12-06, the others 2026-12-05), the median of 5 runs (llama.cpp: 3
on Q5_K_M; Qwen4 IQ4_XS: the mean of five such runs), 256 output tokens, **greedy (temperature 0) unless a row says
otherwise** ([how](docs/rdna3-log/NEXT.md#test-a-change)). Greedy is the best case for drafting. At temperature 1 with the model
card's top-p 0.95 / top-k 20, Qwen4 IQ4_XS is 3-5% slower on English; code is 5% slower at 4K and the same at 32K. The drafting stays
exact when sampling: a draft is kept only when the model's own sampled token at that position equals it. Qwen4 IQ4_XS drafts with
[DFlash2](docs/rdna3-log/DFLASH.md), a 5-layer drafter that guesses 7 tokens at once. It made code +13-21% and English
+3-5% over the MTP head, with prompts ~4% slower. Since 2026-12-06 the MTP head drafts the first token of a window
whenever DFlash2 is unsure of it (+2.5% decode, [LOG.md step 6](docs/rdna3-log/LOG.md)). Short prompts: code ~300-330 tok/s, prose ~220-225.

**GPU tune.** The default is core <= 2,300 MHz and a 294 W cap (heat, coil whine), with the VRAM clock (1,250 MHz) and
the voltage at the card's stock values. Until 2026-12-07 it also had VRAM 1,400 MHz and -50 mV, and a 3,000 MHz `perf`
mode that measured about 9% faster (chart below). That perf mode dropped the card off the bus after 51 minutes, and the
card then failed with the old default too, while stock settings ran clean ([LOG.md](docs/rdna3-log/LOG.md)). The
default row above is one 5-repeat run; the other Qwen4 IQ4_XS rows and the llama.cpp rows were measured on the old tune.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/perf-pairs-dark.png">
  <img src="docs/rdna3-log/img/perf-pairs-light.png" alt="Qwen4-35B-A3B IQ4_XS server decode on one RX 7900 XTX: the daily tune against the perf tune at 3,000 MHz, greedy and temperature 1">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/qwen4-q5km-dark.png">
  <img src="docs/rdna3-log/img/qwen4-q5km-light.png" alt="Qwen4-35B-A3B Q5_K_M on one RX 7900 XTX: llama.cpp against this engine">
</picture>

## Quick start

```sh
cd ~/work/rdna3
./strata-rdna3.sh serve            # Qwen3.8-Flash-Next  -> http://127.0.0.1:8080/v1, model "qwen-flash-iq3"
./strata-rdna3.sh qwen4 serve      # Qwen4-35B-A3B UD-Q4_K_M, 64K window -> http://127.0.0.1:8080/v1, model "qwen4-35b-a3b"
./strata-rdna3.sh iq4xs serve      # the earlier engine on UD-IQ4_XS, 131K window (branch main-pre-upstream)
SETUP=qwen4q5-1gpu ./strata-rdna3.sh serve   # Qwen4-35B-A3B Q5_K_M (set up as in docs/rdna3-log/Q5_K_M.md)
./strata-rdna3.sh stop | status | monitor
```

Only one model fits on the card at a time, so starting one stops the other. Any OpenAI- or Anthropic-compatible
client works:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello"}],
  "chat_template_kwargs": {"enable_thinking": false}}'
```

### First time on a new box

```sh
mkdir -p ~/work/rdna3 && cd ~/work/rdna3
git clone https://github.com/toreanjoel/rdna3-moe-tuning engine
cp -r engine/rdna3/launcher/* .        # the launcher and its tools sit next to the engine, data/ and logs/
./strata-rdna3.sh install              # Flash-Next: ROCm deps, engine build, model download, expert pack
./strata-rdna3.sh qwen4 setup          # Qwen4 UD-Q4_K_M: ~35 GB download, trunk view, pack, drafter pack, q4_lite build (resumable)
./strata-rdna3.sh iq4xs setup          # the earlier engine: UD-IQ4_XS, ~34 GB (branch main-pre-upstream)
```

After changing engine code: `./strata-rdna3.sh build` (Flash-Next, `engine/strata`) or `./strata-rdna3.sh qwen4 build`
(Qwen4, `engine/strata-qwen4-35b`). Clock changes need root; `tools/strata-oc` is a passwordless helper (steps in
its header).

## The box

| part | what |
|---|---|
| GPU | AMD Radeon RX 7900 XTX 24 GB (gfx1100); default tune: core ≤2300 MHz, VRAM 1250 MHz (stock), stock voltage, 294 W cap |
| CPU | AMD Ryzen 9 7945HX (16 Zen 4 cores, AVX-512) |
| RAM | 92 GB DDR5-5200, dual channel |
| OS / stack | Ubuntu 24.04, ROCm 7.2.4 |

`./strata-rdna3.sh perf` serves at 3,000 MHz core instead (Flash-Next ~+7%, at the power cap with coil whine); a plain
`serve` goes back to the daily tune.

## The models

| | Qwen3.8-Flash-Next, IQ3_S | Qwen4-35B-A3B, IQ4_XS | Qwen4-35B-A3B, Q5_K_M |
|---|---|---|---|
| Size | 125B, mixture of experts | 35B (3B active per token), mixture of experts | same model |
| File | GSQ-RCO IQ3_S (82 GB) | Unsloth UD-IQ4_XS (32 GB: 20.5 GB model + 11.5 GB n-gram table) | Unsloth UD-Q5_K_M (42 GB: 27 GB model + 15.4 GB n-gram table) |
| Where the experts live | system RAM, the most used ones cached in VRAM (~90% hit rate), misses computed on the CPU | all 10,240 in VRAM | the 8,320 most used in VRAM (99.6% hit rate), the rest read over PCIe |
| Engine binary | `engine/strata` | `engine/strata-qwen4-35b` | `engine/strata-qwen4-35b` |
| Settings | `rdna3/configs/iq3-1gpu.json` (default) | `rdna3/configs/qwen4-1gpu.json` | `rdna3/configs/qwen4q5-1gpu.json` |
| Strongest at | hard coding, science | agent tasks, speed, long context | the same, a little closer to the full model (perplexity -0.9%) |

Both models are the same architecture family (`qwen4exp`): linear-attention (GDN) and full-attention layers in a 3:1 pattern,
four-stream hyper-connections, an n-gram lookup table, mixture-of-experts layers, and an MTP head that drafts tokens
ahead for the big model to check in one pass. Qwen4 is the narrower shape (2048 wide instead of 2560, 256 experts
instead of 512, 8 used per token instead of 10), so the same kernels serve both once their sizes come from the model:

```mermaid
flowchart LR
  subgraph prep["Qwen4: once (qwen4 setup)"]
    G["Unsloth GGUF<br/>merged tensors, MTP inside"] --> C["tools/qwen4_strata_gguf.py<br/>split tensors byte-exactly"]
    C --> P["tools/iq_pack.py<br/>pack + BF16 small weights"]
    M["MTP GGUF (Q8_0)"] --> R["tools/qwen4_mtp_rt.py<br/>MTP runtime folder"]
    D["DFlash2 drafter<br/>(safetensors)"] --> DP["tools/dflash2_pack.py<br/>Q8_0 drafter pack"]
  end
  subgraph src["one source tree"]
    S["kernels sized by<br/>core/geometry.hpp"] -->|STRATA_GEOMETRY=FLASH_NEXT| E1["engine/strata"]
    S -->|STRATA_GEOMETRY=QWEN4_35B| E2["engine/strata-qwen4-35b"]
  end
  P --> E2
  R --> E2
  DP --> E2
  E1 --> SV["serve/server.py<br/>OpenAI + Anthropic API"]
  E2 --> SV
```

## Qwen4 at Q5_K_M: bigger than the card

Unsloth's UD-Q5_K_M has 27 GB of weights, and the card has 24 GB. This engine keeps the 8,320 most used of the
10,240 experts in VRAM, ranked by a routing trace (`SETUP=qwen4q5-1gpu ./strata-rdna3.sh serve`). 99.6% of expert reads
hit VRAM.

| tok/s, 2026-12-05 | decode English 4K / 32K | decode code 4K / 32K | prompt 4K / 32K |
|---|---|---|---|
| llama.cpp v1.1.1 + MTP, Q5_K_M (`--n-cpu-moe 8`) | 66 / 63 | 71 / 67 | 1,632 / 1,546 |
| **this engine, Q5_K_M** | **155 / 144** | **167 / 162** | **3,604 / 4,877** |
| this engine, IQ4_XS (fits in VRAM; DFlash2 drafts) | 202 / 205 | 271 / 238 | 3,961 / 4,943 |

Q5_K_M has 0.9% lower perplexity than IQ4_XS (English -2.8%), at 62-77% of its decode speed (IQ4_XS drafts with DFlash2, Q5_K_M with the MTP head). Details, the split
and how to reproduce it: [`docs/rdna3-log/Q5_K_M.md`](docs/rdna3-log/Q5_K_M.md).

## Is it correct?

Every position of a fixed 5,000-token text set was scored by this engine and by llama.cpp on the same tokens
(`tools/quant_quality.py`, `rdna3/llama_logpos.cpp`). On Qwen4 the most likely next token is the same at 92.4% of
positions, and at every position where llama.cpp is at least 80% sure; perplexity is 6.40 here and 6.34 in llama.cpp.
Flash-Next was not changed by adding Qwen4: its binary gives byte-identical log-probabilities on 4,995 positions and the
same tokens on an 8K prompt as before. Details: [`docs/rdna3-log/QUALITY.md`](docs/rdna3-log/QUALITY.md).

## The running record

Every tune is measured and kept, including the ones that did not help, so progress can be compared over time:

- [`docs/rdna3-log/LOG.md`](docs/rdna3-log/LOG.md): every change and decision, in order
- [`docs/rdna3-log/TABLE.md`](docs/rdna3-log/TABLE.md): every benchmark result (`results.jsonl` is the source)
- `docs/rdna3-log/img/`: the charts, redrawn with `.venv/bin/python docs/rdna3-log/plot.py` (style: `chartstyle.py`)
- [`docs/rdna3-log/NEXT.md`](docs/rdna3-log/NEXT.md): how to start, how to test a change, what to try next

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/progress-qwen4-35b-a3b-iq4xs-dark.png">
  <img src="docs/rdna3-log/img/progress-qwen4-35b-a3b-iq4xs-light.png" alt="Qwen4-35B-A3B IQ4_XS: every benchmark run, in order">
</picture>

Per model and quant, `img/` has `compare-<model>-<quant>` (llama.cpp against this engine) and
`progress-<model>-<quant>` (every run), each in a light and a dark version.
Test loop: `rdna3/q4quick.sh` (2 min, speed + exact-token check), then `REPEATS=5 rdna3/q4ab.sh "label" "ENV=1" "--flag"`
(10 min, the number that goes in the record). Only changes the 5-run benchmark confirms are adopted.

## Adding a model

Another model of this family (another Qwen4 size, a fine-tune): add its shape to `include/strata/core/geometry.hpp`
and a `STRATA_GEOMETRY` value in `CMakeLists.txt`, set its n-gram constants in `include/strata/kernels/ngram.hpp` and
`src/kernels/ngram.cpp`, write a `rdna3/configs/<name>.json`, and check it against llama.cpp with
`rdna3/llama_logpos.cpp`. A model of a different family (DeepSeek, GLM, Mixtral-style) needs its own layer code; the
expert cache, the planner, MTP drafting and the benchmark tools carry over.

## Layout

| path | what |
|---|---|
| `src/`, `include/` | the engine (C++ / HIP); RDNA3 kernels in `src/kernels/cuda/` (built as HIP) |
| `serve/` | the OpenAI- and Anthropic-compatible server |
| `rdna3/` | configs, run and benchmark scripts, the launcher snapshot (`rdna3/launcher/`) |
| `tools/` | model conversion, packing, MTP, quality tools |
| `docs/rdna3-log/` | the running record |
| `docs/RDNA3_BASE_ENGINE.md` | dual-GPU paths and settings of the base engine |

## Credits and license

Built on the [Strata](https://github.com/Niko1221/Strata) engine by Niko1221 and contributors, and its RDNA3 port,
under the [MIT License](LICENSE). Strata uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp).
The models are by the Qwen team; the quantized files by Unsloth and ISTA-DASLab. Some parts and every model have their
own licenses ([which ones](docs/HOW_IT_WORKS.md#license)).
