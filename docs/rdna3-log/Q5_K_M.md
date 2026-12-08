# Qwen4-35B-A3B UD-Q5_K_M on one RX 7900 XTX (2026-12-05)

The question: how fast does Qwen4-35B-A3B run at Q5_K_M on a 7900 XTX? The weights are bigger than the card's memory,
so part of the model has to live in system RAM.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/qwen4-q5km-dark.png">
  <img src="img/qwen4-q5km-light.png" alt="Qwen4-35B-A3B Q5_K_M decode and prompt speed on one RX 7900 XTX: llama.cpp, llama.cpp + MTP, this engine, and this engine on IQ4_XS">
</picture>

## Results

Decode speed (tok/s), measured 2026-12-05. 4K / 32K-token prompts, 256 output tokens, temperature 0, thinking off.

| engine and quant | English 4K | English 32K | Code 4K | Code 32K |
|---|---:|---:|---:|---:|
| llama.cpp v1.1.1, Q5_K_M | 51 | 48 | 51 | 48 |
| llama.cpp v1.1.1 + MTP, Q5_K_M | 66 | 63 | 71 | 67 |
| **rdna3-moe-tuning, Q5_K_M** | **155** | **144** | **167** | **162** |
| rdna3-moe-tuning, IQ4_XS (fits in VRAM, for reference) | 190 | 184 | 211 | 202 |

Prompt processing (tok/s), same runs:

| engine and quant | English 4K | English 32K | Code 4K | Code 32K |
|---|---:|---:|---:|---:|
| llama.cpp v1.1.1, Q5_K_M | 1,698 | 1,624 | 1,692 | 1,627 |
| llama.cpp v1.1.1 + MTP, Q5_K_M | 1,632 | 1,546 | 1,628 | 1,540 |
| **rdna3-moe-tuning, Q5_K_M** | **3,604** | **4,877** | **3,614** | **4,892** |
| rdna3-moe-tuning, IQ4_XS (for reference) | 4,001 | 5,164 | 4,014 | 5,320 |

- **Q5_K_M in this engine compared with llama.cpp + MTP:** 2.3-2.4x faster decode and 2.2-3.2x faster prompt processing.
- **Q5_K_M compared with IQ4_XS in this engine:** decode is about 80% of the speed, at 0.9% lower perplexity (below).
- Every request returned the three hidden codes in the prompt (retrieval 100%).
- MTP draft acceptance: 0.66-0.77 in this engine, 0.41-0.48 in llama.cpp.

## How the model is split

| | file | in VRAM | in system RAM |
|---|---|---|---|
| Model weights | 27.0 GB: experts 24.2 GB (Q5_K gate/up, Q6_K down), everything else 2.8 GB | | |
| n-gram (PLE) table | 15.4 GB | | all of it, in both engines |
| **llama.cpp** (`-ngl 99 --n-cpu-moe 8`, 40K context) | | the experts of 32 of 40 layers, plus everything else (95% of VRAM) | the experts of 8 layers, computed by the CPU |
| **this engine** (`qwen4q5-1gpu`, 128K context, int8 KV) | | **8,320 of 10,240 experts (17.8 GiB)**, plus everything else | 1,920 experts, read over PCIe on a miss |

- **llama.cpp's split:** `--n-cpu-moe 8` was the fastest setting with headroom. At 7 decode was the same; at 6 VRAM was 99% full
  and decode was 6% slower.
- **This engine's split:** a fixed split by layer doesn't fit how MoE routing works. The engine caches individual experts
  instead, chosen by how often they are used, so the ones a token needs are almost always on the card:
  - **The usage profile:** a routing trace of two short chats (one code, one prose; not the benchmark prompts) ranks all
    10,240 experts by use. The ranking is in [`rdna3/profiles/qwen4-q5km-usage.bin`](../../rdna3/profiles/qwen4-q5km-usage.bin).
  - **Hit rate:** with the profile, the decode cache hit rate is **99.6%**. Without it (experts loaded in layer order),
    the hit rate is 89.5% and decode is 113 / 109 English, 121 / 118 code: the profile is worth **+33-37%**.

## Quality: how much closer to the full model is Q5_K_M?

This uses the same teacher-forced test as [QUALITY.md](QUALITY.md): perplexity on 4,995 positions of real text (lower is
better), both quants in this engine.

| segment | IQ4_XS | Q5_K_M | change |
|---|---:|---:|---:|
| code | 1.954 | 1.976 | +1.1% |
| docs | 8.836 | 8.790 | -0.5% |
| English | 5.621 | 5.465 | **-2.8%** |
| other languages | 3.021 | 2.975 | -1.5% |
| agent transcript | 34.864 | 34.601 | -0.8% |
| **all** | **6.337** | **6.280** | **-0.9%** |

Q5_K_M is a little closer to the full model: clearest on English and other languages, level on code. Without the
113 GB BF16 model as a reference, perplexity is the measure used here.

## Reproduce

```sh
cd ~/work/rdna3/engine
# the files (42.4 GB) and the engine's form of them (~1 min)
M=../data/models/Qwen4-35B-A3B; HF=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q5_K_M
for i in 1 2; do curl -fL -C - -o $M/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-0000$i-of-00002.gguf $HF/Qwen4-35B-A3B-UD-Q5_K_M-0000$i-of-00002.gguf; done
PYTHONPATH=../llama.cpp-v1.1.1/gguf-py .venv/bin/python tools/qwen4_strata_gguf.py --src $M/UD-Q5_K_M --out $M/UD-Q5_K_M-strata
STRATA_GGUF_PY=$PWD/third_party/llama.cpp/gguf-py .venv/bin/python tools/iq_pack.py \
  --gguf $M/UD-Q5_K_M-strata/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --out ../data/packs/qwen4-35b-q5km --compat-bf16
# serve and measure this engine (config rdna3/configs/qwen4q5-1gpu.json)
SETUP=qwen4q5-1gpu ../strata-rdna3.sh serve
.venv/bin/python rdna3/xbench.py --url http://127.0.0.1:8080 --engine strata-rdna3 --model qwen4-35b-a3b --quant UD-Q5_K_M \
  --lengths 4096,32768 --repeats 5 --tokenizer ../data/packs/qwen4-35b-iq4xs/tokenizer
# llama.cpp (stop the engine first)
MODEL=$M/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf XARGS="--n-cpu-moe 8" rdna3/llamacpp-serve.sh mtp 18090
# the chart
.venv/bin/python rdna3/q5km_chart.py
```

A new usage profile for your own workload: record routing with a CLI run, then rank it.

```sh
CFG=rdna3/state/qwen4q5-1gpu-8080.json rdna3/q4quick.sh trace "" "--dump-routing ../bench/q5km/route-mine.bin"
.venv/bin/python rdna3/usage_profile.py ../bench/q5km/route-*.bin --out rdna3/profiles/qwen4-q5km-usage.bin
```
