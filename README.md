# rdna3-moe-tuning

**Run big open models fast on one AMD RX 7900 XTX.** One command to set a model up, one to serve it.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/readme-models-dark.png">
  <img src="docs/rdna3-log/img/readme-models-light.png" alt="Writing speed in tokens per second, English and code, 4K prompt: Qwen4-35B 229 and 263, NemoChonk 95B 153 and 160, Flash-Next 125B 138 and 158, DeepSeek 1214 29 and 29">
</picture>

## Pick a model

| model | file | good for | English / code, tok/s | at temperature 1 | smartness | download |
|---|---|---|---|---|---|---|
| **Qwen4-35B** | UD-Q4_K_M | speed, everyday chat and tools, pictures | **229 / 263** | 220 / 268 | 24.7 | 35 GB |
| **NemoChonk-Nano-95B** | GSQ-RCO IQ3_S | harder coding and reasoning | **153 / 160** | 143 / 153 | 35.6 | 41 GB |
| Qwen3.8-Flash-Next 125B | GSQ-RCO IQ3_S | the first model here, older engine | 138 / 158 | not measured | 28.2 | 82 GB |
| DeepSeek-V4.1-Flash-1214 | GSQ-RCO IQ1_S | the smartest, but slow | 29 / 29 | 30 / 29 | 40.6 | 214 GB |

<sub>Speeds: 4K prompt, 256 tokens written, greedy unless it says temperature 1, core at most 2,300 MHz, 294 W cap. Qwen4 measured
2026-12-22, NemoChonk 12-26, DeepSeek 12-23, Flash-Next 12-05 on an earlier GPU tune. Smartness: Artificial Analysis index of the full
models as listed by Mistral; the smaller files used here can score a little lower.</sub>

## Quick start

You need an RX 7900 XTX, Linux with ROCm 7.2, and llama.cpp's `gguf-py` for Qwen4 ([setup notes](docs/rdna3-log/DETAILS.md#setup-notes)).

```sh
mkdir -p ~/work/rdna3 && cd ~/work/rdna3
git clone https://github.com/toreanjoel/rdna3-moe-tuning engine
cp -r engine/rdna3/launcher/* .
```

| model | set up once | start |
|---|---|---|
| **Qwen4-35B** | `./strata-rdna3.sh setup` | `./strata-rdna3.sh serve` |
| **NemoChonk** | `./strata-rdna3.sh nemochonk setup` | `./strata-rdna3.sh nemochonk serve` |
| Flash-Next | `./strata-rdna3.sh flashnext install` | `./strata-rdna3.sh flashnext serve` |
| DeepSeek 1214 | `./strata-rdna3.sh deepseek setup` | `./strata-rdna3.sh deepseek serve` |

Every model answers at `http://127.0.0.1:8080/v1` (OpenAI and Anthropic compatible). One runs at a time: starting one stops the other.
`./strata-rdna3.sh stop` stops it, `status` shows what is running.

Qwen4 also comes as IQ4_XS (34 GB, 218 / 278 tok/s on the [earlier engine](docs/rdna3-log/DETAILS.md#the-earlier-engine-branch-main-pre-upstream)):
`./strata-rdna3.sh iq4xs setup`.

## Faster than the usual way

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/readme-speed-dark.png">
  <img src="docs/rdna3-log/img/readme-speed-light.png" alt="Writing code with a 4K prompt, this repo against the usual engine: Qwen4-35B 263 against 113 in llama.cpp, NemoChonk 160 against 121 in Strata 0.2.44">
</picture>

<sub>Every bar was measured on the same RX 7900 XTX. Writing code, 4K prompt, greedy. Qwen4 against llama.cpp with MTP drafting (IQ4_XS file, 12-05); NemoChonk against Strata 0.2.44's
ready-made build with the same file.</sub>

## More

| | |
|---|---|
| [Details](docs/rdna3-log/DETAILS.md) | every model's speeds, settings, how it works, the test PC |
| [Log](docs/rdna3-log/LOG.md) | everything tried, including what did not help |
| [All results](docs/rdna3-log/TABLE.md) | every benchmark run |
| [Quality checks](docs/rdna3-log/QUALITY.md) | answers compared with llama.cpp |

## Credits

Qwen4 runs on **[Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3)** by nicejunjie: please star it, and report engine
issues there. It is built on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors, whose engines also run NemoChonk
and DeepSeek here. NemoChonk's fast prompt reading is the work of [Makdok](https://github.com/Makdok/strata-c2-lite/tree/rx7900xtx). The repo also uses parts of [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). This repo adds the one-command setup,
faster kernels for this card, the GPU tune and the measured log.

Models by the Qwen team, Mistral and DeepSeek; quantized files by Unsloth and ISTA-DASLab; drafters by RadixArk, dari-ai and Strata.
[MIT License](LICENSE); some parts and every model have their own licenses.
