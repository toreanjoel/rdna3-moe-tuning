# rdna3-moe-tuning

**Run Qwen4-35B at over 200 tokens a second on one AMD RX 7900 XTX.** One command to set up, one to serve.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/readme-speed-dark.png">
  <img src="docs/rdna3-log/img/readme-speed-light.png" alt="Qwen4-35B writing speed in tokens per second, this repo against llama.cpp: English 229 against 97 (4K prompt) and 214 against 90 (32K), code 263 against 113 (4K) and 287 against 99 (32K)">
</picture>

- **At temperature 1:** 217-220 tokens a second for English, 237-268 for code
- **Reads prompts** at about 6,000 tokens a second
- **128K context** by default, 256K with `CTX=262144`
- **Reads pictures:** about 5 seconds for a full screenshot
- **Works with your tools:** OpenAI and Anthropic compatible API

## Quick start

You need an RX 7900 XTX, Linux with ROCm 7.2, and llama.cpp's `gguf-py` ([setup notes](docs/rdna3-log/DETAILS.md#setup-notes)).

```sh
mkdir -p ~/work/rdna3 && cd ~/work/rdna3
git clone https://github.com/toreanjoel/rdna3-moe-tuning engine
cp -r engine/rdna3/launcher/* .
./strata-rdna3.sh setup            # once: ~35 GB download
./strata-rdna3.sh serve            # http://127.0.0.1:8080/v1
```

`./strata-rdna3.sh stop` stops it, `status` shows what is running.

## Models

One model runs at a time. Qwen4-35B is the default; the others are optional downloads.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rdna3-log/img/readme-models-dark.png">
  <img src="docs/rdna3-log/img/readme-models-light.png" alt="Tokens per second writing code with a 4K prompt: Qwen4-35B 263, Flash-Next 125B 158, DeepSeek 1214 29">
</picture>

| model | download | English / code, tok/s | get it |
|---|---|---|---|
| **Qwen4-35B** Q4_K_M | 35 GB | **229 / 263** | `./strata-rdna3.sh setup` |
| Qwen4-35B IQ4_XS | 34 GB | 218 / 278 | `./strata-rdna3.sh iq4xs setup` |
| Qwen3.8-Flash-Next 125B | 82 GB | 138 / 158 | `./strata-rdna3.sh flashnext install` |
| DeepSeek-V4.1-Flash-1214 | 214 GB | 29 / 29 | `./strata-rdna3.sh deepseek setup` |

Then start it with `serve` in place of `setup` or `install`. IQ4_XS and Flash-Next run on the
[earlier engine](docs/rdna3-log/DETAILS.md#the-earlier-engine-branch-main-pre-upstream).

<sub>Greedy, 4K prompt, 256 tokens written, core at most 2,300 MHz, 294 W cap. Qwen4 Q4_K_M measured 2026-12-22, DeepSeek 12-23,
the others and llama.cpp (with MTP drafting, on Qwen4 IQ4_XS) 12-05 on an earlier GPU tune.</sub>

## More

| | |
|---|---|
| [Details](docs/rdna3-log/DETAILS.md) | all speeds, settings, how it works, the test PC |
| [Log](docs/rdna3-log/LOG.md) | everything tried, including what did not help |
| [All results](docs/rdna3-log/TABLE.md) | every benchmark run |
| [Quality checks](docs/rdna3-log/QUALITY.md) | answers compared with llama.cpp |

## Credits

The engine is **[Strata-rdna3](https://github.com/nicejunjie/Strata-rdna3)** by nicejunjie: please star it, and report engine
issues there. It is built on [Strata](https://github.com/Niko1221/Strata) by Niko1221 and contributors, and uses parts of
[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp). This repo adds the one-command setup, the GPU tune and the measured log.

Models by the Qwen team and DeepSeek; quantized files by Unsloth and ISTA-DASLab; drafters by RadixArk and dari-ai.
[MIT License](LICENSE); some parts and every model have their own licenses.
