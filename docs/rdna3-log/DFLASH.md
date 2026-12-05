# DFlash2 for Qwen4-35B-A3B: will a better drafter pay off on one RX 7900 XTX? (2026-12-05)

DFlash2 is a 5-layer drafter that proposes 7 tokens in one pass. It reads five hidden states of the main model
(the attention hyper-connection mix of layers 20, 24, 28, 32 and 36). Weights: `Integral-Inference/Qwen4-35B-A3B-NVFP4`,
folder `dflash2/` (Apache-2.0, 790 MB BF16), kept in `data/models/Qwen4-35B-A3B/dflash2/`. The reference
implementation read for this study is satellitedown/qwengine (CUDA, RTX 5090, Apache-2.0).

This is step 1: measure before building. Nothing in the engine changed.

## Method

1. `rdna3/dflash/prompts.py`: the prompts. That is the xbench 4K prompts (English guide and Python module, 2 repeats each)
   and the 8 short chat tasks of `rdna3/xconc.py`. Qwen4's chat template is used, with thinking off.
2. `rdna3/dflash/taps.cpp` (llama.cpp v1.1.1, the same UD-IQ4_XS file) does two passes per prompt:
   - It makes a 512-token greedy answer.
   - It runs prompt + answer through the model again in one teacher-forced pass, and keeps the five taps at every
     position.
3. `rdna3/dflash/sim.py` runs the drafter in numpy FP32 over each answer:
   - The drafter is written line by line from qwengine's kernels: the dynamic 2-tap convolutions, sliding-window
     attention over the context, the target's own embedding and lm_head, the top-16 and the candidate-selector walk.
   - The replay goes round by round. A round starts at a frontier and drafts k tokens. Its yield is the matching prefix
     plus the target's own next token.
4. Cost of a round, measured with `rdna3/q4quick.sh` and MTP drafting:
   - `--spec 3` (5-row windows): 11.1 ms a round, of which drafting is 1.2 ms.
   - `--spec 7 --spec-min-p 0` (8-row windows): 18.0 ms a round, of which drafting is 3.15 ms.
   - So verify is 9.9 ms at 5 rows and 14.8 ms at 8 rows, about 1.6 ms for each extra row.
   - The DFlash2 drafting cost is an estimate (~1.2 ms, the same as the MTP head now). It has not been measured.

## Result

Tokens per round (DFlash2 with the candidate selector; all prompts in a group summed):

| | 3 drafts | 5 drafts | 7 drafts | MTP head now (`--spec 3`) |
|---|---|---|---|---|
| code, 4K xbench | 3.04 | 3.63 | 4.05 | 2.47 (short code prompt) |
| code, short chats | 3.21 | 4.03 | 4.47 | |
| English, 4K xbench | 2.30 | 2.43 | 2.50 | 2.15 (short prose prompt) |
| English, short chats | 2.31 | 2.51 | 2.57 | |

Without the selector (plain top-1 per slot), 7 drafts give 2.43 English and 4.13 code. The selector is worth ~5%.

Projected decode in tok/s: tokens per round / (verify + 1.2 ms). Three drafts are costed as today's 5-row window, so
this is conservative. Today's measured decode on the same quick prompts is 223 tok/s for code and 195 for prose.

| | 3 drafts | 5 drafts | 7 drafts |
|---|---|---|---|
| code, 4K xbench | 274 | **285** | 253 |
| code, short chats | 289 | **317** | 279 |
| English, 4K xbench | **207** | 191 | 156 |
| English, short chats | **208** | 197 | 161 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/dflash-acceptance-dark.png">
  <img src="img/dflash-acceptance-light.png" alt="DFlash2 tokens per round and projected tok/s at 3, 5 and 7 drafts against the MTP head">
</picture>

## What it means

- **Code: +25-40%**, ~275-315 tok/s, against 211-223 now. This is the gain that makes 300 reachable for coding work.
- **English: ~+5%**, ~205 tok/s. The drafter guesses prose barely better than the MTP head does.
- **The window size has to adapt.** Always drafting 7 loses on prose, because each extra window row costs ~1.6 ms on this
  card. qwengine has the same problem and chooses the length per round with a cost model. A rule from the drafter's
  own confidence (as `--spec-min-p` does for MTP) should capture most of both columns.
- **Cheaper window rows multiply the gain.** At 1.6 ms a row, every row cut from the verify window (fewer distinct
  experts, expert dedup across rows) is worth more with DFlash2 than with MTP.

## Caveats

- The answers are llama.cpp's greedy output, not this engine's. The two agree on the top token at 92.4% of teacher-forced
  positions (QUALITY.md), so acceptance should be close but not identical.
- The replica runs in FP32 and the real kernels would run in BF16 or Q8. That is a small effect on argmax matches.
- The drafter cost (~1.2 ms) is an estimate:
  - weights ~0.28 GB at Q8_0, and ~60 kernels a round;
  - the existing 65K-token draft head (105 MB) can replace the full 248K lm_head, as qwengine does with 32K.
- 12 answers of 512 tokens each. The spread between prompts is large: code chats range from 3.65 to 5.33 tokens a round
  at 7 drafts.

## Reproduce

```sh
cd ~/work/rdna3/engine
.venv/bin/python rdna3/dflash/prompts.py --out ../bench/dflash/prompts.json
L=$(realpath ../llama.cpp-v1.1.1); g++ -O2 -std=c++17 -Wno-deprecated-declarations rdna3/dflash/taps.cpp -I$L/include \
  -I$L/ggml/include -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o rdna3/dflash/taps
../strata-rdna3.sh stop     # needs the GPU, ~2 min
rdna3/dflash/taps ../data/models/Qwen4-35B-A3B/UD-IQ4_XS/<shard 1>.gguf ../bench/dflash/prompts.json ../bench/dflash/taps 512
PYTHONPATH=../llama.cpp-v1.1.1/gguf-py .venv/bin/python rdna3/dflash/sim.py --taps ../bench/dflash/taps \
  --dflash ../data/models/Qwen4-35B-A3B/dflash2 --gguf <shard 1> --out docs/rdna3-log/dflash-acceptance.json   # ~25 min CPU
.venv/bin/python rdna3/dflash/plot.py
```
