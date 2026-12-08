# Quality checks (running record)

Teacher-forced comparisons on `data/quant_quality/v1` (5 segments x 999 positions: code, docs, English, other
languages, an agent transcript). Strata writes per-position log-probabilities with `tools/quant_quality.py run`
(`STRATA_LOGPOS`), llama.cpp with `rdna3/llama_logpos.cpp` over the same token ids; `tools/quant_quality.py compare`
scores them (top-1 = same most likely next token, KL over the reference's top 64, perplexity of the real text).

## 2026-12-05 - Qwen4-35B-A3B port (UD-IQ4_XS), Strata vs llama.cpp v1.1.1 on the same GGUF

| segment | positions | top-1 agreement | KL | PPL Strata | PPL llama.cpp |
|---|---:|---:|---:|---:|---:|
| code | 999 | 96.90% | 0.0091 | 1.961 | 1.945 |
| docs | 999 | 88.99% | 0.0266 | 8.853 | 9.026 |
| english | 999 | 89.49% | 0.0397 | 5.572 | 5.668 |
| multilingual | 999 | 96.80% | 0.0186 | 3.011 | 3.038 |
| agent | 999 | 89.69% | 0.1885 | 36.827 | 33.942 |
| **all** | **4995** | **92.37%** | **0.0565** | **6.399** | **6.342** |

Where llama.cpp puts >= 80% on its top token, the two agree at every position of code, docs, English and the other
languages (2,037 of 2,037); the agent transcript has 7 of 609 such positions that differ, 5 of them a jump to
`<|endoftext|>` mid-code - which llama.cpp itself does at another position (674, 83%), so both engines sit near the
same bifurcation there. Agreement by llama.cpp's own gap between its two most likely tokens: < 0.2: 54.2%,
0.2-0.5: 74.5%, 0.5-1: 93.9%, >= 1: 98.8%. For scale, upstream's Flash-Next vs llama.cpp (docs/UNSLOTH_Q4.md):
89-91% on real text, KL 0.035-0.061, perplexities within 3%.

Known difference: the pack rounds Qwen4's F32 router and its Q8_0 / Q5_K hyper-connection, SSM-gate and output-mix
weights to BF16 (`iq_pack.py --compat-bf16`, max |err| 0.0156); Flash-Next ships those in BF16, so it pays no such
rounding. A native F32 / Q8_0 read of them is the first quality follow-up.

## 2026-12-05 - Flash-Next is unchanged by the Qwen4 port

The engine built from branch `qwen4-35b` (`STRATA_GEOMETRY=FLASH_NEXT`, the default) against the binary before the port
(`rdna3-local`, 6cbc289f), production config `iq3-1gpu` with the local tunes:
- teacher-forced, all 4,995 positions: the STRATA_LOGPOS files are **byte-identical** (target log-probability and the
  top 64, every position);
- an 8,192-token prompt (the batched prompt path) and 64 greedy tokens: **identical output tokens**.

Re-checked after the Qwen4 kernel work (commit 771f02f9: batched routing, LFUSE for 256x8, fused top-k + plan, the shared
resident-plan body): Flash-Next's teacher-forced log-probabilities are still **byte-identical** to the pre-port binary
(4,995 positions), and the 8,192-token prompt gives the same 64 tokens.
