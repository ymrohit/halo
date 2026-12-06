# One-GPU Inkling-2-Mini training with packed experts

**Track** `opt-inkling`, custom memory benchmark (`other`), one H200. **Team lead** @ymrohit. **Branch** `halo-inkling-mini-fused-down`. **Best-use tracks** none.

Stock Halo runs single-GPU attention LoRA by expanding the released expert matrices to BF16. Setting `HALO_FROZEN_QUANTIZED_EXPERTS=1` keeps the original NVFP4 and MXFP8 banks compressed and decodes one projection at a time. A 128-column tile handles all 24 down projections of width 1,152. The existing 256-column tile handles the 24 gate/up projections of width 2,304. The scale and rounding order follows the stock loader. [Official base](https://github.com/whitecircle/halo/tree/2e91de0e3aab1387d608845ecc3ec119c7924775) · [Pinned model release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)

## Results

The organizer’s recorder measured **51.06 → 20.23 GiB peak allocation (60.38% less)**. Median warm throughput was **169.15 → 185.00 attended tokens/s (9.37% higher)**. All six launches used the same H200, data and command. The first pair was fractionally slower with packed experts. Each pair matched on every batch digest, loss, gradient norm and optimizer-step record. [Organizer-recorder results](inkling_memory/tile128-finalist.json)

The complete 16-update command finished sooner in each pair. Median elapsed time fell from **68.07 to 51.46 seconds (24.40%)**, including process startup and data preparation. Each process started fresh on the same worker with a shared download cache. Stock ran first in pairs one and three. [Individual launch times](inkling_memory/tile128-finalist.json)

| Pair | Stock peak GiB | Packed peak GiB | Stock tokens/s | Packed tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 51.055 | 20.226 | 189.63 | 189.43 |
| 2 | 51.059 | 20.226 | 160.10 | 184.00 |
| 3 | 51.055 | 20.226 | 169.15 | 185.00 |

On a separate H200, changing the tile raised median warm throughput from 51.61 to 156.94 tokens/s in two pairs. Each of the four processes updated all 240 trainable adapter tensors and reproduced the historical BF16 run’s final adapter checksum. [Packed-path comparison](inkling_memory/ab-result.json)

A separate RTX 4090 decoder check sampled four full-width rows from each of the 24 down projections. All 110,592 BF16 weights matched the pinned stock converter bit for bit. [Physical CUDA cross-check](inkling_memory/ada-release-result.json)

At 1,024 attended tokens per update and 200 updates, three additional pairs reduced peak allocation from **53.63 to 22.66 GiB (57.74% less)**. Every paired loss, gradient norm, optimizer-step record and final adapter digest matched. Median paired warm throughput changed **-3.05%** and complete process time changed **-1.51%**. These repeat runs use one fixed seed and a shared download cache. [Long-run measurements, six recorder traces and replay](inkling_memory/scale/README.md)

## Reproduction and limits

From a clean checkout, run the manifest command verbatim on stock `2e91de0e` and candidate `196b4072` in `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. It selects the first 96 public GSM8K training examples, seed 42, maximum length 256, batch one and 16 optimizer updates. Hugging Face Jobs supplied the H200s. Peak memory counts CUDA allocations during model load and training. The two measured lengths use batch one and attention adapters. [Literal command](inkling_memory/judge_command.txt) · [Manifest](submission.yaml) · [Pinned GSM8K data](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
