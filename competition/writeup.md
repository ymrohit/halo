# Why unpack 30 GiB of weights the optimizer never touches?

Rohit YM

I wanted to train the attention adapters in Inkling-2-Mini. Its frozen experts already ship in NVFP4 and MXFP8, but on one GPU Halo unpacked them all into BF16 and kept them there. I left the experts packed and decoded each projection when the model needed it.

Peak GPU allocation on the short run fell from **51.06 to 20.23 GiB**. I then filled every input to 1,024 attended tokens and ran 200 updates. Peak allocation fell from **53.63 to 22.66 GiB**. All 240 trained tensors matched stock byte for byte in each of the three pairs. [Short benchmark](inkling_memory/tile128-finalist.json) · [Long-run data and recorder traces](inkling_memory/scale/README.md)

## Why the tile width mattered

Once the weights were packed, the down projections were the slow part. Mini's 24 down projections are 1,152 columns wide. The fused decoder used 256-column tiles. That width divides the 2,304-column gate and up projections exactly. It does not divide 1,152, so the old dispatcher fell back to eager unpacking for the down projections. I added a 128-column path that covers each down projection exactly. Both paths follow the stock loader's scaling and rounding order. [Packed decoder](../halo/kernels/lowp/dequant_triton.py)

I isolated that change on an H200 by running both packed implementations with the same training workload. Across two pairs, warm throughput went from **51.61 to 156.94 attended tokens/s**. Those are two packed paths. The comparison with ordinary stock Halo is below. On a physical RTX 4090 I also decoded four full-width rows from each of the 24 down projections. All 110,592 sampled BF16 values matched the stock converter. That check exercised the decoder only. [Tile comparison](inkling_memory/ab-result.json) · [4090 decoder check](inkling_memory/ada-release-result.json)

## What happened in training

The short benchmark uses 16 optimizer updates, batch one and a 256-token cap. I started a fresh trainer for each of three stock/packed pairs on one H200. The processes shared a download cache, and stock went first in two pairs. Peak memory includes model loading and training. [Individual runs](inkling_memory/tile128-finalist.json)

| Median across three launches per version | Stock | Packed |
| --- | ---: | ---: |
| Peak CUDA allocation | 51.06 GiB | 20.23 GiB |
| Warm attended tokens/s | 169.15 | 185.00 |
| Elapsed time per process | 68.07 s | 51.46 s |

The first pair was almost tied on warm throughput, with stock at 189.63 and packed at 189.43 tokens/s. All six launches had matching batches, losses, gradient norms and update counts. [Halo recorder results](inkling_memory/tile128-finalist.json)

Each long run processed 204,800 attended tokens in 200 updates at the same fixed seed. Inputs, losses and final adapter weights matched in all three pairs. Peak allocation fell **57.74%**. Decoding during training cost some speed. Warm throughput fell **3.05%** at the paired median. The complete process still finished **1.51% sooner**. Reserved memory peaked at **23.14 GiB** on the H200. I haven’t trained this recipe on a physical 24 GiB card. [Long-run measurements and replay](inkling_memory/scale/README.md)

## Reproduce

Use one H200 with `public.ecr.aws/whitecircle/halo:hopper-1.3.0`. My short benchmark uses the first 96 public GSM8K worked examples, seed 42, and Halo's single-GPU attention LoRA recipe. Copy the linked command file to a shared path and run it once from the stock checkout (`2e91de0e`) and once from the candidate checkout (`196b4072`). It sets `HALO_FROZEN_QUANTIZED_EXPERTS=1` for both. Stock ignores the option. [Command](inkling_memory/judge_command.txt) · [Manifest](submission.yaml)

```bash
bash /path/to/entry/competition/inkling_memory/judge_command.txt
```

For the full 1,024-token comparison, run the following from the patched checkout. Use a new output directory. The replay checks both revisions, runs the six training processes and saves a compact record of each. [Long-run protocol and data](inkling_memory/scale/README.md)

```bash
python competition/inkling_memory/scale/replay.py --output /scratch/inkling-scale-results
```

## Platforms used

Hugging Face Jobs provided the H200s. The short final comparison and the tile-only test were each billed for seven minutes, about $0.58 per job. The 200-update series, including its setup attempt, cost $2.50. I used a local RTX 4090 for the decoder check. I used the released Thinking Machines checkpoint, Halo's attention LoRA trainer and the public GSM8K training split. [Short-run receipts](inkling_memory/tile128-finalist.json) · [Long-run receipts](inkling_memory/scale/billing.json) · [Halo baseline](https://github.com/whitecircle/halo/tree/2e91de0e3aab1387d608845ecc3ec119c7924775) · [Inkling-2-Mini revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) · [GSM8K revision](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)

Team lead: @ymrohit
