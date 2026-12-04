# Batched raw-text tokenization for Mistral Small 4

## Track

- Track and category: `opt-mistral`, tokenization
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Reference row: `mistral-small-4-tokenization-cpu16`
- Best-use tracks: none
- Team lead: @ymrohit
- Intended branch of the public fork: `halo-mistral-tokenization`

## What changed and why

Halo used to encode raw documents individually, construct attention masks as Python lists and reread the output to find rejected rows. Eligible raw-text datasets now use batched Rust encoding and build the Arrow token and mask arrays in one pass. Large batches are split at document boundaries to limit memory. Dataset formats, existing output columns and customized tokenizers keep their original behavior through the stock path.

## Result

On one RTX 6000 PRO machine with 16 pinned CPUs, stock Halo processed **4,769,011.1 text-tokens/s** and the candidate processed **7,451,840.3 text-tokens/s**. The whole sample was the row’s only point. The kit measured three cold launches per side after one discarded warm-up per side. Preparation is deterministic. All input, batch-digest, cold-launch and whole-launch checks passed. In the separate packing benchmark, throughput increased from 4,322.3 to 6,598.0 input rows/s. [Tokenizer evidence](writeup/evidence/tokenization.json) · [Packing evidence](writeup/evidence/packed-preparation.json)

The same official tokenizer comparison on a second host (H200, 16 pinned CPUs) gained 52.88%, with all output checks passing. [H200 replication](writeup/evidence/h200-tokenization.json)

A separate H200 test timed raw documents through one optimizer update on pretrained Ministral 3B. Median elapsed time fell from 59.32 s to 52.96 s across three alternating pairs. All six runs matched on prepared data, step-one loss and the observed adapter matrix after its update. [Measurements](writeup/evidence/training-start.json) · [Training replay](mistral/training_start/README.md)

## How to reproduce

Run this on an RTX PRO 6000 in the official Blackwell 1.3.0 image from each clean checkout with its own empty scratch root and Hub cache. Allow **2 minutes per invocation**. Four measured invocations, including downloads, took 74.34 s and 71.55 s on stock, and 60.36 s and 60.99 s on the candidate. [Cold replay](writeup/evidence/judge-replay.json)

```sh
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

## What it builds on

White Circle Halo, Mistral Small 4, FineWeb-Edu, Hugging Face Tokenizers and Datasets, NumPy, and Apache Arrow. Source links and the full reproduction procedure are in the [writeup](writeup/index.html).

## Limits

The measured gain is for raw-text preparation. Specialized dataset or tokenizer behavior can select the stock implementation, and the longest document must fit in memory.

## Acknowledgment

- Rules read and accepted by: @ymrohit, 2026-12-03
