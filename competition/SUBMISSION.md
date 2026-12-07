# Getting Mistral to its first training step sooner

`opt-mistral` · Tokenization · `mistralai/Mistral-Small-4-119B-2603`
Team lead: @ymrohit · Public fork branch: `halo-mistral-tokenization`

Before a training run takes a step, Halo has to turn the input documents into tokens. We found it was calling the tokenizer once per document, building masks as Python lists and reading the results again to remove empty rows. We batched the calls and built the token and mask columns together. The same batching idea runs in our Qwen, Gemma and Meta entries. For Mistral we added a limit on the number of characters in a batch so long documents use less memory.

On the official `mistral-small-4-tokenization-cpu16` workload, throughput rose from **4.77 million to 7.45 million tokens/s** on an RTX PRO 6000 host with 16 pinned CPUs. On a second host with an H200 the gain was **52.88%**. Both comparisons used three timed launches per side. The tokens matched stock on every launch. [RTX PRO 6000 result](writeup/evidence/tokenization.json) · [H200 result](writeup/evidence/h200-tokenization.json)

Did that buy us any training time? On a smaller pretrained Ministral 3B model, we timed 100,000 raw documents through one optimizer update. The median fell from **59.32 to 52.96 seconds** across three pairs. All six launches agreed on prepared data, loss and the updated adapter matrix we sampled. We measured the first step only. [Training measurements](writeup/evidence/training-start.json) · [Full writeup and sources](writeup/index.html)

## Reproduce the tokenizer result

From each clean checkout in the official Blackwell 1.3.0 image, use a fresh scratch root and Hub cache. Allow two minutes for the cold command. [Cold replay](writeup/evidence/judge-replay.json)

```sh
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
