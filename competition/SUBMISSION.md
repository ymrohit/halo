# One change, two results for Meta’s tokenizers

`opt-meta` · Tokenization · `unsloth/Muse-Spark-Open-816B-A42B`
Team lead: @ymrohit · Public fork branch: `halo-meta-tokenization`

We ran the same Halo patch on Meta’s Muse Spark Open and Muse Glimmer. **Spark earned a 53.30% throughput gain. Glimmer earned zero.** Spark processed 100,000 documents at 6.48 million tokens/s, up from 4.22 million. Every launch produced the same 100,954,325 IDs. Glimmer’s timings varied enough that its raw gain fell inside the organizer’s noise margin. [Spark report](evidence/spark/result.json) · [Glimmer report](evidence/glimmer/result.json)

Halo used to call the tokenizer on each document and read the dataset again to drop empty rows. For compatible raw text, we send up to 64 documents per call and build the Arrow token and mask columns as we go. We use this same batching technique in our other tokenizer entries. Here we measured CPU preparation with the published model tokenizers. [Full writeup and sources](writeup.md)

## Reproduce Spark

Use the official Blackwell 1.3.0 image on an RTX PRO 6000 host with 16 available CPUs. Run the command from each clean checkout with its own fresh scratch root and Hub cache. Allow two minutes per cold invocation. [Hardware and timing](evidence/hardware.json)

```sh
python scripts/benchmarks/reference/compare.py measure muse-spark-open-tokenization-cpu16
```

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
