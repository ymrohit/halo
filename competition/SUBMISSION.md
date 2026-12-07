# One change, two results for Meta’s tokenizers

`opt-meta` · Tokenization · `unsloth/Muse-Spark-Open-816B-A42B`
Team lead: @ymrohit · Public fork branch: `halo-meta-tokenization`

I ran the same Halo patch on Meta’s Muse Spark Open and Muse Glimmer. **Spark processed 53.30% more tokens per second.** On Glimmer, the raw gain fell inside the benchmark’s noise margin. Spark processed 100,000 documents at 6.48 million tokens/s, up from 4.22 million. Every launch produced the same 100,954,325 IDs. [Spark report](evidence/spark/result.json) · [Glimmer report](evidence/glimmer/result.json)

Halo used to call the tokenizer on each document and read the dataset again to drop empty rows. For compatible raw text, I send up to 64 documents per call and build the Arrow token and mask columns as I go. I also tested this approach on Mistral, Qwen and Gemma. The timings here cover raw-text preparation on CPU. [Full writeup and sources](writeup.md)

## Reproduce Spark

Use the official Blackwell 1.3.0 image on an RTX PRO 6000 host with 16 available CPUs. Run the command from each clean checkout with its own fresh scratch root and Hub cache. Allow two minutes per cold invocation. [Hardware and timing](evidence/hardware.json)

```sh
python scripts/benchmarks/reference/compare.py measure muse-spark-open-tokenization-cpu16
```

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
