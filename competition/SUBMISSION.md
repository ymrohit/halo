# Batched raw-text preparation for Muse Spark Open

**Track** `opt-meta` · **Category** tokenization · **Team lead: @ymrohit**

**Model** `unsloth/Muse-Spark-Open-816B-A42B` · **Designated public fork branch** `halo-meta-tokenization` · **Best-use tracks** none

Halo’s raw-text bake called the tokenizer separately for each document and made a second pass to remove rejected examples. The change sends up to 64 compatible documents to the Hugging Face Rust tokenizer together and constructs Arrow token and attention-mask columns in the same pass. Existing typed output columns, custom formats and unsupported tokenizer behavior preserve their original processing path. The same preprocessing work was also measured for other sponsors.

## Result

On the official `muse-spark-open-tokenization-cpu16` row, throughput rose from **4,224,038.4 to 6,475,491.8 text tokens/s**. The credited gain was **53.30%**, with a 1.56% noise margin. All eight launches produced the same 100,954,325 token IDs over 100,000 pinned FineWeb-Edu documents. Each side used 16 pinned CPU workers, one discarded warm-up and three cold measured repetitions. Median time from process launch to exit fell from 39.8 to 31.1 seconds. [Original judge report](evidence/spark/result.json) · [Output checks](evidence/all-launch-digests.json)

Muse Glimmer, measured on the same revision, yielded the same token stream. Its 83.2% raw gain fell within an 85.1% noise margin, earning zero speed credit. On 1,047 separate technical-documentation excerpts, Spark produced the same token IDs and masks as stock HF and stock Gigatoken. Single-core median tokenization times were 0.926s, 0.977s and 1.689s respectively. The broader timing claim is limited to the official Spark workload. The largest 64-document batch must fit in memory. Meta training time was not measured. [Glimmer report](evidence/glimmer/result.json) · [Documentation workload and replay](diagnostics/README.md)

## Reproduction and platforms used

Hugging Face Jobs ran the original comparison in the official Blackwell 1.3.0 image, on one RTX PRO 6000 host. From each clean checkout, use a fresh reference scratch root and Hub cache, and allow two minutes for the following command. [Hardware and timings](evidence/hardware.json) · [Clean CPU replay](evidence/local-replay.json)

```sh
python scripts/benchmarks/reference/compare.py measure muse-spark-open-tokenization-cpu16
```

The change builds on Halo, Hugging Face Tokenizers and Datasets, PyArrow and NumPy. The manifest lists all sources. [Pinned Muse tokenizer](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B/tree/49cade7b0c6ed297f0434229ac67eea5f9ae1220) · [Pinned FineWeb-Edu source](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

## Acknowledgment

Rules read and accepted by: @ymrohit, 2026-12-03.
