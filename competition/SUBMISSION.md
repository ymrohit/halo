# Qwen3-4B raw-text tokenization in Halo

**Track** `opt-hf` · **Category** tokenization · **Team lead: @ymrohit**

**Model** `Qwen/Qwen3-4B-Instruct-2507` · **Designated public fork branch** `halo-hf-qwen-tokenization` · **Best-use tracks** none

Halo called the Hugging Face tokenizer separately for each raw-text document and used a second dataset pass to filter rejected rows. The change encodes compatible documents in batches of up to 64 and emits token IDs and Arrow attention masks in the same pass. Custom tokenizers, formatted datasets and existing output columns retain their original behavior. The team used this implementation across sponsor families.

## Results

The official `qwen3-4b-tokenization-cpu16` repeat raised throughput from **3,882,155.4 to 5,662,252.7 text tokens/s**, a **45.85% gain** with a 2.86% noise margin. Each version processed the same 100,000 FineWeb-Edu documents with 16 pinned CPUs in six cold measured launches and one discarded warm-up. Every launch produced the same 103,997,880 token IDs. Median process launch-to-exit fell from 42.25 to 33.60 seconds. [Complete six-repeat result](evidence/repeat/result.json) · [All launch checks](evidence/all-launch-digests.json)

The first three-repeat job measured a 28.81% raw increase at 76.11% noise and earned **zero credited gain**. Before launching a second job, the team recorded a local 10% maximum noise margin and required a gain beyond that margin. Both jobs used the same commits, model, sample, library versions and judging code. A separate three-repeat packed-preparation row gained 33.50% raw at 77.14% noise, also earning zero. On 1,047 shorter technical-document paragraphs, candidate and stock medians were 1.082s and 1.141s, with identical IDs and masks. No Qwen training-time improvement has been established. The largest batch of up to 64 documents must fit in memory. [First measurement](evidence/first/result.json) · [Repeat decision](evidence/repeat-protocol.md) · [Packed preparation](evidence/packed/result.json) · [Technical-document check](diagnostics/README.md)

## Reproduction and platforms used

Hugging Face Jobs ran both official comparisons as separate jobs on RTX PRO 6000 hardware in the Blackwell 1.3.0 image. The measured operation ran on CPU. Allow two minutes for one cold command, including preparing the sample and tokenizer files. Use a separate empty scratch root and Hub cache on each checkout. To reproduce the complete reported comparison, use the kit’s `run` command with `--repeats 6` and the manifest's `base_commit`. [Host and timing evidence](evidence/hardware.json)

```sh
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

The change uses Halo, Hugging Face Tokenizers and Datasets, PyArrow and NumPy. [Pinned Qwen tokenizer](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) · [Pinned FineWeb-Edu data](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

## Acknowledgment

Rules read and accepted by: @ymrohit, 2026-12-03.
