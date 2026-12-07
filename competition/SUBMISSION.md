# Batched Gemma 4 raw-text tokenization for Halo

**Track** `opt-gemma` · **Model** `google/gemma-4-26B-A4B-it` · **Category** `tokenization` · **Reference row** `gemma4-26b-a4b-tokenization-cpu16` · **Branch** `halo-gemma-tokenization` · **Team lead** @ymrohit · **Best-use tracks** none

On compatible raw text, Halo encodes 64 documents at a time using the native Rust tokenizer and builds typed Arrow token columns. Both measurements use the official 16-CPU Gemma reference row on the full pinned FineWeb-Edu sample. The implementation skips the Python tokenizer wrapper only when it recognizes its standard hooks. Custom tokenizers, formatted datasets and completion-only examples use Halo’s existing implementation.

## Measurements

| Official run | Interleaved cold repeats per side | Stock text-tokens/s | Candidate text-tokens/s | Noise margin | Credited gain |
|---|---:|---:|---:|---:|---:|
| First | 3 | 2,155,882.8 | 3,042,365.8 | 79.88% | 0.00% |
| Fresh follow-up | 6 | 3,579,402.8 | 4,910,846.8 | 3.24% | **37.20%** |

On the follow-up, median whole-process time fell from 46.0 s to 37.9 s. The follow-up used a new worker after the initial result was known. Its protocol and six repeats were fixed before launch. All 22 processes, including four discarded warm-ups, tokenized 100,000 documents into the same 103,527,061 token IDs. [First comparison](evidence/first/result.json) · [Follow-up comparison](evidence/repeat/result.json) · [Decision protocol](evidence/protocol.md)

## Reproduction and platforms used

Hugging Face Jobs hosted two independent RTX PRO 6000 Blackwell workers. Each comparison pinned the data preparation processes to 16 CPUs. Run this judge command on each clean checkout using the official Blackwell 1.3.0 image and a fresh scratch directory. Budget 2 minutes per invocation. [Hardware and versions](evidence/hardware.json)

```sh
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

To reproduce the published head-to-head comparison from this branch, run `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 --repeats 6 --base 2e91de0e3aab1387d608845ecc3ec119c7924775`. From `competition/evidence`, `python verify_output.py first/result.json first/launches.json repeat/result.json repeat/launches.json` checks the source revisions, dataset, output token digest and all official checks across both jobs.

## Scope and dependencies

Applies to compatible raw-text Hugging Face tokenizers. The CPU tokenization row measures no GPU training or inference, packing throughput, or output quality. A batch of up to 64 documents must fit in memory per map worker. The patch uses Halo, Hugging Face Tokenizers and Datasets, Apache Arrow and NumPy. [Pinned Gemma tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
