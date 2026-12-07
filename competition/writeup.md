# Our Qwen patch scored zero, then gained 45.85% on the repeat

Team lead: @ymrohit

We wanted to know how much of Qwen’s data preparation time Halo was spending calling Hugging Face’s tokenizer once per document. We changed that call and ran the official 100,000-document test. The first comparison of the submitted patch used three cold launches per version and gave a 28.81% raw throughput increase. The kit put the noise at 76.11% and awarded zero. [First comparison](evidence/first/result.json)

Before trying again, we wrote down a limit. We’d do one fresh run with six launches per side, keep every launch, and report a speed gain only if the noise stayed at or below 10% and the gain cleared it. We kept the code, tokenizer, dataset and benchmark fixed. On the fresh host the code processed **5.66 million tokens/s** versus **3.88 million** for stock. Halo credited **45.85%**, with a 2.86% noise margin. Median process start to exit fell from 42.25 to 33.60 seconds. All fourteen launches in that job produced the same 103,997,880 token IDs. [Decision made before the repeat](evidence/repeat-protocol.md) · [Six-repeat result](evidence/repeat/result.json) · [Output checks](evidence/all-launch-digests.json)

## Where the time went

Hugging Face Datasets gives Halo batches of documents. Halo still called the tokenizer on one document at a time and made a second pass over the dataset to remove empty outputs. We let the existing Rust tokenizer accept up to 64 compatible documents at once. Halo writes the IDs and attention masks together as Arrow columns. Custom hooks, formatted data and pre-existing output columns still go through the stock path.

We also measured this batching approach in the Mistral, Meta and Gemma entries. For the Hugging Face track, the change is in how Halo uses Datasets and Tokenizers, and the result belongs to the pinned Qwen3-4B tokenizer. Each map worker must have enough memory for its largest batch. [Qwen tokenizer revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

## How far does the result travel?

We ran Qwen’s full packed-preparation benchmark too. It scored zero. The raw gain of 33.50% sat inside the 77.14% noise margin. On a smaller corpus of 1,047 technical paragraphs, stock and our code produced the same IDs and masks in 1.141 and 1.082 seconds respectively, measured on one CPU. We’d claim a gain for the official raw-text tokenizer job. Faster packed preparation or faster Qwen training still needs its own evidence. [Packed comparison](evidence/packed/result.json) · [Short-text timing and replay](diagnostics/README.md)

## Reproduce it

Use the official Halo Blackwell 1.3.0 image on an RTX PRO 6000 host with 16 usable CPUs. From the candidate checkout, run the two commands below with a fresh scratch directory. The organizer’s kit prepares the pinned data, runs both versions and applies its noise rule.

```sh
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775 --repeats 6 --root /tmp/halo-qwen-reference
python scripts/benchmarks/reference/compare.py report /tmp/halo-qwen-reference/results/qwen3-4b-tokenization-cpu16
```

## Platforms used

We used two Hugging Face Jobs workers with one RTX PRO 6000 each. The first job included the initial tokenizer comparison and the packed workload and ran for 1,302 seconds in total. The repeat ran for 610 seconds. Both tokenizer rows run on the host CPUs. The Hub supplied the pinned Qwen tokenizer and FineWeb-Edu. The patch uses Halo, Hugging Face Datasets and Tokenizers, PyArrow and NumPy. [Hardware and job timings](evidence/hardware.json) · [FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)
