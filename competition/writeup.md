# Getting Qwen3-4B past 5 million tokens a second on CPU

Rohit YM

Halo was calling Qwen’s tokenizer once for every document. I batched those calls and timed 100,000 documents. My first comparison of this patch looked 28.81% faster, but with three cold launches per version the noise margin was 76.11%. That run couldn’t tell me how much time I’d saved. [First comparison](evidence/first/result.json)

I repeated the test on a fresh host with the same code, tokenizer and documents. Before the run I set six measured launches per version and a 10% ceiling on timing noise. Stock processed **3.88 million tokens/s**. Batching reached **5.66 million**, a **45.85% gain** at a 2.86% noise margin. Median time from process start to exit fell from 42.25 to 33.60 seconds. All fourteen launches, including warm-ups, returned the same 103,997,880 token IDs. [Decision made before the repeat](evidence/repeat-protocol.md) · [Six-repeat result](evidence/repeat/result.json) · [Output checks](evidence/all-launch-digests.json)

## Where the time went

Hugging Face Datasets gives Halo batches of documents. Halo still called the tokenizer on one document at a time and made a second pass over the dataset to remove empty outputs. I let the existing Rust tokenizer accept up to 64 compatible documents at once. Halo writes the IDs and attention masks together as Arrow columns. Custom hooks, formatted data and pre-existing output columns still go through the stock path.

I used the same batching technique for Mistral, Meta and Gemma. Here I measured the pinned Qwen3-4B tokenizer on CPU. Each worker needs enough memory for its largest batch. [Qwen tokenizer revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)

## Does it help with packing or short documents?

Packing the examples into training sequences changed the result. Throughput rose 33.50%, inside the 77.14% noise margin. I also timed 1,047 technical paragraphs on one CPU. Stock took 1.141 seconds and the patch took 1.082. Both produced identical IDs and masks. The gain I could reproduce was on the 100,000-document raw-text job. [Packed comparison](evidence/packed/result.json) · [Short-text timing and replay](diagnostics/README.md)

## Reproduce it

Use the official Halo Blackwell 1.3.0 image on an RTX PRO 6000 host with 16 usable CPUs. From the candidate checkout, run the two commands below with a fresh scratch directory. The organizer’s kit prepares the pinned data, runs both versions and applies its noise rule.

```sh
python scripts/benchmarks/reference/compare.py run qwen3-4b-tokenization-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775 --repeats 6 --root /tmp/halo-qwen-reference
python scripts/benchmarks/reference/compare.py report /tmp/halo-qwen-reference/results/qwen3-4b-tokenization-cpu16
```

## Platforms used

I used two Hugging Face Jobs workers with one RTX PRO 6000 each. The first job included the initial tokenizer comparison and the packed workload and ran for 1,302 seconds in total. The repeat ran for 610 seconds. Both tokenizer rows run on the host CPUs. The Hub supplied the pinned Qwen tokenizer and FineWeb-Edu. The patch uses Halo, Hugging Face Datasets and Tokenizers, PyArrow and NumPy. [Hardware and job timings](evidence/hardware.json) · [FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

Team lead: @ymrohit
