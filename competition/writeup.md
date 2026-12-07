# Why we’re submitting Muse Spark and keeping the Glimmer result

Team lead: @ymrohit

We took one patch, two of Meta’s tokenizers and the same 100,000 documents. The Spark timings were consistent. On Glimmer, the variation between launches was bigger than the improvement we saw.

On Muse Spark Open, Halo went from 4.22 million to 6.48 million tokens a second, a **53.30% gain**. From process start to exit, the median fell from 39.8 to 31.1 seconds. All eight launches, including warm-ups, produced the same 100,954,325 token IDs. On Muse Glimmer, the raw throughput difference was even bigger, 83.2%, but the noise margin was 85.1%. Under the same scoring rule, Glimmer earned **zero**. [Spark result](evidence/spark/result.json) · [Glimmer result](evidence/glimmer/result.json) · [Launch digests](evidence/all-launch-digests.json)

## What we changed

Halo took each piece of raw text through the Python tokenizer wrapper, built its attention mask as a Python list and read the dataset again to drop empty outputs. We send the existing Rust tokenizer up to 64 documents per call and write the IDs and masks directly into Arrow columns. Document boundaries still matter. An empty document still has to go to the same place in the output, and a custom tokenizer still gets to apply its own rules. Halo takes its existing path when the faster one can’t preserve that behavior.

This is the same batching approach we tested on Mistral, Qwen and Gemma. Spark and Glimmer each use their own pinned tokenizer. Both official comparisons used 16 pinned CPUs, one warm-up and three interleaved cold launches per side. The gain we’re entering is for preparing raw text with Spark’s tokenizer. We did not time training an 816B model. [Spark tokenizer](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B/tree/49cade7b0c6ed297f0434229ac67eea5f9ae1220) · [Glimmer tokenizer](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7)

## What happened on shorter text?

We took 1,047 paragraphs from Halo’s technical docs and ran three backends on one CPU. Our version took 0.926 seconds at the median, stock Hugging Face took 0.977 seconds, and stock Gigatoken took 1.689 seconds. All three produced identical IDs and masks in the same order. With that small a gap between our version and stock Hugging Face, we’d use the FineWeb measurement only for workloads like the one it covers. Each worker also needs room for its largest batch. [Paragraph-level check and replay](diagnostics/README.md) · [Full timings](evidence/off-workload.json)

## Reproduce it

From this branch in the official Halo Blackwell 1.3.0 image, give the benchmark a fresh scratch directory on a host with at least 16 usable CPUs. The official row pins both versions to the same FineWeb-Edu sample. These two commands run the comparison and print the kit’s result.

```sh
python scripts/benchmarks/reference/compare.py run muse-spark-open-tokenization-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775 --repeats 3 --root /tmp/halo-meta-reference
python scripts/benchmarks/reference/compare.py report /tmp/halo-meta-reference/results/muse-spark-open-tokenization-cpu16
```

The second model’s row is `muse-glimmer-30b-tokenization-cpu16`. The judge’s single-launch command is in the [submission summary](SUBMISSION.md).

## Platforms used

Hugging Face Jobs hosted both reference rows in one RTX PRO 6000 job. The job ran for 693 seconds. Its 16 CPUs did the tokenization. Hugging Face Hub supplied FineWeb-Edu and the two tokenizers. We used Halo’s existing preprocessing, Hugging Face Datasets and Tokenizers, PyArrow and NumPy. [Host receipt](evidence/hardware.json) · [Pinned FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)
