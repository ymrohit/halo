# How I got Muse Spark to tokenize 6.48 million tokens a second

Rohit YM

I ran 100,000 documents through Muse Spark Open and Muse Glimmer. Same Halo patch, same documents, same 16 CPUs. Spark finished the whole job in 31.1 seconds, down from 39.8. Glimmer was harder to pin down.

Spark went from 4.22 million to 6.48 million tokens a second, a **53.30% gain**. All eight launches, including warm-ups, produced the same 100,954,325 token IDs. Glimmer looked even faster on the raw numbers, up 83.2%. Its timings varied by more than that. The noise margin was 85.1%, so I couldn’t establish a speedup on Glimmer. [Spark result](evidence/spark/result.json) · [Glimmer result](evidence/glimmer/result.json) · [Launch digests](evidence/all-launch-digests.json)

## Batching the calls

Halo called the tokenizer from Python for every document, built attention masks as Python lists, then read the dataset again to drop empty outputs. I sent up to 64 documents at a time to the same Rust tokenizer and wrote the IDs and masks directly into Arrow. I kept document order and empty-output handling intact. Inputs with custom tokenizer behavior still use the original path.

I also used this batching approach on Mistral, Qwen and Gemma. Spark and Glimmer each used their own pinned tokenizer, one warm-up per version and three interleaved cold launches per version. The clock measured raw-text preparation on CPU. [Spark tokenizer](https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B/tree/49cade7b0c6ed297f0434229ac67eea5f9ae1220) · [Glimmer tokenizer](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7)

## What happened on shorter text?

I also tried 1,047 paragraphs from Halo’s technical docs on one CPU. My version took 0.926 seconds at the median, stock Hugging Face took 0.977 and stock Gigatoken took 1.689. All three returned the same IDs and masks in the same order. On short paragraphs, batching saved about five hundredths of a second against stock Hugging Face. Each worker still needs memory for its largest batch. [Paragraph-level check and replay](diagnostics/README.md) · [Full timings](evidence/off-workload.json)

## Reproduce it

From this branch in the official Halo Blackwell 1.3.0 image, give the benchmark a fresh scratch directory on a host with at least 16 usable CPUs. The official row pins both versions to the same FineWeb-Edu sample. These two commands run the comparison and print the kit’s result.

```sh
python scripts/benchmarks/reference/compare.py run muse-spark-open-tokenization-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775 --repeats 3 --root /tmp/halo-meta-reference
python scripts/benchmarks/reference/compare.py report /tmp/halo-meta-reference/results/muse-spark-open-tokenization-cpu16
```

To test Glimmer, use the row `muse-glimmer-30b-tokenization-cpu16`. The [single-launch command](SUBMISSION.md) runs one version at a time.

## Platforms used

Hugging Face Jobs hosted both reference rows in one RTX PRO 6000 job. The job ran for 693 seconds. Its 16 CPUs did the tokenization. Hugging Face Hub supplied FineWeb-Edu and the two tokenizers. I used Halo’s existing preprocessing, Hugging Face Datasets and Tokenizers, PyArrow and NumPy. [Host receipt](evidence/hardware.json) · [Pinned FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

Team lead: @ymrohit
