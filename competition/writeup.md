# The same 103,527,061 Gemma token IDs, eight seconds sooner

Rohit YM

I timed Gemma’s tokenizer on 100,000 FineWeb-Edu documents. Batching looked 41.12% faster on my first comparison of this patch, but the noise margin was 79.88%. I planned one more test on a fresh host with the same code and data, this time with six interleaved cold launches per version. [First comparison](evidence/first/result.json) · [Follow-up protocol](evidence/protocol.md)

Stock processed 3.58 million tokens a second. My patch processed 4.91 million, a **37.20% throughput gain** with a 3.24% noise margin. The full process took 37.90 seconds at the median, down from 46.05. I compared the outputs across both jobs. All 22 launches, including warm-ups, returned the same 103,527,061 token IDs in the same order. [Fresh comparison](evidence/repeat/result.json) · [First-job outputs](evidence/first/launches.json) · [Fresh-job outputs](evidence/repeat/launches.json)

## Why batching helped

Halo already handed its data preparation code groups of documents. Inside each group it sent the tokenizer one document at a time, made attention masks as Python lists and went back over the output to drop rejected rows. I send the existing Rust tokenizer up to 64 documents together and build the IDs and masks in Arrow during the same pass. Halo keeps its usual path for custom tokenizer behavior, formatted datasets and completion-only examples.

I used the same batching approach on Meta, Qwen and Mistral. This run timed the Gemma 4 26B A4B tokenizer on CPU. Each worker needs memory for up to 64 documents at once. [Pinned Gemma tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [FineWeb-Edu revision](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

## Check the token IDs and timings

With Python installed, you can check both archived comparisons before doing any compute. From the repository root, run the following.

```sh
(cd competition/evidence && python verify_output.py first/result.json first/launches.json repeat/result.json repeat/launches.json)
```

For a fresh head-to-head comparison, use the official Blackwell 1.3.0 image on an RTX PRO 6000 host with 16 available CPUs and empty benchmark scratch. From the candidate checkout, run the following.

```sh
python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-tokenization-cpu16 --base 2e91de0e3aab1387d608845ecc3ec119c7924775 --repeats 6 --root /tmp/halo-gemma-reference
python scripts/benchmarks/reference/compare.py report /tmp/halo-gemma-reference/results/gemma4-26b-a4b-tokenization-cpu16
```

## Platforms used

Hugging Face Jobs hosted both runs on separate RTX PRO 6000 machines. Sixteen pinned CPUs did the tokenization. The first job ran for 964 seconds, and the follow-up ran for 643 seconds and cost $0.50. I used the official Halo kit, Hugging Face Datasets and Tokenizers, PyArrow and NumPy. [Hardware, versions and follow-up charge](evidence/hardware.json)

Team lead: @ymrohit
