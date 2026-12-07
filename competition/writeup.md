# The same 103,527,061 Gemma token IDs, eight seconds sooner

Team lead: @ymrohit

Our first Gemma comparison with the submitted patch showed a 41.12% raw gain. Timings jumped around enough to put the noise margin at 79.88%, and the official score was zero. We kept that result and wrote down one follow-up before launching it. Same code and documents, fresh host, six interleaved cold launches of each version. [First comparison](evidence/first/result.json) · [Follow-up protocol](evidence/protocol.md)

This time, stock Halo produced 3.58 million tokens/s and our version produced 4.91 million. The kit credited a **37.20% throughput gain** at a 3.24% noise margin. Counting the entire process, the median went from 46.05 to 37.90 seconds. We checked the output against the first job too. All 22 launches, including the warm-ups, took the same 100,000 FineWeb-Edu documents and produced exactly the same 103,527,061 token IDs. [Fresh comparison](evidence/repeat/result.json) · [First-job outputs](evidence/first/launches.json) · [Fresh-job outputs](evidence/repeat/launches.json)

## Why batching helped

Halo already handed its data preparation code groups of documents. Inside each group it sent the tokenizer one document at a time, made attention masks as Python lists and went back over the output to drop rejected rows. We send the existing Rust tokenizer up to 64 documents together and build the IDs and masks in Arrow during the same pass. Halo keeps its usual path for custom tokenizer behavior, formatted datasets and completion-only examples.

This is the same batching technique we used for the Meta, Qwen and Mistral experiments. The comparison here measures the Gemma 4 26B A4B tokenizer on CPU. An inference request or a GPU training step would have a different clock. Each worker also needs room for up to 64 documents at a time. [Pinned Gemma tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [FineWeb-Edu revision](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

## Check our numbers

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

Hugging Face Jobs hosted both runs on separate RTX PRO 6000 machines. Sixteen pinned CPUs did the tokenization. The first job ran for 964 seconds, and the follow-up ran for 643 seconds and cost $0.50. We used the official Halo kit, Hugging Face Datasets and Tokenizers, PyArrow and NumPy. [Hardware, versions and follow-up charge](evidence/hardware.json)
