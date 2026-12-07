# How much time can Halo save tokenizing Qwen’s input?

`opt-hf` · Tokenization · `Qwen/Qwen3-4B-Instruct-2507`
Team lead: @ymrohit · Public fork branch: `halo-hf-qwen-tokenization`

My first comparison of this Qwen patch was too noisy to establish a speedup. For the repeat I fixed six launches per version and a 10% limit on timing noise. With the same patch and documents on a fresh host, throughput rose from **3.88 million to 5.66 million tokens/s**. The kit credited **45.85%**. The whole process took 33.60 seconds at the median, down from 42.25. Each launch of the repeat produced the same 103,997,880 IDs. [First run](evidence/first/result.json) · [Repeat decision](evidence/repeat-protocol.md) · [Six-repeat result](evidence/repeat/result.json)

The change sits between Hugging Face Datasets and Tokenizers in Halo. I batch compatible raw documents, use the existing Rust tokenizer and write token IDs and attention masks together. I also timed Qwen’s complete packed preparation workload. On that workload the raw gain fell inside the noise margin. [Packed result](evidence/packed/result.json) · [Full writeup and sources](writeup.md)

## Reproduce the measurement

Use the official Blackwell 1.3.0 image on an RTX PRO 6000 host with 16 usable CPUs. Give each clean checkout a fresh scratch root and Hub cache. Allow two minutes per cold invocation.

```sh
python scripts/benchmarks/reference/compare.py measure qwen3-4b-tokenization-cpu16
```

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
