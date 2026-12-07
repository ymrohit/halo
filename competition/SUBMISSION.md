# Preparing 103 million Gemma tokens in Halo

`opt-gemma` · Tokenization · `google/gemma-4-26B-A4B-it`
Team lead: @ymrohit · Public fork branch: `halo-gemma-tokenization`

Gemma’s first run showed a 41.12% raw speedup and earned zero. The organizer measured timing noise at 79.88%. We kept that run and fixed one follow-up on a fresh host, with six interleaved cold launches per side. The second run processed **4.91 million tokens/s**, up from **3.58 million**. It earned **37.20%** with a 3.24% noise margin. Across both jobs, every launch turned the same 100,000 documents into exactly the same 103,527,061 token IDs. [First result](evidence/first/result.json) · [Follow-up result](evidence/repeat/result.json) · [Decision before the repeat](evidence/protocol.md)

We changed how Halo feeds raw documents to the existing Rust tokenizer. It takes up to 64 at once, and Halo builds Arrow token and mask columns in the same pass. This is the batching technique we also tested on Mistral, Qwen and Meta. The timing here covers CPU tokenization before training. [Full writeup and sources](writeup.md)

## Reproduce the measurement

Run this command in each clean checkout with a fresh scratch root and Hub cache on an RTX PRO 6000 host with 16 usable CPUs. We used the official Blackwell 1.3.0 image. Allow two minutes per cold invocation.

```sh
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
