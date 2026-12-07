# Training Nemotron Lightning on 10.2% more rated completions per second

White Circle Halo Competition | NVIDIA optimization (`opt-nemotron`, offline GRPO)

Team lead: @ymrohit | Public submission branch: `halo-nemotron-offline-grpo`

I found Halo copying a matrix once per head inside the Mamba scan of `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. Several heads already shared the underlying coefficients. I wrote two Triton kernels so each head can apply its own decay directly to those shared values. The backward pass keeps the stock order of FP32 reductions. [Kernel and integration](nemotron-grpo/writeup.md#where-the-copies-came-from)

On the organizer's complete offline GRPO benchmark, stock Halo trained **5.00 rated completions per second per GPU**. My kernel trained **5.51**, a **10.20% gain**. Both versions used the same batches from UltraFeedback, the same seed and the same eight H200s. Batches matched on every repeat. The mean-loss comparison across the three launches passed. These are updates on previously generated responses. [Organizer report](nemotron-grpo/report.txt) · [Pinned checkpoint and data](nemotron-grpo/writeup.md#platforms-used)

Two candidate runs had unusually large gradient norms at one update. I reran the offline task with a fresh seed and two stock controls. The speed gain held, and that spike did not recur. A separate supervised fine-tuning stress test did produce different final adapters. The speed gain applies to offline GRPO training. [Three-way check](nemotron-grpo/stability/README.md) · [Supervised stress test](nemotron-grpo/sft-stress.json)

## Reproduce

Run this from each checkout on one eight-H200 node in the organizer's Hopper 1.3.0 image. Stock ignores the feature switch. Hugging Face Jobs hosted the comparisons. [Manifest](submission.yaml) · [Full writeup, timings and prior work](nemotron-grpo/writeup.md)

```bash
HALO_NEMOTRON_FUSED_SCAN=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
