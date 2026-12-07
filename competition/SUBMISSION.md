# Faster offline reinforcement learning on Nemotron 3.5 Lightning

**NVIDIA optimization · `opt-nemotron` · `async-rl` (offline GRPO)**

Team lead: @ymrohit. The intended public-fork branch is `halo-nemotron-offline-grpo`. This local working entry uses `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` and the `nemotron-3.5-lightning-offline-grpo-ep8` reference row. Hugging Face Jobs provided compute.

## What changed

Lightning’s Mamba layers share state coefficients across groups of heads. Halo copies a group matrix once for every head before applying the causal decay. The opt-in Triton kernel computes those weights directly and preserves the order of the FP32 scan and its backward reductions. The model keeps its ordinary projections, adapter handling, packed-document boundaries and optimizer.

## Result

**5.00 → 5.51 trained completions/s/GPU**, a **10.20% throughput increase**. The complete row has one point, an eight-GPU H200 node at eight-way expert parallelism, batch eight per rank, a 512-token prompt cap and a 6,144-token completion cap. Stock and candidate trained 100 optimizer steps per launch, seed 42, with three interleaved measured repeats per side. The judge verified that batch digests and loss checks passed on every repeat. [Organizer report](nemotron-grpo/report.txt) · [Machine-readable result](nemotron-grpo/result.json)

At seed 137, a separate 120-update stability test measured **10.05% and 10.36% higher throughput** against two stock runs on the same batches. At update 82 the relative distance between sampled signed weight updates was 1.035 against first stock and 0.945 against second stock. The two stock runs differed by 1.018 on that measure. [Fresh-seed results, scope and replay](nemotron-grpo/stability/README.md)

## Reproduce

```bash
HALO_NEMOTRON_FUSED_SCAN=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

Run from the checkout root in the organizer’s Hopper image on eight H200s. The candidate’s cold run took 5 minutes rounded up. The baseline is `b33183caa566f75af85d7d9d71b53f28ac91bd47`. [Cold replay](nemotron-grpo/cold-replay.json)

## Scope and prior work

The result measures training on fixed rated UltraFeedback completions. The timed window covers offline optimizer updates. Online rollout generation and downstream task scores require separate measurements. A separate supervised stress test found divergent gradient norms and final adapters. The implementation builds on Halo, PyTorch, Triton and Mamba-2 state-space duality. [Checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) · [Dataset](https://huggingface.co/datasets/openbmb/UltraFeedback) · [Mamba-2](https://arxiv.org/abs/2405.21060) · [Triton](https://github.com/triton-lang/triton)

[Technical writeup with platform details](nemotron-grpo/writeup.md)

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
