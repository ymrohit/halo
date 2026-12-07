# Train 245 more rated completions per minute on Nemotron Lightning

Team lead: @ymrohit

On one node with eight H200 GPUs, a change to Halo’s state-space layers let the full Nemotron 3.5 Lightning 30B-A3B model train on **5.513 rated completions per second per GPU**, up from **5.002** with stock Halo. At those steady rates, that is **245 additional completions per minute** on the same hardware. Offline reinforcement learning uses responses another model has already generated and a rater has already scored. The speedup comes from updating the policy on those responses. [Reference report](report.txt)

## How it works

Lightning has 23 Mamba layers. Inside a 128-token chunk, multiple heads share the same matrix of content coefficients. Stock Halo repeats that matrix for each head, then applies a different decay to each copy. Our two Triton kernels read from the shared matrix, compute each head’s decayed weights and propagate gradients in reverse through the chunk. They retain the stock FP32 accumulation order for these operations. Halo uses the new path when the feature switch is enabled and the input matches the supported CUDA configuration. The remainder of the trainer runs its ordinary code. [Kernel](../../halo/kernels/nemotron_chunk_scan.py) · [Model integration](../../halo/models/families/nemotron_h.py) · [GPU regression test](../../tests/gpu/kernels/test_nemotron_mamba_mixer.py)

## The comparison

Both versions trained the same eight-rank, full-fine-tuning workload with seed 42. Halo’s public reference fixes 2,048 UltraFeedback groups containing 8,192 rated completions. The completion cap was 6,144 tokens. The median prompt plus response was 460 tokens with the tokenizer and formatting used in our data profile. Each version received a warm-up and three interleaved 100-step launches.

| Timed completion rate per GPU | Repeat 1 | Repeat 2 | Repeat 3 | Median |
| --- | ---: | ---: | ---: | ---: |
| Stock Halo | 5.002 | 4.999 | 5.009 | 5.002 |
| Fused scan | 5.512 | 5.523 | 5.513 | 5.513 |

The unmodified reference kit passed its entire offline GRPO row, including finite loss, matching training batches, first-step loss and mean loss. The measured noise margin was 1%. Mean loss was −0.158153 for stock and −0.159613 for the kernel. The absolute difference of 0.00146 was inside the reference band of 0.00337. Peak allocation per GPU fell from 44.11 to 43.81 GiB. [Machine-readable verdict](result.json) · [Training records](reference-records.zip)

These measurements cover training throughput. They leave open how the trained model would score on downstream tasks or how fast it would generate online rollouts. In a separate three-repeat, 200-step supervised fine-tuning test the candidate exceeded our gradient-norm tolerance in all three pairs. At step three of one repeat the norm reached 2.431, versus 0.482–0.483 across stock runs. The trained adapters and router states also differed. [Separate SFT stress test](sft-stress.json)

## Fresh-seed stability check

At seed 137, all three 120-update runs saw the same batches. The candidate trained 5.492 completions/s/GPU against 4.990 and 4.976 for the two stock runs. At update 82, the candidate’s gradient norm was 1.509, versus 1.462 and 1.355 for stock. The sampled signed-update distances at that step were 1.035 against first stock and 0.945 against second stock, compared with 1.018 between the stock runs. Across 20 sampled updates the corresponding medians were 0.917, 0.830 and 0.947. The earlier supervised result and the absence of downstream task scoring still limit the claim. [All three runs, direct comparisons and replay](stability/README.md)

## Replay

Use the public organizer image `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on a single eight-H200 node with scratch space for the public checkpoint. Run this command from the root of the stock or candidate checkout.

```bash
HALO_NEMOTRON_FUSED_SCAN=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

In separate clean checkouts and empty model, data and compiler caches, the complete command took **5.48 minutes for stock and 4.84 minutes for the candidate**. Both printed the same final batch digest across eight ranks and 100 updates. The full reference comparison used base `b33183caa566f75af85d7d9d71b53f28ac91bd47` and candidate `e61da052ffdee2c8f698fd8c9acf47a7d73e32b3`. The entry branch adds regression coverage, documentation and these records. [Cold timings and checksums](cold-replay.json) · [Original final stdout and recordings](cold-records.zip)

## Platforms used

Hugging Face Jobs hosted the tests on H200s so each paired comparison could run on the same node. The complete reference comparison cost $22.00. The independent cold replay cost $8.00 and the 120-update stability test cost $10.00. A local RTX 4090 supported kernel development. The kernel builds on the Mamba-2 state-space formulation, PyTorch and Triton. The dataset and model revisions below match the pinned reference. [Halo at the measured baseline](https://github.com/whitecircle/halo/tree/b33183caa566f75af85d7d9d71b53f28ac91bd47) · [NVIDIA checkpoint](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) · [UltraFeedback](https://huggingface.co/datasets/openbmb/UltraFeedback/tree/40b436560ca83a8dba36114c22ab3c66e43f6d5e) · [Mamba-2](https://arxiv.org/abs/2405.21060) · [PyTorch](https://github.com/pytorch/pytorch) · [Triton](https://github.com/triton-lang/triton)
