# What one repeated matrix cost Nemotron Lightning

Rohit YM

In Nemotron Lightning’s Mamba layers, several heads use the same matrix. Halo copied it for each head, then applied a different decay to each copy. I wanted to see how much training time those copies were costing.

On eight H200s, stock Halo processed **5.002 rated completions per second per GPU**. With the copies removed it processed **5.513**. Across the node that works out to about **245 extra completions a minute** at the measured steady rates. This was offline GRPO training on responses that had already been generated and rated. [Organizer report](report.txt)

## Where the copies came from

Lightning uses 23 Mamba layers. Inside each 128-token chunk, one group matrix holds the content coefficients that several heads need. Each head combines those coefficients with its own causal decay. I wrote one Triton kernel to calculate those weights from the shared matrix in the forward pass and another for the backward pass. I kept the order of the stock FP32 scan and reductions. The option takes effect on supported CUDA inputs. The projections, packed-document boundaries and optimizer still run through Halo. [Kernel](../../halo/kernels/nemotron_chunk_scan.py) · [Integration](../../halo/models/families/nemotron_h.py) · [GPU regression test](../../tests/gpu/kernels/test_nemotron_mamba_mixer.py)

## What the full trainer did

I ran Halo’s offline GRPO benchmark with eight-way expert parallelism and eight examples per rank. The runner draws from 2,048 fixed UltraFeedback groups containing 8,192 rated completions. Prompts are capped at 512 tokens and completions at 6,144. My sample's median formatted prompt plus response was 460 tokens. Both versions used seed 42, one discarded warm-up and three interleaved runs of 100 optimizer updates. [Official result](result.json) · [Training records](reference-records.zip)

| Trained completions per second per GPU | First run | Second run | Third run |
| --- | ---: | ---: | ---: |
| Stock Halo | 5.002 | 4.999 | 5.009 |
| Fused scan | 5.512 | 5.523 | 5.513 |

The kit credited a **10.20% gain** against a 1% noise margin. The kit verified matching batches on every repeat. Its comparison of mean loss across the three launches found a difference of 0.00146 against a permitted band of 0.00337. In two independent cold launches with empty caches, stock took 5.48 minutes to finish and the candidate took 4.84. Those wall times include setup, while the table counts the steady training window. [Verdict](result.json) · [Cold replay](cold-replay.json)

## The gradient spike at update 82

Two runs with my kernels had a larger gradient norm at update 82 than any stock run. I reran the comparison for 120 updates at seed 137, in the order stock, patch, stock. On the same batches the three runs processed 4.990, 5.492 and 4.976 completions per second per GPU. At update 82 the gradient norms were 1.462, 1.509 and 1.355. The speed gain held at the new seed and the spike didn’t recur. [Fresh-seed records](stability/README.md)

I also sampled actual signed weight changes across 16 tensor shards per rank before and after the optimizer step. At update 82 the relative distance from the candidate to the first stock run was 1.035. The two stock runs differed by 1.018 on the same measure. Across 20 sampled updates, the two stock runs differed more at the median than either did from the candidate. Even at the same seed, the two stock runs moved the weights by different amounts. [Method and paired distances](stability/README.md)

In a separate 200-step supervised fine-tuning test, all three pairs exceeded my gradient-norm tolerance and produced different final adapters. The 10.20% gain applies to the offline GRPO training run. I haven’t measured downstream policy quality or generation speed. [Supervised stress test](sft-stress.json)

## Replay

Use the organizer's `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image on an eight-H200 node with scratch space for the pinned public model. Run this command from both stock `b33183caa566f75af85d7d9d71b53f28ac91bd47` and candidate `e61da052ffdee2c8f698fd8c9acf47a7d73e32b3`. [Manifest](../submission.yaml) · [Cold launch records](cold-records.zip)

```bash
HALO_NEMOTRON_FUSED_SCAN=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

## Platforms used

Hugging Face Jobs billed **$22.00** for the complete benchmark, **$8.00** for the cold replay and **$10.00** for the fresh-seed stability check. I used a local RTX 4090 for kernel development. The implementation builds on Halo, PyTorch, Triton and Mamba-2's state-space formulation. [Halo baseline](https://github.com/whitecircle/halo/tree/b33183caa566f75af85d7d9d71b53f28ac91bd47) · [NVIDIA model revision](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) · [UltraFeedback revision](https://huggingface.co/datasets/openbmb/UltraFeedback/tree/40b436560ca83a8dba36114c22ab3c66e43f6d5e) · [Mamba-2](https://arxiv.org/abs/2405.21060) · [PyTorch](https://github.com/pytorch/pytorch) · [Triton](https://github.com/triton-lang/triton)

Team lead: @ymrohit
