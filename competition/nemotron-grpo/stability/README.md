# Nemotron offline GRPO stability at seed 137

The fused Mamba scan trained **5.492 completions/s/GPU**, versus **4.990** on the first stock run and **4.976** on the second. That gives **10.05%** and **10.36%** higher throughput on these instrumented runs. All three arms trained the same batches for 120 updates on the same eight H200s. The official speed result uses three pairs at seed 42 and the unmodified reference kit. [Official result](../result.json) · [Fresh-seed records](records.json.gz) · [Pinned sources, hardware and billing](receipt.json)

## What happened at the suspect updates

At seed 42, two of the three candidate runs recorded larger gradient norms at update 82 than any of the stock runs. At seed 137 the candidate’s norm was **1.509**, the first stock run’s was **1.462**, and the second stock run’s was **1.355**. All runs used maximum gradient norm 1.0. At other updates the candidate’s norm reached **2.75×** the first stock run’s and **3.56×** the second stock run’s. A stock run itself reached **2.51×** the other stock run’s value. [Seed-42 recorder data](../reference-records.zip) · [Seed-137 recorder data](records.json.gz)

We also recorded what the optimizer changed after clipping. On each rank, we sampled 2,048 elements from each of 16 named tensor shards immediately before and after the optimizer step. We divided the Euclidean distance between the two signed update vectors by the norm of the reference arm’s signed update. A distance of zero means identical sampled updates. Positive or negative changes at each coordinate retain their sign. The median covers 20 preselected updates, including 75–86. The sample includes rank-local shards and can include replicated parameters.

| Reference arm → comparison arm | Relative distance at step 81 | At step 82 | At step 120 | Median across 20 sampled updates | Median absolute loss difference across 120 updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| First stock → candidate | 0.843 | 1.035 | 1.076 | 0.917 | 0.00101 |
| First stock → second stock | 0.878 | 1.018 | 1.272 | 0.947 | 0.00179 |
| Second stock → candidate | 0.810 | 0.945 | 1.005 | 0.830 | 0.00124 |

At step 82, the candidate-to-first-stock distance of 1.035 slightly exceeded the stock-to-stock distance of 1.018. Both candidate comparisons had a smaller median distance across the 20 sampled updates than the two stock runs had with each other. Identical batches still produced different update trajectories even across the stock runs. This one-seed check probes recurrence on offline GRPO. The separate supervised test found divergent gradients, final adapters and router states. Downstream task quality remains unmeasured. [Separate supervised test](../sft-stress.json)

## Inspect or replay

The CPU check recalculates the rates, loss differences, gradient ratios, cosine similarities and signed-update distances from all three records. The source check reconstructs both detached Git revisions from a full clone of the entry and verifies the four harness files against their recorded hashes.

```bash
python competition/nemotron-grpo/stability/check.py
python competition/nemotron-grpo/stability/replay.py --check-sources
```

For a GPU replay, use the organizer’s Hopper 1.3.0 image on a single eight-H200 NVLink node. The harness downloads the pinned public checkpoint and data, runs first stock, candidate and a second stock when time remains, and saves the per-rank measurements. Its default worker deadline is 1,025 seconds. Supply a longer `--seconds` value if local setup requires more time. The hosted run cost **$10.00** for 15 billed eight-H200 minutes.

```bash
python competition/nemotron-grpo/stability/replay.py --output ./seed137-records.json.gz
python competition/nemotron-grpo/stability/check.py --records ./seed137-records.json.gz
```
