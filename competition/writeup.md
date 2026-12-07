# Can two 20B models share one weight bank?

White Circle Halo Competition | OpenAI GPT-OSS optimization | Team lead: @ymrohit

GPT-OSS and GPT-OSS-Safeguard are two different 20B models. We wanted the first to learn from the second. Stock Halo loaded both BF16 models onto an H200 and used **81.77 GiB**. Yet the student was only training attention adapters. Its entire base would stay frozen, and large parts of the Safeguard checkpoint had the same weights. We tried keeping those weights on the GPU once.

Peak allocation fell to **44.82 GiB**. All three paired runs ended with exactly the same student adapter as stock. The teacher can still answer a prompt it has never seen. The catch is time. Stock was faster on this hardware, and a simple cache beat our method when the training inputs were known in advance. [Primary results](shared_teacher/h200/results/summary.json) · [Cache comparison](shared_teacher/h200/cache-control/README.md)

## Two models can share a weight without sharing a prediction

The student reads its original BF16 weights throughout the run. The teacher borrows those tensors when their bytes agree. For weights that differ, we store a lossless patch and reconstruct the Safeguard layer as it runs. The teacher retains its own output head so Halo can compute the full-vocabulary distillation loss in chunks. Teacher and student run in turn. We checked both tokenizers and all source weights used by the replay. [Implementation and replay](shared_teacher/h200/README.md) · [Weight and gradient checks](shared_teacher/model-pair/halo/README.md)

Our first implementation read and decompressed the patch from disk on each forward pass. It saved memory, but managed only 144.4 tokens/s against 2,829.3 for stock. We stopped after one complete pair. We then kept the patch on the GPU for the rest of the experiment. [Disk pilot](shared_teacher/h200/results/result-6b14b1295f905d98005dba91.json)

## What we paid for the memory saving

We ran stock and candidate as fresh processes on the same H200, alternating their order. We fixed the data, seed 42, rank-four attention adapters, batch size one and 16 optimizer updates per process. The data came from 32 pinned UltraChat conversations. The recorded input batches, losses, gradient norms and distillation signals matched in all three pairs. The hashes covered all 192 trained adapter tensors. [Model and data revisions](shared_teacher/h200/README.md) · [Full comparison](shared_teacher/h200/results/summary.json)

| Median across three launches | Stock resident teacher | GPU patch |
| --- | ---: | ---: |
| Peak CUDA allocation | 81.77 GiB | 44.82 GiB |
| Steady tokens/s/GPU | 2,821.8 | 2,661.8 |
| Fresh 16-update process | 53.8 s | 137.8 s |

The paired median change in steady throughput was **5.32% slower**. The short process took **2.56 times as long**. Shared cold preparation took another 139.5 seconds before these launches. The benefit we can reproduce here is the memory saving. [Timings by run](shared_teacher/h200/results/result-6b14b40b5f905d98005dc4ae.json)

## Why not just cache the teacher?

For a fixed corpus, we would. We saved the final teacher hidden vectors for the 16 training inputs and applied the teacher's original output head to them. That took **43.89 GiB** of peak GPU allocation. Starting from already staged inputs, the cache took **65.67 seconds** to build and train. The live patch took **210.03 seconds**, including its one-time pack. Our actual cache replay first captured the inputs in a 54.96-second stock run, which brings its first-pass total to **120.63 seconds**. Both approaches produced the same final adapter. [Four-way control, input capture and construction costs](shared_teacher/h200/cache-control/README.md)

After the 16 training updates, we let the student choose one more token. Neither cache contained the resulting 30-token prefix. The warm patch-backed teacher produced the full set of **201,088 next-token logits in 67.4 ms**, byte for byte identical to the resident teacher's output. Stock took **48.5 ms** with both models loaded. A cold fallback that moved the student to CPU, loaded the teacher and then restored the student took **65.12 seconds**. That last figure is the cost of one cold swap. It says nothing about the latency of a well-provisioned serving system. [Per-method timings and output checksums](shared_teacher/h200/cache-control/evidence.json)

We tested one unseen prefix, and the 48 GiB cap on the patch run was a PyTorch allocator limit on a physical H200. A cheaper physical card, long online training runs and downstream model quality remain open tests. The current method requires a frozen student base and a related teacher. The student and teacher cannot use the shared layers concurrently.

## Reproduce

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200 with a large scratch volume. The public model downloads alone need about 84 GB of disk. Run these commands from the checkout root, once on stock `b33183caa566f75af85d7d9d71b53f28ac91bd47` and once on the entry. Give the stock checkout the same replay kit from the candidate. It chooses the training path from the current checkout and verifies the source hashes. [Manifest command](submission.yaml) · [Paired replay and full source audit](shared_teacher/h200/README.md)

```bash
export HALO_PAIR_KIT=/path/to/entry/competition/shared_teacher/h200/replay.pyz
export HALO_PAIR_SCRATCH=/scratch/halo-gptoss-device-patch
python "$HALO_PAIR_KIT" --check
python "$HALO_PAIR_KIT"
```

## Platforms used

Hugging Face Jobs billed 28 H200 minutes for the primary comparisons and disk pilot, and 15 more for the cache experiment and its setup attempt. The total was **$3.58**. A local RTX 4090 supported the earlier packed-weight prototype. We used Halo's trainer, Transformers, Unsloth's BF16 mirrors of OpenAI's checkpoints and the public UltraChat supervised training split. ZipLLM/BitX and DeltaZip previously explored parameter differences for storage and serving. Our measurement here covers live, lossless teacher reconstruction during adapter training. [Job summaries](shared_teacher/h200/results/summary.json) · [Supplemental billing](shared_teacher/h200/cache-control/evidence.json) · [Pinned sources](shared_teacher/h200/README.md) · [ZipLLM and BitX](https://www.usenix.org/system/files/nsdi26-wang-zirui.pdf) · [DeltaZip](https://arxiv.org/abs/2312.05215)
