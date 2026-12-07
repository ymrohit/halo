# Can GPT-OSS learn from a second 20B model on the same GPU?

Rohit YM

I wanted GPT-OSS to learn from GPT-OSS-Safeguard. Stock Halo put both 20B models on an H200 in BF16 and used **81.77 GiB**. I was only training attention adapters, so the student’s base weights stayed frozen. A lot of those weights were identical to the teacher’s. Why load them twice?

Keeping one copy of the shared weights cut peak GPU allocation to **44.82 GiB**. In all three paired runs, the student finished with exactly the same adapter as stock. The tradeoff was speed. Stock finished sooner, and caching the teacher was faster still when I knew the training inputs in advance. [Primary results](shared_teacher/h200/results/summary.json) · [Cache comparison](shared_teacher/h200/cache-control/README.md)

## Two models can share a weight without sharing a prediction

The student reads its original BF16 weights throughout the run. The teacher borrows those tensors when their bytes agree. For weights that differ, I store a lossless patch and reconstruct the Safeguard layer as it runs. The teacher retains its own output head so Halo can compute the full-vocabulary distillation loss in chunks. Teacher and student run in turn. I checked both tokenizers and all source weights used by the replay. [Implementation and replay](shared_teacher/h200/README.md) · [Weight and gradient checks](shared_teacher/model-pair/halo/README.md)

I first tried reading and decompressing the patch from disk on every forward pass. It saved memory, but managed only 144.4 tokens/s against 2,829.3 for stock. I stopped after one complete pair. I then kept the patch on the GPU for the rest of the experiment. [Disk pilot](shared_teacher/h200/results/result-6b14b1295f905d98005dba91.json)

## How much slower was the live teacher?

I ran stock and candidate as fresh processes on the same H200, alternating their order. I fixed the data, seed 42, rank-four attention adapters, batch size one and 16 optimizer updates per process. The data came from 32 pinned UltraChat conversations. The recorded input batches, losses, gradient norms and distillation signals matched in all three pairs. The hashes covered all 192 trained adapter tensors. [Model and data revisions](shared_teacher/h200/README.md) · [Full comparison](shared_teacher/h200/results/summary.json)

| Median across three launches | Stock resident teacher | GPU patch |
| --- | ---: | ---: |
| Peak CUDA allocation | 81.77 GiB | 44.82 GiB |
| Steady tokens/s/GPU | 2,821.8 | 2,661.8 |
| Fresh 16-update process | 53.8 s | 137.8 s |

Median paired steady throughput fell **5.32%**. A fresh 16-update process took **2.56 times as long**. Both versions also shared 139.5 seconds of cold preparation before the timed launches. [Timings by run](shared_teacher/h200/results/result-6b14b40b5f905d98005dc4ae.json)

## Why not just cache the teacher?

For a fixed corpus, I’d cache the teacher. I saved its final hidden vectors for the 16 training inputs and used its original output head. Peak allocation was **43.89 GiB**. From staged inputs the cache took **65.67 seconds** to build and train. The live patch took **210.03 seconds** including its one-time pack. Capturing the inputs for the cache took another 54.96 seconds in a stock run, bringing its first-pass total to **120.63 seconds**. Both methods produced the same final adapter. [Four-way control, input capture and construction costs](shared_teacher/h200/cache-control/README.md)

After the 16 training updates, I let the student choose one more token. Neither cache contained the resulting 30-token prefix. The warm patch-backed teacher produced the full set of **201,088 next-token logits in 67.4 ms**, byte for byte identical to the resident teacher's output. Stock took **48.5 ms** with both models loaded. A cold fallback that moved the student to CPU, loaded the teacher and then restored the student took **65.12 seconds**. Those 65.12 seconds include moving the models. The warm query took 67.4 ms with the patch already on the GPU. [Per-method timings and output checksums](shared_teacher/h200/cache-control/evidence.json)

I tested one unseen prefix, and the 48 GiB cap on the patch run was a PyTorch allocator limit on a physical H200. A cheaper physical card, long online training runs and downstream model quality remain open tests. The current method requires a frozen student base and a related teacher. The student and teacher cannot use the shared layers concurrently.

## Reproduce

Use `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200 with a large scratch volume. The public model downloads alone need about 84 GB of disk. Run these commands from the checkout root, once on stock `b33183caa566f75af85d7d9d71b53f28ac91bd47` and once on the patched branch. Give the stock checkout the same replay kit from the candidate. It chooses the training path from the current checkout and verifies the source hashes. [Manifest command](submission.yaml) · [Paired replay and full source audit](shared_teacher/h200/README.md)

```bash
export HALO_PAIR_KIT=/path/to/entry/competition/shared_teacher/h200/replay.pyz
export HALO_PAIR_SCRATCH=/scratch/halo-gptoss-device-patch
python "$HALO_PAIR_KIT" --check
python "$HALO_PAIR_KIT"
```

## Platforms used

Hugging Face Jobs billed 28 H200 minutes for the primary comparisons and disk pilot, and 15 more for the cache experiment and its setup attempt. The total was **$3.58**. A local RTX 4090 supported the earlier packed-weight prototype. I used Halo's trainer, Transformers, Unsloth's BF16 mirrors of OpenAI's checkpoints and the public UltraChat supervised training split. ZipLLM/BitX and DeltaZip previously explored parameter differences for storage and serving. My measurement here covers live, lossless teacher reconstruction during adapter training. [Job summaries](shared_teacher/h200/results/summary.json) · [Supplemental billing](shared_teacher/h200/cache-control/evidence.json) · [Pinned sources](shared_teacher/h200/README.md) · [ZipLLM and BitX](https://www.usenix.org/system/files/nsdi26-wang-zirui.pdf) · [DeltaZip](https://arxiv.org/abs/2312.05215)

Team lead: @ymrohit
