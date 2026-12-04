# One-GPU Inkling-2-Mini training with packed experts

**Local research draft for `opt-inkling`, category `other`.** The model is `thinkingmachines/Inkling-2-Mini`. Team lead @ymrohit. Local branch `halo-inkling-mini-single-gpu`.

The released model has quantized expert weights. The stock single-GPU LoRA path expands these during loading. This change keeps the expert banks in their original compact form and decodes one projection at a time. The arithmetic preserves the stock loader’s order of scaling and rounding. A user enables the mode with `HALO_FROZEN_QUANTIZED_EXPERTS=1`. [Upstream model release](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)

## Results

On one H200, three paired 16-update runs used a median **51.06 GiB** with stock Halo and **20.23 GiB** with the packed experts. The organizer’s own recorder measured a **60.38% reduction** across three pairs with the identical command. Warm throughput fell from **169.46 to 52.06 attended tokens/second**. Every paired update had identical input-batch digests, losses and gradient norms. All 240 trainable tensors changed and the resulting adapters matched byte for byte. In a separate three-update diagnostic all 48 fully decoded expert-projection checksums matched as well. [Three organizer-recorder pairs](inkling_memory/h200-native-three-pairs.json) · [Separate final adapter checks](inkling_memory/h200-gsm8k-16x3.json) · [Projection audit](inkling_memory/h200-final.json)

The data comprised 96 public GSM8K worked examples, with seed 42, maximum length 256 and batch size one. Peak CUDA memory measures device allocations, excluding total platform overhead. Longer contexts, larger batches and other adapter targets can have different memory and speed costs. [Evaluation protocol](inkling_memory/long_protocol.md)

## Replay and platforms used

The [literal command](inkling_memory/judge_command.txt) is embedded in [the manifest](submission.yaml). Run it from each Halo checkout on one H200 in the sponsor image. It prepares the same pinned public data and calls the stock reference recorder and SFT trainer. Hugging Face Jobs supplied the H200 workers. Public release and writeup are pending. [Public GSM8K source](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866)

Rules read and accepted by @ymrohit on 2026-12-03.
