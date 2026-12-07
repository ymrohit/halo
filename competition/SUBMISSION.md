# Training Inkling Mini without unpacking the whole model

White Circle Halo Competition | Thinking Machines optimization (`opt-inkling`, custom memory benchmark)

Team lead: @ymrohit | Public submission branch: `halo-inkling-mini-fused-down`

We trained attention adapters on `thinkingmachines/Inkling-2-Mini`. The model ships with packed expert weights, but stock Halo expands them to BF16 on a single GPU. Those weights stay frozen throughout training. We kept the original packs on the GPU and decoded one projection at a time, using a smaller tile for Mini's down projections. [Method and tile comparison](writeup.md#why-the-tile-width-mattered)

On one H200, peak CUDA allocation fell from **51.06 to 20.23 GiB** across loading and training, **60.38% less**. We used the first 96 public GSM8K training examples, a 256-token cap, batch one and 16 updates. Across three pairs, Halo's recorder found identical batches, losses, gradient norms and optimizer-step records. Median warm throughput went from 169.15 to 185.00 attended tokens/s. The first pair was slightly slower with packed weights. [Primary measurements](inkling_memory/tile128-finalist.json)

In a longer check, each of 200 updates used a full 1,024 attended tokens. Peak allocation again fell by more than half and all six final adapters matched byte for byte. Warm throughput was slower on this job. Both training comparisons ran on H200s. [Full results, longer runs and hardware limits](writeup.md)

## Reproduce

On a single H200, run the same command from both the stock and candidate checkout roots in the organizer's Hopper 1.3.0 image. Copy the literal command file from the entry to a shared path first. [Literal command](inkling_memory/judge_command.txt) · [Manifest](submission.yaml)

```bash
bash /path/to/entry/competition/inkling_memory/judge_command.txt
```

We used Halo's existing attention LoRA trainer, the released NVFP4 and MXFP8 expert weights, and public worked answers. Hugging Face Jobs hosted the comparisons. [Pinned model and data, platform usage](writeup.md#platforms-used)

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
