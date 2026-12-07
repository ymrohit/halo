# Keeping two GPT-OSS models on one GPU

White Circle Halo Competition | OpenAI optimization (`opt-gpt-oss`, custom memory benchmark)

Team lead: @ymrohit | Public submission branch: `halo-gpt-oss-shared-teacher`

We wanted `openai/gpt-oss-20b` to learn from a different model, `openai/gpt-oss-safeguard-20b`. Stock Halo loads both in full. Our student trains attention adapters on a frozen base. We share those base weights with the teacher, keep the exact differences on the GPU and reconstruct each Safeguard layer when the teacher needs it. The teacher keeps its own output head. [How it works and what we reused](writeup.md)

On one H200, peak CUDA allocation fell **45.2%, from 81.77 to 44.82 GiB**. We ran three paired comparisons, each with 16 native Halo distillation updates on the same UltraChat inputs. Every recorded batch, loss, gradient norm and distillation signal matched. The trained adapters matched byte for byte. The saving has a cost. Median paired warm throughput fell **5.3%**, and a fresh 16-update process took **137.8 seconds** compared with **53.8 seconds** on stock. [Primary results](shared_teacher/h200/results/summary.json)

We also tested the obvious alternative. If the batches are known up front, caching the teacher's hidden vectors was faster and used slightly less memory. After training, we let the student pick one new token. The warm teacher scored that unseen prefix in 67.4 ms. This test covered one new prefix on an H200 under a software memory cap. [Cache and live-prefix comparisons](shared_teacher/h200/cache-control/README.md)

## Reproduce

In the organizer's Hopper 1.3.0 image on one H200, run this command from each checkout. Point it at the same copy of the entry's replay kit and give it scratch space for both model downloads. The manifest includes the self-contained version and checksum. Hugging Face Jobs hosted the comparisons. [Manifest](submission.yaml) · [Replay and pinned models](shared_teacher/h200/README.md)

```bash
python /path/to/entry/competition/shared_teacher/h200/replay.pyz
```

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
