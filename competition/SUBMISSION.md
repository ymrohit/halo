# One weight bank for GPT-OSS and its frozen Safeguard teacher

Private nominee for `opt-gpt-oss / other`. Intended public branch: `halo-gpt-oss-shared-teacher`. Team lead: @ymrohit. Final review is off.

The device-patch implementation reduced median peak allocated GPU memory by 45.2% on one H200. The student trains attention adapters over an immutable BF16 base. A separately trained Safeguard teacher reconstructs one layer at a time from compact patches on the GPU and keeps its output head for chunked KL backward. Stock Halo keeps both models resident. Every recorded loss, gradient norm, batch digest, distillation signal, and final adapter hash matched within all three fresh-process pairs. [Method](shared_teacher/h200/README.md) · [Verified H200 results](shared_teacher/h200/results/summary.json)

| Run, stock / candidate | Peak allocated (GiB) | Steady tokens/s/GPU | Full 16-update process (s) |
| --- | ---: | ---: | ---: |
| GPU-resident patches, three pairs | 81.77 / 44.82 | 2,821.8 / 2,661.8 | 53.8 / 137.8 |
| Disk-decompressed patches, one pair | 81.77 / 43.89 | 2,829.3 / 144.4 | 57.4 / 224.1 |

The device result reports medians. Paired steady throughput was 5.3% slower than stock, and the median 16-update process took 2.56× as long. Cold preparation took 139.5 s before the training processes. The earlier disk prototype inflated and uploaded patches each forward. We stopped it after the first complete pair. Both variants used the same cohort and final adapter. For 16 fixed batches, the exact compact cache used 43.89 GiB and took 41.32 s to train plus 24.35 s for construction. Our replay obtained its inputs from a 54.96 s stock run. For a new student-generated prefix the live patch returned all 201,088 BF16 teacher logits in 67.4 ms. The cache missed and its cold teacher-swap fallback took 65.12 s. [Full-size cache controls](shared_teacher/h200/cache-control/README.md) · [Device receipts](shared_teacher/h200/results/result-6b14b40b5f905d98005dc4ae.json) · [Disk pilot](shared_teacher/h200/results/result-6b14b1295f905d98005dba91.json)

Run the manifest command from each checkout in the organizer Hopper image. The workload uses 16 native distillation updates, seed 42, rank-four q/k/v/o LoRA, a fixed cohort of 32 UltraChat conversations, batch one and chunked full-vocabulary KL. The pinned Unsloth BF16 mirrors of OpenAI's assistant and Safeguard releases and cohort hash are documented in the replay. [Reproduction](shared_teacher/h200/README.md) · [Manifest](submission.yaml)

## Platforms used

Hugging Face Jobs billed 28 H200 minutes ($2.333324) across the three-pair experiment and disk pilot, plus 15 minutes ($1.249995) across the two supplemental attempts. Total cost was $3.583319. Hugging Face Hub supplied the models and UltraChat. The trainer builds on Halo and Transformers. ZipLLM/BitX and DeltaZip are prior work on model deltas. [Supporting evidence and prior work](shared_teacher/model-pair/README.md)

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
