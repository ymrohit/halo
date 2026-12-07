# GPT-OSS shared teacher: what would count in judging?

**Original design review, written before the H200 experiments.** The completed [stock comparison](../h200/results/summary.json) and [fixed-cache and changed-prefix tests](../h200/cache-control/README.md) report what happened after this review. The local full-weight test establishes numerical correctness and a 24 GB use case. It compares reversible swaps to repeated host reloads. H200 has room to keep both checkpoints resident and fixed-prompt distillation can precompute a frozen teacher. Neither stronger alternative has a measured end-to-end comparison. [Full 4090 receipt](full-device.json) · [Native miniature Halo receipt](halo/native-result.json)

## Which weights fit?

| Per checkpoint | Indexed tensor payload | Safetensors files, including headers | Pair of tensor payloads |
| --- | ---: | ---: | ---: |
| Original GPT-OSS-20B / Safeguard-20B, three packed shards each | 13,761,264,768 B | 13,761,316,904 B | 27,522,529,536 B (25.632 GiB) |
| Pinned Unsloth BF16 mirrors, nine shards each | 41,829,514,368 B | 41,829,561,328 B | 83,659,028,736 B (77.914 GiB) |

The two original tensor payloads exceed the test 4090’s entire 25,756,696,576 B device by **1,765,832,960 B** before any model activations. In the three fixed-prompt experiment, the shared implementation peaked at **14.55 GiB**. Reloading from the host peaked at **12.90 GiB**. Swapping saved repeated transfers and cost **1.66 GiB** against this runnable reload baseline. Two BF16 payloads or two packed payloads fit within the listed 141 GB H200 before runtime allocations. Actual full-training peak on H200 still requires a launch. The 456 MiB-class compressed archive, 1.64 GiB GPU patch, and runtime memory are three different numbers. [Original student](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) · [Original teacher](https://huggingface.co/openai/gpt-oss-safeguard-20b/tree/8a11e17b25c973a24099d4016bf2e17dd7ec1574) · [BF16 index receipt](bf16-inventory.json) · [Full archive](full-archive.json) · [H200 specifications](https://huggingface.co/docs/hub/jobs-pricing#gpu)

## Which comparison is fair?

- **Ordinary Halo, H200.** Keep the BF16 teacher and student resident. Run identical student LoRA, fixed teacher, exact full-vocabulary KL, fixed-initialization sink policy and labeled tokens. Test Halo’s existing `use_chunked_distillation_loss:true` as the stronger memory control. It projects only supervised positions from both models in chunks. Resident models incur zero role-switch transfer. A packed two-resident baseline is also appropriate if both sides implement exactly the same packed operator. Distinct precision/layout paths need a separate result. [Halo trainer](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/halo/trainers/distillation/teacher_distillation.py#L332) · [Halo chunked option](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/halo/configs/distillation.py#L32)
- **Fixed inputs, H200 or 4090.** Run the teacher once across the fixed corpus, save full-vocabulary target logits at each supervised position in their original arithmetic dtype, release it, then train the student. This is exact with the same tokenization, masks, positions and teacher state. Count the prepass and I/O from the same starting state. The three-prompt full verifier scores exactly one next-token position each. Together the three Float32 vectors occupy **2,413,056 B** in its output dtype. A natively BF16 target would occupy **1,206,528 B**. Even for one epoch this exchanges per-step model flips for one phase transition. At larger corpus sizes a full BF16 vector takes **402,176 B per supervised token**. Another exact design saves the final BF16 hidden row (**5,760 B**) and retains Safeguard’s correct frozen head (**1,158,266,880 B**). Replay the identical head and projection shape. Standard Halo currently computes these rows online. It does not expose an offline cache switch. Top-k targets can change full-vocabulary KL. [Full verifier](full_device.py) · [Frozen teacher and stable dataset](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/agent-docs/training-methods/distillation/teacher-distillation.md) · [Actual head projection](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/halo/trainers/head_projection.py#L31)
- **Student-generated prefixes.** A prepass cannot know which prefixes subsequent updates will generate. A conditional online experiment can make on-demand role switching valuable on a small GPU. It is a different workload from native off-policy `teacher_distill.py`. Compare the same generated action sequence/rewards, seeds and optimization objective to two resident networks on H200. Host reload is relevant on the 4090. [Actual objective and switch logic](full_device.py)

## What remains before official evaluation

The native packer now reads separately indexed BF16 shards with different layouts. A two-shard versus three-shard test reconstructed every tensor, and several real BF16 tensors passed independently. The stock and candidate trainers also ran the same YAML and command with an opt-in environment variable that stock ignores. Chunked KL now keeps the true teacher head alive through backward. On the miniature the default tile and a three-row stress test both reproduced stock. These resolve the original three implementation objections at fixture scale. [Sharding control](halo/shard-result.json) · [Identical trainer command](halo/common-command-result.json) · [Default chunked result](halo/chunk-native.json) · [Three-row stress test](halo/chunk-three-row.json)

The native loader uses BF16 mirrors; the full 4090 test uses OpenAI’s original MXFP4 files. Building and measuring the full BF16 bundle on the eligible node is still pending. In that path the permanently materialized teacher output head would add 1,158,266,880 bytes. Report peak device memory across restoration, ordinary training and checkpointing, alongside wall time and setup cost.

**Official discriminator.** Use `opt-gpt-oss`, category `other`, one H200 in the organizer Hopper image. Teacher distillation has no stock reference row. Fix the two BF16 revisions above, raw-data digest and ordering, LoRA targets/seed, full KL and CE coefficients, temperature, live frozen sinks, sequence window, batch and optimizer steps. Sections 2–3 should state that the primary metric is maximum GPU bytes allocated from process load through the final optimizer step, sampling the whole life for resident/device and host peaks as secondary measures. Record fully synchronized wall-clock including startup, steady throughput, per-step losses/grad norms, ordered batch digests and final adapter equivalence. Use at least three paired fresh-process repeats per side on the same node. Separately run exact cached teacher and strongest stock chunking. Disclose all slower points. Judges must be able to run the same public no-install command at least twice on each checkout in 30 minutes. A 4090 is outside the eligible list. Reserve until peak improvement over strongest ordinary stock, full-pair parity, and that replay window all hold. [Measurement rules](https://github.com/whitecircle/halo/blob/71fadc48426797d70e9f69a90944587dd86d839a/README.md#measuring-an-optimization) · [Manifest conditions](https://github.com/whitecircle/halo/blob/71fadc48426797d70e9f69a90944587dd86d839a/competition/submission.yaml#L49)


The preparation scaffold stages both pinned BF16 mirrors and 32 fixed UltraChat sequences on worker scratch, builds the teacher bundle and writes the stock-compatible YAML. This full-size preparation and run have not been executed. From the candidate checkout on the eligible worker, prepare the inputs once. [Preparation](eligible_prepare.py)

```bash
python competition/shared_teacher/model-pair/eligible_prepare.py "$PWD" /scratch/gpt-oss-pair
```

From each checkout under identical environment and cache conditions, use the ordinary stock runner with its recorder. Give each launch its own `REF_OUT` path and a fresh output location.

```bash
HALO_GPT_OSS_TEACHER_XOR=/scratch/gpt-oss-pair/bundle \
REF_OUT=/scratch/measured-arm-1.json REF_SIGNALS=distillation_loss,sft_loss \
torchrun --standalone --nproc-per-node=1 scripts/benchmarks/reference/recording.py \
scripts/training/distillation/teacher_distill.py /scratch/gpt-oss-pair/train.yaml
```

The full 4090 fixed-target control is now measured. Caching the three FP32 target vectors reproduced every student update and the final adapter. Three live-prefix runs independently reproduced their reference updates as well. [Fixed cache result](offline-cache.json) · [Local summary](summary.json)
