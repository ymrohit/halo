# Two released GPT-OSS models on one 24 GB GPU

**A GPT-OSS student and OpenAI’s distinct Safeguard teacher can take turns using one physical copy of the weights.** A reversible GPU patch switches all 459 tensors between the two original releases. In the full-model proof, all 24 transformer layers ran on the RTX 4090. The student learned a rank-four adapter on the final attention value projection. Three optimizer updates reproduced the independent loads’ complete 201,088-way teacher and student output vectors, both adapter gradients and final adapter weights bit for bit. [Full-device evidence](full-device.json) · [OpenAI model relationship](https://openai.com/index/gpt-oss-safeguard-technical-report/)

## What we measured

| Measurement | Result |
| --- | ---: |
| Bytes in one original checkpoint’s three weight files | 13,761,316,904 |
| Bytes that differ between the two original weight files | 454,440,039 (3.30%) |
| Actual reversible disk patch, three payloads including block framing | 478,110,145 bytes |
| Reversible plain XOR + Zstandard comparator with block framing | 654,202,099 bytes |
| Target checkpoint compressed independently with Zstandard | 12,257,249,028 bytes |
| Native tensor payload for two independent packed banks | 25.63 GiB |
| Extra GPU-resident patch payload for the second model | 1.64 GiB |
| PyTorch peak allocated during three full-model adapter updates | 14.55 GiB |

The archive records both pinned source hashes and the encoded shard hashes in a separate small manifest. Applying it recovered all six published SHA-256 values, including the original safetensors headers, in both directions. Each test compared against the complete released files. The GPU kernel uses a different representation optimized for in-place switching. The peak measures allocated PyTorch GPU memory, with short sequences and a last-layer adapter. It excludes the CUDA context and host setup. The fixed-prompt control’s host-reload peak was 12.90 GiB. Switching is faster than reloading from this host and uses additional device memory. Two already-resident models need more memory and can switch via a pointer. [Archive manifest](full-archive.json) · [Reconstructed Safeguard hashes](full-to-safeguard.json) · [Reconstructed GPT-OSS hashes](full-to-base.json) · [GPU format](gpu/README.md)

The two checkpoints encode genuinely different distributions. Each of the three fixed examples had nonzero teacher–student KL divergence. The GPU test uses the public tensors for model weights, routing, biases, embedding, attention, sinks and output head. A Transformers 4.57.6 GPT-OSS skeleton runs BF16 attention; our expert module decodes the released MXFP4 tensors on demand. Both arms use this interpreter, comparing shared storage with independent reloads. Absolute throughput against an optimized serving engine and changes in task quality are separate questions. The small saved adapter exists to verify identical updates. [Model runner](full_device.py) · [Expert numerical checks](../systems/README.md)

## What changed when the student chose the next input?

In each of three fresh processes the student generated the next token, Safeguard evaluated the resulting prefix, and a rank-four student adapter learned from the teacher’s full next-token distribution. Each process completed three updates. The generated actions, all teacher and student output vectors, both gradient tensors and final adapter bytes matched independent checkpoint loads. The starting weights, short prompts and seed were fixed across processes. This verifies repeatability and fidelity. General task improvement was outside the test. [Paired runs](summary.json) · [1](online-1.json) · [2](online-2.json) · [3](online-3.json)

Twelve warm switches took a median **14.55 ms**, with a range of 14.47–14.81 ms, excluding the first transition in each direction per launch. Moving one bank’s worth of bytes from an already-pinned host tile to the device took **601.69 ms** across seven warm repetitions. This is a transfer comparison. It excludes model computation, storage I/O and loading the patch initially. The third full online run with bounded, pinned host staging took 2.73 s for the shared three-update loop and 13.87 s for the reload loop. The first two reload runs took 214 s and 412 s under host memory pressure. They should not be used to claim a training speedup. [Pinned-transfer control](pinned-transfer.json) · [Staged full-model control](online-3.json)

For fixed prompts, the original teacher was run once and its three FP32 output vectors cached using **2,413,056 bytes**. The independent student then reproduced the fixed run’s gradients and final adapter in 0.82 s once loaded, 11.15 s including the teacher load, scoring and switch to the student. This gives a practical alternative for known inputs. [Fixed-prompt cache experiment](offline-cache.json)

## Why this could be a Halo entry

The intended workload is online distillation. The student produces an action; the independent teacher evaluates the resulting prefix; the student updates. With exact GPU switching the teacher can be used whenever the student produces a new prefix. On a fixed corpus its outputs can instead be cached. The stock dual-resident trainer is also a strong comparison on an H200. A model or dataset from unrelated training lineages may have little similarity to exploit. This implementation requires a frozen student base and serializes teacher and student use.

A separate miniature test exercised Halo’s normal teacher-distillation trainer on the pinned competition revision. It compared full supervision, teacher and student logits, gradients and saved adapter bytes. The full-checkpoint RTX 4090 experiment and the native miniature are distinct experiments. We subsequently compared the complete 20B BF16 models on an H200 using the same native Halo distillation command on stock and candidate. [Three paired H200 runs](../h200/README.md) [Native trainer receipts](halo/native-result.json) · [Judge’s controls](judging.md) · [Organizer’s rules](https://github.com/whitecircle/halo/blob/competition/README.md#measuring-an-optimization)

Lossless delta storage already exists in ZipLLM/BitX. DeltaZip serves families of models using compressed parameter differences. Our contribution is an exact, reversible GPU switch demonstrated across two complete named OpenAI releases, with gradients checked through distillation. The archive comparison covers independent Zstandard and plain XOR+Zstandard; it does not establish a compression record against BitX. [ZipLLM and BitX](https://www.usenix.org/system/files/nsdi26-wang-zirui.pdf) · [DeltaZip](https://arxiv.org/abs/2312.05215)

## Local replay

On a CUDA machine with Python, NumPy, Requests, PyTorch 2.10.0+cu130, Triton 3.6 and Transformers 4.57.6, run the following in this directory. The command downloads 27.52 decimal GB into a private temporary directory, verifies all published shard hashes, runs a three-update live-prefix comparison, and removes scratch on exit. It retains the JSON and the learned adapter alongside it. Provide a fresh output filename and enough temporary disk.

```bash
python replay.py /tmp/new-gpt-oss-pair-result.json
```

For an independent disk-only verification, run the following commands from this directory using a fresh scratch path. These commands require Zstandard’s Python package. The two replay commands validate every output hash without retaining reconstructed files. To materialize the original three shards, add `--output` with a fresh directory. Model configuration and tokenizer files remain available from the respective upstream release.

```bash
python fetch_full.py /scratch/gpt-oss-pair
python pair_codec.py build /scratch/gpt-oss-pair /scratch/gpt-oss-pair/archive
python pair_codec.py replay /scratch/gpt-oss-pair/archive /scratch/gpt-oss-pair/gpt-oss-20b gpt-oss-20b
python pair_codec.py replay /scratch/gpt-oss-pair/archive /scratch/gpt-oss-pair/gpt-oss-safeguard-20b gpt-oss-safeguard-20b
```

The initial random-window studies were recorded before the complete-file test. They used 64 KiB windows and another set of codecs, estimating a marginal 524–528 MB. The complete archive above uses 1 MiB blocks with three encodings. [Locked screen](protocol.md) · [Initial sample](sample.json) · [Disjoint confirmation](confirmation.json)


The private scratch cleanup reclaimed **28.04 GB** of regular files, including both complete public checkpoints and the generated archive. Unique trained adapters, verify-only replay code, upstream hashes and compact measurements remain available. The full-model trials used local hardware. [Storage receipt](storage.json)
