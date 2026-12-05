# Native Halo distillation with a distinct frozen teacher over the student’s base weights

**The two-layer GPT-OSS training run reproduced stock exactly.** Across four LoRA updates, the student logits, teacher logits, gradients at the student logits, objectives, KL losses and gradient norms matched. The trained adapter had the same SHA-256 in two independent launches of each arm: `1ac8995fc82dacc9585f7a757f4961aa03569a62095e757b7d6e6e173a9a7c6d`. The teacher and student produced different logits at every step. [Common-command results](common-command-result.json) · [Earlier independent pair](native-result.json)

## What the normal entry point ran

Both checkouts started at organizer commit `b33183caa566f75af85d7d9d71b53f28ac91bd47`. One was pristine. The other applied the four-file prototype patch. The common replay used the same data, YAML, bundle environment variable, trainer launch and single RTX 4090. Stock ignored `HALO_GPT_OSS_TEACHER_XOR` and loaded the separately saved dense teacher. For the candidate, we moved the dense weights out of the teacher directory. Its tokenizer and configuration remained available. The changed loader read the packed deltas and initialized the teacher’s module structure without allocating independent dense weights. [Patch](teacher-xor.patch) · [Run configuration, command and log hashes](run-receipt.json) · [Stock log](stock_common.log.gz) · [Candidate log](candidate_common.log.gz)

The tiny fixture uses two transformer blocks, sliding and full attention with nonzero sinks, four experts, and rank-four adapters in Q/K/V/O projections. It uses BF16, a 75% KL/25% supervised loss and 88 supervised tokens. The teacher differs from the student in 13,540 of 630,000 base-weight bytes. Its common-run patch stream is 34,926 bytes; checksums, shapes and offsets add 14,878 bytes. These fixture compression figures are specific to the constructed differences. [Fixture definition](pair_fixture.py) · [Native result](common-command-result.json)

| Measurement | Stock teacher | XOR teacher |
|---|---:|---:|
| Logged KL over four updates | 0.09988629, 0.10742252, 0.10327025, 0.10726801 | Same four |
| Final adapter bytes | 13,296 | 13,296 |
| PyTorch allocator peak in the observed training process | 21,288,448 bytes | 20,940,288 bytes |
| Teacher parameters sharing student storage after each forward | Separate model | 37 of 37 |
| Largest set of reconstructed target weights simultaneously held by a decoder-group hook | — | 286,680 bytes |

The difference in measured allocator peaks was 348,160 bytes. The per-group weight count omits temporary decoding, indexing and kernel buffers. Both local timings included diagnostic hooks; the shared GPU also had other work. These runs establish numerical and integration behavior. They do not establish a throughput gain or eligible-hardware performance.

## Why the student’s backward remains valid

Idle teacher parameters are separate, frozen Parameter objects sharing storage with verified student base tensors. Before each teacher decoder block, embedding or output head, the loader rebuilds the changed teacher parameters in fresh storage. After its forward it restores the teacher’s aliases. Only the teacher’s module references change. All frozen student storage pointers, internal version counters and byte hashes were unchanged across every intervening teacher forward. A separate CPU backward test yielded identical input gradients with and without an intervening teacher, with 2,110 nonzero gradient elements. Wrong base hashes, corrupted patches, trainable base weights and grad-enabled teacher execution were rejected. A patch-read failure restored all idle aliases. [CPU guard and gradient results](safety-result.json) · [Passive native tracing](observe.py)

## Sharded BF16 input

The packer accepts one safetensors file or a checkpoint directory with a HF `model.safetensors.index.json`. The student and teacher may use different shard assignments. It validates the file headers and checks each index entry against actual shard contents, names, shapes, dtypes and byte lengths. It streams aligned stripes, hashes both source tensors, selects a lossless dense or indexed sparse XOR representation, and atomically installs the verified bundle. Stripes default to 1 MiB; sparse encoding may reread a tensor twice and spool one compressed candidate to disk. Six of the 37 fixture tensors took an indexed sparse representation, 25 a compressed dense-XOR representation and six were unchanged. [Importer](pack.py)

A two-shard student and a reversed-order, three-shard teacher produced the same manifest and encoded bytes as an unsharded pair. All 37 reconstructed tensors were byte-identical on three separate runs with stripe sizes of 37, 4,093 and 1,048,576 bytes. A wrong shard assignment, missing index entry, shape mismatch, FP32 tensor and preexisting output bundle were rejected. [Sharded test](test_shards.py) · [Shard receipts](shard-result.json)

## Real released BF16 weights

Five full tensors totaling 2,961,792 bytes came from the released GPT-OSS 20B and Safeguard 20B checkpoints. Reconstruction reproduced every target tensor’s SHA-256. A BF16 CPU V-projection of shape 3 × 512 produced the exact Safeguard output. The untouched base projection differed by up to 0.0625. This exercised two layer norms, attention sinks, the V-projection matrix and its bias. It used the public release’s existing local shards, and downloaded no duplicate weights. [Per-tensor hashes and projection](release-bf16.json) · [Base revision](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) · [Safeguard revision](https://huggingface.co/openai/gpt-oss-safeguard-20b/tree/8a11e17b25c973a24099d4016bf2e17dd7ec1574)

## Boundaries for a competition claim

The tested paths require single-rank GPT-OSS, an immutable BF16 LoRA base, eager attention and fixed sinks. The public checkpoints also contain native packed MXFP4 expert tensors: the BF16 importer explicitly rejects that mixed layout. The full-model runtime path for quantized experts and a complete 20B Halo training result are separate work. Runtime reconstruction and validation can still allocate or copy a *whole tensor* in CPU memory. A changed projection may allocate the whole output head on device for one call, in addition to the logits; per-block sharing does not eliminate that peak. The original full-logit patch refuses chunked loss. The separately verified chunked extension pins one independent dense teacher output head across the training run.

The full-checkpoint evidence needed next is an eligible, same-command training measurement with distinct teacher targets, complete quantized-weight handling and three repetitions on the official image. Cached bytes, recurrent materialization cost, wall time and peak allocated memory should be measured separately. The stock and patched tiny ordinary trainer did require CUDA; two earlier CPU attempts stopped at Halo’s NCCL initialization and CUDA model loader.

## Native chunked KL and the cost of the teacher head

The extended loader also passed four updates with `use_chunked_distillation_loss: true` using the same YAML and ordinary Halo command in stock and candidate. This revision of Halo chooses its own number of supervised positions per chunk. Its projector directly reads the output-embedding weight and retains it for backward recomputation. The extension reconstructs and verifies each distinct output-embedding parameter after LoRA device placement, and keeps that storage alive for the entire trainer lifetime. The GPU forward hooks continue to free the distinct decoder-block tensors after use. [Extended patch](teacher-xor-chunked.patch) · [Stock implementation](https://github.com/whitecircle/halo/blob/b33183caa566f75af85d7d9d71b53f28ac91bd47/halo/trainers/distillation/teacher_distillation.py)

With the native chunk setting, all 16 projected-logit results across forward and backward recomputation, all four student hidden-state gradients, all four optimizer histories and both final adapter files matched byte for byte. Only the teacher’s 28,224-byte output head remained independent at idle. A second, instrumented run forced three positions per tile in both arms, giving eight forward tiles and eight backward recomputations per model at each step. All 128 projected-logit results and all four hidden gradients matched. Stock and candidate reached the same adapter in each comparison. Changing the tile size itself changed the stock and candidate adapters equally. [Native chunk result](chunk-native.json) · [Three-row tile stress result](chunk-three-row.json) · [Launch receipts and logs](chunk-receipt.json)

At the 20B release dimensions of 201,088 × 2,880 BF16 weights, keeping the changed teacher head in this implementation would require 1,158,266,880 additional persistent bytes (1.079 GiB). Runtime decompression can consume additional transient memory. The figure is calculated from the released tensor shape. Neither tiny training measurement includes a full-scale head or packed MXFP4 expert training. [Released head shape and source ranges](../gpu/manifest.json)

## Reproduce

The replay makes fresh local clones, builds its tiny models offline, packs the delta, withholds the dense teacher from the candidate, checks the four-step trajectories and removes its scratch files. Run inside a Halo environment with one CUDA GPU.

```bash
bash competition/shared_teacher/model-pair/halo/replay.sh /path/to/halo /tmp/halo-xor-check.json
bash competition/shared_teacher/model-pair/halo/replay.sh /path/to/halo /tmp/halo-xor-chunk-check.json chunk
bash competition/shared_teacher/model-pair/halo/replay.sh /path/to/halo /tmp/halo-xor-chunk-stress.json chunk-three
```

For two existing raw BF16 checkpoint directories, run the offline packer once. Both source indices must describe the same parameter names, shapes and dtype.

```bash
python competition/shared_teacher/model-pair/halo/pack.py student-dir teacher-dir new-bundle-dir
```

With the patch applied, set `HALO_GPT_OSS_TEACHER_XOR` to that bundle and use the standard trainer entry point. The candidate also exposes `teacher_xor_bundle` as an optional YAML argument; use the environment form for a head-to-head comparison against stock Halo. No entrant branch or hosted worker was changed.
