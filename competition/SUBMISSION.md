# A shared GPU weight bank for GPT-OSS and its policy teacher

Local working candidate for `opt-gpt-oss / other`, on branch `halo-gpt-oss-shared-teacher`. Eligible-hardware results and final submission are pending.

OpenAI’s GPT-OSS assistant and Safeguard policy model share most of their original weight bytes. Holding one weight bank and a reversible patch lets a frozen teacher score a student’s newly generated prefix on a consumer GPU. The student can then update its adapter with the original weights restored.

On an RTX 4090 the two full checkpoints completed three last-layer adapter updates with a peak PyTorch allocation of 14.55 GiB. Independently loading each original checkpoint gave identical full output vectors, adapter gradients and final adapter bytes. All original shard SHA-256 hashes also reproduced with a 478,110,145-byte disk patch. This full-size diagnostic uses a custom packed-weight runner. The ordinary Halo BF16 trainer ran four updates on a separate miniature, with byte-identical learned weights and the full teacher weight file removed from the candidate run. [Full checkpoint and native evidence](shared_teacher/model-pair/README.md)

For the full-device comparison, run `python competition/shared_teacher/model-pair/replay.py /tmp/new-pair-result.json` in the CUDA environment documented with the evidence. For the native fixture, run `bash competition/shared_teacher/model-pair/halo/replay.sh "$PWD" /tmp/new-native-result.json` in a Halo environment.

The relevant competition comparison is peak memory and speed against two resident models on the same eligible GPU. Fixed prompts also permit precomputing the teacher’s targets. The 4090 figures are local engineering measurements. [Judging controls](shared_teacher/model-pair/judging.md)

## Platforms used

The local NVIDIA RTX 4090 ran the measurements. Hugging Face Hub supplied the pinned public checkpoints. The implementation builds on Halo and Transformers. ZipLLM/BitX and DeltaZip establish prior work on weight delta compression and multi-model serving. [Original releases and prior art](shared_teacher/model-pair/README.md)

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
