# H200 distillation replay

Run inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on one H200. The worker used public BF16 mirrors of the OpenAI 20B assistant and Safeguard policy teacher, simultaneous stock residency, rank-four q/k/v/o attention adapters, fixed attention sinks, exact chunked KL, and 16 optimizer updates with seed 42. Each arm starts a fresh training process. The candidate stores the frozen teacher's patch on the GPU and keeps a separate frozen teacher output head. Model/download files live on worker scratch. The public models alone require about 84 GB of disk. [Input preparation](../model-pair/eligible_prepare.py) · [Measured source hashes and image](source.json)

## Run either checkout

Keep the candidate's `replay.pyz` in a location available to both checkouts. It contains the exact archived HF job inputs and the original observer and paired worker. The replay sets its code import path to the current checkout. The pristine stock checkout loads both dense models. The candidate reads the device patch. Both launches execute the same ordinary Halo distillation script with the same recorder, config, data and environment.

```bash
export HALO_PAIR_KIT=/absolute/path/to/candidate/competition/shared_teacher/h200/replay.pyz
export HALO_PAIR_SCRATCH=/scratch/halo-gptoss-device-patch
python "$HALO_PAIR_KIT" --check
python "$HALO_PAIR_KIT"
```

Use a new, writable scratch directory outside the checkout. For a cold measurement, start with an empty scratch directory. The next arm can reuse the same staged checkpoints, dataset and bundle, as in the hosted job. Run those commands first in a checkout of `b33183caa566f75af85d7d9d71b53f28ac91bd47`, then in the candidate. The `run.command` in the submission manifest locates the kit from a normal candidate clone or shared Git object store and checks its SHA-256. A standalone shallow stock clone can point `HALO_PAIR_KIT` at the local file. The public branch fallback becomes available on publication.

The replay prints `PAIR_REPLAY_RESULT` and leaves an individual result JSON outside the repository. Compare the lifetime peak allocated bytes, tokens per second per GPU and elapsed time separately. The official recorder includes every batch digest, loss, gradient norm and distillation signal. The attached observer hashes every final trainable parameter. A cold call reports preparation in `total_command_seconds`. The underlying `train_wall_seconds` measures the training subprocess.

## Verify the data and source

The preparer takes the first 32 rows of 768–1,000 tokens in the first pinned UltraChat `train_sft` shard. It verifies the selected JSONL against `b67b3a7a34a8c6aecd4db23146ca477433a0bd76b3e9357be5b5555461281629`. Both tokenizers must have the same vocabulary. The model revisions are `cc89b3e7fd423253264883a80a4fa5abc619649f` for `unsloth/gpt-oss-20b-BF16` and `14a933ebf082b8921d1852a1763e66f9f2ea4aa1` for `unsloth/gpt-oss-safeguard-20b-BF16`. The dataset revision is `8049631c405ae6576f93f445c6b8166f76f5505a`. [Student](https://huggingface.co/unsloth/gpt-oss-20b-BF16/tree/cc89b3e7fd423253264883a80a4fa5abc619649f) · [Teacher](https://huggingface.co/unsloth/gpt-oss-safeguard-20b-BF16/tree/14a933ebf082b8921d1852a1763e66f9f2ea4aa1) · [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a)

The measured archive has SHA-256 `057cb6e1e4ad6f66c92c45f1b31387fe30cedeece396b19802a34293a3b870e9`. The uncompressed source files for the per-arm replay and packaging script sit beside the kit. To reproduce the hosted three-pair order from fresh inputs, extract the original worker and observer from the embedded archive and run them with the stock and candidate paths.

```bash
kit_dir=$(dirname "$HALO_PAIR_KIT")
audit_dir=$(mktemp -d)
unzip -p "$HALO_PAIR_KIT" measured-source.zip > "$audit_dir/source.zip"
python "$kit_dir/build_replay.py" "$audit_dir/source.zip" "$audit_dir/rebuilt.pyz"
cmp "$HALO_PAIR_KIT" "$audit_dir/rebuilt.pyz"
unzip -q "$audit_dir/source.zip" 'harness/*' -d "$audit_dir"
HALO_GPT_OSS_TEACHER_PATCH_STORAGE=device python "$audit_dir/harness/worker.py" \
    /absolute/path/to/stock /absolute/path/to/candidate /scratch/fresh-paired-run \
    --pairs 3 --budget-seconds 1400
```
