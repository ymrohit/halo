# Reproduce the question-conditioned Gemma adapter

The scored adapter uses `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. Use the competition checkout descended from `f08583f65e4bb927f0f3d61d6d16daaa01ef7824` and the official `public.ecr.aws/whitecircle/halo:hopper-1.3.0` image on one H200. The commands below run from the checkout root inside the container, with `HF_HOME` and `TMPDIR` on capacious ephemeral storage. The training command needs a new scratch and output directory. While the warm repository is private, the runtime must be authorized to read it or supplied the exact warm file locally.

```bash
python competition/photo_check/joint_train.py --work /scratch/photo-check --output /scratch/seed113
```

The default warm start resolves `YMRohit/halo-vizwiz-warm83` at revision `828a87274671955de29608e577649b8ee031069b`. A local copy can be passed with `--warm /path/to/adapter`. Both paths check its original SHA-256 **297d4716b85d149dbe0bde3f14c1b3414d180fe3a04974f59349a97322d68659** and compare all 110 restored tensors. The manifest command covers both stages in one invocation. It starts from the original Google model.

```bash
bash competition/photo_check/train_from_base.sh /scratch/halo-photo-run /scratch/halo-retrained
```

The wrapper runs the following training entry points in separate processes.

```bash
python competition/photo_check/actions.py train --seed 83 --out /scratch/stage-one
python competition/photo_check/joint_train.py --regenerated-warm /scratch/stage-one/seed-83/adapter --work /scratch/continuation --output /scratch/retrained
```

The separate regenerated option records its actual input hash. The completed full retrain produced different serialized adapters at both stages. Its scores appear in the [two-cohort verification](evidence/full-retrain.json). The distributed final adapter is the complete LoRA and needs only the base model for inference.

## Inputs and optimizer

```bash
python competition/photo_check/joint_data.py --verify-labels
python competition/photo_check/joint_data.py --export /scratch/seed113-data --scratch /scratch
```

The second command produces a Hub-compatible directory with the `joint` and `warmup` configurations and embedded JPEGs. It performs no upload. The reference trainer downloads the pinned official annotations and exact original JPEGs directly. It verifies input order, source labels and aggregate image checksums before optimization. `joint_data/splits.json` contains only aggregate hashes and a one-image checksum per split. [Dataset schema and attribution](joint-dataset-card.md)

Stage one starts from the pristine base and runs 384 ordinary Halo SFT updates at seed 83. Stage two restores that LoRA, resets the optimizer, and runs 512 updates at seed 113 with rank 8, alpha 16, no dropout, learning rate 0.0001, batch size 8 and a cap of 70 visual tokens per image. Only the language attention Q/V adapters train. The assistant label metadata combines answerability with six flaw-majority bits. Before Halo collates any model input, the trainer replaces the metadata by the fixed token G. The loss uses the logits just before G. For each flaw it compares the A–F option logit against G using binary cross-entropy. A positive requires an unanswerable question and majority support for that specific flaw. Positive weights come from the fitting rows. A visible flaw in an answerable photo receives a 1.5× negative weight for that dimension. Inference subtracts the log positive weight from each corresponding margin before taking its sigmoid.

The original run completed 512 updates in 596.87 seconds of training on an H200 with PyTorch 2.11.0+cu130, training loss 0.294336 and peak allocation 65.74 GiB. These are measurements of the original cloud run. The packaged full adapter SHA-256 is **9f5a32b5d8cdf991f78c1887e881a1d2a2176e93da09d2a41f1991b84b6817be**. Each rerun records its actual warm hash, full hash, step count, loss, GPU and memory. [Original training](joint_data/training.json) · [Checkpoint identity](joint_data/artifact.json) · [Training recipe](joint-recipe.yaml)

## CPU verification

```bash
python competition/photo_check/joint_verify.py --out /scratch/seed113-cpu-check.json
```

The verification regenerated the official labels and IDs for all 8,192 rows. It round-tripped one original JPEG from each split through Parquet and checked its bytes, question and six crowd votes. It rebuilt 3,479 stage-one training messages and 14 validation messages, checked all 4,092 stage-two masks, and compared the trainer’s loss and gradients on a two-row CPU fixture against independent scalar calculations. It inspected all 110 tensors in the exact historical warm checkpoint. Training and GPU scoring remain separate from this CPU check. [CPU receipt](joint_data/cpu-verification.json)
