"""Create the fixed two-task VizWiz dataset and train the named-warning Halo LoRA."""

import collections
import hashlib
import json
import math
import sys
import time
from pathlib import Path

from action_inference import ACTION_PROMPT, CODES, LETTERS
from native import DEFECTS, PROMPT, say, target


def make_data(work, out, rows):
    from datasets import Dataset, DatasetDict  # noqa: PLC0415

    train = rows[:-4]
    counts = collections.Counter(code for r in train for code in DEFECTS if r["flaws"][code] >= 3)
    weights = {k: min(2.0, math.sqrt(max(counts.values()) / n)) if n >= 10 else 1.0 for k, n in counts.items()}

    def make(split):
        records = []

        def add(row, prompt, answer):
            records.append(
                {
                    "images": [str(work / "data" / row["image"])],
                    "messages": [
                        {"role": "user", "content": prompt + row["question"]},
                        {"role": "assistant", "content": answer},
                    ],
                }
            )

        for row in split:
            # Two binary rows and positive and negative reason rows keep both skills present.
            for _ in range(2):
                add(row, PROMPT, "Yes" if target(row) else "No")
            matches = [k for k in DEFECTS if row["flaws"][k] >= 3]
            for k in matches or ["NONE"]:
                add(row, ACTION_PROMPT, LETTERS[CODES.index(k)])
                rate = weights.get(k, 1) - 1
                value = int.from_bytes(hashlib.sha256((row["image"] + k).encode()).digest()[:8], "big") / 2**64
                if value < rate:
                    add(row, ACTION_PROMPT, LETTERS[CODES.index(k)])
        return Dataset.from_list(records)

    ds = DatasetDict(train=make(train), validation=make(rows[-4:]))
    ds.save_to_disk(str(work / "ds"))
    out.mkdir(exist_ok=True, parents=True)
    (out / "training-summary.json").write_text(
        json.dumps(
            {
                "training_source": len(train),
                "records": len(ds["train"]),
                "majority_frequency": counts,
                "reason_oversampling": weights,
                "source_photos_sha256": hashlib.sha256("\n".join(r["image"] for r in train).encode()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )


def train(work, out, seed):
    import torch  # noqa: PLC0415
    import yaml  # noqa: PLC0415

    from scripts.training import sft  # noqa: PLC0415

    cfg = yaml.safe_load((Path(__file__).parent / "action-recipe.yaml").read_text())
    cfg.update(
        model_name_or_path=str(work / "model"),
        dataset=str(work / "ds"),
        output_dir=str(work / f"trained-{seed}"),
        seed=seed,
        data_seed=seed,
        max_steps=384,
    )
    dest = out / f"seed-{seed}"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "train.yml").write_text(yaml.safe_dump(cfg))

    def instrument(trainer, context, *args, **kwargs):
        start = time.monotonic()
        result = trainer.train()
        model = trainer.accelerator.unwrap_model(trainer.model)
        assert trainer.state.global_step == 384
        model.save_pretrained(str(dest / "adapter"), safe_serialization=True, save_embedding_layers=False)
        trainer.state.save_to_json(str(dest / "trainer-state.json"))
        hardware = {
            "seed": seed,
            "steps": 384,
            "seconds": time.monotonic() - start,
            "loss": result.training_loss,
            "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "trainable_parameters": model.get_nb_trainable_parameters()[0],
        }
        (dest / "training-metrics.json").write_text(json.dumps(hardware, indent=2) + "\n")
        say("ACTION_TRAINED", hardware)

    sft.run_trainer = instrument
    sys.argv = ["scripts/training/sft.py", str(dest / "train.yml")]
    sft.main()
