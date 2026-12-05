"""Run one pinned Halo Gemma VLM SFT job and score both checkpoints on the same photos."""

import contextlib
import json
import shutil
import sys
import time
from pathlib import Path

MODEL = "google/gemma-4-26B-A4B-it"
REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
HALO = "f08583f65e4bb927f0f3d61d6d16daaa01ef7824"
DEFECTS = ("BLR", "BRT", "DRK", "FRM", "OBS", "ROT")
PROMPT = "A blind photographer asks the following question about this photo. Assess whether it is likely that people could not answer it AND the photo has a substantial visible flaw in focus, exposure, framing, obstruction or rotation. Reply Yes or No. Question: "


def target(row):
    return (not row["answerable"]) and max(row["flaws"][k] for k in DEFECTS) >= 3


def say(tag, value):
    print("VIZ_" + tag + " " + json.dumps(value, sort_keys=True), flush=True)


def configure_checkpoint(source, checkpoint):
    checkpoint.mkdir(exist_ok=True)
    for file in source.iterdir():
        if file.is_file() and file.name != "processor_config.json":
            (checkpoint / file.name).symlink_to(file.resolve())
    settings = json.loads((source / "processor_config.json").read_text())
    settings["image_seq_length"] = 70
    settings["image_processor"].update(max_soft_tokens=70, image_seq_length=70)
    (checkpoint / "processor_config.json").write_text(json.dumps(settings))


def prepare(work, validation_count=512):
    from concurrent.futures import ThreadPoolExecutor

    import yaml
    from datasets import Dataset, DatasetDict
    from huggingface_hub import snapshot_download
    from sample import main as fetch_images

    raw = work / "data"
    raw.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as ex:
        data = ex.submit(fetch_images, raw, [1024, validation_count], 1024)
        weights = ex.submit(
            snapshot_download,
            MODEL,
            revision=REV,
            allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model"],
            ignore_patterns=["original/*", "*/*safetensors"],
        )
        data.result()
        source = Path(weights.result())
    # The local config chooses the same visual token budget for every evaluation and training input.
    checkpoint = work / "model"
    configure_checkpoint(source, checkpoint)
    package = json.loads((raw / "samples.json").read_text())
    rows = package["rows"]["train"]

    def records(group):
        return Dataset.from_list(
            [
                {
                    "images": [str(raw / r["image"])],
                    "messages": [
                        {"role": "user", "content": PROMPT + r["question"]},
                        {"role": "assistant", "content": "Yes" if target(r) else "No"},
                    ],
                }
                for r in group
            ]
        )

    dataset = work / "ds"
    # Some Halo loaders require an eval split even with eval_strategy=no. A disjoint four-row
    # train-only diagnostic is supplied; the 1,024 labeled training records remain the source.
    DatasetDict({"train": records(rows[:-4]), "validation": records(rows[-4:])}).save_to_disk(str(dataset))
    cfg = yaml.safe_load((Path(__file__).parent / "recipe.yaml").read_text())
    cfg.update(model_name_or_path=str(checkpoint), dataset=str(dataset), output_dir=str(work / "trained"))
    (work / "train.yml").write_text(yaml.safe_dump(cfg))
    return package


def predict_scores(m, p, rows, photo_dir, modes):
    import torch
    from PIL import Image, ImageOps

    p.tokenizer.padding_side = "left"
    m.eval()

    def render(row, ans):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": PROMPT + row["question"]},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": ans}]},
        ]
        return p.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    def eval_batch(group):
        texts = []
        cols = []
        imgs = []
        for r in group:
            a, b = [render(r, ans) for ans in ("Yes", "No")]
            ta, tb = [p.tokenizer(t, add_special_tokens=False)["input_ids"] for t in (a, b)]
            diff = next(i for i, (x, y) in enumerate(zip(ta, tb, strict=False)) if x != y)
            rel = diff - len(ta) - 1
            assert ta[diff + 1 :] == tb[diff + 1 :] and rel >= -16
            cols.append((rel, ta[diff], tb[diff]))
            texts.append(a)
            with Image.open(photo_dir / r["image"]) as im:
                imgs.append([ImageOps.exif_transpose(im).convert("RGB")])
        inputs = p(
            images=imgs,
            text=texts,
            padding=True,
            add_special_tokens=False,
            return_tensors="pt",
        )
        batch = inputs.to(m.device)
        # For a causal likelihood the answer token cannot affect its preceding logit.
        scores = []
        for tag in modes:
            with (
                m.disable_adapter() if tag == "disabled_adapter" else contextlib.nullcontext(),
                torch.inference_mode(),
            ):
                logits = m(**batch, logits_to_keep=16, use_cache=False).logits.float()
                scores.append(
                    [float((logits[i, pos, yes] - logits[i, pos, no]).item()) for i, (pos, yes, no) in enumerate(cols)]
                )
        return scores

    all_scores = [[] for _ in modes]
    for i in range(0, len(rows), 4):
        pair = eval_batch(rows[i : i + 4])
        for a, b in zip(all_scores, pair, strict=False):
            a.extend(b)
        if i % 128 == 0:
            say("EVAL_ROWS", i)
    return all_scores


def score_models(m, p, rows, photo_dir, modes):
    import numpy as np
    from sklearn.metrics import average_precision_score

    all_scores = predict_scores(m, p, rows, photo_dir, modes)
    out = {}
    y = np.array([target(r) for r in rows])
    answerable = np.array([r["answerable"] for r in rows])
    for tag, preds in zip(modes, all_scores, strict=False):
        a = np.array(preds)
        selected = np.argsort(-a, kind="stable")[: len(y) // 5]
        out[tag] = {
            "caught": int(y[selected].sum()),
            "flagged_answerable": int(answerable[selected].sum()),
            "average_precision": float(average_precision_score(y, a)),
            "finite": bool(np.isfinite(a).all()),
        }
    return out, all_scores


def evaluate(trainer, work, output, seed=37):
    from transformers import AutoProcessor

    rows = json.loads((work / "data/samples.json").read_text())["rows"]["val"]
    processor = AutoProcessor.from_pretrained(str(work / "model"))
    model = trainer.accelerator.unwrap_model(trainer.model)
    out, all_scores = score_models(model, processor, rows, work / "data", ("disabled_adapter", "halo"))
    out["base"] = out.pop("disabled_adapter")
    y = [target(r) for r in rows]
    result = {
        "model": MODEL,
        "model_revision": REV,
        "halo": HALO,
        "trained_steps": trainer.state.global_step,
        "seed": seed,
        "validation": len(rows),
        "target_cases": sum(y),
        "budget": len(rows) // 5,
        "metrics": out,
        "predictions": [
            {
                "image": r["image"],
                "target": bool(label),
                "answerable": bool(r["answerable"]),
                "base_logit": b,
                "adapted_logit": a,
            }
            for r, label, b, a in zip(rows, y, *all_scores, strict=False)
        ],
    }
    (output / "native-result.json").write_text(json.dumps(result, indent=2) + "\n")
    say("RESULT", out)


def train(work, output, seed=37, after_eval=None):
    import torch

    from scripts.training import sft

    def instrument(trainer, context, *args, **kwargs):
        started = time.monotonic()
        report = trainer.train()
        model = trainer.accelerator.unwrap_model(trainer.model)
        assert hasattr(model, "peft_config") and trainer.state.global_step == 128
        model.save_pretrained(
            str(output / "adapter"),
            safe_serialization=True,
            save_embedding_layers=False,
        )
        trainer.state.save_to_json(str(output / "trainer-state.json"))
        shutil.copyfile(work / "train.yml", output / "train.yml")
        say(
            "TRAINED",
            {
                "steps": trainer.state.global_step,
                "seconds": time.monotonic() - started,
                "loss": report.training_loss,
                "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
            },
        )
        evaluate(trainer, work, output, seed=seed)
        if after_eval is not None:
            after_eval(trainer)

    sft.run_trainer = instrument
    sys.argv = ["scripts/training/sft.py", str(work / "train.yml")]
    sft.main()
