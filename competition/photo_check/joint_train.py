"""Replay the seed-113 native Halo SFT continuation with the sealed seed-83 warm start."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import yaml
from action_inference import LETTERS, answer_tokens
from joint_data import DIRECT, HERE, META, collator_values, fetch_verified, fit_stats, load_splits, training_example
from native import MODEL, REV, say
from package_adapter import normalize
from run import stage_checkpoint

WARM_REPO = "YMRohit/halo-vizwiz-warm83"
WARM_REV = "828a87274671955de29608e577649b8ee031069b"
WARM_SHA = "297d4716b85d149dbe0bde3f14c1b3414d180fe3a04974f59349a97322d68659"


def main(work, output, warm, regenerated_warm):
    from datasets import Dataset, DatasetDict  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    if output.exists() or work.exists():
        raise ValueError("Provide new output and scratch directories")
    work.mkdir(parents=True)
    output.mkdir(parents=True)
    if warm is None and regenerated_warm is None:
        weight = Path(hf_hub_download(WARM_REPO, "adapter_model.safetensors", revision=WARM_REV))
    else:
        weight = (warm or regenerated_warm).resolve() / "adapter_model.safetensors"
    warm_digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    if regenerated_warm is None and warm_digest != WARM_SHA:
        raise ValueError("Warm-start SHA256 differs from the original measured training input")
    splits = load_splits(("train", "sanity"))
    pos_weight = fit_stats(splits["train"])
    dataset = {}
    for split, rows in splits.items():
        image_dir = work / "photos" / split
        fetch_verified(rows, image_dir, split)
        dataset["validation" if split == "sanity" else "train"] = Dataset.from_list(
            [training_example(row, image_dir) for row in rows]
        )
    DatasetDict(dataset).save_to_disk(str(work / "ds"))
    model_path = stage_checkpoint(work)
    cfg = yaml.safe_load((HERE / "joint-recipe.yaml").read_text())
    cfg.update(model_name_or_path=str(model_path), dataset=str(work / "ds"), output_dir=str(work / "trained"))
    (output / "train.yml").write_text(yaml.safe_dump(cfg))
    train(output, model_path, weight, pos_weight, cfg["max_steps"])
    packaged = normalize(output)
    report = {
        "warm_adapter_sha256": warm_digest,
        "original_warm_start": warm_digest == WARM_SHA,
        "recorded_seed": 113,
        "base_model": MODEL,
        "revision": REV,
        "replay": packaged,
        "original_final_sha256": json.loads((META / "artifact.json").read_text())["full_lora_sha256"],
    }
    (output / "replay.json").write_text(json.dumps(report, indent=2) + "\n")


def install_objective(trainer, token_ids, pos_weight):
    import torch  # noqa: PLC0415
    import torch.nn.functional as F  # noqa: PLC0415

    original_collator = trainer.data_collator

    def collate(examples):
        cleaned = []
        outcomes = []
        penalties = []
        for ex in examples:
            conversation = ex["history"]
            final = conversation[-1]
            assert final["role"] == "assistant"
            content = final["content"]
            annotation = (
                content if isinstance(content, str) else next(c["text"] for c in content if c.get("type") == "text")
            )
            targets, penalty = collator_values(annotation)
            outcomes.append(targets)
            penalties.append(penalty)
            # Replace all label metadata before Halo's ordinary image/text collation.
            tail = {"role": "assistant", "content": [{"type": "text", "text": "G"}]}
            cleaned.append({**ex, "history": [*conversation[:-1], tail]})
        batch = original_collator(cleaned)
        batch["joint_targets"] = torch.tensor(outcomes)
        batch["interruption_penalty"] = torch.tensor(penalties)
        return batch

    trainer.data_collator = collate
    trainer.model_accepts_loss_kwargs = False

    def compute(model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        payload = dict(inputs)
        targets = payload.pop("joint_targets")
        penalty = payload.pop("interruption_penalty")
        labels = payload.pop("labels")
        anchors = labels == token_ids[-1]
        assert torch.all(anchors.sum(dim=1) == 1)
        pos = anchors.long().argmax(dim=1) - 1
        assert torch.all(pos >= 0)
        keep, inverse = pos.unique(sorted=True, return_inverse=True)
        result = model(**payload, logits_to_keep=keep, use_cache=False)
        batch_ix = torch.arange(labels.shape[0], device=labels.device)
        selected = result.logits[batch_ix, inverse][:, token_ids].float()
        logits = selected[:, :6] - selected[:, 6:]
        loss = F.binary_cross_entropy_with_logits(
            logits,
            targets.to(logits),
            weight=penalty.to(logits),
            pos_weight=pos_weight.to(logits),
            reduction="mean",
        )
        return (loss, result) if return_outputs else loss

    trainer.compute_loss = compute


def train(output, model_path, warm_weight, weights, steps):
    import torch  # noqa: PLC0415
    from peft import get_peft_model_state_dict, set_peft_model_state_dict  # noqa: PLC0415
    from safetensors.torch import load_file  # noqa: PLC0415
    from transformers import AutoProcessor  # noqa: PLC0415

    sys.path.insert(0, str(HERE.parents[1]))
    from scripts.training import sft  # noqa: PLC0415

    processor = AutoProcessor.from_pretrained(model_path)
    _, _, token_ids = answer_tokens(processor, DIRECT, "What does this show?", LETTERS)
    pos_weight = torch.tensor(weights)

    def instrument(trainer, context, *args, **kwargs):
        m = trainer.accelerator.unwrap_model(trainer.model)
        state = load_file(str(warm_weight))
        assert len(state) == 110 and "default" in m.peft_config
        set_peft_model_state_dict(m, state, adapter_name="default")
        restored = get_peft_model_state_dict(m, adapter_name="default", save_embedding_layers=False)
        assert set(restored) == set(state) and all(
            torch.equal(restored[k].cpu().to(v.dtype), v) for k, v in state.items()
        )
        install_objective(trainer, token_ids, pos_weight)
        start = time.monotonic()
        report = trainer.train()
        assert trainer.state.global_step == steps
        m.save_pretrained(
            str(output / "adapter"),
            safe_serialization=True,
            save_embedding_layers=False,
        )
        trainer.state.save_to_json(str(output / "trainer-state.json"))
        detail = {
            "steps": trainer.state.global_step,
            "elapsed_seconds": time.monotonic() - start,
            "loss": report.training_loss,
            "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "trainable_parameters": m.get_nb_trainable_parameters()[0],
            "warm_start_verified_tensors": len(state),
            "torch_version": torch.__version__,
            "device": torch.cuda.get_device_name(),
        }
        (output / "training.json").write_text(json.dumps(detail, indent=2) + "\n")
        say("CEILING_TRAINED", detail)

    sft.run_trainer = instrument
    sys.argv = ["scripts/training/sft.py", str(output / "train.yml")]
    sft.main()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--warm", type=Path, help="directory with the exact original seed-83 LoRA")
    source.add_argument("--regenerated-warm", type=Path, help="directory from an independent from-base seed-83 rerun")
    args = p.parse_args()
    main(args.work.resolve(), args.output.resolve(), args.warm, args.regenerated_warm)
