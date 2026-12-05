"""Verify original input joins, four photo round trips, warm weights and per-token loss on CPU."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from action_recipe import make_data
from datasets import load_from_disk
from huggingface_hub import hf_hub_download
from joint_data import SPLITS, annotation, collator_values, fit_stats, load_splits, write_split
from joint_train import WARM_REPO, WARM_REV, WARM_SHA, install_objective
from native import say
from safetensors import safe_open
from sample import fetch_photos


def verify(warm_path, out):
    splits = load_splits(SPLITS)
    weights = fit_stats(splits["train"])

    def sha(b):
        return hashlib.sha256(b).hexdigest()

    sample_sizes = {}
    with tempfile.TemporaryDirectory(prefix="halo-seed113-cpu-") as temporary:
        tmp = Path(temporary)
        make_data(tmp, tmp, splits["train"][:1024])
        warmset = load_from_disk(str(tmp / "ds"))
        warm_sizes = {n: len(d) for n, d in warmset.items()}
        assert warm_sizes["train"] == 3479
        photos = [rows[0] for rows in splits.values()]
        fetch_photos(tmp, "train", photos)
        for name, photo in zip(splits, photos, strict=True):
            assert photo["jpg_sha256"] == SPLITS[name]["first_jpeg_sha256"]
            path = tmp / (name + ".parquet")
            write_split([photo], tmp, path)
            [row] = pq.read_table(path).to_pylist()
            assert row["question"] == photo["question"] and sha(row["image"]["bytes"]) == photo["jpg_sha256"]
            assert row["image_id"] == row["image"]["path"] == photo["image"]
            assert row["training_annotation"] == annotation(photo)
            assert row["flaw_votes"] == [photo["flaws"][k] for k in ["BLR", "BRT", "DRK", "FRM", "OBS", "ROT"]]
            sample_sizes[name] = len(row["image"]["bytes"])
    original = []

    def collator(items):
        original.extend(items)
        return {"labels": torch.tensor([[-100, -100, -100, 8, -100], [-100, -100, 8, -100, -100]])}

    trainer = SimpleNamespace(data_collator=collator)
    tokens = [2, 3, 4, 5, 6, 7, 8]
    install_objective(trainer, tokens, torch.tensor(weights))
    examples = [
        {"history": [{"role": "user", "content": "fixed question"}, {"role": "assistant", "content": a}]}
        for a in ["0:101010", "1:010101"]
    ]
    batch = trainer.data_collator(examples)
    assert all(row["history"][-1]["content"] == [{"type": "text", "text": "G"}] for row in original)
    assert batch["joint_targets"].tolist() == [[1, 0, 1, 0, 1, 0], [0, 0, 0, 0, 0, 0]]
    assert batch["interruption_penalty"].tolist() == [[1] * 6, [1, 1.5, 1, 1.5, 1, 1.5]]
    z = (
        torch.arange(2 * 5 * 10, dtype=torch.float64)
        .reshape(2, 5, 10)
        .mul(0.043)
        .sin()
        .float()
        .detach()
        .requires_grad_()
    )

    class Model:
        def __call__(self, logits_to_keep, use_cache):
            assert not use_cache
            return SimpleNamespace(logits=z[:, logits_to_keep, :])

    loss = trainer.compute_loss(Model(), batch)
    expected = []
    for i, (pos, qs, ps) in enumerate(zip([2, 1], batch["joint_targets"], batch["interruption_penalty"], strict=True)):
        for k in range(6):
            margin = z[i, pos, tokens[k]] - z[i, pos, 8]
            expected.append(F.softplus(-margin) * weights[k] if qs[k] else F.softplus(margin) * ps[k])
    reference = torch.stack(expected).mean()
    assert torch.allclose(loss, reference, atol=1e-7)
    reference_grad = torch.autograd.grad(reference, z)[0]
    loss.backward()
    assert torch.allclose(z.grad, reference_grad, atol=1e-7)
    assert z.grad.abs().sum() > 0 and not z.grad[:, 0, :].any()
    for row in splits["train"]:
        y, penalty = collator_values(annotation(row))
        assert bool(sum(y)) == row["target"] and all(v in (1.0, 1.5) for v in penalty)
    warm = (
        warm_path / "adapter_model.safetensors"
        if warm_path
        else Path(hf_hub_download(WARM_REPO, "adapter_model.safetensors", revision=WARM_REV))
    )
    assert sha(warm.read_bytes()) == WARM_SHA
    with safe_open(warm, framework="pt", device="cpu") as f:
        tensors = len(f.keys())
    assert tensors == 110
    receipt = {
        "kind": "local CPU input and objective verification",
        "no_new_fitting_or_cuda": True,
        "source_rows": {k: len(v) for k, v in splits.items()},
        "official_labels_and_order_checked": True,
        "positive_weights": weights,
        "checked_masks": len(splits["train"]),
        "preserved_jpeg_bytes_by_split_for_one_verified_parquet_row": sample_sizes,
        "stored_original_photos": 0,
        "objective_fixture": {
            "examples": 2,
            "multi_label_and_answerable_penalty": True,
            "causal_positions": [2, 1],
            "actual_loss": float(loss.detach()),
            "manual_softplus_loss": float(reference.detach()),
            "gradient_checked": True,
        },
        "stage_one_message_rows": warm_sizes,
        "warm_tensors": tensors,
        "warm_sha256": sha(warm.read_bytes()),
        "cpu_torch": torch.__version__,
    }
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    say("JOINT_CPU_VERIFICATION", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", type=Path, help="original warm adapter directory; defaults to the pinned Hub file")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.warm, args.out)
