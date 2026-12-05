"""Exercise actual safetensors indices, adversarially different shard layouts and small stripes."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from safetensors.torch import load_file, save_file
import torch

from halo.models.gpt_oss_xor_teacher import _restore
from pack import pack


def split(tensors, to, n, reverse=False):
    to.mkdir()
    names = sorted(tensors, reverse=reverse)
    where = {}
    for i in range(n):
        part = names[i::n]
        f = f"model-{i + 1:05}-of-{n:05}.safetensors"
        save_file({k: tensors[k] for k in part}, to / f)
        where.update({k: f for k in part})
    (to / "model.safetensors.index.json").write_text(json.dumps({"weight_map": where}))


def expect(action, kind):
    try:
        action()
    except kind as failure:
        return str(failure)
    raise AssertionError("Expected " + kind.__name__)


p = argparse.ArgumentParser()
p.add_argument("base", type=Path)
p.add_argument("teacher", type=Path)
p.add_argument("result", type=Path)
args = p.parse_args()
base = load_file(args.base)
target = load_file(args.teacher)
with tempfile.TemporaryDirectory(prefix="halo-shard-test-") as tmp:
    t = Path(tmp)
    a, b = t / "student", t / "teacher"
    split(base, a, 2)
    split(target, b, 3, True)
    manifests = []
    for label, left, right, size in [
        ("unsharded", args.base, args.teacher, 1 << 20),
        ("shards37", a, b, 37),
        ("shards4093", a, b, 4093),
    ]:
        dest = t / label
        pack(left, right, dest, stripe_bytes=size)
        raw = (dest / "manifest.json").read_bytes()
        m = json.loads(raw)["tensors"]
        manifests.append((raw, (dest / "patches.bin").read_bytes()))
        for k, r in m.items():
            v = (
                _restore(base[k], r, dest / "patches.bin")
                if r["changed_bytes"]
                else base[k]
            )
            assert torch.equal(v.view(torch.uint8), target[k].view(torch.uint8))
    assert len(set(manifests)) == 1
    errors = {}
    ix = b / "model.safetensors.index.json"
    raw = ix.read_bytes()
    bad = json.loads(raw)
    names = list(bad["weight_map"])
    bad["weight_map"][names[0]] = bad["weight_map"][names[-1]]
    if bad["weight_map"][names[0]] == json.loads(raw)["weight_map"][names[0]]:
        bad["weight_map"][names[0]] = bad["weight_map"][names[len(names) // 2]]
    ix.write_text(json.dumps(bad))
    errors["wrong_shard_index"] = expect(lambda: pack(a, b, t / "invalid"), ValueError)
    ix.write_bytes(raw)
    bad = json.loads(raw)
    bad["weight_map"].pop(names[0])
    ix.write_text(json.dumps(bad))
    errors["missing_parameter_in_index"] = expect(
        lambda: pack(a, b, t / "invalid"), ValueError
    )
    ix.write_bytes(raw)
    bad_target = target.copy()
    one = next(k for k, v in target.items() if v.numel() > 2)
    bad_target[one] = bad_target[one].reshape(-1)[:-1].clone()
    save_file(bad_target, t / "shape.safetensors")
    errors["shape_mismatch"] = expect(
        lambda: pack(a, t / "shape.safetensors", t / "invalid"), ValueError
    )
    bad_target[one] = target[one].float()
    save_file(bad_target, t / "dtype.safetensors")
    errors["unexpected_dtype"] = expect(
        lambda: pack(a, t / "dtype.safetensors", t / "invalid"), ValueError
    )
    errors["existing_bundle"] = expect(
        lambda: pack(a, b, t / "shards37"), FileExistsError
    ).split("/")[-1]
    assert not (t / "invalid").exists()
    result = {
        "source_layouts": [
            "single file",
            "two indexed student shards",
            "three differently ordered indexed teacher shards",
        ],
        "stripe_bytes": [1 << 20, 37, 4093],
        "verified_tensors": len(base),
        "verified_tensor_bytes_per_run": sum(
            v.numel() * v.element_size() for v in base.values()
        ),
        "identical_manifest_bytes_across_layouts": True,
        "identical_patch_stream_across_layouts": True,
        "exact_tensor_reconstruction_all_three": True,
        "manifest_sha256": hashlib.sha256(manifests[0][0]).hexdigest(),
        "stream_sha256": hashlib.sha256(manifests[0][1]).hexdigest(),
        "stream_bytes": len(manifests[0][1]),
        "rejections": errors,
    }
    args.result.write_text(json.dumps(result, indent=2) + "\n")
