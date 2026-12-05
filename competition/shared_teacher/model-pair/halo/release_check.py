"""Restore real released BF16 tensors from two read-only local safetensors layouts and compare a projection."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from halo.models.gpt_oss_xor_teacher import _restore
from pack import pack

NAMES = [
    "model.layers.0.input_layernorm.weight",
    "model.layers.0.post_attention_layernorm.weight",
    "model.layers.0.self_attn.v_proj.weight",
    "model.layers.0.self_attn.v_proj.bias",
    "model.layers.0.self_attn.sinks",
]


def sha(t):
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
    ).hexdigest()


def read(m):
    out = {}
    for f in sorted(m.glob("*.safetensors")):
        with safe_open(f, framework="pt") as store:
            for n in set(NAMES) & set(store.keys()):
                out[n] = store.get_tensor(n)
    assert set(out) == set(NAMES)
    return out


p = argparse.ArgumentParser()
p.add_argument("base", type=Path)
p.add_argument("teacher", type=Path)
p.add_argument("out", type=Path)
a = p.parse_args()
b, t = map(read, (a.base, a.teacher))
with tempfile.TemporaryDirectory(prefix="halo-real-bf16-") as d:
    root = Path(d)
    save_file(b, root / "b")
    save_file(t, root / "t")
    pack(root / "b", root / "t", root / "bundle")
    m = json.loads((root / "bundle/manifest.json").read_bytes())["tensors"]
    v = {}
    for n, r in m.items():
        v[n] = (
            _restore(b[n], r, root / "bundle/patches.bin")
            if r["changed_bytes"]
            else b[n]
        )
    assert all(sha(v[n]) == sha(t[n]) for n in NAMES)
    inputs = torch.randn(
        (3, b[NAMES[2]].shape[1]), generator=torch.Generator().manual_seed(271)
    ).bfloat16()
    linear = lambda weights: torch.nn.functional.linear(
        inputs, weights[NAMES[2]], weights[NAMES[3]]
    )
    got, original, base = (linear(pack) for pack in (v, t, b))
    assert torch.equal(got, original) and not torch.equal(got, base)
    o = {
        "sources": {
            "openai/gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
            "openai/gpt-oss-safeguard-20b": "8a11e17b25c973a24099d4016bf2e17dd7ec1574",
        },
        "input_sha256": sha(inputs),
        "base_projection": sha(base),
        "stock_teacher_projection": sha(original),
        "reconstructed_teacher_projection": sha(got),
        "stock_teacher_vs_base_max_abs": float((original - base).abs().max()),
        "projection_shape": list(got.shape),
        "total_tensor_bytes": sum(x["bytes"] for x in m.values()),
        "xor_stream_bytes": (root / "bundle/patches.bin").stat().st_size,
        "manifest_bytes": (root / "bundle/manifest.json").stat().st_size,
        "tensors": m,
    }
    a.out.write_text(json.dumps(o, indent=2) + "\n")
