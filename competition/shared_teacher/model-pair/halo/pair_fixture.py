"""Make a distinct sparsely changed BF16 teacher; weights remain ordinary safetensors for stock Halo."""

import argparse
from pathlib import Path
from safetensors.torch import load_file, save_file
import torch

p = argparse.ArgumentParser()
p.add_argument("fixture", type=Path)
args = p.parse_args()
root = args.fixture
weights = load_file(root / "student/model.safetensors")
g = torch.Generator().manual_seed(971)
for name, t in weights.items():
    if ("layers.0." in name and "proj" not in name) or name.startswith("model.norm"):
        continue
    view = t.reshape(-1)
    indices = torch.randperm(view.numel(), generator=g)[: max(1, view.numel() // 45)]
    view[indices] = (
        view[indices].float() + torch.randn(len(indices), generator=g) * 0.19
    ).to(t.dtype)
save_file(weights, root / "teacher/model.safetensors", metadata={"format": "pt"})
