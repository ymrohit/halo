"""Retain a distinct teacher's XOR bytes on CUDA while its dense base stays owned by the student."""

import hashlib
import zlib
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl
from torch import nn


@triton.jit(do_not_specialize=["count"])
def _scatter_xor(output, offsets, changes, count, BLOCK: tl.constexpr):
    lane = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    live = lane < count
    address = tl.load(offsets + lane, mask=live, other=0).to(tl.uint32).to(tl.int64)
    before = tl.load(output + address, mask=live, other=0)
    update = tl.load(changes + lane, mask=live, other=0)
    tl.store(output + address, before ^ update, mask=live)


@dataclass
class DeviceXor:
    offsets: torch.Tensor | None
    changes: torch.Tensor

    @classmethod
    def load(cls, path, record, base):
        if base.device.type != "cuda":
            raise ValueError("Device patch storage requires a CUDA base")
        size = base.numel() * base.element_size()
        count = record["changed_bytes"]
        if not 0 < count <= size <= 2**32 or size != record["bytes"]:
            raise ValueError("Incompatible byte range for the GPU patch")
        with path.open("rb") as f:
            f.seek(record["offset"])
            stored = f.read(record["length"])
        if hashlib.sha256(stored).hexdigest() != record["patch_sha256"]:
            raise ValueError("Frozen teacher patch checksum differs")
        raw = zlib.decompress(stored)
        del stored
        data = np.frombuffer(raw, dtype=np.uint8)
        offsets = None
        if record["mode"] == "sparse":
            if len(data) != count * 5:
                raise ValueError("Invalid encoded sparse length")
            offsets = np.frombuffer(raw, dtype="<u4", count=count)
            if int(offsets[-1]) >= size or np.any(offsets[1:] <= offsets[:-1]):
                raise ValueError("Sparse offsets must be sorted and in bounds")
            data = data[count * 4 :]
            if np.any(data == 0):
                raise ValueError("A stored sparse change is empty")
        elif record["mode"] == "dense":
            if len(data) != size or np.count_nonzero(data) != count:
                raise ValueError("Invalid encoded dense tensor")
        else:
            raise ValueError("Unknown stored XOR encoding")
        if 5 * count < size:
            if offsets is None:
                offsets = np.flatnonzero(data).astype("<u4")
                data = data[offsets]
        elif offsets is not None:
            dense = np.zeros(size, dtype=np.uint8)
            dense[offsets] = data
            data, offsets = dense, None

        def upload(arr):
            return torch.from_numpy(arr.copy()).to(base.device)

        return cls(None if offsets is None else upload(offsets), upload(data))

    def materialize(self, base):
        original = base.detach().view(torch.uint8).reshape(-1)
        if self.offsets is None:
            out = original.bitwise_xor(self.changes)
        else:
            out = original.clone()
            n = self.offsets.numel()
            _scatter_xor[(triton.cdiv(n, 256),)](
                out, self.offsets, self.changes, n, 256
            )
        return nn.Parameter(out.view(base.dtype).reshape_as(base), requires_grad=False)

    @property
    def nbytes(self):
        return self.changes.nbytes + (
            0 if self.offsets is None else self.offsets.nbytes
        )


def warm_sparse(device):
    """Compile the size-generic kernel before the first training step."""
    a = torch.zeros(1, dtype=torch.uint8, device=device)
    idx = torch.zeros(1, dtype=torch.uint32, device=device)
    _scatter_xor[(1,)](a, idx, a, 1, 256)
