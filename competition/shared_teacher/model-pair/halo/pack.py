"""Pack exact BF16 XOR patches from two safetensors files or differently sharded indexed directories."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zlib

import numpy as np
from safetensors import safe_open


@dataclass(frozen=True)
class Extent:
    file: Path
    offset: int
    size: int
    shape: tuple[int, ...]


def header(file):
    # The Rust safetensors reader validates header size, dtype, shape, contiguous offsets and file length.
    with safe_open(file, framework="np") as model:
        keys = set(model.keys())
    with file.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        table = json.loads(f.read(n))
    table.pop("__metadata__", None)
    if set(table) != keys:
        raise ValueError(f"Safetensors header mismatch in {file.name}")
    out = {}
    for name, entry in table.items():
        if entry["dtype"] != "BF16":
            raise ValueError(
                f"Only raw BF16 tensors are supported: {name} is {entry['dtype']}"
            )
        start, end = entry["data_offsets"]
        out[name] = Extent(file, 8 + n + start, end - start, tuple(entry["shape"]))
    return out


def layout(source):
    source = Path(source)
    if source.is_file():
        return header(source)
    index = source / "model.safetensors.index.json"
    if not index.is_file():
        return header(source / "model.safetensors")
    mapping = json.loads(index.read_bytes())["weight_map"]
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Invalid or empty safetensors weight_map")
    result = {}
    for shard in sorted(set(mapping.values())):
        f = (source / shard).resolve()
        if not f.is_relative_to(source.resolve()) or f.suffix != ".safetensors":
            raise ValueError(f"Unexpected shard path {shard}")
        found = header(f)
        assigned = {name for name, where in mapping.items() if where == shard}
        if set(found) != assigned:
            raise ValueError(f"Weight index does not describe {shard} exactly")
        result.update(found)
    return result


def stripes(a, b, size):
    with a.file.open("rb") as first, b.file.open("rb") as second:
        first.seek(a.offset)
        second.seek(b.offset)
        for start in range(0, a.size, size):
            want = min(a.size - start, size)
            left, right = first.read(want), second.read(want)
            if len(left) != want or len(right) != want:
                raise ValueError("Source file changed during packing")
            yield (
                start,
                left,
                right,
                np.bitwise_xor(np.frombuffer(left, "u1"), np.frombuffer(right, "u1")),
            )


def sparse_candidate(a, b, stripe, delta_sha, writer):
    compressor = zlib.compressobj(3)
    word = "<u4" if a.size <= 2**32 else "<u8"
    # The existing runtime format places all offsets before their values. Reread to avoid buffering either plane.
    for offsets in (True, False):
        verification = hashlib.sha256()
        for start, _, _, delta in stripes(a, b, stripe):
            verification.update(delta)
            indices = np.flatnonzero(delta)
            chunk = (
                (indices + start).astype(word).tobytes()
                if offsets
                else delta[indices].tobytes()
            )
            writer.write(compressor.compress(chunk))
        if verification.digest() != delta_sha:
            raise ValueError("Source changed between dense and sparse encoding")
    writer.write(compressor.flush())


def encode(a, b, out, stripe, temporary):
    pos = out.tell()
    dense = zlib.compressobj(3)
    base_sha = hashlib.sha256()
    target_sha = hashlib.sha256()
    delta_sha = hashlib.sha256()
    packed_sha = hashlib.sha256()
    changed = 0

    def emit(block):
        out.write(block)
        packed_sha.update(block)

    for _, left, right, delta in stripes(a, b, stripe):
        base_sha.update(left)
        target_sha.update(right)
        delta_sha.update(delta)
        changed += int(np.count_nonzero(delta))
        emit(dense.compress(delta))
    emit(dense.flush())
    rec = {
        "dtype": "torch.bfloat16",
        "shape": list(a.shape),
        "base_sha256": base_sha.hexdigest(),
        "target_sha256": target_sha.hexdigest(),
        "changed_bytes": changed,
        "bytes": a.size,
    }
    if not changed:
        out.seek(pos)
        out.truncate()
        return rec
    length = out.tell() - pos
    mode = "dense"
    if changed <= a.size // 5:
        with tempfile.TemporaryFile(dir=temporary) as sp:
            sparse_candidate(a, b, stripe, delta_sha.digest(), sp)
            if sp.tell() <= length:
                mode = "sparse"
                length = sp.tell()
                sp.seek(0)
                out.seek(pos)
                packed_sha = hashlib.sha256()
                while part := sp.read(stripe):
                    emit(part)
                out.truncate()
    rec.update(
        mode=mode, offset=pos, length=length, patch_sha256=packed_sha.hexdigest()
    )
    return rec


@contextmanager
def lock_destination(path):
    lock = path.parent / ("." + path.name + ".pack.lock")
    with lock.open("x"):
        try:
            yield
        finally:
            lock.unlink()


def pack(base, teacher, directory, *, stripe_bytes=1 << 20):
    directory = Path(directory)
    if not 1 <= stripe_bytes <= 16 << 20:
        raise ValueError("stripe_bytes must be between 1 byte and 16 MiB")
    left, right = layout(base), layout(teacher)
    if left.keys() != right.keys():
        raise ValueError("Checkpoint parameter names differ")
    for k, a in left.items():
        if a.shape != right[k].shape or a.size != right[k].size:
            raise ValueError(f"Parameter shape or byte size differs: {k}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with (
        lock_destination(directory),
        tempfile.TemporaryDirectory(
            dir=directory.parent, prefix=".xor-pack-"
        ) as parent,
    ):
        if directory.exists():
            raise FileExistsError(directory)
        dest = Path(parent) / "bundle"
        dest.mkdir()
        with (dest / "patches.bin").open("wb") as out:
            tensors = {
                k: encode(left[k], right[k], out, stripe_bytes, dest)
                for k in sorted(left)
            }
        (dest / "manifest.json").write_text(
            json.dumps(
                {"format": "halo-gptoss-xor-v1", "tensors": tensors}, sort_keys=True
            )
            + "\n"
        )
        os.rename(dest, directory)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "teacher", "bundle"):
        p.add_argument(name, type=Path)
    p.add_argument("--stripe-bytes", type=int, default=1 << 20)
    a = p.parse_args()
    pack(a.base, a.teacher, a.bundle, stripe_bytes=a.stripe_bytes)
