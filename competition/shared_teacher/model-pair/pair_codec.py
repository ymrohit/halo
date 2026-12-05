"""Build and apply a symmetric, bounded-memory patch between the pinned public weight shards."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile, TemporaryDirectory
import time

import numpy as np
import zstandard as zstd

from probe import PINS

BLOCK = 1024 * 1024
NAMES = tuple(f"model-{i:05d}-of-00002.safetensors" for i in range(3))
MAGIC = b"GPTPAIR01"
DESC = struct.Struct("<BII")
SIDES = ("gpt-oss-20b", "gpt-oss-safeguard-20b")


def sha():
    return hashlib.sha256()


def compress_block(args):
    parent, child = args
    a, b = np.frombuffer(parent, "u1"), np.frombuffer(child, "u1")
    x = a ^ b
    c = zstd.ZstdCompressor(level=3)
    xor_zstd = c.compress(x)
    nonzero = x != 0
    mask = np.packbits(nonzero, bitorder="little")
    selected = c.compress(mask.tobytes() + x[nonzero].tobytes())
    lanes = c.compress(x[::2].tobytes() + x[1::2].tobytes())
    kind, payload = min(
        enumerate([xor_zstd, selected, lanes]), key=lambda kv: len(kv[1])
    )
    return (
        kind,
        payload,
        len(x),
        len(xor_zstd),
        len(c.compress(child)),
        int(nonzero.sum()),
    )


def build(scratch, pack):
    if pack.exists():
        raise FileExistsError(str(pack))
    with TemporaryDirectory(
        dir=pack.parent, prefix=".building-pair-"
    ) as scratch_parent:
        ready = Path(scratch_parent) / "archive"
        ready.mkdir()
        build_into(scratch, ready)
        ready.rename(pack)


def build_into(scratch, pack):
    origin = json.loads((scratch / "verified.json").read_text())
    report = dict(format=1, revisions=PINS, block_bytes=BLOCK, files={})
    timer = time.monotonic()
    with ThreadPoolExecutor(8) as pool:
        for name in NAMES:
            source = scratch / SIDES[0] / name
            target = scratch / SIDES[1] / name
            stats = dict(
                changed_bytes=0,
                xor_zstd_bytes=0,
                standalone_target_zstd_bytes=0,
                block_code_counts=[0, 0, 0],
            )
            assert (
                source.stat().st_size
                == target.stat().st_size
                == origin[SIDES[0] + "/" + name]["size"]
            )
            with (
                source.open("rb") as f,
                target.open("rb") as g,
                (pack / (name + ".pair")).open("xb") as out,
            ):
                out.write(MAGIC)
                while True:
                    batch = [
                        (a, g.read(len(a))) for _ in range(8) if (a := f.read(BLOCK))
                    ]
                    if not batch:
                        break
                    for kind, payload, n, xor_bytes, alone, changed in pool.map(
                        compress_block, batch
                    ):
                        out.write(DESC.pack(kind, n, len(payload)))
                        out.write(payload)
                        stats["block_code_counts"][kind] += 1
                        stats["changed_bytes"] += changed
                        stats["xor_zstd_bytes"] += xor_bytes + DESC.size
                        stats["standalone_target_zstd_bytes"] += alone + DESC.size
                assert not g.read(1)
            stats["patch_bytes"] = (pack / (name + ".pair")).stat().st_size
            stats["file_bytes"] = source.stat().st_size
            stats["sha256"] = [origin[s + "/" + name]["sha256"] for s in SIDES]
            with (pack / (name + ".pair")).open("rb") as obj:
                stats["patch_sha256"] = hashlib.file_digest(obj, "sha256").hexdigest()
            report["files"][name] = stats
            print(name, "patch bytes", stats["patch_bytes"], flush=True)
    report["build_seconds_including_comparator"] = time.monotonic() - timer
    (pack / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


def decode(kind, n, payload, parent):
    d = zstd.ZstdDecompressor()
    if len(parent) != n or not (0 < n <= BLOCK):
        raise ValueError("invalid shard or block size")
    frame_size = zstd.frame_content_size(payload)
    if not 0 <= frame_size <= n + (n + 7) // 8:
        raise ValueError("invalid decompressed size")
    raw = d.decompress(payload, max_output_size=n + (n + 7) // 8)
    if kind == 0:
        x = np.frombuffer(raw, "u1")
    elif kind == 1:
        split = (n + 7) // 8
        bits = np.unpackbits(np.frombuffer(raw[:split], "u1"), bitorder="little")[
            :n
        ].astype(bool)
        x = np.zeros(n, dtype="u1")
        x[bits] = np.frombuffer(raw[split:], "u1")
    elif kind == 2:
        x = np.empty(n, dtype="u1")
        y = np.frombuffer(raw, "u1")
        x[::2] = y[: (n + 1) // 2]
        x[1::2] = y[(n + 1) // 2 :]
    else:
        raise ValueError("unknown encoding")
    if x.size != n:
        raise ValueError("decoded length mismatch")
    return (x ^ np.frombuffer(parent, "u1")).tobytes()


def replay_file(info, source, patch, direction, destination=None):
    path = None
    try:
        with ExitStack() as stack:
            f = stack.enter_context(source.open("rb"))
            g = stack.enter_context(patch.open("rb"))
            writer = None
            if destination is not None:
                writer = stack.enter_context(
                    NamedTemporaryFile(dir=destination.parent, delete=False)
                )
                path = Path(writer.name)
            if g.read(len(MAGIC)) != MAGIC:
                raise ValueError("invalid file type")
            original, recovered = sha(), sha()
            remaining = info["file_bytes"]
            while remaining:
                kind, n, size = DESC.unpack(g.read(DESC.size))
                if n != min(remaining, BLOCK) or not 0 < size < BLOCK * 2:
                    raise ValueError("invalid block header")
                p = f.read(n)
                output = decode(kind, n, g.read(size), p)
                original.update(p)
                recovered.update(output)
                if writer:
                    writer.write(output)
                remaining -= n
            actual = [original.hexdigest(), recovered.hexdigest()]
            expected = [info["sha256"][direction], info["sha256"][1 - direction]]
            if actual != expected or f.read(1) or g.read(1):
                raise ValueError("source or reconstructed hash mismatch")
        if path is not None:
            os.link(path, destination)
        return actual
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def replay(pack, input_dir, side, output=None):
    receipt = json.loads((pack / "manifest.json").read_text())
    if receipt["revisions"] != PINS or set(receipt["files"]) != set(NAMES):
        raise ValueError("incompatible manifest")
    direction = SIDES.index(side)
    if output is not None and output.exists():
        raise FileExistsError(str(output))
    start = time.monotonic()

    def one(name):
        return name, replay_file(
            receipt["files"][name],
            input_dir / name,
            pack / (name + ".pair"),
            direction,
            (output / name) if output else None,
        )

    final = output
    with ExitStack() as stack:
        if final is not None:
            final.parent.mkdir(parents=True, exist_ok=True)
            tmp = stack.enter_context(
                TemporaryDirectory(dir=final.parent, prefix=".replay-pair-")
            )
            output = Path(tmp) / "weights"
            output.mkdir()
        with ThreadPoolExecutor(3) as pool:
            hashes = dict(pool.map(one, NAMES))
        if final is not None:
            output.rename(final)
    return dict(
        source_side=side, verified_sha256_pairs=hashes, seconds=time.monotonic() - start
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    ops = parser.add_subparsers(dest="operation", required=True)
    p = ops.add_parser("build")
    p.add_argument("scratch", type=Path)
    p.add_argument("pack", type=Path)
    p = ops.add_parser("replay")
    p.add_argument("pack", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("side", choices=SIDES)
    p.add_argument("--output", type=Path)
    p.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.operation == "build":
        build(args.scratch, args.pack)
    else:
        report = replay(args.pack, args.source, args.side, args.output)
        data = json.dumps(report, indent=2) + "\n"
        if args.receipt:
            args.receipt.write_text(data)
        print(data)
