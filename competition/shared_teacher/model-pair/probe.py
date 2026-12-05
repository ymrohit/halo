"""Stream matched, pinned GPT-OSS tensor pages and measure byte-exact delta coding."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import requests

PINS = {
    "gpt-oss-20b": "6cee5e81ee83917806bbde320786a8fb61efebee",
    "gpt-oss-safeguard-20b": "8a11e17b25c973a24099d4016bf2e17dd7ec1574",
}
WIDTH = 65536
SEED = "halo-dec05-checkpoint-v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def get(model, file, start=None, stop=None):
    url = f"https://huggingface.co/openai/{model}/resolve/{PINS[model]}/{file}"
    if start is not None:
        url += f"?pair_range={start}-{stop}"
    for attempt in range(4):
        try:
            headers = {} if start is None else {"Range": f"bytes={start}-{stop - 1}"}
            with requests.get(
                url, headers=headers, timeout=(8, 35), stream=True
            ) as res:
                res.raise_for_status()
                if start is None:
                    return res.json()
                if res.status_code != 206 or not res.headers[
                    "Content-Range"
                ].startswith(f"bytes {start}-{stop - 1}/"):
                    raise ValueError("range not honored")
                data = res.raw.read(stop - start + 1)
                if len(data) != stop - start:
                    raise ValueError("wrong size")
                return data
        except (requests.RequestException, OSError):
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def table(model):
    idx = get(model, "model.safetensors.index.json")["weight_map"]

    def header(file):
        n = int.from_bytes(get(model, file, 0, 8), "little")
        return file, (8 + n, json.loads(get(model, file, 8, 8 + n)))

    with ThreadPoolExecutor(3) as pool:
        headers = dict(pool.map(header, set(idx.values())))
    out = {}
    for key, file in sorted(idx.items()):
        start, h = headers[file]
        t = h[key]
        a, b = t["data_offsets"]
        out[key] = (file, start + a, b - a, t["dtype"], t["shape"])
    return out


def schedule(meta, confirm):
    for key, (_, _, size, dtype, _) in meta.items():
        pages = size // WIDTH
        large_table = key in ("model.embed_tokens.weight", "lm_head.weight")
        if confirm and size < 2 * WIDTH:
            continue
        n = min(8 if large_table else 1, max(1, pages))
        seen = set()
        for panel in range(2 if confirm else 1):
            if confirm and panel == 1 and pages <= len(seen):
                break
            take = min(n, max(1, pages) - len(seen))
            for i in range(take):
                salt = 0
                while True:
                    name = f"{SEED}/{panel}/{key}/{i}/{salt}"
                    j = int(digest(name.encode()), 16) % max(pages, 1)
                    if j not in seen:
                        break
                    salt += 1
                seen.add(j)
                if panel == int(confirm):
                    yield key, j * WIDTH, min(size, WIDTH), size, take, dtype


def bitpack(raw):
    bits = np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(-1, 8)
    return np.packbits(bits.T.copy()).tobytes()


def bitunpack(raw):
    bits = np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(8, -1)
    return np.packbits(bits.T.copy()).tobytes()


def order_float(bits, sign):
    return np.where((bits & sign) != 0, ~bits, bits ^ sign).astype(bits.dtype)


def unorder(bits, sign):
    return np.where((bits & sign) != 0, bits ^ sign, ~bits).astype(bits.dtype)


def nibbles(u):
    return np.stack((u & 15, u >> 4), axis=1).ravel()


def ordered_encode(p, t, key, dtype):
    a, b = np.frombuffer(p, np.uint8), np.frombuffer(t, np.uint8)
    if key.endswith("_blocks"):

        def order(x):
            return np.where(x >= 8, 15 - x, 8 + x).astype("u1")

        x = (order(nibbles(b)) - order(nibbles(a))) & 15
        return (x[::2] | (x[1::2] << 4)).tobytes()
    if dtype in ("BF16", "F32"):
        typ = "<u2" if dtype == "BF16" else "<u4"
        sign = 1 << (8 * np.dtype(typ).itemsize - 1)
        n = order_float(b.view(typ), sign) - order_float(a.view(typ), sign)
        return n.view("u1").reshape(len(n), -1).T.copy().tobytes()
    return (b - a).tobytes()


def ordered_decode(p, raw, key, dtype):
    a = np.frombuffer(p, np.uint8)
    if key.endswith("_blocks"):
        x = nibbles(a)
        y = (
            np.where(x >= 8, 15 - x, 8 + x).astype("u1")
            + nibbles(np.frombuffer(raw, np.uint8))
        ) & 15
        b = np.where(y >= 8, y - 8, 15 - y).astype("u1")
        return (b[::2] | (b[1::2] << 4)).tobytes()
    if dtype in ("BF16", "F32"):
        typ = "<u2" if dtype == "BF16" else "<u4"
        sign = 1 << (8 * np.dtype(typ).itemsize - 1)
        delta = (
            np.frombuffer(raw, "u1")
            .reshape(np.dtype(typ).itemsize, -1)
            .T.copy()
            .view(typ)
            .ravel()
        )
        return unorder(order_float(a.view(typ), sign) + delta, sign).tobytes()
    return (a + np.frombuffer(raw, "u1")).tobytes()


def score(p, t, key, dtype):
    import zstandard as zstd

    a, b = np.frombuffer(p, "u1"), np.frombuffer(t, "u1")
    x = (a ^ b).tobytes()
    e = ordered_encode(p, t, key, dtype)
    c = zstd.ZstdCompressor(level=3)
    payloads = {
        "raw": t,
        "xor": x,
        "xor_planes": bitpack(x),
        "ordered": e,
        "ordered_planes": bitpack(e),
    }
    sizes = {k: len(c.compress(v)) for k, v in payloads.items()}
    method = min(sizes, key=sizes.get)
    raw = zstd.ZstdDecompressor().decompress(c.compress(payloads[method]))
    if method in ("xor_planes", "ordered_planes"):
        raw = bitunpack(raw)
    output = (
        raw
        if method == "raw"
        else (
            (a ^ np.frombuffer(raw, "u1")).tobytes()
            if method.startswith("xor")
            else ordered_decode(p, raw, key, dtype)
        )
    )
    assert (
        output == t
        and ordered_decode(p, e, key, dtype) == t
        and bitunpack(bitpack(x)) == x
    )
    neg = (np.roll(a, min(4096, max(1, len(a) // 2))) ^ b).tobytes()
    chunks = len(x) // 4096
    same_pages = int(
        (np.frombuffer(x, "u1")[: 4096 * chunks].reshape(chunks, 4096) == 0)
        .all(1)
        .sum()
    )
    return dict(
        codec=method,
        chosen=1 + sizes[method],
        control=min(len(c.compress(neg)), len(c.compress(bitpack(neg)))),
        sizes=sizes,
        equal_bytes=int((a == b).sum()),
        equal_pages=same_pages,
        pages=chunks,
    )


def group(k):
    if k.endswith("_blocks"):
        return "MXFP4 blocks"
    if k.endswith("_scales"):
        return "MXFP4 scales"
    if k in ("lm_head.weight", "model.embed_tokens.weight"):
        return "embeddings and output"
    if "self_attn." in k and k.endswith("weight"):
        return "attention projections"
    return "other"


def main(path, confirm):
    with ThreadPoolExecutor(2) as pool:
        maps = list(pool.map(table, PINS))
    assert maps[0].keys() == maps[1].keys()
    assert all(maps[0][k][2:] == maps[1][k][2:] for k in maps[0])

    def measure(job):
        key, offset, width, total, n, dtype = job
        parts = []
        for model, meta in zip(PINS, maps):
            file, start, *_ = meta[key]
            parts.append(get(model, file, start + offset, start + offset + width))
        return dict(
            key=key,
            offset=offset,
            width=width,
            total=total,
            windows=n,
            group=group(key),
            hashes=list(map(digest, parts)),
            **score(*parts, key, dtype),
        )

    jobs = list(schedule(maps[0], confirm))
    with ThreadPoolExecutor(20) as pool:
        rows = list(pool.map(measure, jobs))

    def summarize(rs):
        ans = Counter()
        for r in rs:
            f = r["total"] / r["windows"] / r["width"]
            for k, val in {
                "native": r["width"],
                "chosen": r["chosen"],
                "shifted_control": r["control"],
                "identical_bytes": r["equal_bytes"],
                "identical_4k_page_bytes": r["equal_pages"] * 4096,
                **r["sizes"],
            }.items():
                ans[k] += f * val
        return {k: round(v) for k, v in ans.items()}

    results = {
        "pins": PINS,
        "confirmation": confirm,
        "windows": len(rows),
        "source_tensor_count": len(maps[0]),
        "sample_target_bytes": sum(r["width"] for r in rows),
        "estimated_bytes": summarize(rows),
        "groups": {
            g: summarize([r for r in rows if r["group"] == g])
            for g in sorted({r["group"] for r in rows})
        },
        "rows": rows,
    }
    path.write_text(json.dumps(results, indent=1) + "\n")
    print(
        json.dumps(
            {k: v for k, v in results.items() if k not in ("rows", "pins")}, indent=1
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("result", type=Path)
    p.add_argument("--confirm", action="store_true")
    args = p.parse_args()
    main(args.result, args.confirm)
