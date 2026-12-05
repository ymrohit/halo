"""Fetch six pinned public shards to caller-owned scratch with resumable range writes."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import hashlib
import json
import os
import time

import requests
from probe import PINS, get


def main(path):
    path.mkdir(parents=True, exist_ok=True)
    files = {}
    jobs = []
    for m, rev in PINS.items():
        publication = requests.get(
            f"https://huggingface.co/api/models/openai/{m}/revision/{rev}",
            params={"blobs": "true"},
            timeout=15,
        )
        publication.raise_for_status()
        j = publication.json()
        assert j["sha"] == rev
        d = path / m
        d.mkdir(exist_ok=True)
        for row in j["siblings"]:
            name = row["rfilename"]
            if not (name.startswith("model-") and name.endswith(".safetensors")):
                continue
            f = d / name
            size = row["size"]
            if not f.exists():
                with f.open("wb") as out:
                    out.truncate(size)
            assert f.stat().st_size == size
            files[m, name] = dict(size=size, sha256=row["lfs"]["sha256"])
            jobs.extend(
                (m, name, i, min(i + 2**24, size)) for i in range(0, size, 2**24)
            )
    assert len(files) == 6

    def save(j):
        m, name, start, end = j
        f = path / m / name
        stamp = path / "ranges" / m / name / str(start)
        stamp.parent.mkdir(parents=True, exist_ok=True)
        if stamp.is_file():
            return 0
        for k in range(4):
            try:
                data = get(m, name, start, end)
                break
            except (requests.RequestException, OSError, ValueError):
                if k == 3:
                    raise
                time.sleep(k + 1)
        with f.open("r+b", buffering=0) as out:
            if os.pwrite(out.fileno(), data, start) != len(data):
                raise OSError("incomplete range write")
        stamp.touch()
        return len(data)

    t = time.monotonic()
    with ThreadPoolExecutor(16) as pool:
        futures = [pool.submit(save, j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            f.result()
            if i % 100 == 0:
                print(
                    "ranges complete",
                    i,
                    "of",
                    len(jobs),
                    "seconds",
                    round(time.monotonic() - t),
                    flush=True,
                )
    for (m, name), details in files.items():
        with (path / m / name).open("rb") as f:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        if actual != details["sha256"]:
            retries = [job for job in jobs if job[:2] == (m, name)]
            for _, _, start, _ in retries:
                (path / "ranges" / m / name / str(start)).unlink(missing_ok=True)
            with ThreadPoolExecutor(16) as pool:
                list(pool.map(save, retries))
            with (path / m / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != details["sha256"]:
                    raise ValueError(f"upstream checksum mismatch: {m}/{name}")
    receipt = {f"{m}/{name}": v for (m, name), v in files.items()}
    (path / "verified.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("verified", sum(f["size"] for f in files.values()), "bytes", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("scratch", type=Path)
    main(p.parse_args().scratch)
