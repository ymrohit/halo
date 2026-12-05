"""Fetch reproducible VizWiz samples, extracting only the selected JPEG ranges."""

import argparse
import hashlib
import io
import json
import struct
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = "https://vizwiz.cs.colorado.edu/VizWiz_final/"
SEED = "halo-retake-feasibility-v1"


class RemoteZip(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        response = requests.get(url, headers={"Range": "bytes=-1"}, timeout=30)
        assert response.status_code == 206
        self.length = int(response.headers["Content-Range"].split("/")[-1])
        self.position = 0

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = [0, self.position, self.length][whence] + offset
        return self.position

    def read(self, n=-1):
        end = self.length if n < 0 else min(self.length, self.position + n)
        if self.position >= end:
            return b""
        result = payload(self.url, self.position, end - 1)
        self.position = end
        return result


local = threading.local()


def payload(url, start, end):
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(4):
        try:
            r = local.session.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=30)
            if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                raise ValueError(f"Bad range HTTP {r.status_code} for {start}:{end}")
            return r.content
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise


def load_annotations():
    endpoints = {
        "vqa": "vqa_data/Annotations.zip",
        "quality": "image_quality/annotations.zip",
    }
    provenance = json.loads((Path(__file__).parent / "data-sources.json").read_text())
    expected = {
        "vqa": provenance["original_photos_and_vqa"]["annotation_archive_sha256"],
        "quality": provenance["quality_annotations"]["official_sha256"],
    }
    archives = {}
    hashes = {}
    for key, path in endpoints.items():
        r = requests.get(BASE + path, timeout=60)
        r.raise_for_status()
        hashes[key] = hashlib.sha256(r.content).hexdigest()
        if hashes[key] != expected[key]:
            raise ValueError(f"Source annotations changed for {key}")
        archives[key] = zipfile.ZipFile(io.BytesIO(r.content))
    return archives, hashes


def joined_rows(archives, split):
    name = split + ".json"
    q = json.loads(archives["vqa"].read(name))
    defects = {r["image"]: r for r in json.loads(archives["quality"].read(name))}
    rows = [
        {
            "image": r["image"],
            "question": r["question"],
            "answerable": int(r["answerable"]),
            "flaws": defects[r["image"]]["flaws"],
            "unrecognizable": defects[r["image"]]["unrecognizable"],
        }
        for r in q
        if r["image"] in defects
    ]
    rows.sort(key=lambda r: hashlib.sha256((SEED + r["image"]).encode()).hexdigest())
    return rows


def fetch_photos(folder, split, rows):
    if not rows:
        return
    url = BASE + "images/" + split + ".zip"
    remote = RemoteZip(url)
    with zipfile.ZipFile(remote) as archive:
        entries = {Path(i.filename).name: i for i in archive.infolist() if i.filename.endswith(".jpg")}

    def fetch(row):
        target = folder / row["image"]
        if not target.exists():
            info = entries[row["image"]]
            packet = payload(
                url,
                info.header_offset,
                min(info.header_offset + info.compress_size + 512, remote.length - 1),
            )
            assert packet[:4] == b"PK\x03\x04"
            name_size, extra_size = struct.unpack_from("<HH", packet, 26)
            offset = 30 + name_size + extra_size
            blob = packet[offset : offset + info.compress_size]
            if info.compress_type == zipfile.ZIP_DEFLATED:
                blob = zlib.decompress(blob, -15)
            assert len(blob) == info.file_size and zlib.crc32(blob) == info.CRC
            target.write_bytes(blob)
        row["jpg_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=20) as pool:
        list(pool.map(fetch, rows))


def main(folder, counts, val_skip=0, train_skip=0):
    folder.mkdir(exist_ok=True, parents=True)
    archives, hashes = load_annotations()
    samples = {}
    for split, count in zip(["train", "val"], counts, strict=False):
        rows = joined_rows(archives, split)
        start = val_skip if split == "val" else train_skip
        assert len(rows) >= start + count
        rows = rows[start : start + count]
        fetch_photos(folder, split, rows)
        samples[split] = rows
        (folder / "samples.json").write_text(json.dumps({"annotation_sha256": hashes, "rows": samples}))
        print(split, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--counts", nargs=2, type=int, default=[1024, 512])
    p.add_argument("--val-skip", type=int, default=0)
    a = p.parse_args()
    main(a.folder, a.counts, a.val_skip)
