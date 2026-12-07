"""Rebuild the standalone judge archive from the exact worker source ZIP."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measured_source_zip", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    raw = args.measured_source_zip.read_bytes()
    receipt = (HERE / "source.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != json.loads(receipt)["payload_sha256"]:
        p.error("Worker source archive digest differs")
    with zipfile.ZipFile(args.output, "w") as out:
        for name, data in (
            ("__main__.py", (HERE / "measure.py").read_bytes()),
            ("measured-source.zip", raw),
            ("source.json", receipt),
            ("train.yaml", (HERE / "train.yaml").read_bytes()),
        ):
            info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            out.writestr(info, data, compress_type=zipfile.ZIP_STORED)
