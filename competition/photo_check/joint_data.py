"""Reconstruct the fixed seed-113 VizWiz joins and serialize them with self-contained image bytes."""

import argparse
import hashlib
import json
import math
import shutil
import tempfile
from pathlib import Path

from native import DEFECTS, say
from sample import fetch_photos, joined_rows, load_annotations

HERE = Path(__file__).resolve().parent
META = HERE / "joint_data"
DIRECT = (
    "A blind photographer asks the question below. If people could answer it from this photo, proceed "
    "normally even if the photo is imperfect. Otherwise select a specific visible limitation that "
    "warrants interrupting the photographer: A = check focus or steadiness (blur); B = check excess brightness "
    "or glare; C = check for too little light; D = check whether the intended subject is in frame; "
    "E = check whether something blocks the camera; F = check rotation or orientation. "
    "Choose G to proceed normally if the question is answerable or none of those flaws is visible. "
    "Respond using only one letter. Question: "
)
SPLITS = json.loads((META / "splits.json").read_text())


def annotation(row):
    return str(int(row["answerable"])) + ":" + "".join(str(int(code in row["majority_flaws"])) for code in DEFECTS)


def collator_values(annotation_text):
    answerable, bits = annotation_text.split(":")
    if answerable not in ("0", "1") or len(bits) != 6 or set(bits) - {"0", "1"}:
        raise ValueError("Invalid answerability or six-flaw mask")
    return (
        [float(answerable == "0" and bit == "1") for bit in bits],
        [1.5 if answerable == "1" and bit == "1" else 1.0 for bit in bits],
    )


def training_example(row, image_dir):
    return {
        "images": [str(image_dir / row["image"])],
        "messages": [
            {"role": "user", "content": DIRECT + row["question"]},
            {"role": "assistant", "content": annotation(row)},
        ],
    }


def load_splits(names):
    archives, _ = load_annotations()
    try:
        full = joined_rows(archives, "train")
    finally:
        for archive in archives.values():
            archive.close()
    result = {}
    for split in names:
        seal = SPLITS[split]
        offset, size = seal["offset"], seal["rows"]
        rows = []
        labels = []
        for row in full[offset : offset + size]:
            majority = [code for code in DEFECTS if row["flaws"][code] >= 3]
            answerable = bool(row["answerable"])
            target = not answerable and bool(majority)
            rows.append({**row, "answerable": answerable, "majority_flaws": majority, "target": target})
            labels.append([row["image"], answerable, majority, target])
        digest = hashlib.sha256(json.dumps(labels, separators=(",", ":")).encode()).hexdigest()
        if len(rows) != size or digest != seal["label_sha256"]:
            raise ValueError("The source labels or input IDs differ in " + split)
        result[split] = rows
    ids = [r["image"] for rows in result.values() for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("A source ID appears in more than one split")
    return result


def fit_stats(rows):
    counts = [sum(not r["answerable"] and c in r["majority_flaws"] for r in rows) for c in DEFECTS]
    weights = [max(1.0, min(6.0, math.sqrt((len(rows) - n) / n))) for n in counts]
    expected = json.loads((META / "setup.json").read_text())
    if counts != expected["positive_counts"] or weights != expected["positive_weights"]:
        raise ValueError("Fit labels do not reproduce the recorded positive weights")
    return weights


def fetch_verified(rows, folder, split):
    folder.mkdir(parents=True, exist_ok=True)
    fetch_photos(folder, "train", rows)
    digest = hashlib.sha256("".join(row["jpg_sha256"] for row in rows).encode()).hexdigest()
    if digest != SPLITS[split]["images_sha256"]:
        raise ValueError("The JPEG bytes or order differ from the original " + split + " split")


def write_split(rows, images, path):
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    schema = pa.schema(
        [
            ("image_id", pa.string()),
            ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
            ("image_sha256", pa.string()),
            ("question", pa.string()),
            ("answerable", pa.bool_()),
            ("flaw_votes", pa.list_(pa.int16())),
            ("majority_flaws", pa.list_(pa.string())),
            ("target", pa.bool_()),
            ("training_annotation", pa.string()),
        ]
    )
    with pq.ParquetWriter(str(path), schema, compression="zstd") as writer:
        for start in range(0, len(rows), 16):
            chunk = []
            for row in rows[start : start + 16]:
                raw = (images / row["image"]).read_bytes()
                if hashlib.sha256(raw).hexdigest() != row["jpg_sha256"]:
                    raise ValueError("Image changed before serialization")
                chunk.append(
                    {
                        "image_id": row["image"],
                        "image": {"path": row["image"], "bytes": raw},
                        "image_sha256": row["jpg_sha256"],
                        "question": row["question"],
                        "answerable": row["answerable"],
                        "flaw_votes": [row["flaws"][k] for k in DEFECTS],
                        "majority_flaws": row["majority_flaws"],
                        "target": row["target"],
                        "training_annotation": annotation(row),
                    }
                )
            writer.write_table(pa.Table.from_pylist(chunk, schema=schema))


def export(splits, destination, scratch):
    if destination.exists():
        raise ValueError("Provide a new export directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        baked = Path(stage) / "dataset"
        data = baked / "data"
        data.mkdir(parents=True)
        for name, rows in splits.items():
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                fetch_verified(rows, Path(tmp), name)
                write_split(rows, Path(tmp), data / (name + ".parquet"))
        shutil.copyfile(HERE / "joint-dataset-card.md", baked / "README.md")
        shutil.copyfile(HERE / "data-sources.json", baked / "sources.json")
        from export_dataset import package as export_warm_data  # noqa: PLC0415

        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            warm = Path(tmp)
            export_warm_data(warm, warm / "warmup")
            shutil.copytree(warm / "warmup" / "data", baked / "warmup")
        baked.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify-labels", action="store_true")
    mode.add_argument("--export", type=Path)
    parser.add_argument("--scratch", type=Path, help="ephemeral scratch directory for photos")
    args = parser.parse_args()
    split_rows = load_splits(SPLITS)
    result = {"rows": {k: len(v) for k, v in split_rows.items()}, "positive_weights": fit_stats(split_rows["train"])}
    say("JOINT_INPUTS", result)
    if args.export:
        export(split_rows, args.export.resolve(), args.scratch)
