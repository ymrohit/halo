"""Write the full, self-contained Hugging Face training dataset on ephemeral storage."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from action_recipe import make_data
from sample import main as fetch


def package(work, out):
    from datasets import Image, Sequence, load_from_disk  # noqa: PLC0415

    fetch(work / "data", [1024, 0])
    rows = json.loads((work / "data/samples.json").read_text())["rows"]["train"]
    make_data(work, out, rows)
    data = load_from_disk(str(work / "ds"))
    (out / "data").mkdir(exist_ok=True)
    for split, ds in data.items():
        features = ds.features.copy()
        features["images"] = Sequence(Image(decode=False))

        def embed(batch):
            return {
                "images": [
                    [{"path": Path(p).name, "bytes": Path(p).read_bytes()} for p in group] for group in batch["images"]
                ]
            }

        included = ds.map(embed, batched=True, batch_size=16, features=features, writer_batch_size=16)
        included.to_parquet(str(out / "data" / f"{split}.parquet"), batch_size=16)
    shutil.copyfile(Path(__file__).with_name("dataset-card.md"), out / "README.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="halo-full-vizwiz-data-") as tmp:
        package(Path(tmp), args.out)
