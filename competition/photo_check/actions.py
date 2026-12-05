"""Reproduce the first-stage, seed-83 Halo training initialization."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from run import stage_checkpoint

HERE = Path(__file__).resolve().parent


def train_replay(work, out, seed):
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    from action_recipe import make_data, train  # noqa: PLC0415
    from package_adapter import normalize  # noqa: PLC0415
    from sample import main as fetch  # noqa: PLC0415

    repo = HERE.parents[1]
    sys.path.insert(0, str(repo))
    with ThreadPoolExecutor(1) as pool:
        inputs = pool.submit(fetch, work / "data", [1024, 0])
        (work / "model").symlink_to(stage_checkpoint(work), target_is_directory=True)
        inputs.result()
    train_rows = json.loads((work / "data/samples.json").read_text())["rows"]["train"]
    make_data(work, out, train_rows)
    train(work, out, seed)
    # Preserve the original trainer fields and set a portable, pinned public base.
    normalize(out / f"seed-{seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    train = parser.add_subparsers(dest="command", required=True).add_parser("train")
    train.add_argument("--seed", type=int, default=83)
    train.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="halo-warm-train-") as scratch:
        train_replay(Path(scratch), output, args.seed)
