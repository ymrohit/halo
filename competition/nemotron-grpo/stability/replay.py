"""Rebuild the two measured trees and replay the optimizer audit on one eight-H200 node."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent


def git(cwd, *args):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check-sources", action="store_true", help="reconstruct both trees and verify harness checksums on CPU"
    )
    cli.add_argument("--output", type=Path, help="new file path for replayed records.json.gz")
    cli.add_argument(
        "--seconds",
        type=int,
        default=1025,
        help="trainer and preparation time budget, matching the historical run by default",
    )
    args = cli.parse_args()
    if not args.check_sources and (args.output is None or args.output.exists() or args.seconds < 1):
        cli.error("A GPU run needs a new --output file and a positive --seconds value.")
    receipt = json.loads((HERE / "receipt.json").read_bytes())
    with tempfile.TemporaryDirectory(prefix="nemotron-stability-") as work:
        root = Path(work)
        stock = root / "stock"
        candidate = root / "candidate"
        git(root, "clone", "--quiet", "--shared", "--no-checkout", str(REPO), str(stock))
        git(stock, "checkout", "--quiet", "--detach", receipt["stock"])
        git(stock, "worktree", "add", "--quiet", "--detach", str(candidate), receipt["candidate"])
        assert (
            git(stock, "rev-parse", "HEAD") == receipt["stock"]
            and git(candidate, "rev-parse", "HEAD") == receipt["candidate"]
        )
        with zipfile.ZipFile(HERE / "measured-code.zip") as zipped:
            assert (
                set(zipped.namelist())
                == set(receipt["measured_sources"])
                == {"infra.py", "observe.py", "transport.py", "worker.py"}
            )
            for name, digest in receipt["measured_sources"].items():
                source = zipped.read(name)
                assert hashlib.sha256(source).hexdigest() == digest
                compile(source, name, "exec")
                (root / name).write_bytes(source)
        if args.check_sources:
            sys.stdout.write("Stock, candidate and all four measured harness files verified.\n")
            return
        cmd = [
            sys.executable,
            "-u",
            str(root / "worker.py"),
            str(stock),
            str(candidate),
            str(root / "run"),
            "--pairs",
            "1",
            "--budget-seconds",
            str(args.seconds),
        ]
        process = subprocess.run(
            cmd,
            cwd=root,
            env={
                **os.environ,
                "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "HALO_NEMOTRON_FUSED_SCAN": "1",
            },
            check=False,
        )
        arms = {}
        for side in ("stock", "candidate", "stock_repeat"):
            directory = root / "run" / side
            recording = directory / "recording.json"
            ranks = [directory / f"rank-{rank}.json" for rank in range(8)]
            if recording.is_file() and all(f.is_file() for f in ranks):
                rec = json.loads(recording.read_bytes())
                rec["fused_by_rank"] = [json.loads(f.read_bytes()) for f in ranks]
                arms[side] = rec
        if arms:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("xb") as handle:
                handle.write(gzip.compress(json.dumps(arms, separators=(",", ":")).encode(), mtime=0))
        process.check_returncode()
        if len(arms) != 3:
            raise SystemExit(
                "The worker completed fewer than three arms. The saved records identify the arms available."
            )


if __name__ == "__main__":
    main()
