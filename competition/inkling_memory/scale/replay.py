"""Reproduce the supplemental scale comparison from a clone containing this branch."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
BASE = "2e91de0e3aab1387d608845ecc3ec119c7924775"
CANDIDATE = "196b40721fd00b02c3c65fc097f06b8eebddc6d7"
MODEL = "thinkingmachines/Inkling-2-Mini"
REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
RECIPE = "scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml"
ORDER = (("stock", "candidate"), ("candidate", "stock"), ("stock", "candidate"))
CHECKS = (
    "batch_digests",
    "layout_digests",
    "losses",
    "grad_norms",
    "parameter_steps",
    "stepped_parameters",
    "adapter",
)


def git(*args, cwd):
    return subprocess.check_output(["git", *args], cwd=cwd, text=True).strip()


def check_history():
    for revision in (BASE, CANDIDATE):
        assert git("rev-parse", revision + "^{commit}", cwd=REPO) == revision
    assert git("rev-parse", CANDIDATE + ":halo", cwd=REPO) == "98a44a2173bb64aff80362a36664364257d079df"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="new directory for the six small records")
    parser.add_argument(
        "--check-history",
        action="store_true",
        help="only verify the two measured sources",
    )
    args = parser.parse_args()
    check_history()
    if args.check_history:
        sys.stdout.write("Both measured revisions are available.\n")
        return
    if args.output is None:
        parser.error("--output is required for a GPU run")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    import yaml  # noqa: PLC0415 -- history checks need only the standard library.
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    with tempfile.TemporaryDirectory(prefix="inkling-scale-") as tmp:
        root = Path(tmp)
        trees = {"stock": root / "stock", "candidate": root / "candidate"}
        git(
            "clone",
            "--quiet",
            "--shared",
            "--no-checkout",
            str(REPO),
            str(trees["stock"]),
            cwd=root,
        )
        git("checkout", "--quiet", "--detach", BASE, cwd=trees["stock"])
        git(
            "worktree",
            "add",
            "--quiet",
            "--detach",
            str(trees["candidate"]),
            CANDIDATE,
            cwd=trees["stock"],
        )
        env = dict(
            os.environ,
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            TOKENIZERS_PARALLELISM="false",
            HALO_FROZEN_QUANTIZED_EXPERTS="1",
            PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            CUBLAS_WORKSPACE_CONFIG=":4096:8",
            PYTHONDONTWRITEBYTECODE="1",
        )
        subprocess.run(
            [sys.executable, str(HERE / "prepare.py"), str(root)],
            env={**env, "PYTHONPATH": str(trees["stock"])},
            cwd=trees["stock"],
            check=True,
        )
        build = json.loads((root / "data/build.json").read_text())
        measured = json.loads((HERE / "result.json").read_text())
        if build["sha256"] != measured["data"]["sha256"]:
            raise ValueError("Rebuilt canonical sequences differ from measured data")
        snapshot_download(MODEL, revision=REV, token=False, ignore_patterns=["mtp.safetensors"])
        cfg = yaml.safe_load((trees["stock"] / RECIPE).read_text())
        cfg.update(
            dataset=str(root / "data/halo"),
            max_length=1024,
            max_steps=200,
            per_device_train_batch_size=1,
            output_dir=str(root / "out"),
            attn_implementation="eager",
            train_on_completions_only=True,
            packing=False,
            conversation_field="messages",
            enable_efficiency_metrics=False,
            dataloader_num_workers=0,
        )
        config = root / "train.yaml"
        config.write_text(yaml.safe_dump(cfg))
        for number, order in enumerate(ORDER, 1):
            pair = {}
            for side in order:
                tree = trees[side]
                metrics = root / "recording.json"
                end = root / "end.json"
                metrics.unlink(missing_ok=True)
                end.unlink(missing_ok=True)
                shutil.rmtree(root / "out", ignore_errors=True)
                run_env = {
                    **env,
                    "PYTHONPATH": str(tree),
                    "REF_OUT": str(metrics),
                    "INK_END": str(end),
                    "REF_CANON": str(root / "data/canonical.jsonl"),
                }
                cmd = [
                    "torchrun",
                    "--standalone",
                    "--nproc-per-node=1",
                    str(HERE / "train.py"),
                    "scripts/training/sft.py",
                    str(config),
                ]
                with (root / "train.log").open("w") as log:
                    start = time.monotonic()
                    proc = subprocess.run(
                        cmd,
                        env=run_env,
                        cwd=tree,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                if proc.returncode:
                    sys.stderr.write((root / "train.log").read_text(errors="replace")[-12000:])
                    proc.check_returncode()
                rec = json.loads(metrics.read_text())
                rec["adapter"] = json.loads(end.read_text())
                rec["total_seconds"] = time.monotonic() - start
                (out / f"{number}-{side}.json").write_text(json.dumps(rec, indent=1) + "\n")
                assert rec["num_steps"] == 200 and rec["tokens_per_step_list"] == [1024] * 200
                assert (
                    rec["data_verification"]["result"] == "exact match"
                    and rec["data_verification"]["rows_checked"] == 200
                )
                assert rec["order_verification"]["canonical_rows_by_rank"]["0"] == list(range(200))
                assert rec["samples_per_step_list"] == [1] * 200
                pair[side] = rec
            checks = {k: pair["stock"][k] == pair["candidate"][k] for k in CHECKS}
            sys.stdout.write(f"Pair {number} {checks}\n")
            sys.stdout.flush()
            if not all(checks.values()):
                raise RuntimeError("Training equivalence failed")


if __name__ == "__main__":
    main()
