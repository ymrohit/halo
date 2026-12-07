"""Reproduce a single measured H200 arm in the current Halo checkout using the attached source archive."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile

import yaml

BASE = "b33183caa566f75af85d7d9d71b53f28ac91bd47"
SOURCE = "057cb6e1e4ad6f66c92c45f1b31387fe30cedeece396b19802a34293a3b870e9"
DATA = "b67b3a7a34a8c6aecd4db23146ca477433a0bd76b3e9357be5b5555461281629"
PREP = "competition/shared_teacher/model-pair/eligible_prepare.py"
PACK = "competition/shared_teacher/model-pair/halo/pack.py"
TRAIN = "scripts/training/distillation/teacher_distill.py"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify source and current checkout without downloading assets or using a GPU",
    )
    parser.add_argument("--scratch", type=Path, default=os.environ.get("HALO_PAIR_SCRATCH"))
    args = parser.parse_args()
    start = time.monotonic()
    tree = Path.cwd().resolve()
    if not (tree / TRAIN).is_file():
        raise RuntimeError("Run from the root of the Halo checkout being measured")
    # zipapp supplies the very same bytes given to the HF job, including its original paired worker.
    with zipfile.ZipFile(sys.argv[0]) as kit, tempfile.TemporaryDirectory(prefix="halo-pair-kit-") as temp:
        work = Path(temp)
        source = work / "source.zip"
        source.write_bytes(kit.read("measured-source.zip"))
        if sha(source) != SOURCE:
            raise RuntimeError("Measured archive hash mismatch")
        receipt = json.loads(kit.read("source.json"))
        expected_config = yaml.safe_load(kit.read("train.yaml"))
        with zipfile.ZipFile(source) as archive:
            for name, checksum in receipt["source_hashes"].items():
                content = archive.read(name)
                if hashlib.sha256(content).hexdigest() != checksum:
                    raise RuntimeError(f"Source checksum mismatch for {name}")
                if name.removeprefix("candidate/") in (PREP, PACK) or name == "harness/observe.py":
                    target = work / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(content)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if (tree / "halo/models/device_restore.py").exists():
            role = "candidate"
            for name, checksum in receipt["source_hashes"].items():
                if name.startswith("candidate/") and sha(tree / name.removeprefix("candidate/")) != checksum:
                    raise RuntimeError(f"The checkout differs from the measured candidate in {name}")
        else:
            if head != BASE:
                raise RuntimeError("Checkout is neither the measured candidate nor the pinned stock commit")
            subprocess.run(["git", "diff", "--quiet", BASE, "--", "halo", "scripts"], check=True)
            role = "stock"
        print(
            "PAIR_REPLAY_SOURCE",
            json.dumps(
                {
                    "arm": role,
                    "checkout": head,
                    "source_sha256": SOURCE,
                    "data_sha256": DATA,
                    "image": receipt["image"],
                }
            ),
            flush=True,
        )
        if args.check:
            return
        selected = args.scratch or Path(tempfile.gettempdir()) / f"halo-pair-{os.getuid()}-{SOURCE[:12]}"
        root = Path(selected).resolve()
        if root == tree or root.is_relative_to(tree):
            raise ValueError("Use scratch storage outside the checkout")
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".replay.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            inputs = root / "inputs"
            env = dict(
                os.environ,
                HF_HOME=str(root / "hf"),
                HF_DATASETS_CACHE=str(root / "datasets"),
                WANDB_MODE="disabled",
                WANDB_DISABLED="true",
                TOKENIZERS_PARALLELISM="false",
                PYTHONDONTWRITEBYTECODE="1",
                PYTHONUNBUFFERED="1",
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
            )
            if not (inputs / "bundle/manifest.json").is_file():
                subprocess.run(
                    [sys.executable, "-u", str(work / "candidate" / PREP), str(tree), str(inputs)], env=env, check=True
                )
            provenance = json.loads((inputs / "inputs.json").read_text())
            if provenance["sha256"] != DATA or sha(inputs / "ultrachat-32.jsonl") != DATA:
                raise ValueError("Cohort hash differs from the measured run")
            # The hosted paired worker made exactly these two overrides after shared preparation.
            config = yaml.safe_load((inputs / "train.yaml").read_text())
            output = root / "training"
            config.update(output_dir=str(output), enable_efficiency_metrics=False)
            relative_config = dict(config)
            for field in ("model_name_or_path", "teacher_model", "output_dir"):
                relative_config[field] = str(Path(config[field]).relative_to(root))
            relative_config["dataset"] = [str(Path(p).relative_to(root)) for p in config["dataset"]]
            if relative_config != expected_config:
                raise ValueError("Generated configuration differs from the measured configuration")
            cfg = root / "train.yaml"
            cfg.write_text(yaml.safe_dump(config))
            arm = Path(tempfile.mkdtemp(prefix=role + "-", dir=root))
            if output.exists():
                output.rename(arm / "previous-training")
            primary, extra = arm / "metrics.json", arm / "end.json"
            env.update(
                HF_HUB_OFFLINE="1",
                HF_DATASETS_OFFLINE="1",
                PYTHONPATH=str(tree),
                HALO_GPT_OSS_TEACHER_XOR=str(inputs / "bundle"),
                HALO_GPT_OSS_TEACHER_PATCH_STORAGE="device",
                REF_OUT=str(primary),
                PAIR_END=str(extra),
                REF_SIGNALS="distillation_loss,sft_loss",
            )
            launch = time.monotonic()
            subprocess.run(
                ["torchrun", "--standalone", "--nproc-per-node=1", str(work / "harness/observe.py"), TRAIN, str(cfg)],
                env=env,
                cwd=tree,
                check=True,
            )
            result = json.loads(primary.read_text()) | json.loads(extra.read_text())
            result.update(
                arm=role,
                checkout=head,
                source_sha256=SOURCE,
                data_sha256=DATA,
                train_wall_seconds=time.monotonic() - launch,
                total_command_seconds=time.monotonic() - start,
            )
            if result["num_steps"] != 16 or result["final_trainable"]["tensor_count"] < 1:
                raise RuntimeError("Incomplete training receipt")
            if output.exists():
                output.rename(arm / "training")
            (arm / "result.json").write_text(json.dumps(result, indent=2) + "\n")
            print("PAIR_REPLAY_RESULT", json.dumps(result, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
