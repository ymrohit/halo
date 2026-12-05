"""Reproduce a full-model paired online study in isolated scratch and keep just the results."""

import argparse
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import requests
from fetch_full import main as fetch
from probe import PINS

HERE = Path(__file__).resolve().parent


def main(output, scratch):
    output = output.expanduser().resolve()
    if output.exists() or output.with_suffix(".safetensors").exists():
        raise SystemExit("Choose a new output filename")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gpt-oss-pair-", dir=scratch) as raw:
        work = Path(raw)
        fetch(work)
        assets = work / "assets"
        assets.mkdir()
        for name in ["config.json", "tokenizer.json"]:
            uri = f"https://huggingface.co/openai/gpt-oss-20b/resolve/{PINS['gpt-oss-20b']}/{name}"
            with requests.get(uri, stream=True, timeout=45) as resp:
                resp.raise_for_status()
                with (assets / name).open("wb") as f:
                    for chunk in resp.iter_content(1 << 20):
                        f.write(chunk)
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "TRITON_CACHE_DIR": str(work / "triton"),
            "CUDA_CACHE_PATH": str(work / "cuda"),
            "TORCHINDUCTOR_CACHE_DIR": str(work / "torchinductor"),
        }
        subprocess.run(
            [
                sys.executable,
                str(HERE / "full_device.py"),
                str(work),
                str(assets),
                str(output),
                "--online",
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--scratch-parent", type=Path)
    a = p.parse_args()
    main(a.output, a.scratch_parent)
