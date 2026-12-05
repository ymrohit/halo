"""Make the measured LoRA portable in a fresh clone, retaining the original trainer metadata."""

import argparse
import hashlib
import json
from pathlib import Path

MODEL = "google/gemma-4-26B-A4B-it"
REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def normalize(directory):
    config = directory / "adapter/adapter_config.json"
    if not config.exists():
        return
    original = directory / "trainer-adapter-config.json"
    if not original.exists():
        original.write_bytes(config.read_bytes())
    settings = json.loads(original.read_text())
    assert settings["r"] == 8 and settings["lora_alpha"] == 16
    settings.update(base_model_name_or_path=MODEL, revision=REV)
    config.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n")
    payload = directory / "adapter/adapter_model.safetensors"
    with payload.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    return {"directory": directory.name, "bytes": payload.stat().st_size, "checksum": checksum}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directories", type=Path, nargs="+")
    for folder in p.parse_args().directories:
        print(normalize(folder))
