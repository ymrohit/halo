"""Single-forward seven-option reader for the fixed 70-image-token Gemma task."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from action_inference import LETTERS, answer_tokens
from huggingface_hub import snapshot_download
from joint_data import DIRECT
from native import MODEL, REV, configure_checkpoint
from peft import PeftModel
from PIL import Image, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor


def snapshot(identifier, revision, base_only=False):
    path = Path(identifier).expanduser()
    if path.is_dir():
        if revision is not None:
            raise ValueError("Use --revision for Hub IDs. A local directory already identifies its snapshot.")
        return path.resolve()
    patterns = ["*.json", "*.jinja", "*.model", "*.safetensors", "*.bin"]
    return Path(
        snapshot_download(
            identifier,
            revision=revision,
            allow_patterns=patterns,
            ignore_patterns=["*/*"] if base_only else ["original/*", "*/*safetensors"],
        )
    )


def load_model(identifier, revision, base_path, work):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "Live scoring requires a CUDA GPU with enough memory for BF16 Gemma. CPU replay uses --replay."
        )
    revision = revision or (REV if identifier == MODEL else None)
    source = snapshot(identifier, revision, base_only=identifier == MODEL)
    adapter = (source / "adapter_config.json").is_file()
    if adapter:
        config = json.loads((source / "adapter_config.json").read_text())
        reference = config.get("base_model_name_or_path")
        # Halo training can record an ephemeral local model directory in the PEFT configuration.
        # The challenge always supplies the pinned Gemma base for these q/v adapters.
        if not base_path and reference and not reference.startswith("/") and reference != MODEL:
            raise ValueError("This adapter names another base. Supply the compatible snapshot with --base-path.")
        weights = Path(base_path).resolve() if base_path else snapshot(MODEL, REV, base_only=True)
    else:
        if base_path:
            raise ValueError("--base-path applies when --model identifies a PEFT adapter")
        weights = source
    if (weights / "processor_config.json").is_file():
        processor_source = weights
    else:
        processor_source = Path(
            snapshot_download(
                MODEL, revision=REV, allow_patterns=["*.json", "*.jinja", "*.model"], ignore_patterns=["*/*"]
            )
        )
    processor_dir = work / "processor"
    configure_checkpoint(processor_source, processor_dir)
    processor = AutoProcessor.from_pretrained(processor_dir)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        weights, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": "cuda:0"}
    )
    if adapter:
        model = PeftModel.from_pretrained(model, str(source), is_trainable=False, autocast_adapter_dtype=True)
    model.eval()
    return model, processor


def infer(identifier, revision, base_path, work, inputs, seed, weights):
    """Only paths and questions enter this boundary. All labels and masks stay with the evaluator."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model, processor = load_model(identifier, revision, base_path, work)
    log_weights = torch.tensor(weights, dtype=torch.float32, device=model.device).log()
    predictions = []
    with torch.inference_mode():
        for start in range(0, len(inputs), 4):
            group = inputs[start : start + 4]
            pictures, encoded = [], []
            for path, question in group:
                with Image.open(path) as image:
                    pictures.append([ImageOps.exif_transpose(image).convert("RGB")])
                encoded.append(answer_tokens(processor, DIRECT, question, LETTERS))
            batch = processor(
                images=pictures,
                text=[x[0] for x in encoded],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to(model.device)
            all_logits = model(**batch, logits_to_keep=16, use_cache=False).logits.float()
            for j, (_, index, tokens) in enumerate(encoded):
                logits = all_logits[j, index, tokens]
                probs = (logits[:6] - logits[6] - log_weights).sigmoid()
                predictions.append({"logits": logits.cpu().tolist(), "scores": probs.cpu().tolist()})
            if (start + 4) % 256 == 0:
                sys.stderr.write(f"Scored {start + 4} photos\n")
    return predictions
