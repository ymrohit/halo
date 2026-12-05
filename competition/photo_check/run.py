"""Stage the pinned Gemma base and its 70-token vision processor for training."""

from pathlib import Path

from native import MODEL, REV, configure_checkpoint


def stage_checkpoint(work):
    from huggingface_hub import snapshot_download

    source = Path(
        snapshot_download(
            MODEL,
            revision=REV,
            allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.model"],
            ignore_patterns=["original/*", "*/*safetensors"],
        )
    )
    processor_dir = work / "processor"
    configure_checkpoint(source, processor_dir)
    return processor_dir
