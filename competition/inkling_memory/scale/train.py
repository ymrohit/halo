"""Record the end-of-training trainable-weight digest in addition to Halo's native metrics."""

import hashlib
import json
import os
from pathlib import Path

import torch
from scripts.benchmarks.reference import recording

original_end = recording.RecordingCallback.on_train_end


def on_train_end(self, args, state, control, **kwargs):
    original_end(self, args, state, control, **kwargs)
    digest = hashlib.sha256()
    count = 0
    for key, tensor in sorted(kwargs["model"].named_parameters()):
        if tensor.requires_grad:
            digest.update(
                (
                    key + "|" + str(tensor.dtype) + "|" + str(tuple(tensor.shape))
                ).encode()
            )
            digest.update(
                tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            )
            count += 1
    if count != 240:
        raise ValueError(f"expected 240 adapted parameter tensors, got {count}")
    Path(os.environ["INK_END"]).write_text(
        json.dumps({"tensors": count, "sha256": digest.hexdigest()})
    )


if __name__ == "__main__":
    recording.RecordingCallback.on_train_end = on_train_end
    recording.main()
