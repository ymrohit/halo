"""Compare stock and candidate Halo on typed, formatted and customized raw-text datasets."""

import argparse
import copy
import json
import os
import sys
import tempfile
from pathlib import Path

from datasets import Dataset, Features, List, Value, disable_progress_bars
from transformers import AutoTokenizer


def examples():
    docs = {"doc": ["bus", "headphones", None, "🍎"]}
    original = Dataset.from_dict(docs)
    cases = {}
    for dtype in ("int64", "int32", "uint32", "int8", "bool", "float32", "string"):
        features = Features(
            {"doc": Value("string"), "input_ids": List(Value(dtype)), "attention_mask": List(Value("int64"))}
        )
        cases[f"preexisting-{dtype}"] = Dataset.from_dict(
            {**docs, "input_ids": [[0]] * 4, "attention_mask": [[0]] * 4}, features=features
        )
    for fmt in ("numpy", "torch", "arrow", "pandas"):
        cases[f"format-{fmt}"] = original.with_format(fmt)
    cases["already-flat"] = Dataset.from_dict({**docs, "input_ids": [1] * 4, "attention_mask": [1] * 4})
    with_extra = Dataset.from_dict({**docs, "aux": [1, 9, 2, 4]})
    cases["subset-hidden-doc"] = with_extra.with_format(None, columns=["aux"])
    cases["subset-only-doc"] = with_extra.with_format(None, columns=["doc"])
    cases["all-rejected"] = Dataset.from_dict({"doc": [None, ""] * 35})
    cases["mixed-empty-callback"] = Dataset.from_dict({"doc": [""] * 64 + ["bus", "🍎"] + [""] * 70 + ["bus"]})
    cases["deepcopied-tokenizer"] = original
    cases["added-token"] = Dataset.from_dict({"doc": ["<extra_apple> bus", "<extra_apple>", None, "", "🍎"]})
    cases["split-specials"] = Dataset.from_dict({"doc": ["<|endoftext|> bus", "<|im_end|>", None, "", "🍎"]})
    cases["wild-data"] = original.with_transform(
        lambda batch: {"doc": [str(len(batch["doc"])) + " " + doc if doc else None for doc in batch["doc"]]}
    )
    cases["length-callback"] = original
    cases["default"] = original
    return cases


def output_record(dataset):
    table = dataset.with_format("arrow")[:]
    metadata = {key.decode(): value.decode() for key, value in (table.schema.metadata or {}).items()}
    if "huggingface" in metadata:
        hub = json.loads(metadata["huggingface"])
        hub.pop("fingerprint", None)  # Each implementation has its own transform cache identity.
        metadata["huggingface"] = hub
    return {"features": dataset.features.to_dict(), "metadata": metadata, "rows": dataset.with_format(None).to_list()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.tree.resolve()))
    from halo.data.preprocessed.metadata import PreprocessingConfig
    from halo.data.preprocessed.tokenization import tokenize_dataset

    disable_progress_bars()
    original = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = PreprocessingConfig(
        model_name_or_path=str(args.model), max_length=16, mode="text", text_field="doc",
        num_proc=1, tokenizer_backend="hf",
    )

    class RejectLong(type(original)):
        def _eventual_warn_about_too_long_sequence(self, ids, max_length, verbose):
            if len(ids) > 1:
                raise ValueError("custom sequence length policy")

    results = {}
    for name, dataset in examples().items():
        tokenizer = copy.deepcopy(original)
        if name == "added-token":
            tokenizer.add_special_tokens({"additional_special_tokens": ["<extra_apple>"]})
        if name == "split-specials":
            tokenizer.split_special_tokens = True
        if name == "length-callback":
            tokenizer.__class__ = RejectLong
        with tempfile.TemporaryDirectory(prefix="halo-dataset-contract-") as cache:
            os.environ["HF_DATASETS_CACHE"] = cache
            try:
                results[name] = output_record(tokenize_dataset(dataset, tokenizer, config))
            except Exception as exc:
                results[name] = {"error": type(exc).__name__, "message": str(exc)}
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
