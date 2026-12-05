"""Local stock-backend diagnostic on public Halo documentation and exact sponsor tokenizers.

Run once per source checkout and backend from the same working directory, passing
this file and an empty HF_DATASETS_CACHE. Supply a directory holding the three
pinned tokenizer files and the stock 2e91de0e checkout used to derive the texts.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

from datasets import Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path.cwd()))
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("backend", choices=["hf", "gigatoken"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    docs = sorted((args.stock / "human-docs").rglob("*.md"))
    chunks = [
        piece.strip()
        for doc in docs
        for piece in re.split(r"\n\s*\n", doc.read_text())
        if 20 <= len(piece.strip()) <= 8000
    ]
    # Deterministic by public content, independent of a tokenizer or a timing.
    texts = sorted(
        set(chunks), key=lambda text: hashlib.sha256(text.encode()).digest()
    )[:2048]
    source = Dataset.from_dict({"text": texts})
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer), local_files_only=True
    )
    config = PreprocessingConfig(
        model_name_or_path=str(args.tokenizer),
        text_field="text",
        mode="text",
        tokenizer_backend=args.backend,
        max_length=4096,
        num_proc=1,
        append_eos=True,
    )
    receipt = {
        "backend": args.backend,
        "texts": len(texts),
        "text_sha256": hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
        "tokenizer_json_sha256": hashlib.sha256(
            (args.tokenizer / "tokenizer.json").read_bytes()
        ).hexdigest(),
    }
    start = time.perf_counter()
    try:
        result = tokenize_dataset(source, tokenizer, config, eos_token_ids=frozenset())
        receipt["tokenize_seconds"] = round(time.perf_counter() - start, 6)
    except Exception as exc:
        receipt["status"] = "failed"
        receipt["exception"] = type(exc).__name__
        receipt["diagnostic"] = str(exc).replace(
            str(args.tokenizer), "<pinned-tokenizer>"
        )[:900]
    else:
        receipt.update(
            status="passed",
            output_rows=len(result),
            token_count=sum(map(len, result["input_ids"])),
            output_sha256=hashlib.sha256(
                json.dumps(result.to_dict(), separators=(",", ":")).encode()
            ).hexdigest(),
        )
    receipt["process_seconds"] = round(time.perf_counter() - start, 4)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
