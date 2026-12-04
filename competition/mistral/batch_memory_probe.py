"""Measure peak resident memory and hash all output on a 16 MiB raw-text corpus."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import pyarrow as pa
from datasets import Dataset, disable_progress_bars
from transformers import AutoTokenizer


def digest(dataset):
    table = dataset.with_format("arrow")[:].combine_chunks().replace_schema_metadata(None)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, table.schema) as writer:
        writer.write_table(table, max_chunksize=10000)
    return hashlib.sha256(sink.getvalue()).hexdigest()


def peak_rss_kib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.tree.resolve()))
    from halo.data.pipeline.coordinated_map import coordinated_pack
    from halo.data.preprocessed.metadata import PreprocessingConfig
    from halo.data.preprocessed.tokenization import tokenize_dataset

    disable_progress_bars()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    line = ' ". Water is evaporated in a warm room. Results are recorded after the control sample has dried completely. '
    length = 262144
    body = (line * (length // len(line) + 1))[:length]
    documents = [f"{i} " + body for i in range(64)]
    data = Dataset.from_dict({"doc": documents})
    config = PreprocessingConfig(
        model_name_or_path=str(args.tokenizer),
        max_length=4096 if args.pack else 64,
        mode="text",
        text_field="doc",
        num_proc=1,
        tokenizer_backend="hf",
        pack_sequences=args.pack,
        packing_strategy="bfd_split" if args.pack else "bfd",
    )
    with tempfile.TemporaryDirectory(prefix="halo-batch-size-") as scratch:
        os.environ["HF_DATASETS_CACHE"] = scratch
        gc.collect()
        initial_rss = peak_rss_kib()
        start = time.monotonic()
        raw = tokenize_dataset(data, tokenizer, config)
        tokenization_seconds = time.monotonic() - start
        tokenization_rss = peak_rss_kib()
        result = coordinated_pack(raw, 4096, "bfd_split", "train", 1) if args.pack else raw
        inclusive_rss = peak_rss_kib()
        print(json.dumps({
            "packed": args.pack,
            "initial_kib": initial_rss,
            "tokenization_peak_kib": tokenization_rss,
            "inclusive_peak_kib": inclusive_rss,
            "tokenization_s": tokenization_seconds,
            "raw_digest": digest(raw),
            "output_digest": digest(result),
            "output_rows": len(result),
            "output_columns": result.column_names,
        }))


if __name__ == "__main__":
    main()
