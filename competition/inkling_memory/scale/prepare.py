"""Build 200 unpadded 1,024-token rows with Halo's canonical SFT preprocessing."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from datasets import Dataset
from huggingface_hub import hf_hub_download
from scripts.benchmarks.reference import canonical, data

BASE = "2e91de0e3aab1387d608845ecc3ec119c7924775"
HEAD = "196b40721fd00b02c3c65fc097f06b8eebddc6d7"
MODEL = {
    "id": "thinkingmachines/Inkling-2-Mini",
    "revision": "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
}
DATASET = {
    "id": "openai/gsm8k",
    "revision": "740312add88f781978c0658806c59bc2815b9866",
    "file": "main/train-00000-of-00001.parquet",
}
CONFIG = "scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml"


def main(root):
    row = {"id": "inkling-scale-1024-gsm8k", "model": MODEL, "dataset": DATASET}
    config = yaml.safe_load(Path(CONFIG).read_text())
    config["conversation_field"] = "messages"
    tokenizer, model_path = canonical.load_row_tokenizer(row, config, 1024)
    params = canonical.build_preprocessing_config(config, model_path, 1024)
    source = hf_hub_download(
        DATASET["id"],
        DATASET["file"],
        repo_type="dataset",
        revision=DATASET["revision"],
    )
    public = pq.read_table(source, columns=["question", "answer"]).to_pylist()
    chats = Dataset.from_list(
        [
            {
                "messages": [
                    {"role": "user", "content": r["question"]},
                    {"role": "assistant", "content": r["answer"]},
                ]
            }
            for r in public
        ]
    )
    conversations = data.TokenizedConversations(
        chats, tokenizer, params, root / "scratch"
    )
    rows = data.join_conversations(conversations, 1024, 200)
    meta = replace(
        conversations.metadata,
        model_name=MODEL["id"],
        config={**asdict(params), "model_name_or_path": MODEL["id"]},
    )
    digest = data.write_token_length(
        row, root / "data", rows, 1, conversations.features, meta
    )
    trained = [int(np.count_nonzero(r["labels"][1:] != -100)) for r in rows]
    assert all(len(r["input_ids"]) == 1024 for r in rows)
    print(  # noqa: T201 -- compact data receipt for the benchmark runner.
        "INK_DATA",
        json.dumps(
            {
                "sha256": digest,
                "rows": len(rows),
                "attended": 204800,
                "labels": sum(trained),
                "min_labels": min(trained),
                "max_labels": max(trained),
                "dataset": DATASET,
                "model": MODEL,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
