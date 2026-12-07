"""Stage the proposed full native BF16 comparison on an ephemeral eligible host."""

import argparse
from pathlib import Path
import sys
import hashlib
import json

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, snapshot_download
from transformers import AutoTokenizer
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "halo"))
from pack import pack  # noqa: E402

BASE = ("unsloth/gpt-oss-20b-BF16", "cc89b3e7fd423253264883a80a4fa5abc619649f")
PEER = (
    "unsloth/gpt-oss-safeguard-20b-BF16",
    "14a933ebf082b8921d1852a1763e66f9f2ea4aa1",
)
DATA = ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a")


DATA_FILE = "data/train_sft-00000-of-00003-a3ecf92756993583.parquet"
DATA_SHA256 = "b67b3a7a34a8c6aecd4db23146ca477433a0bd76b3e9357be5b5555461281629"


def messages_from_first_shard():
    source = f"datasets/{DATA[0]}@{DATA[1]}/{DATA_FILE}"
    with HfFileSystem().open(source, "rb", block_size=4 << 20) as handle:
        with pq.ParquetFile(handle, pre_buffer=False) as parquet:
            for batch in parquet.iter_batches(batch_size=32, columns=["messages"], use_threads=False):
                yield from batch.column(0).to_pylist()


def main(repo, root):
    root = root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    assets = [
        "model-*.safetensors",
        "model.safetensors.index.json",
        "config.json",
        "generation_config.json",
        "tokenizer*",
        "*.jinja",
        "special_tokens_map.json",
    ]
    paths = [
        Path(
            snapshot_download(
                repo_id=name,
                revision=sha,
                allow_patterns=assets,
                local_dir=root / "models" / name.split("/")[-1],
            )
        )
        for name, sha in (BASE, PEER)
    ]
    tokenizers = [
        AutoTokenizer.from_pretrained(p, local_files_only=True) for p in paths
    ]
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
        raise ValueError("Teacher and student token mappings differ")
    template = (repo / "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja").read_text()
    data = root / "ultrachat-32.jsonl"
    rows = []
    with data.open("w") as f:
        for i, messages in enumerate(messages_from_first_shard()):
            n = len(
                tokenizers[0].apply_chat_template(
                    messages, chat_template=template, tokenize=True, return_dict=False
                )
            )
            if 768 <= n <= 1000:
                f.write(
                    json.dumps(
                        {"messages": messages},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                rows.append([i, n])
                if len(rows) == 32:
                    break
            if i >= 8191:
                break
    if len(rows) != 32:
        raise ValueError("Insufficient eligible examples")
    provenance = {
        "source": DATA,
        "ordinals_and_lengths": rows,
        "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "student": BASE,
        "teacher": PEER,
    }
    if provenance["sha256"] != DATA_SHA256:
        raise ValueError("Selected rows do not match the pinned benchmark examples")
    (root / "inputs.json").write_text(json.dumps(provenance, indent=2) + "\n")
    cfg = dict(
        model_name_or_path=str(paths[0]),
        teacher_model=str(paths[1]),
        attn_implementation="eager",
        reset_sinks=False,
        train_sinks=False,
        use_peft=True,
        lora_r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        lora_target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        moe_balancing="none",
        use_grouped_gemm=False,
        use_liger_kernel=False,
        distill_loss="kl_divergence",
        distill_alpha=0.75,
        distill_temperature=1.0,
        use_chunked_distillation_loss=True,
        dataset=[str(data)],
        test_size=0.1,
        conversation_field="messages",
        chat_template="jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
        force_chat_template=True,
        assistant_message_template="<|start|>assistant<|channel|>final<|message|>",
        train_on_completions_only=True,
        max_length=1024,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        learning_rate=0.0005,
        lr_scheduler_type="constant",
        seed=42,
        data_seed=42,
        max_steps=16,
        train_sampling_strategy="sequential",
        output_dir=str(root / "training"),
        bf16=True,
        save_strategy="no",
        eval_strategy="no",
        logging_steps=1,
        logging_first_step=True,
        report_to="none",
        dataloader_num_workers=0,
        enable_efficiency_metrics=True,
    )
    (root / "train.yaml").write_text(yaml.safe_dump(cfg))
    pack(paths[0], paths[1], root / "bundle")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("halo_checkout", type=Path)
    p.add_argument("fresh_ephemeral_dir", type=Path)
    args = p.parse_args()
    main(args.halo_checkout, args.fresh_ephemeral_dir)
