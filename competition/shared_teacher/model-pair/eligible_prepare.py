"""Stage the proposed full native BF16 comparison on an ephemeral eligible host."""

import argparse
from pathlib import Path
import sys
import hashlib
import json

from datasets import load_dataset
from huggingface_hub import snapshot_download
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
                cache_dir=root / "hub",
            )
        )
        for name, sha in (BASE, PEER)
    ]
    tokenizers = [
        AutoTokenizer.from_pretrained(p, local_files_only=True) for p in paths
    ]
    if tokenizers[0].get_vocab() != tokenizers[1].get_vocab():
        raise ValueError("Teacher and student token mappings differ")
    dataset = load_dataset(
        DATA[0],
        revision=DATA[1],
        split="train_sft",
        streaming=True,
        cache_dir=str(root / "data-cache"),
    )
    template = (repo / "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja").read_text()
    data = root / "ultrachat-32.jsonl"
    rows = []
    with data.open("w") as f:
        for i, row in enumerate(dataset):
            messages = row["messages"]
            n = len(
                tokenizers[0].apply_chat_template(
                    messages, chat_template=template, tokenize=True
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
