"""Validate four forwards, backwards, histories and the final adapter file, then save the compact evidence."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    w = a.root
    m = json.loads((w / "fixture/bundle/manifest.json").read_bytes())["tensors"]
    res = {
        "base_halo_commit": "b33183caa566f75af85d7d9d71b53f28ac91bd47",
        "trainer": "scripts/training/distillation/teacher_distill.py",
        "dense_teacher_file_present_during_candidate": (
            w / "fixture/teacher/model.safetensors"
        ).exists(),
        "fixture_sha256": {
            "student": digest(w / "fixture/student/model.safetensors"),
            "teacher": digest(w / "dense-teacher.offline"),
            "chat": digest(w / "fixture/chat.jsonl"),
        },
        "pack": {
            "source_weight_bytes": sum(rec["bytes"] for rec in m.values()),
            "changed_bytes": sum(rec["changed_bytes"] for rec in m.values()),
            "mode_counts": dict(
                Counter(rec.get("mode", "unchanged") for rec in m.values())
            ),
            "xor_stream_bytes": (w / "fixture/bundle/patches.bin").stat().st_size,
            "json_manifest_bytes": (w / "fixture/bundle/manifest.json").stat().st_size,
        },
    }
    assert not res["dense_teacher_file_present_during_candidate"]
    for arm in ("stock", "candidate"):
        if not (w / (arm + "-out") / "checkpoint-4").is_dir():
            raise RuntimeError("Both native runs must finish four optimizer updates")
        d = w / (arm + "-out") / "checkpoint-4"
        trace = json.loads((w / (arm + "-trace.json")).read_bytes())
        history = json.loads((d / "trainer_state.json").read_bytes())["log_history"]
        history = [
            {
                k: r[k]
                for k in ("step", "loss", "sft_loss", "distillation_loss", "grad_norm")
            }
            for r in history
            if "grad_norm" in r
        ]
        assert (
            len(history)
            == len(trace["student_logits"])
            == len(trace["teacher_logits"])
            == len(trace["student_logit_gradients"])
            == 4
        )
        assert all(trace["base_unchanged_across_teacher"])
        res[arm] = {
            "trajectory": history,
            "trace": trace,
            "adapter_sha256": digest(d / "adapter_model.safetensors"),
            "adapter_bytes": (d / "adapter_model.safetensors").stat().st_size,
        }
    left, right = (res[name] for name in ("stock", "candidate"))
    assert (
        left["trajectory"] == right["trajectory"]
        and left["adapter_sha256"] == right["adapter_sha256"]
    )
    for field in ("student_logits", "teacher_logits", "student_logit_gradients"):
        assert left["trace"][field] == right["trace"][field]
    assert all(
        s != t
        for s, t in zip(
            left["trace"]["teacher_logits"],
            left["trace"]["student_logits"],
            strict=True,
        )
    )
    assert all(
        x["active_after_forward"] == 0
        and x["idle_aliased_parameters"] == x["parameter_count"]
        for x in right["trace"]["teacher_groups"]
    )
    res["equal_at_all_four_updates"] = True
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
