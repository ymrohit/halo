"""Distinct fixed-prefix control. Compute the original teacher's targets once, then train."""

import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from transformers import PreTrainedTokenizerFast
from full_device import (
    BASE,
    PEER,
    PROMPTS,
    catalogue,
    network,
    digest,
    synchronized_seconds,
)


def main(scratch, assets, original, out):
    expected = json.loads(original.read_text())["direct_reload"]
    start = time.monotonic()
    teacher = catalogue(scratch / PEER)
    bank = {
        k: torch.from_numpy(raw).cuda().view(dt).reshape(shape)
        for k, (raw, dt, shape) in teacher.items()
    }
    model, adapter = network(assets, bank)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(assets / "tokenizer.json"))
    samples = [
        (
            torch.tensor([tok.encode(p, add_special_tokens=False)], device="cuda"),
            tok.encode(y, add_special_tokens=False)[0],
        )
        for p, y in PROMPTS
    ]

    def logits(ids):
        return (
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
            .logits[0, -1]
            .float()
        )

    adapter.enabled = False
    torch.cuda.synchronize()
    load_teacher = time.monotonic() - start

    def targets():
        with torch.no_grad():
            return [logits(x).cpu() for x, _ in samples]

    get_targets, cache = synchronized_seconds(targets)
    assert [digest(x) for x in cache] == [
        r["teacher_sha256"] for r in expected["steps"]
    ]
    del teacher
    source = catalogue(scratch / BASE)

    def load_student():
        for k, (raw, _, _) in source.items():
            bank[k].view(torch.uint8).reshape(-1).copy_(torch.from_numpy(raw))

    swap_seconds, _ = synchronized_seconds(load_student)
    adapter.enabled = True
    opt = torch.optim.AdamW([adapter.A, adapter.B], lr=0.0005)

    def train():
        checks = []
        for (ids, target), t, row in zip(
            samples, cache, expected["steps"], strict=True
        ):
            y = logits(ids)
            kl = F.kl_div(y.log_softmax(-1), t.cuda().softmax(-1), reduction="sum")
            loss = 0.75 * kl - 0.25 * y.log_softmax(-1)[target]
            opt.zero_grad()
            loss.backward()
            assert (
                digest(y) == row["student_sha256"]
                and digest(adapter.A.grad) == row["grad_A"]
                and digest(adapter.B.grad) == row["grad_B"]
            )
            assert loss.item() == row["loss"]
            checks.append(loss.item())
            opt.step()
        return checks

    train_seconds, losses = synchronized_seconds(train)
    assert (
        digest(adapter.A) == expected["adapter_A"]
        and digest(adapter.B) == expected["adapter_B"]
    )
    out.write_text(
        json.dumps(
            dict(
                load_teacher_seconds=load_teacher,
                build_targets_seconds=get_targets,
                host_reload_student_seconds=swap_seconds,
                train_from_cached_seconds=train_seconds,
                wall_seconds=time.monotonic() - start,
                logit_bytes=sum(t.numel() * t.element_size() for t in cache),
                losses=losses,
                adapter_A=expected["adapter_A"],
                adapter_B=expected["adapter_B"],
                status="full finite teacher and student vectors, gradients, losses and final adapter matched fixed-prompt reference",
                hardware=torch.cuda.get_device_name(),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("scratch", "assets", "original", "out"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    main(a.scratch, a.assets, a.original, a.out)
