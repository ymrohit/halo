"""Verify a reversible, full-release GPT-OSS teacher/student on one GPU against independent loads."""

import argparse
import hashlib
import json
import mmap
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import GptOssConfig, GptOssForCausalLM, PreTrainedTokenizerFast
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssRotaryEmbedding

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "gpu"))
sys.path.insert(0, str(HERE.parent / "systems"))
from patch import encode  # noqa: E402  (shared study implementation)
from expert_kernels import expand  # noqa: E402  (shared GPT-OSS decoder)

BASE = "gpt-oss-20b"
PEER = "gpt-oss-safeguard-20b"
PROMPTS = [
    ("Water turns into ice when its temperature is sufficiently", " low"),
    ("If a bus leaves at six and travels for two hours, it arrives at", " eight"),
    ("On a compass, the opposite of east is", " west"),
]


def digest(t):
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy()
    ).hexdigest()


def catalogue(root):
    result = {}
    for f in sorted(root.glob("model-*.safetensors")):
        with f.open("rb") as h:
            size = int.from_bytes(h.read(8), "little")
            fields = json.loads(h.read(size))
        raw = np.memmap(f, dtype="u1", mode="c")
        for k, v in fields.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            result[k] = (
                raw[8 + size + a : 8 + size + b],
                {"BF16": torch.bfloat16, "U8": torch.uint8, "F32": torch.float32}[
                    v["dtype"]
                ],
                v["shape"],
            )
    if len(result) != 459:
        raise ValueError("expected all released tensors")
    return result


class ReleasedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, blocks, scales):
        ctx.save_for_backward(blocks, scales)
        w = expand(blocks.flatten(1), scales.flatten(1))
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, grad):
        blocks, scales = ctx.saved_tensors
        w = expand(blocks.flatten(1), scales.flatten(1))
        return grad @ w, None, None


class ReleasedExperts(nn.Module):
    def __init__(self, bank, key):
        super().__init__()
        self.bank = {
            n: bank[key + "." + n]
            for n in (
                "gate_up_proj_blocks",
                "gate_up_proj_scales",
                "gate_up_proj_bias",
                "down_proj_blocks",
                "down_proj_scales",
                "down_proj_bias",
            )
        }

    def project(self, x, expert, stem):
        w = self.bank
        return (
            ReleasedLinear.apply(
                x, w[stem + "_blocks"][expert], w[stem + "_scales"][expert]
            )
            + w[stem + "_bias"][expert]
        )

    def forward(self, hidden_states, router_indices, routing_weights):
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        result = torch.zeros_like(x)
        for e in torch.unique(router_indices, sorted=True).tolist():
            rows = torch.where((router_indices == e).any(dim=-1))[0]
            both = self.project(x[rows], e, "gate_up_proj")
            gate = both[:, ::2].clamp(max=7)
            up = both[:, 1::2].clamp(-7, 7)
            combined = (up + 1) * (gate * torch.sigmoid(gate * 1.702))
            y = self.project(combined, e, "down_proj") * routing_weights[rows, e, None]
            result = result.index_add(0, rows, y.to(x.dtype))
        return result.reshape_as(hidden_states)


class LastAdapter(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.linear = linear
        device = linear.weight.device
        generator = torch.Generator(device=device).manual_seed(104729)
        self.A = nn.Parameter(
            torch.randn((4, linear.in_features), generator=generator, device=device)
            * 0.01
        )
        self.B = nn.Parameter(torch.zeros(linear.out_features, 4, device=device))
        self.enabled = True

    def forward(self, x):
        y = self.linear(x)
        if self.enabled:
            y = y + F.linear(F.linear(x.float(), self.A), self.B).to(y.dtype)
        return y


def network(conf, bank):
    cfg = GptOssConfig.from_pretrained(conf, local_files_only=True)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        model = GptOssForCausalLM(cfg)
    model.model.rotary_emb = GptOssRotaryEmbedding(cfg, device="cuda")
    for i, layer in enumerate(model.model.layers):
        name = f"model.layers.{i}.mlp.experts"
        layer.mlp.experts = ReleasedExperts(bank, name)
    for name, _ in list(model.named_parameters()):
        parent, key = name.rsplit(".", 1)
        setattr(
            model.get_submodule(parent),
            key,
            nn.Parameter(bank[name], requires_grad=False),
        )
    module = model.model.layers[-1].self_attn
    module.v_proj = LastAdapter(module.v_proj)
    model.eval()
    return model, module.v_proj


def synchronized_seconds(fn):
    torch.cuda.synchronize()
    start = time.monotonic()
    ans = fn()
    torch.cuda.synchronize()
    return time.monotonic() - start, ans


def main(scratch, assets, out, online=False, reload_first=False):
    verified = json.loads((scratch / "verified.json").read_text())
    sources = {s: catalogue(scratch / s) for s in (BASE, PEER)}
    a, b = sources.values()
    assert a.keys() == b.keys()
    for k in a:
        assert a[k][1:] == b[k][1:]
    bank = {}
    patches = {}
    changed = patch_bytes = 0
    start = time.monotonic()
    for i, (name, (raw, dt, sh)) in enumerate(sorted(a.items())):
        # A bytewise buffer underlies all views consumed by the transformer.
        bank[name] = torch.from_numpy(raw).to("cuda").view(dt).reshape(sh)
        enc = encode(raw, b[name][0])
        patches[name] = enc.upload()
        changed += enc.nonzero
        patch_bytes += sum(z.numel() * z.element_size() for z in patches[name].arrays)
        if (i + 1) % 100 == 0:
            print("tensor pairs loaded", i + 1, flush=True)
    del enc
    torch.cuda.synchronize()
    print("full pair on device", patch_bytes, flush=True)
    model, adapter = network(assets, bank)
    tok = PreTrainedTokenizerFast(tokenizer_file=str(assets / "tokenizer.json"))
    batches = [
        (
            torch.tensor([tok.encode(p, add_special_tokens=False)], device="cuda"),
            tok.encode(y, add_special_tokens=False)[0],
        )
        for p, y in PROMPTS
    ]

    # Bound the pinned staging allocation. Process file ranges sequentially so a
    # low-RAM host never pins an entire multi-gigabyte parameter for one copy.
    stage = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
    seen_maps = {
        side: {id(row[0]._mmap): row[0]._mmap for row in tensors.values()}
        for side, tensors in sources.items()
    }

    def reload(side):
        other = PEER if side == BASE else BASE
        for mapping in seen_maps[other].values():
            mapping.madvise(mmap.MADV_DONTNEED)
        for mapping in seen_maps[side].values():
            mapping.madvise(mmap.MADV_SEQUENTIAL)
        rows = sorted(
            sources[side].items(),
            key=lambda row: (id(row[1][0]._mmap), row[1][0].ctypes.data),
        )
        with torch.no_grad():
            for k, (raw, _, _) in rows:
                target = bank[k].view(torch.uint8).reshape(-1)
                for i in range(0, len(raw), stage.numel()):
                    n = min(stage.numel(), len(raw) - i)
                    stage[:n].copy_(torch.from_numpy(raw[i : i + n]))
                    target[i : i + n].copy_(stage[:n])

    def flip():
        for k, patch in patches.items():
            patch.apply(bank[k].view(torch.uint8).reshape(-1))

    def logits(ids):
        return (
            model(input_ids=ids, use_cache=False, logits_to_keep=1)
            .logits[0, -1]
            .float()
        )

    initial = {k: v.detach().clone() for k, v in [("A", adapter.A), ("B", adapter.B)]}

    def run(share):
        with torch.no_grad():
            adapter.A.copy_(initial["A"])
            adapter.B.copy_(initial["B"])
        opt = torch.optim.AdamW([adapter.A, adapter.B], lr=0.0005)
        logs = []
        enter = []
        exit_teacher = []
        torch.cuda.synchronize()
        run_start = time.monotonic()
        for j, (ids, target) in enumerate(batches):
            action = None
            if online:
                # The teacher sees the just-updated student's live greedy continuation.
                # Its target for this prefix becomes available only after that action.
                adapter.enabled = True
                with torch.no_grad():
                    action = int(logits(ids).argmax())
                ids = torch.cat((ids, ids.new_tensor([[action]])), dim=-1)
            elapsed, _ = synchronized_seconds(flip if share else lambda: reload(PEER))
            enter.append(elapsed)
            adapter.enabled = False
            with torch.no_grad():
                teacher = logits(ids)
            elapsed, _ = synchronized_seconds(flip if share else lambda: reload(BASE))
            exit_teacher.append(elapsed)
            adapter.enabled = True
            student = logits(ids)
            if not torch.isfinite(teacher).all() or not torch.isfinite(student).all():
                raise ValueError("nonfinite logits")
            kl = F.kl_div(student.log_softmax(-1), teacher.softmax(-1), reduction="sum")
            target_loss = -student.log_softmax(-1)[target]
            loss = kl if online else 0.75 * kl + 0.25 * target_loss
            opt.zero_grad()
            loss.backward()
            logs.append(
                dict(
                    teacher_sha256=digest(teacher),
                    student_sha256=digest(student),
                    target=None if online else target,
                    online_action=action,
                    kl=kl.item(),
                    loss=loss.item(),
                    teacher_top=int(teacher.argmax()),
                    student_top=int(student.argmax()),
                    grad_A=digest(adapter.A.grad),
                    grad_B=digest(adapter.B.grad),
                )
            )
            opt.step()
            print(
                "shared" if share else "reload",
                "update",
                j + 1,
                logs[-1]["loss"],
                flush=True,
            )
        torch.cuda.synchronize()
        return dict(
            wall_seconds=time.monotonic() - run_start,
            steps=logs,
            adapter_A=digest(adapter.A),
            adapter_B=digest(adapter.B),
            to_teacher_seconds=enter,
            to_student_seconds=exit_teacher,
        )

    if reload_first:
        torch.cuda.reset_peak_memory_stats()
        reference = run(False)
        reference_peak = torch.cuda.max_memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        shared = run(True)
        shared_peak = torch.cuda.max_memory_allocated()
    else:
        torch.cuda.reset_peak_memory_stats()
        shared = run(True)
        shared_peak = torch.cuda.max_memory_allocated()
        del patches
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        reference = run(False)
        reference_peak = torch.cuda.max_memory_allocated()
    matched = [s == r for s, r in zip(shared["steps"], reference["steps"], strict=True)]
    assert all(matched) and all(
        shared[k] == reference[k] for k in ("adapter_A", "adapter_B")
    )
    assert any(r["teacher_sha256"] != r["student_sha256"] for r in reference["steps"])
    assert digest(adapter.B) != digest(initial["B"])
    from safetensors.torch import save_file

    save_file(
        {
            "last_v_proj.A": adapter.A.detach().cpu(),
            "last_v_proj.B": adapter.B.detach().cpu(),
        },
        str(out.with_suffix(".safetensors")),
    )
    adapter_file = out.with_suffix(".safetensors")
    report = dict(
        verified_inputs=verified,
        hardware=torch.cuda.get_device_name(),
        device_total_bytes=torch.cuda.get_device_properties(0).total_memory,
        torch=torch.__version__,
        transformers=__import__("transformers").__version__,
        layers=len(model.model.layers),
        tensor_count=len(bank),
        base_tensor_bytes=sum(x.numel() * x.element_size() for x in bank.values()),
        gpu_patch_payload_bytes=patch_bytes,
        changed_tensor_bytes=changed,
        peak_shared_allocated_bytes=shared_peak,
        peak_reload_allocated_bytes=reference_peak,
        reload_peak_includes_patch=reload_first,
        online=online,
        reload_first=reload_first,
        reload_method="16 MiB pinned staging, file-offset order",
        input_ids=[x.tolist()[0] for x, _ in batches],
        adapter_weights_sha256=hashlib.sha256(adapter_file.read_bytes()).hexdigest(),
        shared=shared,
        direct_reload=reference,
        wall_seconds=time.monotonic() - start,
    )
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("scratch", "assets", "out"):
        p.add_argument(a, type=Path)
    p.add_argument("--online", action="store_true")
    p.add_argument("--reload-first", action="store_true")
    v = p.parse_args()
    main(v.scratch, v.assets, v.out, v.online, v.reload_first)
