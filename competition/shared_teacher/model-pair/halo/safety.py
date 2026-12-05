"""Exercise saved backward weights, patch rejection and alias restoration independently on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
from transformers import AutoConfig, AutoModelForCausalLM

from halo.models.gpt_oss_xor_teacher import make_frozen_xor_teacher


def digest(t):
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).reshape(-1).numpy().tobytes()
    ).hexdigest()


p = argparse.ArgumentParser()
p.add_argument("fixture", type=Path)
p.add_argument("result", type=Path)
a = p.parse_args()
student = AutoModelForCausalLM.from_pretrained(
    a.fixture / "student", attn_implementation="eager", dtype=torch.bfloat16
)
student.eval().requires_grad_(False)
cfg = AutoConfig.from_pretrained(a.fixture / "teacher")
t = make_frozen_xor_teacher(student, cfg, a.fixture / "bundle").eval()
state = t._halo_frozen_xor_groups
state.bind(student, train_prepared=True)
ids = torch.arange(22).reshape(2, 11)


def backward(interpose):
    inp = student.get_input_embeddings()(ids).detach().requires_grad_(True)
    logits = student(inputs_embeds=inp, use_cache=False).logits
    if interpose:
        with torch.no_grad():
            target = t(input_ids=ids, use_cache=False).logits
    else:
        target = None
    logits.float().square().mean().backward()
    return inp.grad, target


g0, _ = backward(False)
g1, target = backward(True)
assert torch.equal(g0, g1)
guards = {}


def refuse(key, action):
    try:
        action()
    except (RuntimeError, ValueError) as e:
        guards[key] = str(e)
    else:
        raise AssertionError("Guard omitted: " + key)


refuse("teacher_grad_enabled", lambda: t(input_ids=ids, use_cache=False))
assert not state.active
param = next(student.parameters())
param.requires_grad_(True)
refuse("trainable_base", lambda: state.bind(student, train_prepared=True))
param.requires_grad_(False)
with tempfile.TemporaryDirectory() as tmp:
    bp = Path(tmp) / "bundle"
    shutil.copytree(a.fixture / "bundle", bp)
    stream = bp / "patches.bin"
    b = bytearray(stream.read_bytes())
    b[0] ^= 1
    stream.write_bytes(b)
    broken = make_frozen_xor_teacher(student, cfg, bp).eval()
    hooks = broken._halo_frozen_xor_groups
    hooks.bind(student, train_prepared=True)
    with torch.no_grad():
        refuse("corrupt_patch", lambda: broken(input_ids=ids, use_cache=False))
    assert hooks.active == set()
    assert all(
        shell._parameters[name] is hooks.aliases[k]
        for k, (shell, name) in hooks.slots.items()
    )
with torch.no_grad():
    param.flatten()[0] += 1
refuse("wrong_base", lambda: state.bind(student, train_prepared=True))
v = {
    "cpu_target_logit_sha256": digest(target),
    "plain_input_grad_sha256": digest(g0),
    "teacher_interposed_input_grad_sha256": digest(g1),
    "input_gradient_nonzero": int(torch.count_nonzero(g0)),
    "guards": guards,
    "corruption_restored_all_teacher_aliases": True,
}
a.result.write_text(json.dumps(v, indent=2) + "\n")
