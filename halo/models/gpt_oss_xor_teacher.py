"""A distinct frozen GPT-OSS teacher, materialized one module group at a time over an immutable LoRA base."""
import copy
import hashlib
import json
import os
from pathlib import Path
import zlib

from accelerate import init_empty_weights
import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM


def _cpu_bytes(p):
    return p.detach().contiguous().view(torch.uint8).reshape(-1).cpu().numpy().tobytes()


def _restore(base, record, stream):
    with stream.open("rb") as fd:
        fd.seek(record["offset"])
        stored = fd.read(record["length"])
    if hashlib.sha256(stored).hexdigest() != record["patch_sha256"]:
        raise ValueError("Frozen teacher patch checksum differs")
    plain = zlib.decompress(stored)
    count = record["changed_bytes"]
    if record["mode"] == "sparse":
        dtype = "<u4" if base.numel()*base.element_size() <= 2**32 else "<u8"
        split = np.dtype(dtype).itemsize * count
        if len(plain) != split + count:
            raise ValueError("Frozen teacher sparse length differs")
        offsets = torch.from_numpy(np.frombuffer(plain[:split],dtype=dtype).astype("int64")).to(base.device)
        changes = torch.from_numpy(np.frombuffer(plain[split:],dtype="u1").copy()).to(base.device)
        data = base.detach().contiguous().view(torch.uint8).reshape(-1).clone()
        data[offsets] = data[offsets].bitwise_xor(changes)
    elif record["mode"] == "dense":
        if len(plain) != base.numel()*base.element_size():
            raise ValueError("Frozen teacher XOR length differs")
        delta = torch.from_numpy(np.frombuffer(plain,dtype="u1").copy()).to(base.device)
        data = base.detach().contiguous().view(torch.uint8).reshape(-1).bitwise_xor(delta)
    else:
        raise ValueError("Unknown teacher patch format")
    return nn.Parameter(data.view(base.dtype).reshape(base.shape),requires_grad=False)


class FrozenXorGroups:
    """Only the teacher shell's parameter references change. The student and its autograd versions never change."""
    def __init__(self, model, manifest, path, *, pin_output_head=False):
        self.model = model
        self.entries = manifest["tensors"]
        self.stream = path / "patches.bin"
        self.patch_storage = os.environ.get("HALO_GPT_OSS_TEACHER_PATCH_STORAGE", "disk")
        if self.patch_storage not in ("disk", "device"):
            raise ValueError("Teacher patch storage must be disk or device")
        self.device_patches = {}
        self.pinned_names = set()
        self.pinned_bytes = 0
        self.slots = {}
        self.active = set()
        self.restored_calls = 0
        self.peak_group_bytes = 0
        self.aliases = {}
        by_group = {}
        for name, p in model.named_parameters():
            parent, leaf = name.rsplit(".",1)
            self.slots[name] = (model.get_submodule(parent),leaf)
            if self.entries[name]["changed_bytes"]:
                # Chunked KL reads the output projection directly and retains it for backward recomputation.
                if pin_output_head and self.slots[name][0] is model.get_output_embeddings():
                    self.pinned_names.add(name)
                    continue
                parts = name.split(".")
                group = ".".join(parts[:3]) if name.startswith("model.layers.") else parent
                by_group.setdefault(group,[]).append(name)
        for group,names in by_group.items():
            module = model.get_submodule(group)
            module.register_forward_pre_hook(self.before(group,names))
            module.register_forward_hook(self.after(group,names),always_call=True)

    def bind(self, student, *, train_prepared):
        if hasattr(student,"get_base_model"):
            student = student.get_base_model()
        actual = {k.replace(".base_layer.","."):p for k,p in student.named_parameters() if ".lora_" not in k}
        if self.active or set(actual)!=set(self.entries) or set(actual)!=set(self.slots):
            raise ValueError("Student and teacher must have matching canonical parameter names")
        self.pinned_bytes = 0
        self.device_patches.clear()
        if train_prepared and self.patch_storage == "device":
            from halo.models.device_restore import DeviceXor, warm_sparse
            warm_sparse(next(iter(actual.values())).device)
        for k,p in actual.items():
            r=self.entries[k]
            if train_prepared and p.requires_grad:
                raise ValueError("Teacher sharing requires an immutable student base; only LoRA may train")
            if list(p.shape)!=r["shape"] or str(p.dtype)!=r["dtype"] or not p.is_contiguous():
                raise ValueError(f"Incompatible frozen parameter {k}")
            if train_prepared and hashlib.sha256(_cpu_bytes(p)).hexdigest()!=r["base_sha256"]:
                raise ValueError(f"Frozen base does not match patch input for {k}")
            shell,leaf=self.slots[k]
            alias=nn.Parameter(p.detach(),requires_grad=False)
            shell._parameters[leaf]=alias
            self.aliases[k]=alias
            if train_prepared and k in self.pinned_names:
                recovered = _restore(alias, r, self.stream)
                if hashlib.sha256(_cpu_bytes(recovered)).hexdigest() != r["target_sha256"]:
                    raise ValueError(f"Reconstructed teacher output projection differs for {k}")
                shell._parameters[leaf] = recovered
                self.pinned_bytes += recovered.numel() * recovered.element_size()
            elif train_prepared and self.patch_storage == "device" and r["changed_bytes"]:
                self.device_patches[k] = DeviceXor.load(self.stream, r, alias)

    def before(self, group, names):
        def load(module,args):
            if group in self.active or torch.is_grad_enabled():
                raise RuntimeError("Frozen teacher group requires nonreentrant no_grad inference")
            self.active.add(group)
            total=0
            for k in names:
                shell,leaf=self.slots[k]
                if self.patch_storage == "device":
                    recovered = self.device_patches[k].materialize(self.aliases[k])
                else:
                    recovered = _restore(self.aliases[k], self.entries[k], self.stream)
                shell._parameters[leaf]=recovered
                total+=recovered.numel()*recovered.element_size()
            self.restored_calls+=1
            self.peak_group_bytes=max(self.peak_group_bytes,total)
        return load

    def after(self, group, names):
        def release(module,args,result):
            for k in names:
                shell,leaf=self.slots[k]
                shell._parameters[leaf]=self.aliases[k]
            self.active.discard(group)
        return release


def make_frozen_xor_teacher(student, config, bundle, *, pin_output_head=False):
    """Build only module structure and independent rotary buffers; no dense teacher checkpoint is opened."""
    path=Path(bundle)
    manifest=json.loads((path/"manifest.json").read_bytes())
    if manifest["format"]!="halo-gptoss-xor-v1" or config.model_type!="gpt_oss" or student.config.model_type!="gpt_oss":
        raise ValueError("Frozen teacher patches currently support GPT-OSS only")
    if getattr(config,"quantization_config",None) or getattr(student.config,"quantization_config",None):
        raise ValueError("Frozen teacher runtime currently supports unpacked floating-point weights only")
    if any(p.dtype!=torch.bfloat16 for p in student.parameters()):
        raise ValueError("Frozen teacher proof currently requires a BF16 LoRA base")
    teacher_config = copy.deepcopy(config)
    with init_empty_weights(include_buffers=False):
        teacher=AutoModelForCausalLM.from_config(teacher_config,attn_implementation="eager",dtype=torch.bfloat16)
    hooks=FrozenXorGroups(teacher,manifest,path,pin_output_head=pin_output_head)
    hooks.bind(student,train_prepared=False)
    teacher._halo_frozen_xor_groups=hooks
    return teacher
