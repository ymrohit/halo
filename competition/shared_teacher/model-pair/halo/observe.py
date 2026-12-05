"""Passive audit hook loaded as sitecustomize by the two native launches."""
import atexit
import hashlib
import json
import os
from pathlib import Path
import sys

if os.environ.get("XOR_AUDIT_TRACE") and sys.argv[0].endswith("teacher_distill.py"):
    import torch
    from torch.nn.modules.module import register_module_forward_hook
    out={"student_logits":[],"teacher_logits":[],"student_logit_gradients":[],"base_unchanged_across_teacher":[],"teacher_groups":[]}
    live={}
    def sha(x):
        return hashlib.sha256(x.detach().contiguous().view(torch.uint8).reshape(-1).cpu().numpy().tobytes()).hexdigest()
    def watch(module, args, result):
        if type(module).__name__!="GptOssForCausalLM" or result is None:return
        logits=result.logits
        if module.training and logits.requires_grad:
            out["student_logits"].append(sha(logits))
            logits.register_hook(lambda grad: out["student_logit_gradients"].append(sha(grad)))
            live.clear()
            for name,p in module.named_parameters():
                if ".lora_" not in name:
                    live[name]=(p,p.data_ptr(),p._version,sha(p))
        else:
            out["teacher_logits"].append(sha(logits))
            if live:out["base_unchanged_across_teacher"].append(all(p.data_ptr()==ptr and p._version==version and sha(p)==ref for p,ptr,version,ref in live.values()))
            groups=getattr(module,"_halo_frozen_xor_groups",None)
            if groups:
                base_ptrs={ptr for _,ptr,_,_ in live.values()}
                out["teacher_groups"].append({"active_after_forward":len(groups.active),"restores":groups.restored_calls,
                  "largest_reconstructed_group_bytes":groups.peak_group_bytes,"idle_aliased_parameters":sum(p.data_ptr() in base_ptrs for p in module.parameters()),
                  "parameter_count":len(list(module.parameters()))})
    register_module_forward_hook(watch)
    @atexit.register
    def write():
        out["device"]=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu'
        out["cuda_alloc_peak_bytes"]=torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        Path(os.environ["XOR_AUDIT_TRACE"]).write_text(json.dumps(out,indent=2)+'\n')
