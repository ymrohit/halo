"""Passive diagnostic for stock and reconstructed teacher calls through Halo's chunked KL path."""
import atexit
import hashlib
import json
import os
from pathlib import Path
import sys

if os.environ.get("XOR_AUDIT_TRACE") and sys.argv[0].endswith("teacher_distill.py"):
    import torch
    from torch.nn.modules.module import register_module_forward_hook

    path = Path(os.environ["HALO_GPT_OSS_TEACHER_XOR"])
    head = json.loads((path / "manifest.json").read_bytes())["tensors"]["lm_head.weight"]
    seen = {"teacher_hidden": [], "student_hidden": [], "student_hidden_gradients": [],
            "projections": [], "teacher_storage": [], "forced_tile_rows": None}
    installed = False
    step = 0
    teacher_head_ptrs = set()
    teacher_owner = None

    def sha(tensor):
        contiguous = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
        return hashlib.sha256(contiguous.cpu().numpy().tobytes()).hexdigest()

    def add_projection_trace():
        from halo.trainers.head_projection import HeadProjector
        original = HeadProjector.project

        def traced(self, *rows):
            key = sha(self.weight)
            assert key in (head["base_sha256"], head["target_sha256"])
            teacher = key == head["target_sha256"]
            if teacher:
                teacher_head_ptrs.add(self.weight.data_ptr())
            output = original(self, *rows)
            seen["projections"].append({"step": step, "model": "teacher" if teacher else "student",
                                       "rows": output.shape[0], "sha256": sha(output)})
            return output
        HeadProjector.project = traced

    def watch(module, args, output):
        global installed, step, teacher_owner
        if type(module).__name__ != "GptOssModel" or output is None:
            return
        hidden = output.last_hidden_state
        if not installed:
            add_projection_trace()
            # Optional diagnostic forces multiple tiles on the tiny model. The default run changes no tile settings.
            if os.environ.get("XOR_TEST_TILE_ROWS"):
                from halo.kernels import logprobs
                limit = int(os.environ["XOR_TEST_TILE_ROWS"])
                logprobs.LOGIT_CHUNK_ELEMENTS = limit * int(head["shape"][0])
                seen["forced_tile_rows"] = limit
            installed = True
        if not module.training:
            step += 1
            seen["teacher_hidden"].append(sha(hidden))
            if teacher_owner is None:
                import gc
                # An observation-only search identifies the shell without changing the trainer or its call graph.
                for candidate in gc.get_referrers(module):
                    if isinstance(candidate, dict) and candidate.get("model") is module:
                        for ref in gc.get_referrers(candidate):
                            if isinstance(ref, dict) and ref.get("_modules") is candidate:
                                manager = ref.get("_halo_frozen_xor_groups")
                                if manager is not None:
                                    teacher_owner = manager
                                    break
            if teacher_owner is not None:
                manager = teacher_owner
                independent = []
                for name, (shell, leaf) in manager.slots.items():
                    if shell._parameters[leaf].data_ptr() != manager.aliases[name].data_ptr():
                        independent.append(name)
                seen["teacher_storage"].append({"independent": sorted(independent),
                    "permanently_owned_bytes": manager.pinned_bytes, "active_decoder_groups": len(manager.active)})
        else:
            seen["student_hidden"].append(sha(hidden))
            if hidden.requires_grad:
                hidden.register_hook(lambda gradient: seen["student_hidden_gradients"].append(sha(gradient)))

    register_module_forward_hook(watch)

    @atexit.register
    def save():
        seen["teacher_head_distinct_pointer_count"] = len(teacher_head_ptrs)
        seen["expected_teacher_head_sha256"] = head["target_sha256"]
        seen["expected_base_head_sha256"] = head["base_sha256"]
        seen["peak_allocated_byte_diagnostic"] = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
        Path(os.environ["XOR_AUDIT_TRACE"]).write_text(json.dumps(seen, indent=2) + "\n")
