"""Audit exact stock/candidate projection, recompute, hidden gradients and LoRA state on the same fixture."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("scratch", type=Path)
p.add_argument("result", type=Path)
args = p.parse_args()
w = args.scratch

def digest(data):
    return hashlib.sha256(data).hexdigest()

assert not (w / "fixture/teacher/model.safetensors").exists()
result = {"trainer": "scripts/training/distillation/teacher_distill.py", "use_chunked_distillation_loss": True,
          "dense_file_withheld_on_candidate": True, "common_yaml_sha256": digest((w/"fixture/train.yaml").read_bytes())}
traces = {}
for arm in ["stock", "candidate"]:
    trace = json.loads((w / f"{arm}-trace.json").read_bytes())
    traces[arm] = trace
    d = w/f"{arm}-out/checkpoint-4"
    keys = ("step","loss","sft_loss","distillation_loss","grad_norm")
    history = [{k:r[k] for k in keys} for r in json.loads((d/"trainer_state.json").read_bytes())["log_history"] if "grad_norm" in r]
    assert len(history) == len(trace["student_hidden"]) == len(trace["student_hidden_gradients"]) == 4
    assert trace["teacher_head_distinct_pointer_count"] == 1
    assert trace["expected_base_head_sha256"] != trace["expected_teacher_head_sha256"]
    assert all(a != b for a,b in zip(trace["teacher_hidden"][-4:], trace["student_hidden"], strict=True))
    result[arm] = {"history":history, "adapter_sha256":digest((d/"adapter_model.safetensors").read_bytes()),
                   "adapter_bytes":(d/"adapter_model.safetensors").stat().st_size}
for key in ["projections", "student_hidden", "student_hidden_gradients", "forced_tile_rows"]:
    assert traces["stock"][key] == traces["candidate"][key], key
assert result["stock"] == result["candidate"]
s = traces["stock"]
c = traces["candidate"]
assert s["teacher_hidden"][-4:] == c["teacher_hidden"][-4:]
assert len(c["teacher_storage"]) >= 4
assert all(item == {"independent":["lm_head.weight"], "permanently_owned_bytes":28224, "active_decoder_groups":0} for item in c["teacher_storage"][-4:])
counts = Counter((r["model"],r["step"]) for r in s["projections"])
assert len(counts) == 8 and all(n >= 2 and n % 2 == 0 for n in counts.values())
shape = {k: [v for (m,_), v in counts.items() if k == m] for k in ["teacher","student"]}
result.update({"teacher_head_sha256":c["expected_teacher_head_sha256"], "base_head_sha256":c["expected_base_head_sha256"],
               "teacher_head_single_allocation_all_steps":True, "teacher_distinct_permanent_bytes":28224,
               "teacher_hidden_sha256":c["teacher_hidden"][-4:], "student_hidden_sha256":c["student_hidden"],
               "student_hidden_gradient_sha256":c["student_hidden_gradients"],
               "projection_calls_by_update_including_backward_recompute":shape,
               "equal_projected_logits_calls":sum(len(r["sha256"])==64 for r in s["projections"]),
               "forced_tile_rows":s["forced_tile_rows"], "all_projection_records_sha256":digest(json.dumps(s["projections"],sort_keys=True).encode()),
               "probe_cuda_bytes_diagnostic":{arm:t["peak_allocated_byte_diagnostic"] for arm,t in traces.items()}})
args.result.write_text(json.dumps(result,indent=2)+"\n")
