"""Recalculate the paired fresh-seed diagnostics from the three rank-distributed records."""

import argparse
import gzip
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIDES = ("stock", "candidate", "stock_repeat")
PAIRS = (("stock", "candidate"), ("stock", "stock_repeat"), ("stock_repeat", "candidate"))
STEPS = {1, 2, 3, 50, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 90, 100, 110, 120}


def check_arm(side, record, receipt):
    assert record["num_steps"] == 120 and record["measured_from_step"] == 6
    assert record["world_size"] == record["data_parallel_size"] == 8
    assert record["halo_commit"] == receipt["candidate" if side == "candidate" else "stock"]
    assert record["samples_per_step_list"] == [64] * 120
    assert len(record["grad_norms"]) == len(record["losses"]) == 120
    assert all(math.isfinite(x) for key in ("grad_norms", "losses") for x in record[key])
    assert all(x > 0 for x in record["grad_norms"])
    assert sorted(r["rank"] for r in record["fused_by_rank"]) == list(range(8))
    for rank in record["fused_by_rank"]:
        assert rank["fused_loaded"] == (side == "candidate")
        assert len(rank["sampled_tensors"]) == 16 and rank["elements_per_tensor"] == 2048
        assert set(map(int, rank["weight_updates"])) == STEPS
        assert all(0 <= count <= 2048 for v in rank["weight_updates"].values() for count in v["changed_per_tensor"])


def compare(arms, left, right):
    a, b = arms[left], arms[right]
    for key in (
        "batch_digests",
        "layout_digests",
        "tokens_per_step_list",
        "samples_per_step_list",
        "parameter_steps",
        "stepped_parameters",
        "config_sha256",
    ):
        assert a[key] == b[key]
    snapshots = {}
    for step in sorted(STEPS):
        inner = []
        for ar, br in zip(a["fused_by_rank"], b["fused_by_rank"], strict=True):
            assert ar["rank"] == br["rank"] and ar["sampled_tensors"] == br["sampled_tensors"]
            previous = br["weight_updates"][str(step)]["dot_products_against_prior_arms"]
            if left in previous:
                inner.append(previous[left])
            else:
                ax, bx, dot_diff, dot = ar["weight_updates"][str(step)]["dot_products_against_prior_arms"][right]
                inner.append((bx, ax, dot_diff, dot))
        a2, b2, d2, ab = map(sum, zip(*inner, strict=True))
        assert min(a2, b2) > 0 and d2 >= 0 and abs(d2 - (a2 + b2 - 2 * ab)) <= 1.0e-8 * (a2 + b2)
        snapshots[step] = {"relative_l2": math.sqrt(d2 / a2), "cosine": ab / math.sqrt(a2 * b2)}
    ratios = [bv / av for av, bv in zip(a["grad_norms"], b["grad_norms"], strict=True)]
    losses = [abs(av - bv) for av, bv in zip(a["losses"], b["losses"], strict=True)]
    return {
        "throughput_change_percent": 100 * (b["samples_per_second_per_gpu"] / a["samples_per_second_per_gpu"] - 1),
        "median_abs_loss_diff": statistics.median(losses),
        "max_abs_loss_diff": max(losses),
        "grad_ratio_range": [min(ratios), max(ratios)],
        "steps_grad_above_double": sum(r > 2 for r in ratios),
        "steps_grad_below_half": sum(r < 0.5 for r in ratios),
        "median_sampled_relative_l2": statistics.median(d["relative_l2"] for d in snapshots.values()),
        "sampled_steps": snapshots,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, help="Replayed records.json.gz to analyze in place of the archived run")
    args = cli.parse_args()
    receipt = json.loads((HERE / "receipt.json").read_bytes())
    packed = (args.records or HERE / "records.json.gz").read_bytes()
    if args.records is None:
        assert hashlib.sha256(packed).hexdigest() == receipt["records_sha256"]
    arms = json.loads(gzip.decompress(packed))
    assert set(arms) == set(SIDES)
    for name in SIDES:
        check_arm(name, arms[name], receipt)
    comparisons = {f"{left}_to_{right}": compare(arms, left, right) for left, right in PAIRS}
    metadata = {
        k: {
            "completions_per_second_per_gpu": arms[k]["samples_per_second_per_gpu"],
            "grad_norm_at_81_82": arms[k]["grad_norms"][80:82],
        }
        for k in SIDES
    }
    sys.stdout.write(json.dumps({"arms": metadata, "comparisons": comparisons}, indent=2) + "\n")


if __name__ == "__main__":
    main()
