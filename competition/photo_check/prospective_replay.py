"""Analyze the fixed complete holdout, or the separately designated two-panel diagnostic."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--data-dir",
    type=Path,
    default=Path(__file__).resolve().parent,
    help="Folder with paired scores, frozen eligibility, and worker completion receipt",
)
parser.add_argument(
    "--output",
    type=Path,
    help="Full result JSON (default result.json beside the source)",
)
args = parser.parse_args()
HERE = args.data_dir
if (HERE / "checksums.json").is_file():
    hashes = json.loads((HERE / "checksums.json").read_bytes())
    for name in (
        "paired-scores.json.gz",
        "locked-holdout.json.gz",
        "progress.json",
        "protocol.md",
    ):
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError("Unexpected checksum for " + name)
CODES = ("BLR", "BRT", "DRK", "FRM", "OBS", "ROT")
ARMS = ("base", "seed113")
r = json.loads(gzip.decompress((HERE / "paired-scores.json.gz").read_bytes()))
done = json.loads((HERE / "progress.json").read_bytes())
locked = json.loads(gzip.decompress((HERE / "locked-holdout.json.gz").read_bytes()))
by_offset = {case["offset"]: case for case in locked}
if len(by_offset) != 4863 or len({case["offset"] for case in r}) != len(r):
    raise ValueError("Unexpected source membership")
for scored in r:
    source = by_offset[scored["offset"]]
    if (scored["image"], scored["hash"], scored["panel"], scored["eligible"]) != (
        source["image"],
        source["sha256"],
        source["panel"],
        source["eligibility"] == "eligible",
    ):
        raise ValueError("Scored item disagrees with frozen eligibility")
if done["archived_forward_check"] != {"base": True, "seed113": True, "n": 4}:
    raise ValueError("Missing prior GPU release-verification receipt")
if done["completed"]:
    assert done["completed"]["n"] == len(r) == 4863
    outcome = "complete_locked_cohort"
else:
    if not {"1.1", "2.1"}.issubset(done["verified_panels"]):
        raise SystemExit("Insufficient complete prespecified fallback panels")
    r = [v for v in r if v["panel"] in ("1.1", "2.1")]
    outcome = "budget_limited_partial_pilot"
yes = np.array([x["answerable"] for x in r])
mask = np.array([x["majority_mask"] for x in r])
target = ~yes & (mask > 0)
clean = np.array([x["eligible"] for x in r])
panels = np.array([x["panel"] for x in r])
blocks = list(dict.fromkeys(panels.tolist()))
scores = {a: np.array([v[a] for v in r]) for a in ARMS}
pred = {a: scores[a].argmax(axis=1) for a in ARMS}
rank = {a: scores[a].max(axis=1) for a in ARMS}
named = {a: target & ((mask >> pred[a]) & 1).astype(bool) for a in ARMS}


def summarize(take):
    bypanel = {}
    total = {}
    for arm in ARMS:
        cases = []
        table = {}
        for panel in blocks:
            ids = np.flatnonzero(take & (panels == panel))
            budget = len(ids) // 5
            selected = ids[np.argsort(-rank[arm][ids], kind="stable")[:budget]]
            table[panel] = dict(
                photos=int(len(ids)),
                alerts=int(len(selected)),
                named=int(named[arm][selected].sum()),
                target_catches=int(target[selected].sum()),
                answerable=int(yes[selected].sum()),
            )
            cases.extend(selected.tolist())
        a = np.array(cases)
        total[arm] = {
            "photos": int(take.sum()),
            "alerts": len(a),
            "named": int(named[arm][a].sum()),
            "target_catches": int(target[a].sum()),
            "answerable": int(yes[a].sum()),
            "all_gold_targets": int(target[take].sum()),
            "correct_without_any_majority_blur": int(
                (named[arm][a] & ((mask[a] & 1) == 0)).sum()
            ),
            "descriptive_always_blur_on_same_selected_alerts": int(
                (target[a] & ((mask[a] & 1) != 0)).sum()
            ),
            "named_by_predicted_flaw": {
                c: int((named[arm][a] & (pred[arm][a] == k)).sum())
                for k, c in enumerate(CODES)
            },
            "misses": {
                "flagged_target_wrong_name": int((target[a] & ~named[arm][a]).sum()),
                "flagged_unanswerable_without_majority_flaw": int(
                    (~yes[a] & ~target[a]).sum()
                ),
                "target_not_flagged": int(target[take].sum() - target[a].sum()),
            },
        }
        bypanel[arm] = table
    return {"totals": total, "panels": bypanel}


# One eligible representative per candidate-only dHash graph component. Resample independently per panel.
# Stable source order on exact rank ties, including repeated representatives.
def paired_ci():
    rng = np.random.default_rng(42113)
    nboot = 10000
    diffs = np.zeros((nboot, 2), int)
    quota = 0
    for p in blocks:
        ids = np.flatnonzero(clean & (panels == p))
        k = len(ids) // 5
        quota += k
        for start in range(0, nboot, 100):
            sample = np.sort(
                rng.choice(ids, (min(100, nboot - start), len(ids)), replace=True),
                axis=1,
            )
            for s, arm in ((-1, "base"), (1, "seed113")):
                order = np.argsort(-rank[arm][sample], axis=1, kind="stable")[:, :k]
                chosen = np.take_along_axis(sample, order, axis=1)
                diffs[start : start + len(sample), 0] += s * named[arm][chosen].sum(
                    axis=1
                )
                diffs[start : start + len(sample), 1] += s * yes[chosen].sum(axis=1)
    ci = np.percentile(diffs * 100 / quota, [2.5, 97.5], axis=0)
    return {
        "draws": nboot,
        "seed": 42113,
        "named_per_100_flags": ci[:, 0].tolist(),
        "answerable_per_100_flags": ci[:, 1].tolist(),
    }


results = {
    "status": outcome,
    "clean": summarize(clean),
    "raw": summarize(np.ones(len(r), bool)),
    "paired_ci": paired_ci(),
}
t = results["clean"]["totals"]
results["observed_difference_per_100"] = {
    k: 100 * (t["seed113"][k] - t["base"][k]) / t["base"]["alerts"]
    for k in ("named", "answerable")
}
results["primary_gate_passed"] = bool(
    outcome == "complete_locked_cohort"
    and results["paired_ci"]["named_per_100_flags"][0] > 0
    and t["seed113"]["answerable"] <= t["base"]["answerable"]
)
out_path = args.output or HERE / "result.json"
out_path.parent.mkdir(exist_ok=True, parents=True)
out_path.write_text(json.dumps(results, indent=2) + "\n")
sys.stdout.write(
    json.dumps(
        {
            "condition": outcome,
            "base": t["base"],
            "seed113": t["seed113"],
            "ci": results["paired_ci"],
            "pass": results["primary_gate_passed"],
        }
    )
    + "\n"
)
