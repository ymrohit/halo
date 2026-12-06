"""Cross-check the six measured records against the published summary without a GPU."""

import gzip
import hashlib
import json
import sys
from statistics import median

from replay import BASE, CANDIDATE, CHECKS, HERE

FIELDS = {
    "allocated_gib": "peak_mem_allocated_gib",
    "reserved_gib": "peak_mem_reserved_gib",
    "warm_tokens_per_second": "tokens_per_second_per_gpu",
    "complete_seconds": "total_seconds",
}


def main():
    summary = json.loads((HERE / "result.json").read_text())
    blob = (HERE / "records.json.gz").read_bytes()
    assert hashlib.sha256(blob).hexdigest() == summary["records_sha256"]
    records = json.loads(gzip.decompress(blob))
    assert set(records) == {f"{i}-{side}" for i in range(1, 4) for side in ("stock", "candidate")}
    metrics = []
    for i in range(1, 4):
        pair = {side: records[f"{i}-{side}"] for side in ["stock", "candidate"]}
        for side, r in pair.items():
            assert r["halo_commit"] == (BASE if side == "stock" else CANDIDATE)
            assert (
                r["num_steps"] == 200
                and r["tokens_per_step_list"] == [1024] * 200
                and r["samples_per_step_list"] == [1] * 200
            )
            assert r["order_verification"]["canonical_rows_by_rank"]["0"] == list(range(200))
            assert r["data_verification"]["result"] == "exact match" and r["data_verification"]["rows_checked"] == 200
            assert set(r["stepped_parameters"]["0"]) == {240} and r["parameter_steps"]["0"] == [1] * 200
        assert all(pair["stock"][k] == pair["candidate"][k] for k in CHECKS)
        values = {side: {key: r[field] for key, field in FIELDS.items()} for side, r in pair.items()}
        changes = {k: 100 * (values["candidate"][k] / values["stock"][k] - 1) for k in FIELDS}
        assert summary["pairs"][i - 1]["values"] == values
        assert summary["pairs"][i - 1]["change_pct"] == changes
        metrics.append(changes)
    assert summary["median_paired_change_pct"] == {k: median(r[k] for r in metrics) for k in FIELDS}
    for side in ["stock", "candidate"]:
        assert summary["medians"][side] == {
            k: median(records[f"{i}-{side}"][field] for i in range(1, 4)) for k, field in FIELDS.items()
        }
    sys.stdout.write(
        "Verified six 200-update records, every paired trajectory and adapter digest, three timing pairs and peaks.\n"
    )


if __name__ == "__main__":
    main()
