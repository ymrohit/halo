"""Verify the two official measurements and every launch's recorded input IDs."""

import argparse
import json
import math
from statistics import median
from pathlib import Path


ROW = "gemma4-26b-a4b-tokenization-cpu16"
BASE = "2e91de0e3aab1387d608845ecc3ec119c7924775"
HEAD = "b18f496516b8ea8c8a09a35a0508e50524137f06"
MODEL = {"id": "google/gemma-4-26B-A4B-it", "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"}
DATA_HASHES = {
    "text_sha256": "387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5",
    "file_sha256": "6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf",
}
EXPECTED_OUTPUT = {
    "content_sha256": "dae5e4493a27859e2b32382bb5dc99205eb24b3ef391b0a552054c3283387cab",
    "digest_columns": ["input_ids"],
    "tokenizer_sha256": "bca34862f49c6a63155300a313b0d3f901ad1c16d619d19c2677ba963449085d",
    "input_rows": 100_000,
    "tokenized_rows": 100_000,
    "total_tokens": 103_527_061,
}


def verify_run(result_path: Path, records_path: Path, repeats: int) -> dict:
    result = json.loads(result_path.read_bytes())
    records = json.loads(records_path.read_bytes())
    assert result["row"] == ROW and result["model"] == MODEL
    assert (result["base_commit"], result["head_commit"]) == (BASE, HEAD)
    assert result["data_sha256"] == DATA_HASHES and result["warm_up"] == "run"
    assert result["cpus_pinned"] == list(range(16)) and result["world_size"] is None
    assert result["repeats"] == repeats and result["launches"] == 2 * (repeats + 1)
    assert result["kit_modified"] is False and result["head_changed_during_run"] is False
    assert result["head"]["modified"] is False and result["points_complete"]
    assert len(result["points"]) == 1
    point = result["points"][0]
    assert set(point["checks"]) == {"inputs", "batch_digests", "cold_launches", "whole_launch"}
    assert all(check["pass"] for check in point["checks"].values())
    assert result["verdict"]["pass"]
    names = {f"{side}-{n}" for side in ("base", "head") for n in range(1, repeats + 1)}
    assert set(records) == names | {"warm-up-base", "warm-up-head"}
    for name, record in records.items():
        assert {key: record[key] for key in EXPECTED_OUTPUT} == EXPECTED_OUTPUT, name
    deviations = []
    for side in ("base", "head"):
        rates = point[f"{side}_repeats"]
        assert len(rates) == repeats and median(rates) == point[f"{side}_rate"]
        for index, rate in enumerate(rates, start=1):
            seconds = records[f"{side}-{index}"]["tokenize_s"]
            assert abs(EXPECTED_OUTPUT["total_tokens"] / rate - seconds) <= 0.00051
        center = median(rates)
        distances = sorted(abs(rate / center - 1) for rate in rates)
        deviations.extend(distances[repeats % 2 :])
    margin = max(0.01, 4 * median(deviations))
    assert math.isclose(margin, point["noise_margin"])
    ratio = point["head_rate"] / point["base_rate"]
    within_noise = abs(ratio - 1) < margin
    assert point["within_noise"] is within_noise
    assert math.isclose(result["verdict"]["gain"], 1 if within_noise else ratio)
    return {
        "repeats": repeats,
        "verified_launches": len(records),
        "base_tokens_per_second": point["base_rate"],
        "head_tokens_per_second": point["head_rate"],
        "raw_gain_pct": 100 * (point["head_rate"] / point["base_rate"] - 1),
        "credited_gain_pct": 100 * (result["verdict"]["gain"] - 1),
        "noise_margin_pct": 100 * point["noise_margin"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first_result", type=Path)
    parser.add_argument("first_launches", type=Path)
    parser.add_argument("repeat_result", type=Path)
    parser.add_argument("repeat_launches", type=Path)
    args = parser.parse_args()
    first = verify_run(args.first_result, args.first_launches, 3)
    repeat = verify_run(args.repeat_result, args.repeat_launches, 6)
    assert first["credited_gain_pct"] == 0
    print(json.dumps({"first": first, "repeat": repeat, "all_launches": EXPECTED_OUTPUT}, indent=2))
