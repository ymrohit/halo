"""Verify the retained receipts and assemble model, storage and switching results offline."""

import hashlib
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text())


def summary():
    archive = read("full-archive.json")["files"]
    forward = read("full-to-safeguard.json")["verified_sha256_pairs"]
    reverse = read("full-to-base.json")["verified_sha256_pairs"]
    for name, item in archive.items():
        assert forward[name] == item["sha256"] == reverse[name][::-1]
    fixed = read("full-device.json")
    online = [read(f"online-{i}.json") for i in (1, 2, 3)]
    for run in [fixed, *online]:
        for key in ("steps", "adapter_A", "adapter_B"):
            assert run["shared"][key] == run["direct_reload"][key]
        assert len(run["shared"]["steps"]) == 3
        assert (
            run["base_tensor_bytes"] * 2
            > run["device_total_bytes"]
            > run["peak_shared_allocated_bytes"]
        )
        for step in run["shared"]["steps"]:
            assert step["student_sha256"] != step["teacher_sha256"]
    for r in online:
        assert r["shared"]["steps"] == online[0]["shared"]["steps"]
    for name, run in [
        ("verified-last-v.safetensors", fixed),
        ("online-1.safetensors", online[0]),
    ]:
        assert (
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            == run["adapter_weights_sha256"]
        )
    warm = [
        s
        for r in online
        for direction in ("to_teacher_seconds", "to_student_seconds")
        for s in r["shared"][direction][1:]
    ]
    pinned = read("pinned-transfer.json")
    cache = read("offline-cache.json")
    assert cache["adapter_B"] == fixed["shared"]["adapter_B"]
    return {
        "native_bytes_per_model": fixed["base_tensor_bytes"],
        "native_bytes_two_banks": 2 * fixed["base_tensor_bytes"],
        "archived_shard_bytes_per_model": sum(
            it["file_bytes"] for it in archive.values()
        ),
        "archive_payload_with_framing_bytes": sum(
            it["patch_bytes"] for it in archive.values()
        ),
        "changed_bytes": fixed["changed_tensor_bytes"],
        "device_delta_bytes": fixed["gpu_patch_payload_bytes"],
        "full_model_peak_allocated_bytes_fixed": fixed["peak_shared_allocated_bytes"],
        "full_model_peak_allocated_bytes_online": [
            r["peak_shared_allocated_bytes"] for r in online
        ],
        "online_paired_processes": len(online),
        "all_three_online_trajectories_and_adapters_equal": True,
        "independent_control_restore_methods": [
            r.get("reload_method", "pageable source tensor copies") for r in online
        ],
        "online_actions": [
            row["online_action"] for row in online[0]["shared"]["steps"]
        ],
        "median_warm_switch_ms": median(warm) * 1000,
        "warm_switch_ms_range": [min(warm) * 1000, max(warm) * 1000],
        "warm_switch_count": len(warm),
        "switch_timing_scope": "On-device role switch only. Excludes the first transition in each direction per run. Local RTX 4090 with other processes present during parts of the experiments.",
        "pinned_host_transfer_seconds_per_bank": pinned["median_seconds"],
        "offline_cache_bytes_for_three_fixed_positions": cache["logit_bytes"],
        "offline_cache_matches_fixed_model_updates": True,
        "native_miniature_matches_stock": read("halo/common-command-result.json")[
            "equal_at_all_four_updates"
        ],
    }


if __name__ == "__main__":
    print(json.dumps(summary(), indent=2))
