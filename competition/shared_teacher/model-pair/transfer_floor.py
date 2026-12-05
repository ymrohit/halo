"""Measure transfer-only time for a full checkpoint with a pre-pinned host tile and no I/O."""

import argparse
import json
from pathlib import Path
import statistics
import torch


def main(report, output):
    d = json.loads(report.read_text())
    size = d["base_tensor_bytes"]
    block = 64 * 1024 * 1024
    source = (
        torch.arange(256, dtype=torch.int16).byte().repeat(block // 256).pin_memory()
    )
    target = torch.empty(block, dtype=torch.uint8, device="cuda")
    times = []
    for i in range(8):
        first = torch.cuda.Event(enable_timing=True)
        last = torch.cuda.Event(enable_timing=True)
        first.record()
        for pos in range(0, size, block):
            n = min(block, size - pos)
            target[:n].copy_(source[:n], non_blocking=True)
        last.record()
        last.synchronize()
        if i:
            times.append(first.elapsed_time(last) / 1000)
    assert torch.equal(target[:32].cpu(), source[:32])
    data = dict(
        bytes_per_pass=size,
        pinned_block_bytes=block,
        seconds=times,
        median_seconds=statistics.median(times),
        hardware=torch.cuda.get_device_name(),
        torch=torch.__version__,
        scope="Repeated pinned host tile to the same device tile, total transfer equals one full native tensor bank. Excludes all filesystem work, host copy and model computation.",
    )
    output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.report, a.output)
