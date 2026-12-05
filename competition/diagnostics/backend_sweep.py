"""Repeat the independent Halo backend diagnostic in a balanced order on one CPU."""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scratch",
        type=Path,
        help="contains tokenizer-only spark/ and nemotron/ directories and stock/ checkout",
    )
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu", type=int, default=2)
    args = parser.parse_args()
    scratch, candidate = args.scratch.resolve(), args.candidate.resolve()
    probe = Path(__file__).with_name("backend_probe.py").resolve()
    os.sched_setaffinity(0, {args.cpu})
    variants = [
        ("stock_hf", scratch / "stock", "hf"),
        ("stock_gigatoken", scratch / "stock", "gigatoken"),
        ("candidate_hf", candidate, "hf"),
    ]
    results = {}
    for model in ("spark", "nemotron"):
        outputs = {variant: [] for variant, _, _ in variants}
        orders = []
        for rotation in range(3):
            order = variants[rotation:] + variants[:rotation]
            orders.append([name for name, _, _ in order])
            for name, tree, backend in order:
                prefix = f"sweep-{model}-{rotation}-{name}"
                env = dict(
                    os.environ,
                    HF_DATASETS_CACHE=str(scratch / f"{prefix}-cache"),
                    PYTHONDONTWRITEBYTECODE="1",
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    TOKENIZERS_PARALLELISM="false",
                )
                out = scratch / f"{prefix}.json"
                with (scratch / f"{prefix}.log").open("w") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            str(probe),
                            str(scratch / "stock"),
                            str(scratch / model),
                            backend,
                            str(out),
                        ],
                        cwd=tree,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                        env=env,
                    )
                result = json.loads(out.read_text())
                assert result["status"] == "passed", result
                outputs[name].append(result)
        rows = [record for runs in outputs.values() for record in runs]
        assert (
            len({r["output_sha256"] for r in rows})
            == len({r["text_sha256"] for r in rows})
            == 1
        )
        results[model] = {
            "orders": orders,
            "input_rows": rows[0]["texts"],
            "source_text_sha256": rows[0]["text_sha256"],
            "tokenizer_file_sha256": rows[0]["tokenizer_json_sha256"],
            "output_sha256": rows[0]["output_sha256"],
            "token_count": rows[0]["token_count"],
            "tokenize_seconds_by_order": {
                k: [r["tokenize_seconds"] for r in v] for k, v in outputs.items()
            },
            "median_tokenize_seconds": {
                k: statistics.median(r["tokenize_seconds"] for r in v)
                for k, v in outputs.items()
            },
        }
        args.output.write_text(
            json.dumps(
                {
                    "cpu": args.cpu,
                    "timing_scope": "Halo tokenize_dataset only; includes backend startup and the built-in stock Gigatoken parity check; excludes tokenizer file/dataset loading and output validation",
                    "gigatoken_version": "0.9.0",
                    "models": results,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
