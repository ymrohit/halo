"""Score a supplied Gemma checkpoint on photographs, or independently replay archived predictions."""

import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from native import DEFECTS, MODEL, REV

WEIGHTS = (2.6442744751632725, 6.0, 6.0, 2.683356256929595, 6.0, 6.0)
HERE = Path(__file__).resolve().parent
FILES = {
    "retake-reserve.json.gz": "bdfde94adba19a681de251afb766732159727339b325fd81976ae0eb5b529b0a",
    "retake-reserve-scores.json.gz": "33e5a37947be8ad4f1129f7a1146d335c519cc4677e609c1dd6abbea7ebb8f6f",
    "retake-reserve-graph.json.gz": "119c988cf449cf2abaae62e6d61e9cffed32028b8d9bf40bc83b1c18b9051f9a",
}


def checked(name):
    override = os.environ.get("RETAKE_AUDIT_DIR")
    path = (Path(override) if override else HERE) / name
    if not path.is_file():
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        path = Path(
            hf_hub_download(
                "YMRohit/halo-vizwiz-posttraining",
                "audit/" + name,
                repo_type="dataset",
                revision="98bf05802a274b2f5d999d12ffabd5d1529fb208",
            )
        )
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != FILES[name]:
        raise ValueError(f"Unexpected SHA-256 for {name}")
    return json.loads(gzip.decompress(raw))


def write_result(path, result):
    data = (json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def metrics(rows, predictions, model, partial):
    if not rows or len(rows) != len(predictions):
        raise ValueError("Expected one prediction per input")
    panels = {}
    labeled = "answerable" in rows[0]
    for row, pred in zip(rows, predictions, strict=True):
        scores = pred["scores"]
        if len(scores) != len(DEFECTS) or not all(math.isfinite(s) and 0 <= s <= 1 for s in scores):
            raise ValueError("Expected six finite scores in [0,1]")
        group = panels.setdefault(row["panel"], [])
        if row["eligible"]:
            idx = max(range(len(DEFECTS)), key=scores.__getitem__)
            group.append((scores[idx], DEFECTS[idx], row))
    totals = {"photos": 0, "alerts": 0, "named": 0, "answerable": 0, "targets": 0}
    details = []
    for panel, group in panels.items():
        selected = sorted(group, key=lambda x: -x[0])[: len(group) // 5]
        item = {"photos": len(group), "alerts": len(selected), "named": 0, "answerable": 0, "targets": 0}
        for _, flaw, row in selected:
            if labeled:
                target = not row["answerable"] and bool(row["majority_flaws"])
                item["named"] += int(target and flaw in row["majority_flaws"])
                item["answerable"] += int(row["answerable"])
                item["targets"] += int(target)
        for key, value in item.items():
            totals[key] += value
        details.append({"panel": panel, **item})
    if not labeled:
        for item in [*details, totals]:
            for key in ("named", "answerable", "targets"):
                item[key] = None
    return {**totals, "panels": details, "model": model, "partial": partial}


def verify_components(rows, reference):
    graph = checked("retake-reserve-graph.json.gz")
    if graph["reserve"] != [r["dhash"] for r in reference]:
        raise ValueError("Reserve perceptual hash order differs")
    # Identical source JPEG digests have identical perceptual hashes, checked when building this graph.
    # Five disjoint bands guarantee every distance <=4 neighbour shares at least one band.
    hashes = [int(value, 16) for part in ("fit", "past", "reserve") for value in graph[part]]
    parent = list(range(len(hashes)))
    buckets = defaultdict(list)

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, value in enumerate(hashes):
        matches = set()
        for offset, width in ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12)):
            bucket = buckets[offset, value >> offset & ((1 << width) - 1)]
            matches.update(bucket)
            bucket.append(i)
        for j in matches:
            if (value ^ hashes[j]).bit_count() <= 4:
                parent[root(i)] = root(j)
    fit = {root(i) for i in range(len(graph["fit"]))}
    offset = len(graph["fit"]) + len(graph["past"])
    if any(row["eligible"] != (root(i + offset) not in fit) for i, row in enumerate(rows)):
        raise ValueError("Eligibility differs from connected-component exclusion")


def replay(limit):
    rows = checked("retake-reserve.json.gz")
    ref = checked("retake-reserve-scores.json.gz")
    verify_components(rows, ref)
    if len(rows) != 2048 or len(ref) != len(rows):
        raise ValueError("Incorrect reserve size")
    for i, (row, old) in enumerate(zip(rows, ref, strict=True)):
        if row["panel"] != i // 512 or any(
            row[k] != old[k] for k in ("image", "hash", "answerable", "majority_flaws")
        ):
            raise ValueError("Archive and reference manifest disagree")
    result = {}
    for model, expected in (("base", (121, 171, 184)), ("seed113", (225, 94, 253))):
        all_predictions = []
        for item in ref[:limit]:
            logits, scores = item[model + "_logits"], item[model + "_probs"]
            if len(logits) != 7 or len(scores) != 6:
                raise ValueError("Incorrect option count in original forward output")
            decoded = [
                1 / (1 + math.exp(-(logit - logits[6] - math.log(w))))
                for logit, w in zip(logits[:6], WEIGHTS, strict=True)
            ]
            if max(abs(a - b) for a, b in zip(decoded, scores, strict=True)) > 1e-7:
                raise ValueError("Archived scores disagree with the original logits and fit weights")
            all_predictions.append({"scores": scores})
        measured = metrics(rows[:limit], all_predictions, model, bool(limit and limit < len(rows)))
        if not measured["partial"] and (
            measured["photos"],
            measured["alerts"],
            measured["named"],
            measured["answerable"],
            measured["targets"],
        ) != (1935, 385, *expected):
            raise ValueError("Archived performance did not reproduce")
        result[model] = measured
    return result


def fresh_items(path):
    result = []
    for i, text in enumerate(path.read_text().splitlines()):
        if not text.strip():
            continue
        obj = json.loads(text)
        image, question = obj["image"], obj["question"]
        if not isinstance(image, str) or not image or not isinstance(question, str) or not question.strip():
            raise ValueError(f"Missing image or question on line {i + 1}")
        file = path.parent / image
        row = {
            "image": image,
            "hash": hashlib.sha256(file.read_bytes()).hexdigest(),
            "panel": obj.get("panel", 0),
            "eligible": True,
            "path": file,
            "question": question,
        }
        if not isinstance(row["panel"], (str, int)):
            raise ValueError("Panel must be an integer or string ID")
        if "answerable" in obj or "majority_flaws" in obj:
            labels = obj["majority_flaws"]
            if (
                type(obj["answerable"]) is not bool
                or not isinstance(labels, list)
                or any(k not in DEFECTS for k in labels)
            ):
                raise ValueError("Use boolean answerable and a list of supported defect codes")
            row.update(answerable=obj["answerable"], majority_flaws=labels)
        result.append(row)
    if not result or len({"answerable" in r for r in result}) != 1:
        raise ValueError("Supply one or more items, with either every row labeled or every row unlabeled")
    return result


def reserve_items(folder, count):
    from sample import main as fetch  # noqa: PLC0415

    ref = checked("retake-reserve.json.gz")[:count]
    with contextlib.redirect_stdout(sys.stderr):
        fetch(folder, [len(ref)], train_skip=17952)
    staged = json.loads((folder / "samples.json").read_bytes())["rows"]["train"]
    for row, raw in zip(ref, staged, strict=True):
        majority = [c for c in DEFECTS if raw["flaws"][c] >= 3]
        if (row["image"], row["hash"], row["answerable"], row["majority_flaws"]) != (
            raw["image"],
            raw["jpg_sha256"],
            bool(raw["answerable"]),
            majority,
        ):
            raise ValueError("Publisher photograph, labels or ordering differ from the recorded reserve")
        row.update(path=folder / row["image"], question=raw["question"])
    return ref


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", help="Pinned base or supplied Gemma full/PEFT checkpoint (Hub ID or local directory)")
    mode.add_argument("--replay", action="store_true", help="Recompute archived base/seed113 counts on CPU")
    p.add_argument("--revision", help="Hub revision of --model; official base defaults to its pinned commit")
    p.add_argument("--base-path", type=Path, help="Optional local snapshot of the pinned base for a mounted adapter")
    p.add_argument(
        "--items", type=Path, help="Optional fresh local JSONL, with image, question and optional human labels"
    )
    p.add_argument("--seed", type=int, help="RNG seed for a live forward pass (default 113)")
    p.add_argument("--cache-dir", type=Path, help="Rehash and reuse source JPEGs in this directory between live runs")
    p.add_argument("--limit", type=int, help="Evaluate only the first N source rows (partial smoke)")
    p.add_argument("--output", type=Path, help="Also write summary JSON to this path")
    p.add_argument("--predictions-out", type=Path, help="Write scored rows as JSON or .json.gz (model mode only)")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if args.replay and any(
        (args.items, args.revision, args.base_path, args.predictions_out, args.cache_dir, args.seed is not None)
    ):
        p.error("--items, --revision, --base-path, --seed, --cache-dir and --predictions-out require --model")
    if args.items and args.cache_dir:
        p.error("--cache-dir stores the fixed reserve only; --items already points to local photographs")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        p.error("--seed must be in [0, 2**32)")
    if args.replay:
        result = replay(args.limit)
    else:
        from retake_eval_model import infer  # noqa: PLC0415

        with tempfile.TemporaryDirectory(prefix="halo-photo-eval-") as scratch:
            work = Path(scratch)
            if args.items:
                full = fresh_items(args.items)
                rows = full[: args.limit]
                size = len(full)
            else:
                size = 2048
                if args.cache_dir:
                    args.cache_dir.mkdir(parents=True, exist_ok=True)
                    with (args.cache_dir / ".retake-fetch.lock").open("a") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX)
                        rows = reserve_items(args.cache_dir, args.limit or size)
                else:
                    rows = reserve_items(work / "photos", args.limit or size)
            seed = 113 if args.seed is None else args.seed
            predictions = infer(
                args.model,
                args.revision,
                args.base_path,
                work,
                [(r["path"], r["question"]) for r in rows],
                seed,
                WEIGHTS,
            )
            result = metrics(rows, predictions, args.model, len(rows) < size)
            result.update(
                source="fresh" if args.items else "reserve",
                rows_scored=len(rows),
                seed=seed,
                revision=args.revision or (REV if args.model == MODEL else None),
            )
            if args.predictions_out:
                output_rows = [
                    {**{k: row[k] for k in ("image", "hash", "panel", "eligible")}, **pred}
                    for row, pred in zip(rows, predictions, strict=True)
                ]
                write_result(args.predictions_out, output_rows)
    if args.output:
        write_result(args.output, result)
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
