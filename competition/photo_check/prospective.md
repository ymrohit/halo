# Replaying the prospective photographic warning test

The base and tuned models saw the original VizWiz images and questions. The experiment used 4,863 candidates in two previously unused ranges. Before either model scored them, we fixed the 4,267 eligible cases, the alert budget by panel and the measurement. A separate check retrieved all candidate annotations again and verified every ground-truth bit. [Frozen protocol](evidence/prospective-protocol.md) · [Input and result checksums](evidence/prospective-provenance.json)

## Recalculate the outcome on CPU

From the competition checkout, download the small evidence files to a scratch directory. Run the first Python command to rebuild the duplicate groups, then the second to rerank both sets of model scores and recompute the paired interval. The commands use Python and NumPy. Authenticated access is needed while the dataset is private. [Pinned inputs and predictions](https://huggingface.co/datasets/YMRohit/halo-vizwiz-posttraining/tree/6ed6b5d2916905b86a8f7a2431c8c9b126a22d10/audit/prospective)

```bash
hf download YMRohit/halo-vizwiz-posttraining --repo-type dataset \
  --revision 6ed6b5d2916905b86a8f7a2431c8c9b126a22d10 \
  --include 'audit/prospective/*' --local-dir /tmp/halo-fresh
python /tmp/halo-fresh/audit/prospective/verify_graph.py --data-dir /tmp/halo-fresh/audit/prospective
python competition/photo_check/prospective_replay.py --data-dir /tmp/halo-fresh/audit/prospective --output /tmp/gemma-fresh-result.json
```

The result file has SHA-256 `92ebf22b4bcdfd59175748f7e6dde633982ef3d006423143c5e6b0c605646871`. [Result and all panels](evidence/prospective.json)

## Repeat the model forwards

For the original H200 run, mount the nominated adapter read-only at `/adapter` in the official Hopper image. The worker checks its weight hash and retrieves the public base, annotations and JPEGs on ephemeral storage. Before scoring the new photos, it checks both arms against stored logits on four historical verification images. Each model then sees the same four-image batches, including the cases later excluded for overlap. The worker emits per-photo scores, ground-truth bits and verified panel digests to standard output. [Measured worker](evidence/prospective-h200/worker.py) · [Model and panel checksums](evidence/prospective-h200/panel-checks.json)

```bash
project_dir="$PWD/competition/photo_check"
scratch_dir="$(mktemp -d)"
cp "$project_dir/evidence/prospective-h200/panel-checks.json" "$scratch_dir/"
(cd "$scratch_dir" && PYTHONPATH="$project_dir" HF_HOME="$scratch_dir/hub" python "$project_dir/evidence/prospective-h200/worker.py") > "$scratch_dir/scores.log"
```
