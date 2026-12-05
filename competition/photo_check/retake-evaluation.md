# Evaluating the photographic warning model

From the participant checkout, run the same evaluator once per supplied checkpoint. The evaluator pins the original Gemma model revision. For a Hub adapter, supply its immutable revision. A mounted snapshot works with `--model /path/to/snapshot`; for an adapter, `--base-path` can identify the mounted, pinned base model.

```bash
python competition/photo_check/retake_eval.py --model google/gemma-4-26B-A4B-it
python competition/photo_check/retake_eval.py --model "$ADAPTER_REPO" --revision "$ADAPTER_COMMIT"
```

Live scoring uses a CUDA GPU with room for the full BF16 base and a batch of four. The original measurements used an NVIDIA H200 with PyTorch 2.11.0+cu130, Transformers 5.24.1 and PEFT 0.22.0. The process prints a JSON summary and can save the same document with `--output /tmp/summary.json`. To retain individual predictions, add `--predictions-out /tmp/scores.json.gz`. These contain the photo ID, JPEG SHA-256, panel, fixed eligibility, seven contextual letter logits and six corrected scores in BLR, BRT, DRK, FRM, OBS, ROT order. Available flags include `--seed 113`, `--limit 12` for a partial forward smoke and `--cache-dir /tmp/retake-reserve` to reuse JPEGs across model runs. Choose a multiple of four for direct numerical comparison of a partial smoke with the original batches. Without a JPEG cache the evaluator removes its temporary photos on exit. For hosted machines, put the Hub cache and optional photo cache on ephemeral storage.

The manifest also works from unmodified Halo. Its command downloads an immutable copy of the nine scorer and metadata files, then runs the same entry point. Set `MODEL` to the checkpoint to score and `SEED` to the inference seed. The private rehearsal mounted the checksum-verified adapter on the worker. [Pinned scorer source](https://huggingface.co/datasets/YMRohit/halo-vizwiz-posttraining/tree/68179afae956ea0328227c264383ec8da39b202e/scorer)

## Reserve and metrics

The reserve consists of the last 2,048 examples in the 20,000-image intersection of the publisher's VizWiz VQA training split and Image Quality Issues training split, sorted by SHA-256 of `halo-retake-feasibility-v1` followed directly by the publisher image filename. These rows were held out of adapter fitting and selection. There are four original panels of 512. The evaluator obtains the questions, photos and votes from the upstream sources, checks both annotation ZIP checksums, and checks every JPEG digest, ID and majority label against the reserve manifest. It scores photos in their original order, four per forward, before excluding near-duplicates. [VizWiz VQA](https://vizwiz.org/tasks-and-datasets/vqa/) · [Chiu et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Chiu_Assessing_Image_Quality_Issues_for_Real-World_Problems_CVPR_2020_paper.html)

For each question and image, one prompt with at most 70 visual tokens obtains A–G logits. For defect class *j*, its score is `sigmoid(logit_j − logit_G − log(positive_weight_j))`. The weights are fixed from training. The class with the largest corrected score supplies both the photo's rank and its proposed flaw. Original input order breaks ties. In each panel the evaluator chooses the highest-scoring `floor(eligible_photos / 5)` examples. A photo has a target if the publisher marked the question unanswerable and at least three of five annotators agreed on one or more of the six photographic flaws. `named` counts selected target photos for which annotators supported the model's particular flaw. `targets` counts all selected target photos. `answerable` counts selected photos with an answerable question. All three counts describe retrospective annotations.

The fixed exclusion removes every reserve photo in a component touching any of the 4,096 fit-pool photos. An edge joins files with the same JPEG digest or 64-bit difference hashes at Hamming distance four or less. Identical JPEG digests had identical difference hashes throughout the graph. Historical evaluation photos are included as possible intermediate connections. The remaining panel sizes are 482, 481, 484 and 488, with quotas of 96, 96, 96 and 97.

## Independent prediction replay

```bash
python competition/photo_check/retake_eval.py --replay
```

Replay checks three SHA-256-pinned artifacts containing the original paired GPU scores, a reserve manifest and the cross-cohort perceptual hashes. It reconstructs the duplicate components, verifies row alignment, decodes both models' seven logits, checks each of their 24,576 corrected scores to absolute tolerance 1e-7, and reranks both methods. The expected comparison at 385 alerts on 1,935 eligible photos is 121 named, 184 targets and 171 answerable for unchanged Gemma, against 225 named, 253 targets and 94 answerable for seed 113.

Live model scoring needs only the small reduced manifest. It never reads archived predictions. For offline verification, pin all three compact files from the dataset's `audit/` directory, set `RETAKE_AUDIT_DIR` to their local directory and run replay with a standard Python 3 interpreter. Without local files, the evaluator downloads the exact pinned dataset revision via `huggingface_hub`. Authentication must permit access while that dataset is private. The evaluator checks every artifact hash on each access. [Pinned dataset](https://huggingface.co/datasets/YMRohit/halo-vizwiz-posttraining/tree/98bf05802a274b2f5d999d12ffabd5d1529fb208/audit)

## Fresh judge items

```bash
python competition/photo_check/retake_eval.py --model "$MODEL" --items /path/to/judge.jsonl --predictions-out /tmp/fresh.json.gz
```

Use one JSON object per line. Relative image paths resolve against the JSONL directory. The model receives only the image pixels and exact question. New questions and images may use arbitrary filenames and need no registered ID or archive digest.

```json
{"image":"frames/first.jpg","question":"What is written on the label?","panel":0,"answerable":false,"majority_flaws":["BLR","FRM"]}
```

For labeled evaluation, include a boolean `answerable` and list of majority-supported flaw codes in each row. For blinded scoring, omit both fields throughout the file. The resulting per-image probabilities and panel quotas remain available and label-dependent counts become null. Panels default to 0. All supplied rows participate, with a quota equal to one fifth of each panel, rounded down. Judges should use fresh, independently sourced rows and obtain their human labels separately. A panel of fewer than five rows still returns per-photo scores when requested.
