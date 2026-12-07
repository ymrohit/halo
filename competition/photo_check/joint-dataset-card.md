---
pretty_name: VizWiz question-conditioned photographic checks
language: [en]
license: cc-by-4.0
configs:
- config_name: joint
  default: true
  data_files:
  - split: train
    path: data/train.parquet
  - split: sanity
    path: data/sanity.parquet
  - split: screen
    path: data/screen.parquet
  - split: reserve
    path: data/reserve.parquet
- config_name: warmup
  data_files:
  - split: train
    path: warmup/train.parquet
  - split: validation
    path: warmup/validation.parquet
---

# VizWiz photographic checks

We used this dataset to train and evaluate a Gemma adapter with Halo for the **White Circle Halo Competition**. On each example we ask two questions. Could people answer the photographer's question from this image? If they couldn't, did at least three of five annotators agree on a specific flaw? The distinction matters because a blurry photo can still contain the answer. [Full writeup](https://ymrohit-halo-competition-entries.static.hf.space/ft-gemma.html) · [Halo training framework](https://github.com/whitecircle/halo) · [Retake model card](https://huggingface.co/YMRohit/halo-retake-seed113-private)

Blind photographers contributed the photos and questions through VizWiz. Gurari and colleagues released the answers and answerability labels. Chiu and colleagues released the votes on image quality. We kept records with both kinds of annotation, joined them by photo ID, and added the training targets. For a reproducible ordering, we sorted the IDs by the SHA-256 of the UTF-8 prefix `halo-retake-feasibility-v1` followed by the ID. The original photos and questions are CC BY 4.0. The quality annotation release uses MIT. The accompanying `sources.json` includes the original notices, revision, URLs and annotation archive checksums. Photographs can contain personal information. Use the data with respect for its contributors. [VizWiz VQA](https://vizwiz.org/tasks-and-datasets/vqa/) · [Image quality issues](https://vizwiz.org/tasks-and-datasets/image-quality-issues/) · [Quality annotation release](https://github.com/chiutaiyin/VizWiz-QualityIssues/tree/736265e64805685d8595bc43c01364e8e51efae2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

All four `joint` splits come from the publisher's training partition, with distinct source IDs. We fit on 4,092 photos and set aside the next four for a sanity check. We used the 2,048 photos at joined offset 14,336 to choose the method. We opened the 2,048-photo reserve at offset 17,952 after choosing the checkpoint. Distinct IDs can still point to identical or nearly identical pictures. The supplied evaluator applies the exclusions and alert quotas described below.

To open the original JPEGs with the Hugging Face Datasets library, load the `joint` configuration and call `dataset.cast_column("image", datasets.Image())` on a split. The stored struct contains both the original JPEG bytes and filename.

## Primary evaluation subset

The [eligible reserve index](https://huggingface.co/datasets/YMRohit/halo-vizwiz-posttraining/resolve/c2a466d0ed90695bd78dfef37853787c759e1a2f/audit/reserve-eligible.jsonl.gz) defines the **1,935 photos counted in the primary result**. Every line contains a filename, exact JPEG SHA-256, question, zero-based panel, original salted training-source index, zero-based position in the 2,048-row reserve, human answerability and majority-supported flaw codes. The four panels contain 482, 481, 484 and 488 counted photos, yielding quotas of 96, 96, 96 and 97 warnings. Rank by maximum of the six scores within each panel. Stable ties retain original reserve order.

The raw reserve Parquet includes 113 additional rows connected to the 4,096-photo fitting pool by exact JPEG identity or a chain of perceptual hashes within four bits. Sixteen reserve JPEGs exactly matched fitting photos. The evaluator forwards **all 2,048 in their original batches of four**, then filters and ranks the eligible photos. Using the eligible index to repack model-inference batches can alter numerical results. Use it to select and audit the scored rows, with the supplied scorer or the original batch order.

| Joint column | Meaning |
|---|---|
| image_id, image, image_sha256 | Original filename, JPEG struct with original bytes and basename, SHA-256 of those bytes |
| question, answerable | Original English question and official crowd answerability |
| flaw_votes | Original counts in the order BLR, BRT, DRK, FRM, OBS, ROT |
| majority_flaws | Codes with at least three votes |
| target | Question judged unanswerable and at least one majority flaw |
| training_annotation | Answerability bit, colon, six majority bits in the same order. The trainer removes this string before any model forward. |

The `warmup` configuration reproduces seed 83. The first 1,020 source photos are expanded into 3,479 supervised messages with the original deterministic oversampling. The following four photos supply validation messages. Each row stores its own `images` (embedded JPEG) and two `messages`. These warmup photos also occur in the joint fitting pool, as expected for continuation training. The answerability and quality votes were collected for the submitted photograph. They do not measure what happened when a photographer retook it.
