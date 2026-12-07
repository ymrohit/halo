# Learning which photographic flaw warrants a retake

**White Circle Halo Competition · Google DeepMind Gemma post-training · planned public branch `halo-gemma-posttraining`**

Team lead: @ymrohit

We are also entering Best Use of Modal. The selected checkpoint trained on a Modal H200. [Platform usage and itemized runs](photo_check/writeup.md#platforms-used)

A photographer asks a question about a picture. An imperfect picture can still contain the answer. We trained Gemma to identify the occasions when a specific visible flaw warrants interrupting the photographer. Each of six outputs learns a joint target from two human judgments: people could not answer this question, and a majority saw this flaw. Answerable pictures with a visible defect receive extra weight as negative examples. [Training recipe](photo_check/joint-recipe.yaml) · [Original VizWiz questions](https://vizwiz.org/tasks-and-datasets/vqa/) · [Quality annotations](https://vizwiz.org/tasks-and-datasets/image-quality-issues/)

On **1,935 held-out photos with 385 alerts per model**, the original Gemma named a supported flaw **121** times. The selected seed-113 adapter did so **225** times. Alerts on questions people could answer fell from **171 to 94**. Both runs used the same photos, questions, prompt and inference settings. The data came from a reserved part of the publisher’s training split with fitting-linked images excluded. The outcome measures agreement with crowd judgments. An improvement in a photographer’s eventual answer remains unverified. [Matched comparison](photo_check/evidence/reserve-comparison.json) · [Per-defect results](photo_check/evidence/defects.json)

On a second set of **4,267 previously unused photos** from the same publisher, both models had 848 alerts. Correctly named warnings rose from **253 to 518**. Alerts on answerable questions fell from **362 to 203**. We fixed the selection and scoring rules before running either model. [Prospective comparison](photo_check/evidence/prospective.json) · [Protocol](photo_check/evidence/prospective-protocol.md)

Starting again from Google’s original weights also reproduced the gain on both cohorts. The independent retrain correctly named **227** flaws on the reserve and **496** on the larger set. [Two-stage retrain](photo_check/evidence/full-retrain.json)

On **308 ORBIT test frames from 16 different photographers**, the tuned model selected 60 missing-target frames at 61 alerts, compared with 44 for the base. It gave a supported framing instruction on only 17 of those alerts versus 44 for the base. ORBIT leaves other defects unlabelled when the target is absent. The joint transfer criterion failed. The study used recorded videos and did not measure the outcome of following a retake instruction. [Independent transfer test](photo_check/evidence/orbit-transfer/README.md)

A follow-up used **750 independently defect-labelled ORBIT frames from 25 additional photographers**. With six alerts per photographer, the adapter named 52 supported defects and interrupted 48 clear frames. The base scored 33 and 66. A simple sharpness rule scored 43 and 48. The adapter gained primarily on blur and recorded zero correct occlusion warnings. [Fresh cohort, paired intervals and cheap controls](photo_check/evidence/orbit-explicit/README.md)

## Reproduction

In the official Halo Hopper image from the repository root, score either model with the same entry point. The experiment used one H200. The selected adapter is a complete LoRA over the pinned Google base.

```bash
python competition/photo_check/retake_eval.py --model google/gemma-4-26B-A4B-it
python competition/photo_check/retake_eval.py --model YMRohit/halo-retake-seed113-private --revision de76d306da03d96634c8b92c35f9f1e8a613a3c4
```

The CPU command `python competition/photo_check/retake_eval.py --replay` audits the recorded predictions. [Training and evaluation discussion](photo_check/writeup.md) · [Original model](https://huggingface.co/google/gemma-4-26B-A4B-it)

## Platforms used

Modal hosted Halo training and the original matched H200 comparisons. Hugging Face hosted both adapters, the datasets, three H200 evaluation passes per model and the second photo comparison. [H200 reruns](photo_check/evidence/entrant-h200.json) · [Hardware](photo_check/evidence/comparison-hardware.json) · [Training receipts](photo_check/evidence/continuation-cost.json)

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
