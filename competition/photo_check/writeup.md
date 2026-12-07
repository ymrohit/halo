# When should Gemma ask for another photo?

**Google DeepMind Gemma post-training · White Circle Halo Competition**

Team lead: @ymrohit

A blurry label can still show its background colour. Asking someone to take the picture again makes sense when the blur prevents them from reading the detail they asked about. We used real questions and photographs contributed by blind photographers to train Gemma to select a specific reason to interrupt. Within a fixed budget of 385 alerts, tuning increased the number of human-supported warnings from 121 to 225 and reduced alerts on answerable questions from 171 to 94. [Reserved comparison](evidence/reserve-comparison.json)

## How we taught the distinction

VizWiz records whether people could answer a question about a photo. The image-quality annotations record whether each of five annotators saw blur, excess brightness, darkness, poor framing, an obstruction or rotation. For each named defect, our positive target requires both an unanswerable question and at least three votes for that particular defect. Several defects can qualify on the same image. A majority vote identifies a visible problem; it cannot establish that fixing it would have made the question answerable. [VizWiz VQA](https://vizwiz.org/tasks-and-datasets/vqa/) · [Chiu et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Chiu_Assessing_Image_Quality_Issues_for_Real-World_Problems_CVPR_2020_paper.html)

Our earlier model used separate prompts for answerability and visible flaws. The submitted model learns six joint targets in one forward pass. Under Halo SFT we continued the original seed-83 language-side LoRA on 4,092 photos. Of these, 1,577 had visible flaws despite being answerable. The loss gives extra weight to those negative cases. Training reads the labels separately from the model input. The readout compares six next-token logits against a shared reference and corrects for training class weights. Its values are ranking scores. [Training recipe](joint-recipe.yaml) · [Training telemetry](evidence/training.json)

## What changed

Both arms used the same pinned Gemma base, prompt, four-image batches, a limit of 70 visual tokens per image, inference precision, class corrections and deterministic alert allocation. The four reserve panels each had a budget of one fifth of eligible photos, rounded down. The cutoff can therefore be different for each model. A warning counts as correct only if the selected defect is supported and the question is unanswerable.

| Reserve result at the same 385-alert budget | Original Gemma | Tuned Gemma |
| --- | ---: | ---: |
| Named a supported flaw on an unanswerable question | 121 | 225 |
| Warned on an answerable question | 171 | 94 |
| Flagged an unanswerable question with at least one majority-supported flaw (392 such photos) | 184 | 253 |

Most of the improvement came from blur. The original model used the framing label for 369 alerts. The tuned model used it for 193. Correct blur warnings rose from 6 to 101, while correct framing warnings fell from 113 to 104. Among the 211 photos both models flagged, correct blur calls rose from 4 to 64. The paired 95% intervals per 102 alerts were +22.75 to +33.42 for supported warnings and −26.11 to −15.94 for interruptions on answerable questions, resampling near-duplicate components. [Counts and uncertainty](evidence/reserve-comparison.json) · [Breakdown by defect](evidence/defects.json)

A separate specialist trained on the same source pool combined frozen image representations, simple quality measures and question text. It named 212 supported issues and interrupted 122 answerable questions. The corresponding figures for tuned Gemma were 225 and 94. Its interval for additional supported names versus this stronger baseline included zero. Combining the two methods gave 228 supported names at the cost of seven more answerable interruptions than Gemma alone. The competition entry uses the single Gemma adapter. [Matched trained controls](evidence/trained-controls.json) · [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) · [DINOv2](https://huggingface.co/facebook/dinov2-base)

Seed 113 was selected before opening the reserve. Two other continuations from the same initialization, seeds 127 and 139, gave 238 and 233 supported warnings there. The score from the selected checkpoint is the headline. On the stricter set that also removes links to earlier evaluations, the base and selected adapter gave 117 and 220 supported names at 375 alerts. The public validation split had already been examined during development, so the reserve is a held-out segment of the publisher’s training split. Exact and perceptual hashes reduce image overlap. Photographer identifiers are unavailable. [Seed audit](evidence/training-seeds.json) · [Artifact identity](evidence/artifact.json)

## A second test on previously unused photos

Before the runs, we froze two unused ranges of the same VizWiz training source, the checkpoint, the four-image inference batches and the alert quota by panel. We compared the candidate files with 19,456 previously used photo IDs. Exact JPEG hashes and a perceptual duplicate graph removed 561 candidates linked to earlier photos and 35 additional representatives of duplicate groups, leaving 4,267 photos. Each of 11 panels had an alert quota of one fifth of its eligible photos, rounded down. Both models scored the same raw batches before those exclusions. [Selection protocol](evidence/prospective-protocol.md) · [Reproduction](prospective.md)

| At 848 alerts per model | Original Gemma | Tuned Gemma |
| --- | ---: | ---: |
| Supported flaw named on an unanswerable question | 253 | 518 |
| Answerable question interrupted | 362 | 203 |
| Supported warning on a photo without majority-reported blur | 104 | 145 |

The tuned model gave 31.25 more supported warnings per 100 alerts (paired 95% interval 27.59 to 35.03). We resampled photographs within their panels and recalculated both models’ alert selections in each of 10,000 paired draws. The tuned model named blur on 285 supported warnings. Simply naming blur on every photo it selected would earn 405 supported warnings, compared with the measured 518. It still missed 270 of the 845 eligible photos with an unanswerable question and a majority-supported flaw. The publisher’s human labels use the same definitions as the primary test. The organizers will provide their own fresh items. [Paired estimates and every panel](evidence/prospective.json)

## Warning selection and naming on ORBIT

We tested the nominated checkpoint on 154 previously unscored videos from 16 blind or low-vision photographers in ORBIT’s test split. For every video we took one frame with the target absent and one frame with all quality flags marked clear. Both models saw the same question and received 61 alerts over 308 frames. The original selected **44 missing targets and 17 clear frames**. The tuned model selected **60 missing targets and one clear frame**. A simple sharpness rule selected 52 missing targets and nine clear frames. The tuned model ranked the missing-target frame above its paired clear frame in 146 of 154 videos. Original Gemma did so in 126, with one tie. [Fixed protocol, data and replay](evidence/orbit-transfer/README.md)

Correct selection and a supported instruction diverged. The base requested reframing on every alert, with **44** such instructions supported by target absence. The tuned model produced **17** supported framing instructions. It also named blur on 40 alerts and darkness on three. ORBIT leaves all other quality fields unlabelled when the target is absent, so those names cannot be verified on the missing-target frames. Per 100 alerts, the tuned-minus-base difference was −44.3 supported instructions (paired 95% interval −61.3 to −18.9) and −26.2 interruptions of clear frames (−38.2 to −14.0). The joint transfer criterion failed. Both counts describe an intentionally balanced sample. These recorded frames do not establish whether a photographer can recover an answer after receiving an alert. [Per-arm measures, contributor bootstrap and label coverage](evidence/orbit-transfer/result.json)

## A follow-up with independently annotated defects

After seeing the missing-target result, we chose a separate ORBIT cohort in which raters explicitly identified the cause. We locked the selection and scoring before model inference on these new photographers. Each of 25 contributors supplied five distinct target-present videos per label, covering blur, framing and occlusion. Each video contributed one frame with exactly the named defect and one explicitly all-clear frame. At six alerts per person, **original Gemma named 33 supported defects and interrupted 66 clear frames. The adapter scored 52 and 48**. The paired difference per 100 alerts was +12.67 supported names (95% photographer-bootstrap interval +5.33 to +20.00) and −12.00 clear interruptions (−22.00 to −1.33). The adapter correctly named 30 blur, 22 framing and zero occlusion cases. Original Gemma’s 33 supported alerts all named framing. [Protocol, sample and replay](evidence/orbit-explicit/README.md)

A cheap sharpness score naming blur reached **43 supported names and 48 clear interruptions**. The tuned-minus-sharpness interval for supported names spanned −3.33 to +14.67 per 100 alerts. A four-class image-statistics model trained on five disjoint contributors scored 29 and 66. This follow-up supports improvement over base Gemma for the selected, explicitly labelled defects. Assessing whether a warning improves human answerability still requires an intervention with people taking photographs. [All four policies and uncertainty](evidence/orbit-explicit/result.json)

## What this buys in practice

A fixed cutoff set on the earlier screen issued 375 warnings on the 1,935 reserve photos. Of these, 224 correctly named a human-supported flaw and 88 interrupted an answerable question. The fixed cutoff is what a standalone request can use. In a separate test on twelve fictional three-frame label sequences, both the original reader and the system with the trained warning resolved eleven sequences correctly. Both chose the same wrong surname when a collection name appeared in place of an artist’s name. Actual benefits from following a suggested retake still need a comparative user study. [Fixed-cutoff evidence](evidence/cutoff.json) · [Sequence outcomes](evidence/sequence-outcomes.json)

In a narrow 24-item capability check the original model answered 17 correctly and the trained model answered 23. All six additional successes came from a single JSON tool-choice template. The organizer’s fresh-item and general-capability evaluations remain independent tests. [Original outputs](evidence/retention-base.json) · [Tuned outputs](evidence/retention-trained.json)

## Independent retraining from Google’s original checkpoint

A fresh H200 rebuilt the seed-83 initialization in 384 Halo updates and continued that new adapter for 512 updates at seed 113. The first stage loaded the original Google model. The second stage checked all 110 tensors it restored from the adapter built in the first stage. At 385 warnings, the full retrain correctly named 227 flaws and flagged 95 answerable questions on the original reserve. On the separately locked 4,267 photos it issued 848 warnings, correctly named 496 flaws and flagged 218 answerable questions. The corresponding results for the nominated adapter were 225/94 and 518/203 (supported names / answerable interruptions). The newly trained adapter has a different weight hash. The nominated checkpoint remains the one scored in the manifest.

The 95% paired interval for additional supported names per 100 alerts on the larger set was +25.24 to +32.55 against unchanged Gemma and -4.48 to -0.35 against the nominee. Original Gemma's reserve score vectors matched the earlier archive on all 2,048 inputs. For the separate photo test we scored the newly trained adapter on the original raw batches and used the frozen archived outputs of both comparators. [Rehearsal evidence](evidence/full-retrain.json) · [Pinned per-photo scores and scoring code](https://huggingface.co/datasets/YMRohit/halo-vizwiz-posttraining/tree/f63cf6e39c3412c78077827755a3c2575f533aab/audit/retrained-83-113)

## Reproduce the result

Use the base and adapter commands in the [submission](../SUBMISSION.md). The CPU replay audits the recorded decisions and exclusion rules. The GPU command measures the checkpoint on the photographic inputs. Run both training stages from the original Google weights with `bash competition/photo_check/train_from_base.sh /tmp/halo-photo-run /tmp/halo-seed113`. The shorter continuation-only replay can start from the supplied original seed-83 adapter. [Training commands](joint-training.md) · [Google base model](https://huggingface.co/google/gemma-4-26B-A4B-it)

## Platforms used

Modal hosted the Halo training and reserved-photo measurements on NVIDIA H200 GPUs. The selected continuation used 512 optimizer updates, about 597 seconds of training and 65.74 GiB of peak allocated GPU memory. The original four continuation-and-evaluation jobs had a combined estimated cost of $14.76 based on their recorded lifetimes and the published rates for the chosen region. Hugging Face hosts the models and data. The two ORBIT tests used five billed H200 minutes ($0.42 combined). Its H200 jobs reran the published evaluator at three inference seeds per model and scored the prospectively selected photos. The subsequent full retrain and both evaluations used 38 billed H200 minutes (3.17 USD). The four earlier Hugging Face verification jobs cost $2.67 in total, including two initial setup failures. All 2,048 score vectors per arm matched the original archive at every inference seed. [H200 verification](evidence/entrant-h200.json) · [Portable scorer](evidence/portable-scorer.json) · [Private verification costs](evidence/verification-cost.json) [Original hardware and software](evidence/comparison-hardware.json) · [Itemized continuation costs](evidence/continuation-cost.json)
