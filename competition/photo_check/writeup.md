# When should Gemma ask for another photo?

Rohit YM

A blurry photo of a bottle can still tell you its colour. Try reading the small print on the same bottle and you might need another shot. I wanted Gemma to use the photographer’s question to decide when asking for a retake was worth the interruption.

I trained Gemma on photos and questions that blind photographers contributed to VizWiz. On 1,935 held-out photos I gave base Gemma and my adapter 385 warnings each. **My adapter correctly named the problem 225 times. Base Gemma did it 121 times.** Warnings on questions people could already answer fell from 171 to 94. [Primary counts and uncertainty](evidence/reserve-comparison.json)

## What makes a warning worth giving?

I counted a warning as correct only when people couldn’t answer the question and at least three of five annotators saw the flaw Gemma named. They voted on blur, excess brightness, darkness, poor framing, obstruction and rotation. More than one flaw could qualify. Those votes describe the original photo. Whether another shot helps is a separate question. [VizWiz VQA](https://vizwiz.org/tasks-and-datasets/vqa/) · [Chiu et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Chiu_Assessing_Image_Quality_Issues_for_Real-World_Problems_CVPR_2020_paper.html)

I first asked about answerability and visible flaws in separate prompts. Then I trained Gemma to score all six warnings in a single pass over the image and question. Of the 4,092 training photos, **1,577 had a visible flaw and an answerable question**. I gave those examples extra weight so the model could learn when a blurry photo was still usable. [Training method and loss](joint-training.md)

I started from Google’s Gemma 4 26B-A4B instruction model, tuned a rank-eight LoRA adapter on language attention for 384 Halo steps at seed 83, then continued it for 512 steps at seed 113. The scorer compares six next-token logits with a shared reference and adjusts for the class weights used in training. At evaluation, the two models saw the same four-image batches, question, prompt and 70-token image limit. I ranked the scores within each group of photos and gave each model the same alert quota. The model never saw the crowd labels as input. [Pinned base](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [Recipe](joint-recipe.yaml)

## What happened on 4,267 fresh photos?

I'd already used VizWiz's public validation split during development, so I took the primary test from a reserved part of the publisher's training split. I chose seed 113 before opening it. I also froze a second test on two previously unused ranges of that same dataset. On this later test I checked the candidate photos against 19,456 previously used IDs, removed exact and near-duplicates, and gave the base and adapter the same 848 alerts. Each model could spend roughly one alert per five photos. Photographer identities are unavailable in VizWiz, so I can't say I held out whole photographers there. [Primary split and exclusions](evidence/reserve-comparison.json) · [Second test protocol](evidence/prospective-protocol.md)

| What I counted | Base Gemma | My adapter | Fresh retrain from base |
| --- | ---: | ---: | ---: |
| Correct flaw named, 385 alerts on 1,935 photos | 121 | 225 | 227 |
| Answerable question interrupted, same 385 alerts | 171 | 94 | 95 |
| Correct flaw named, 848 alerts on 4,267 new photos | 253 | 518 | 496 |
| Answerable question interrupted, same 848 alerts | 362 | 203 | 218 |

On the larger test that's **31.25 extra correct warnings per 100 alerts**, with a paired 95% interval of 27.59 to 35.03. The adapter gave no warning on 270 of the 845 unanswerable photos with a majority-supported flaw. Blur explains a good share of the improvement. If I had simply said “blur” on every picture the adapter flagged, I'd have been right 405 times. The adapter reached 518. [Counts, misses and paired analysis](evidence/prospective.json)

I also tested a specialist trained on the same pool. It combined frozen image features, basic quality measures and the question text. On the primary test it correctly named 212 flaws and interrupted 122 answerable questions. My adapter got 225 and 94. The uncertainty interval on those 13 extra correct names included zero. [Specialist controls](evidence/trained-controls.json) · [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) · [DINOv2](https://huggingface.co/facebook/dinov2-base)

I rebuilt both training stages on a fresh H200 from Google’s original weights, using the same seeds and recipe. The retrain gave 496 correct warnings on the larger test, compared with 518 for the original adapter and 253 for base Gemma. I also reran scoring in three fresh processes per model. Every score matched on all 2,048 primary inputs before filtering. [Fresh training run](evidence/full-retrain.json) · [Scoring reruns](evidence/entrant-h200.json)

I fixed seed 113 before scoring the held-out photos. Two other continuation seeds, 127 and 139, correctly named 238 and 233 flaws on the primary test. With stricter exclusions for photos linked to earlier evaluations, base Gemma and the seed-113 adapter got 117 and 220 right at 375 warnings each. [Seed comparison](evidence/training-seeds.json) · [Stricter exclusions](evidence/reserve-comparison.json)

## Where it broke outside VizWiz

For the first ORBIT test I paired two frames from each of 154 videos shot by 16 blind or low-vision photographers. In one frame the target object was absent. In the other, the recorded quality flags were all clear. With 61 alerts, the adapter picked **60 missing-target frames** and only one clear frame. Base Gemma picked 44 missing-target frames and 17 clear ones. Then I looked at what the models actually said. The adapter gave only 17 framing warnings supported by target absence, down from 44 for base Gemma. It often called out blur instead. ORBIT leaves the other flaw labels blank on missing-target frames, so I couldn't check those blur calls. Gemma found more missing targets, but it got worse at telling the photographer to reframe. [ORBIT data and annotations](https://doi.org/10.25383/city.14294597) · [First ORBIT test](evidence/orbit-transfer/README.md)

That gap led to a follow-up. This time I chose videos with explicit blur, framing or occlusion labels and froze the scoring rules before either model saw the new frames. I used 750 frames from 25 other photographers, with six alerts each. The adapter correctly named **52 defects** and interrupted **48 clear frames**. The base scored **33 and 66**. Of the adapter's 52 correct names, 30 were blur, 22 were framing and zero were occlusion. A cheap sharpness rule that always named blur got **43 correct and 48 clear-frame interruptions**. The paired 95% interval for Gemma's advantage over that rule ran from −3.33 to +14.67 correct names per 100 alerts. On these photos I couldn’t establish that Gemma beat the sharpness rule. [Follow-up design and independent photographers](evidence/orbit-explicit/README.md) · [Four-way comparison](evidence/orbit-explicit/result.json)

## Would it help someone get the answer?

The benchmark decides who gets an alert after ranking a group of pictures. A camera taking one photo at a time needs a cutoff it can use immediately. I fixed that cutoff on an earlier set. It issued 375 warnings on the primary 1,935 photos, with 224 supported names and 88 interruptions on answerable questions. [Fixed-cutoff test](evidence/cutoff.json)

Does a retake actually help someone get their question answered? The VizWiz data ends at the first photo. In a simulation with 12 fictional three-photo sequences, the reader got 11 answers right with warnings and 11 without. Both versions picked the same wrong surname when a collection name appeared in place of an artist’s. I still need real sequences from people taking a second shot to answer that question. [Sequence outcomes](evidence/sequence-outcomes.json)

I also checked 24 general prompts. On those, base Gemma got 17 right and the adapter got 23. All six additional successes used the same JSON tool-choice template. [Base answers](evidence/retention-base.json) · [Adapter answers](evidence/retention-trained.json)

## Reproduce it

The GPU replay needs read access to the [adapter I scored](https://huggingface.co/YMRohit/halo-retake-seed113-private/tree/de76d306da03d96634c8b92c35f9f1e8a613a3c4) and the [held-out evaluation data](https://huggingface.co/datasets/YMRohit/halo-vizwiz-posttraining/tree/c2a466d0ed90695bd78dfef37853787c759e1a2f). Run the first two commands from this branch on one H200 in the official Halo Hopper image. The third command lets you check the archived predictions and exclusions locally on CPU.

```bash
python competition/photo_check/retake_eval.py --model google/gemma-4-26B-A4B-it
python competition/photo_check/retake_eval.py --model YMRohit/halo-retake-seed113-private --revision de76d306da03d96634c8b92c35f9f1e8a613a3c4
python competition/photo_check/retake_eval.py --replay
```

To rebuild the adapter from the original model, run `bash competition/photo_check/train_from_base.sh /tmp/halo-photo-run /tmp/halo-seed113`. The second stage restores all 110 adapter tensors from the first. The checkpoint, dataset, scorer and larger test have their own pinned revisions. [Checkpoint identity](evidence/artifact.json) · [Dataset and exact file checksums](evidence/dataset-release.json) · [Stand-alone scorer revision](evidence/portable-scorer.json) · [Larger test replay](prospective.md)

## Platforms used

I used **Modal** H200s for the 512-step Halo continuation and the original held-out evaluations. Training took 597 seconds and peaked at 65.74 GiB allocated. I estimated **$14.76** across four continuation-and-evaluation jobs from their lifetimes and regional rates. [Training telemetry](evidence/training.json) · [Itemized estimates](evidence/continuation-cost.json)

**Hugging Face** hosted the adapter and dataset. Its H200 jobs ran the repeat evaluations, the larger VizWiz test, the ORBIT tests and the full retrain. Four early verification jobs, including two setup failures, cost $2.67. The full retrain with its two evaluations cost $3.17 for 38 billed minutes. Both ORBIT tests together cost $0.42 for five billed minutes. [Verification and costs](evidence/verification-cost.json) · [Full retrain receipt](evidence/full-retrain.json) · [ORBIT first receipt](evidence/orbit-transfer/receipt.json) · [ORBIT follow-up receipt](evidence/orbit-explicit/receipt.json)

Team lead: @ymrohit
