# When should Gemma ask for another photo?

**White Circle Halo Competition | Gemma post-training | Best Use of Modal**

Team lead: @ymrohit

Say you have a blurry picture of a bottle. You can still tell what colour it is. Can you read the small print on the label? Maybe you need another shot for that. We wanted Gemma to make that call with the photographer's question in front of it. Asking someone to take the same photo again costs them time, especially when the first one already contains the answer.

We trained Gemma on photos and questions that blind photographers contributed to VizWiz. On 1,935 held-out photos we gave the original model and our adapter the same 385 chances to interrupt. **The adapter correctly named the problem 225 times. The original Gemma did it 121 times.** We also counted how often each one interrupted a question that people could answer. That fell from 171 to 94. [Primary counts and uncertainty](evidence/reserve-comparison.json)

## What makes a warning worth giving?

VizWiz gives us two human judgments about a photo. Could people answer the photographer's question? And did five annotators see blur, excess brightness, darkness, poor framing, an obstruction or rotation? We count a warning as supported when people couldn't answer the question and at least three of the five saw the particular flaw Gemma named. Several flaws can qualify. Those votes tell us what people saw. They can't tell us what would happen if the photographer took another picture. [VizWiz VQA](https://vizwiz.org/tasks-and-datasets/vqa/) · [Chiu et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Chiu_Assessing_Image_Quality_Issues_for_Real-World_Problems_CVPR_2020_paper.html)

Our first version asked about answerability and visible flaws in separate prompts. For the submitted version we trained Gemma to score all six warnings from one pass over the image and the question. Of the 4,092 training photos, **1,577 had a visible flaw and an answerable question**. We gave those examples extra weight whenever a flaw was present. That gives the model a reason to leave a blurry but usable photo alone. [Training method and loss](joint-training.md)

We started from Google’s Gemma 4 26B-A4B instruction model, tuned a rank-eight LoRA adapter on language attention for 384 Halo steps at seed 83, then continued it for 512 steps at seed 113. The scorer compares six next-token logits with a shared reference and adjusts for the class weights used in training. At evaluation, the two models saw the same four-image batches, question, prompt and 70-token image limit. We ranked the scores within each group of photos and gave each model the same alert quota. The model never saw the crowd labels as input. [Pinned base](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [Recipe](joint-recipe.yaml)

## The second test mattered more than another training run

We'd already used VizWiz's public validation split during development, so we took the primary test from a reserved part of the publisher's training split. We chose seed 113 before opening it. We also froze a second test on two previously unused ranges of that same dataset. On this later test we checked the candidate photos against 19,456 previously used IDs, removed exact and near-duplicates, and gave the base and adapter the same 848 alerts. Each model could spend roughly one alert per five photos. Photographer identities are unavailable in VizWiz, so we can't say we held out whole photographers there. [Primary split and exclusions](evidence/reserve-comparison.json) · [Second test protocol](evidence/prospective-protocol.md)

| What we counted | Base Gemma | Submitted adapter | Fresh retrain from base |
| --- | ---: | ---: | ---: |
| Correct flaw named, 385 alerts on 1,935 photos | 121 | 225 | 227 |
| Answerable question interrupted, same 385 alerts | 171 | 94 | 95 |
| Correct flaw named, 848 alerts on 4,267 new photos | 253 | 518 | 496 |
| Answerable question interrupted, same 848 alerts | 362 | 203 | 218 |

On the larger test that's **31.25 extra correct warnings per 100 alerts**, with a paired 95% interval of 27.59 to 35.03. The adapter gave no warning on 270 of the 845 unanswerable photos with a majority-supported flaw. Blur explains a good share of the improvement. If we had simply said “blur” on every picture the adapter flagged, we'd have been right 405 times. The adapter reached 518. [Counts, misses and paired analysis](evidence/prospective.json)

One comparison kept us from overstating the result. A specialist trained on the same pool combined frozen image features, basic quality measures and the question text. On the primary test it correctly named 212 flaws and interrupted 122 answerable questions. Our adapter got 225 and 94. The uncertainty interval on those 13 extra correct names included zero. [Specialist controls](evidence/trained-controls.json) · [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) · [DINOv2](https://huggingface.co/facebook/dinov2-base)

We also rebuilt both stages on a fresh H200 from Google's original weights, using the same seeds and recipe. That retrain named 496 supported flaws on the larger test. It kept most of the gain over base, but fell short of our submitted adapter’s 518. Separately, three fresh scoring processes per model reproduced every original reserve score on all 2,048 raw inputs before the eligibility filter. [Fresh training run](evidence/full-retrain.json) · [Scoring reruns](evidence/entrant-h200.json)

Two other continuation seeds, 127 and 139, named 238 and 233 supported flaws on the primary reserve. We kept the seed we'd already chosen. In a stricter reserve that also removed links to earlier evaluations, the original and selected models correctly named 117 and 220 flaws at 375 alerts each. [Seed comparison](evidence/training-seeds.json) · [Stricter exclusions](evidence/reserve-comparison.json)

## Where it broke outside VizWiz

In our first ORBIT test we paired two frames from each of 154 videos shot by 16 blind or low-vision photographers. In one frame the target object was absent. In the other, the recorded quality flags were all clear. With 61 alerts, the adapter picked **60 missing-target frames** and only one clear frame. Base Gemma picked 44 missing-target frames and 17 clear ones. Then we looked at what the models actually said. The adapter gave only 17 framing warnings supported by target absence, down from 44 for base Gemma. It often called out blur instead. ORBIT leaves the other flaw labels blank on missing-target frames, so we couldn't check those blur calls. Our test required better selection *and* better supported advice. It failed. [ORBIT data and annotations](https://doi.org/10.25383/city.14294597) · [First ORBIT test](evidence/orbit-transfer/README.md)

That gap led to a follow-up. This time we chose videos with explicit blur, framing or occlusion labels and froze the scoring rules before either model saw the new frames. We used 750 frames from 25 other photographers, with six alerts each. The adapter correctly named **52 defects** and interrupted **48 clear frames**. The base scored **33 and 66**. Of the adapter's 52 correct names, 30 were blur, 22 were framing and zero were occlusion. A cheap sharpness rule that always named blur got **43 correct and 48 clear-frame interruptions**. The paired 95% interval for Gemma's advantage over that rule ran from −3.33 to +14.67 correct names per 100 alerts. On this task, sharpness alone is a serious baseline. [Follow-up design and independent photographers](evidence/orbit-explicit/README.md) · [Four-way comparison](evidence/orbit-explicit/result.json)

## Would it help someone get the answer?

The benchmark decides who gets an alert after ranking a group of pictures. A camera taking one photo at a time needs a cutoff it can use immediately. We fixed that cutoff on an earlier set. It issued 375 warnings on the primary 1,935 photos, with 224 supported names and 88 interruptions on answerable questions. [Fixed-cutoff test](evidence/cutoff.json)

We still want to know whether someone who follows a warning gets their question answered on the next shot. Our data ends with the original image. In a small simulation with 12 fictional sequences of three photos, both the original reader and the system with our warning got 11 sequences right. Both picked the same wrong surname when a collection name appeared in place of an artist's. We can show the model got better at deciding when to speak up. The benefit of acting on that advice is still an open question. [Sequence outcomes](evidence/sequence-outcomes.json)

One other check was too small to support a broad claim. On 24 general prompts, base Gemma got 17 right and the adapter got 23. All six additional successes used the same JSON tool-choice template. [Base answers](evidence/retention-base.json) · [Adapter answers](evidence/retention-trained.json)

## Reproduce it

The GPU replay needs read access to the [adapter we scored](https://huggingface.co/YMRohit/halo-retake-seed113-private/tree/de76d306da03d96634c8b92c35f9f1e8a613a3c4) and the [held-out evaluation data](https://huggingface.co/datasets/YMRohit/halo-vizwiz-posttraining/tree/c2a466d0ed90695bd78dfef37853787c759e1a2f). The adapter kept its original repository name from our private training runs. Run the first two commands from the submitted branch on one H200 in the official Halo Hopper image. The third command lets you check the archived predictions and exclusions locally on CPU.

```bash
python competition/photo_check/retake_eval.py --model google/gemma-4-26B-A4B-it
python competition/photo_check/retake_eval.py --model YMRohit/halo-retake-seed113-private --revision de76d306da03d96634c8b92c35f9f1e8a613a3c4
python competition/photo_check/retake_eval.py --replay
```

To rebuild the adapter from the original model, run `bash competition/photo_check/train_from_base.sh /tmp/halo-photo-run /tmp/halo-seed113`. The second stage restores all 110 adapter tensors from the first. The checkpoint, dataset, scorer and larger test have their own pinned revisions. [Checkpoint identity](evidence/artifact.json) · [Dataset and exact file checksums](evidence/dataset-release.json) · [Stand-alone scorer revision](evidence/portable-scorer.json) · [Larger test replay](prospective.md)

## Platforms used

We used **Modal** for the submitted Halo continuation and the original held-out comparisons on H200s. The 512-step continuation took 597 seconds of training and peaked at 65.74 GiB allocated. Across four continuation-and-evaluation jobs we estimated **$14.76** from job lifetimes and regional rates. We entered this work for Best Use of Modal. [Training telemetry](evidence/training.json) · [Itemized estimates](evidence/continuation-cost.json)

**Hugging Face** hosted the adapter and dataset. Its H200 jobs ran the repeat evaluations, the larger VizWiz test, the ORBIT tests and the full retrain. Four early verification jobs, including two setup failures, cost $2.67. The full retrain with its two evaluations cost $3.17 for 38 billed minutes. Both ORBIT tests together cost $0.42 for five billed minutes. [Verification and costs](evidence/verification-cost.json) · [Full retrain receipt](evidence/full-retrain.json) · [ORBIT first receipt](evidence/orbit-transfer/receipt.json) · [ORBIT follow-up receipt](evidence/orbit-explicit/receipt.json)
