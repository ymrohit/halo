---
base_model: google/gemma-4-26B-A4B-it
library_name: peft
datasets:
- YMRohit/halo-vizwiz-posttraining
tags:
- halo
- lora
- accessibility
- visual-question-answering
---

# When should Gemma ask for another photo?

We trained this adapter with [Halo](https://github.com/whitecircle/halo) for the **White Circle Halo Competition, Gemma post-training track**. Given a photo and a question, it scores blur, excess brightness, darkness, framing, obstruction and rotation as possible reasons to request another shot. A visible flaw alone doesn't qualify. The training target also asks whether people could answer the question as photographed.

Team lead: @ymrohit

## What changed

On 1,935 held-out VizWiz photos, we allowed both models 385 warnings. The adapter correctly named a visible flaw on 225 unanswerable questions. Base Gemma did so on 121. The adapter interrupted 94 answerable questions, down from 171. On a second set of 4,267 photos, the corresponding counts were 518 versus 253 correct names and 203 versus 362 interruptions, with 848 warnings each. Both sets came from the VizWiz training partition and were withheld from fitting. Most of the gain came from recognising blur.

On 750 ORBIT frames from 25 other photographers with explicit quality labels, the adapter correctly named 52 defects across 150 warnings, compared with 33 for base and 43 for a simple sharpness rule. We could distinguish the gain over base. The interval against the sharpness rule included zero. These studies measured agreement with annotations. We haven't tested whether someone gets a better answer after following a warning. [Full writeup and evidence](https://ymrohit-halo-competition-entries.static.hf.space/ft-gemma.html)

## Use the adapter

Use the fixed prompt, six class corrections and scorer that accompany the dataset. Its scores rank warnings. The inference used BF16 and at most 70 visual tokens per image. A fixed cutoff for a single request and the grouped alert quota for comparing models are documented in the writeup. [Dataset and scorer](https://huggingface.co/datasets/YMRohit/halo-vizwiz-posttraining/tree/68179afae956ea0328227c264383ec8da39b202e/scorer)

The release contains a complete language-side LoRA for Google’s Gemma 4 26B-A4B instruction model at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. We took the seed-83 warm start through another 512 Halo steps at seed 113. The adapter weights occupy 5,607,280 bytes. Their SHA-256 is `9f5a32b5d8cdf991f78c1887e881a1d2a2176e93da09d2a41f1991b84b6817be`. [Pinned Google base and license](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52)

Google released the underlying model under Apache 2.0. VizWiz released the source photos and questions under CC BY 4.0. The quality-annotation repository carries the MIT license. [VizWiz dataset](https://vizwiz.org/tasks-and-datasets/vqa/) · [Quality annotations](https://github.com/chiutaiyin/VizWiz-QualityIssues)
