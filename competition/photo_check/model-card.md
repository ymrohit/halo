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

# Learning which photographic flaw warrants a retake

A research adapter trained for the **White Circle Halo Competition, Gemma post-training track**. Team lead: @ymrohit.

Given an image and a question, the adapter scores six possible visible problems. Its training target combines human answerability judgments and majority votes on each defect. Use the submitted evaluator, its fixed prompt and its six class corrections to reconstruct the decision. The recipe uses the pinned Google Gemma 4 26B-A4B-IT release, a cap of 70 image tokens per photo and BF16 inference. The selected LoRA is 5,607,280 bytes. Its SHA-256 is `9f5a32b5d8cdf991f78c1887e881a1d2a2176e93da09d2a41f1991b84b6817be`. [Base model and license](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [Training data](https://huggingface.co/datasets/YMRohit/halo-vizwiz-posttraining)

Among 1,935 withheld VizWiz photos, allowing each system 385 warnings, this adapter named a supported defect on 225 unanswerable questions. The original base model did so on 121. It flagged 94 answerable questions versus 171 for the base. Most of the improvement came from blur. The reserve is a held-out part of the publisher's training split. It provides evidence of agreement with annotations. Direct benefit to a photographer trying to complete a task remains unverified.

The model continues the recorded seed-83 initialization using 512 Halo updates at seed 113. Public source images and VQA labels are attributed to the VizWiz team under CC BY 4.0. The quality-annotation authors release their repository under MIT. Google releases the underlying Gemma checkpoint under Apache 2.0. [Warm start](https://huggingface.co/YMRohit/halo-vizwiz-warm83) · [VizWiz](https://vizwiz.org/tasks-and-datasets/vqa/) · [Quality annotations](https://github.com/chiutaiyin/VizWiz-QualityIssues)
