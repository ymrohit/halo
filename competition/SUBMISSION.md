# When should Gemma ask for another photo?

**White Circle Halo Competition | Gemma post-training (`ft-gemma`) | Best Use of Modal**

Team lead: @ymrohit

Final branch name: `halo-gemma-posttraining`

Base model: `google/gemma-4-26B-A4B-it`

A photo can be blurry and still tell you what colour a bottle is. Reading the small print on that bottle is a different problem. I wanted Gemma to use the photographer's question when deciding whether to interrupt them for another shot.

I trained a small language-side adapter with Halo on real photos and questions from blind photographers. A warning earns credit when people couldn't answer the question from the picture and at least three of five annotators saw the flaw Gemma named. Photos with a visible flaw that people could still answer counted against unnecessary warnings during training. [VizWiz questions](https://vizwiz.org/tasks-and-datasets/vqa/) · [Quality annotations](https://vizwiz.org/tasks-and-datasets/image-quality-issues/) · [Training recipe](photo_check/joint-recipe.yaml)

**On 1,935 held-out photos, each model issued 385 warnings.** The base model correctly named a flaw 121 times. The adapter did it 225 times. Meanwhile, the number of warnings on questions that people could answer fell from 171 to 94. I froze the adapter before opening that test. On another 4,267 previously unused VizWiz photos, correct warnings went from 253 to 518 with 848 warnings per model. An independent retrain got 496. [Primary results](photo_check/evidence/reserve-comparison.json) · [Second test](photo_check/evidence/prospective.json) · [Retrain](photo_check/evidence/full-retrain.json)

Most of the gain came from blur. On ORBIT, a separate collection, the adapter learned to flag more photos with the object out of frame, but gave fewer supported instructions to reframe. On a follow-up with explicit defect labels it beat base Gemma. A simple sharpness rule came close. I have yet to measure whether someone gets a better answer after following a warning. [Full writeup and controls](photo_check/writeup.md)

## Reproduce the primary comparison

In the official Halo Hopper image, run these commands from the checkout root on one H200. The second command and the manifest evaluator both pin my adapter to the revision I scored, so later edits to its Hub repository cannot change the comparison.

```bash
python competition/photo_check/retake_eval.py --model google/gemma-4-26B-A4B-it
python competition/photo_check/retake_eval.py --model YMRohit/halo-retake-seed113-private --revision de76d306da03d96634c8b92c35f9f1e8a613a3c4
```

## Platforms used

I trained the selected adapter on a Modal H200. Hugging Face hosted the checkpoint, dataset, repeat evaluations and full retrain. [Itemized usage and costs](photo_check/writeup.md#platforms-used)

## Acknowledgment

Rules read and accepted by @ymrohit on 2026-12-03.
