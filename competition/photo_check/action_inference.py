"""Score question-conditioned warnings and return one optional photographic adjustment."""

import math
from contextlib import nullcontext

from native import DEFECTS, PROMPT

CODES = (*DEFECTS, "NONE")
LETTERS = "ABCDEFG"
ACTION_PROMPT = (
    "A blind photographer asks the question below. Inspect the photograph and choose the "
    "single most clearly supported photo check. A = check focus or steadiness (blur); "
    "B = check excess brightness or glare; C = check for too little light; "
    "D = check whether the intended subject is in frame; E = check whether something "
    "blocks the camera; F = check rotation or orientation; G = no listed flaw is clearly "
    "visible. Respond with only the corresponding letter. Question: "
)
SUGGESTIONS = {
    "BLR": "You could steady the camera and give it a moment to focus.",
    "BRT": "You could change the camera angle to reduce glare.",
    "DRK": "You could try brighter lighting.",
    "FRM": "You could reframe the photo to include the item your question is about.",
    "OBS": "You could check whether anything is covering the lens.",
    "ROT": "You could check the orientation of the camera or item.",
}


def answer_tokens(proc, prompt, question, options):
    strings = [
        proc.apply_chat_template(
            [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt + question}]},
                {"role": "assistant", "content": [{"type": "text", "text": option}]},
            ],
            tokenize=False,
            add_generation_prompt=False,
        )
        for option in options
    ]
    ids = proc.tokenizer(strings, add_special_tokens=False)["input_ids"]
    split = next(i for i, col in enumerate(zip(*ids, strict=True)) if len(set(col)) > 1)
    if not all(v[:split] == ids[0][:split] and v[split + 1 :] == ids[0][split + 1 :] for v in ids):
        raise ValueError("Tokenizer must encode each permitted response in one distinct answer token")
    pos = split - len(ids[0]) - 1
    assert -16 <= pos < 0 and len({v[split] for v in ids}) == len(options)
    return strings[0], pos, [v[split] for v in ids]


def predict(model, processor, rows, photo_directory, batch_size=4, include_base=False):
    import torch  # noqa: PLC0415
    from PIL import Image, ImageOps  # noqa: PLC0415

    processor.tokenizer.padding_side = "left"
    model.eval()
    modes = ("base", "scored") if include_base else ("scored",)
    predictions = {key: [] for key in modes}
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            pixels = []
            for row in chunk:
                with Image.open(photo_directory / row["image"]) as image:
                    pixels.append([ImageOps.exif_transpose(image).convert("RGB")])
            scores = {key: [{} for _ in chunk] for key in modes}
            for field, prompt, options in (("binary", PROMPT, ["Yes", "No"]), ("cause", ACTION_PROMPT, list(LETTERS))):
                encoded = [answer_tokens(processor, prompt, r["question"], options) for r in chunk]
                inputs = processor(
                    text=[e[0] for e in encoded],
                    images=pixels,
                    padding=True,
                    add_special_tokens=False,
                    return_tensors="pt",
                ).to(model.device)
                for key in modes:
                    with model.disable_adapter() if key == "base" else nullcontext():
                        logits = model(**inputs, logits_to_keep=16, use_cache=False).logits.float()
                    for j, (_, pos, tokens) in enumerate(encoded):
                        sub = logits[j, pos, tokens]
                        if field == "binary":
                            scores[key][j]["risk_logit"] = float((sub[0] - sub[1]).item())
                        else:
                            scores[key][j]["cause_probs"] = sub.softmax(-1).cpu().tolist()
            for key in modes:
                for record in scores[key]:
                    probs = record["cause_probs"][:-1]
                    best = max(range(len(probs)), key=probs.__getitem__)
                    record["cause"] = CODES[best]
                    record["score"] = probs[best] / (1 + math.exp(-record["risk_logit"]))
                    predictions[key].append(record)
    return predictions
