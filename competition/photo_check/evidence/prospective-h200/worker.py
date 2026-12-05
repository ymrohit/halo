"""Replay locked Gemma and base using the unmodified submitted forward and hash-check every source panel."""
import base64
import contextlib
import hashlib
import json
import random
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import torch

import retake_eval_model as scorer
from native import DEFECTS
from retake_eval import WEIGHTS
from sample import fetch_photos, joined_rows, load_annotations

cfg = json.loads(Path("panel-checks.json").read_bytes())
assert hashlib.sha256(Path("/adapter/adapter_model.safetensors").read_bytes()).hexdigest() == cfg["adapter_sha"]
work = Path.cwd()
pics = work / "photos"
pics.mkdir()
started = time.time()
def prepare():
    archives, _ = load_annotations()
    raw = joined_rows(archives, "train")
    for a in archives.values(): a.close()
    groups = []
    for spec in cfg["panels"]:
        rows = raw[spec["first"]:spec["stop"]]
        groups.append((spec, rows))
    return groups
def fetch(group):
    spec, rows = group
    fetch_photos(pics, "train", rows)
    fingerprint = hashlib.sha256("".join(r["image"] + ":" + r["jpg_sha256"] + "\n" for r in rows).encode()).hexdigest()
    if fingerprint != spec["digest"]:
        raise ValueError(f"Publisher identity changed for panel {spec['panel']}")
    return group
def emit(tag, obj):
    print(tag + " " + json.dumps(obj, separators=(",",":"),allow_nan=False),flush=True)
with ThreadPoolExecutor(max_workers=1) as loader:
    def load():
        return scorer.load_model("/adapter", None, None, work)
    future = loader.submit(load)
    specs = prepare()
    with ThreadPoolExecutor(max_workers=1) as downloader:
        pending=downloader.submit(fetch,specs[0])
        m, processor = future.result()
        assert all(not getattr(layer,"merged",False) for layer in m.modules())
        emit("HOL_ENV",{"gpu":torch.cuda.get_device_name(),"torch":torch.__version__,"adapter_sha256":cfg["adapter_sha"],"seconds_to_load":round(time.time()-started,3)})
        with patch.object(scorer,"load_model",return_value=(m,processor)):
            for index in range(len(specs)):
                spec, rows = pending.result()
                if index+1<len(specs): pending=downloader.submit(fetch,specs[index+1])
                values={}
                inputs=[(pics/r["image"],r["question"]) for r in rows]
                for arm in ("base","seed113"):
                    t=time.monotonic()
                    with (m.disable_adapter() if arm=="base" else contextlib.nullcontext()):
                        values[arm]=scorer.infer("/adapter",None,None,work,inputs,113,WEIGHTS)
                    elapsed=time.monotonic()-t
                    emit("HOL_TIME",{"panel":spec["panel"],"arm":arm,"images":len(rows),"seconds":round(elapsed,4)})
                if spec["panel"]=="replay":
                    for arm in ("base","seed113"):
                        for r,old in zip(values[arm],cfg["replay"],strict=True):
                            assert r["scores"]==old[arm+"_probs"] and r["logits"]==old[arm+"_logits"],arm
                    emit("HOL_CHECK",{"base":True,"seed113":True,"n":len(rows)})
                    continue
                # Positional fixed-width export: six direct scores per arm plus a one-byte gold code.
                # Gold bit 6 is answerability; low bits 0..5 are majority BLR,BRT,DRK,FRM,OBS,ROT.
                for shift in range(0,len(rows),48):
                    out=bytearray()
                    for j, r in enumerate(rows[shift:shift+48],start=shift):
                        truth=(int(r["answerable"])<<6) + sum((int(r["flaws"][c]>=3)<<i) for i,c in enumerate(DEFECTS))
                        out.extend(struct.pack("<12fB",*values["base"][j]["scores"],*values["seed113"][j]["scores"],truth))
                    emit("HOL_ROWS",{"panel":spec["panel"],"offset":shift,"payload":base64.b64encode(zlib.compress(out)).decode()})
                emit("HOL_PANEL",{"panel":spec["panel"],"n":len(rows),"identity":spec["digest"]})
                for row in rows: (pics/row["image"]).unlink()
emit("HOL_DONE",{"seconds":round(time.time()-started,3),"n":sum(s["stop"]-s["first"] for s in cfg["panels"][1:])})
