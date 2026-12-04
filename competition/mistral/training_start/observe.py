"""Observe Halo's normal SFT trainer through its first completed update."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, os.getcwd())
import torch
from transformers import TrainerCallback
from scripts.training import sft

class Captured(Exception):
    pass

def checksum(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

class Observer(TrainerCallback):
    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        # A LoRA B matrix starts at zero and receives gradients on the first step.
        self.name,self.param=next((n,p) for n,p in model.named_parameters() if 'lora_B' in n and p.requires_grad and p.grad is not None)
        self.initial=self.param.detach().clone()
        self.initial_sha=checksum(self.initial)

    def on_optimizer_step(self, args, state, control, **kwargs):
        torch.cuda.synchronize()
        self.stopped=time.monotonic_ns()
        delta=(self.param.detach().float()-self.initial.float()).abs().max().item()
        self.changed=dict(parameter=self.name,before_sha256=self.initial_sha,
                          after_sha256=checksum(self.param.detach()),max_abs_delta=delta)
        if not delta>0 or not torch.isfinite(self.param.detach()).all():
            raise RuntimeError('Optimizer did not make a finite nonzero LoRA update')

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.global_step==1 and logs and 'loss' in logs:
            if not hasattr(self,'stopped'):
                raise RuntimeError('Loss seen without a completed optimizer step')
            result=dict(stopped_ns=self.stopped,global_step=state.global_step,loss=logs['loss'],parameter_change=self.changed)
            Path(os.environ['TRIAL_STEP']).write_text(json.dumps(result))
            raise Captured()

class ObservedSFT(sft.DistributedSFTTrainer):
    def __init__(self, *args, **kwargs):
        kwargs['callbacks']=[*kwargs.get('callbacks',[]),Observer()]
        super().__init__(*args,**kwargs)

if __name__=='__main__':
    try:
        sft.DistributedSFTTrainer=ObservedSFT
        sft.main()
    except Captured:
        pass
