"""Private HF Job payload. Download assets once and compare six fresh full launches."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path.cwd()
STOCK="2e91de0e3aab1387d608845ecc3ec119c7924775"
FINAL="5e8c004a7cb95dfb177d3723f7e3f6e520e7b1a2"
WEIGHTS="mistralai/Ministral-3-3B-Instruct-2512-BF16"
WEIGHTS_REV="ef287ce8b4b5f858eaf679e9d6402265beb8624f"
TOKENIZER="mistralai/Mistral-Small-4-119B-2603"
TOKENIZER_REV="a11f36bebf709121056b1dbcc943d1c6afbe494d"
ORDER=("stock","final","final","stock","stock","final")
SAMPLE_SHA="6c28be092469c33d983d50786511908b4a77261e8dda3c677e8c2d04f1889bcf"

def event(label,obj):
    print("STARTUP_"+label+" "+json.dumps(obj,sort_keys=True),flush=True)

def call(cmd, **kw):
    return subprocess.run(cmd,check=True,**kw)

def captured(cmd,cwd,env,path):
    with path.open('wb') as sink:
        child=subprocess.run(cmd,cwd=cwd,env=env,stdout=sink,stderr=subprocess.STDOUT)
    if child.returncode:
        print(path.read_text(errors='replace')[-12500:],flush=True)
        raise RuntimeError(f'{path.name} failed {child.returncode}')

def environment(tree,run):
    return dict(os.environ,HUGGINGFACE_HUB_CACHE=str(ROOT/'hub'),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
                HF_DATASETS_CACHE=str(run/'datasets-cache'),XDG_CACHE_HOME=str(run/'xdg'),
                TORCHINDUCTOR_CACHE_DIR=str(run/'inductor'),TRITON_CACHE_DIR=str(run/'triton'),
                HF_HOME=str(ROOT/'hf'),PYTHONPATH=str(tree),HALO_DATASET_NUM_PROC='16',TOKENIZERS_PARALLELISM='false',
                RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',WANDB_DISABLED='true',
                PYTHONHASHSEED='42',CUBLAS_WORKSPACE_CONFIG=':4096:8',TRANSFORMERS_NO_ADVISORY_WARNINGS='1',
                HF_HUB_DISABLE_PROGRESS_BARS='1',DATASETS_DISABLE_PROGRESS_BARS='1')

def prep_config(model,run,sample):
    return dict(input=str(sample),output=str(run/'prepared'),model_name_or_path=str(model),mode='text',
                text_field='text',append_eos=True,pack_sequences=False,max_length=512,
                tokenizer_backend='hf',test_size=0.01)

def sft_config(model, run):
    return dict(model_name_or_path=str(model),dataset=str(run/'prepared'),output_dir=str(run/'output'),
                use_liger_kernel=False,use_peft=True,lora_r=8,lora_alpha=16,lora_dropout=0.0,
                lora_target_modules=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))',
                train_on_completions_only=False,bf16=True,dtype='bfloat16',attn_implementation='sdpa',
                packing=False,max_length=512,max_steps=1,per_device_train_batch_size=1,
                per_device_eval_batch_size=1,gradient_accumulation_steps=1,gradient_checkpointing=False,
                learning_rate=0.0001,lr_scheduler_type='constant',warmup_steps=0,optim='adamw_torch',
                save_strategy='no',eval_strategy='no',report_to='none',logging_steps=1,logging_first_step=True,
                disable_tqdm=True,dataloader_num_workers=0,seed=42,data_seed=42,
                generate_eval_examples=False)

def digest(artifact):
    from datasets import load_from_disk
    from scripts.benchmarks.reference.preparation import digest_rows
    ds=load_from_disk(str(artifact))
    return {part:{k:v for k,v in digest_rows(rows,[c for c in ('input_ids','attention_mask','labels') if c in rows.column_names]).items() if k not in ('batch_digests',)} for part,rows in ds.items()}

def run_bake(tree,tok,run,sample):
    import yaml
    config=run/'prep.yaml'
    config.write_text(yaml.safe_dump(prep_config(tok,run,sample)))
    captured([sys.executable,'scripts/before_training/prepare_dataset.py',str(config)],tree,
             environment(tree,run),run/'prep.log')

def main():
    from huggingface_hub import snapshot_download
    import yaml
    quota=Path('/sys/fs/cgroup/cpu.max').read_text().strip()
    affinity=sorted(os.sched_getaffinity(0))[:16]
    assert len(affinity)==16
    os.sched_setaffinity(0,affinity)
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    event('HARDWARE',dict(gpu=gpu,cpus=affinity,quota=quota))
    stock=ROOT/'stock'; final=ROOT/'final'
    call(['git','clone','-q','--branch','competition','--filter=blob:none','https://github.com/whitecircle/halo.git',str(stock)])
    call(['git','checkout','-q','--detach',STOCK],cwd=stock)
    call(['git','fetch','-q',str(ROOT/'commits.bundle'),'refs/heads/halo-tokenizer-bounded-20261203'],cwd=stock)
    call(['git','worktree','add','-q','--detach',str(final),FINAL],cwd=stock)
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=stock,text=True).strip()==STOCK
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=final,text=True).strip()==FINAL
    sys.path.insert(0,str(stock))
    download_start=time.monotonic()
    common=['*.json','*.jinja','*.model','*.tiktoken','merges.txt','vocab.txt']
    model=Path(snapshot_download(WEIGHTS,revision=WEIGHTS_REV,cache_dir=ROOT/'hub',allow_patterns=common+['model-*.safetensors'],ignore_patterns=['original/*','*/*safetensors','consolidated*']))
    tokenizer=Path(snapshot_download(TOKENIZER,revision=TOKENIZER_REV,cache_dir=ROOT/'hub',
                                    allow_patterns=common,ignore_patterns=['*.safetensors.index.json','original/*']))
    sample=ROOT/'sample.parquet'
    # fetch_sample constructs exactly the public benchmark's raw table and verifies its pinned text.
    from scripts.benchmarks.reference.preparation import fetch_sample, file_sha256
    fetch_sample(sample)
    assert file_sha256(sample)==SAMPLE_SHA
    event('ASSETS',dict(weights=WEIGHTS,weights_revision=WEIGHTS_REV,official_tokenizer=TOKENIZER,official_tokenizer_revision=TOKENIZER_REV,sample=SAMPLE_SHA,seconds=round(time.monotonic()-download_start,3)))
    # Exercise the production trainer before the full-data checks. The smoke does not enter the paired numbers.
    import pyarrow.parquet as pq
    smoke=ROOT/'smoke';smoke.mkdir()
    part=next(pq.ParquetFile(sample).iter_batches(batch_size=64))
    import pyarrow as pa
    pq.write_table(pa.Table.from_batches([part]),smoke/'subset.parquet')
    run_bake(stock,model,smoke,smoke/'subset.parquet')
    (smoke/'sft.yaml').write_text(yaml.safe_dump(sft_config(model,smoke)))
    env=environment(stock,smoke);env['TRIAL_STEP']=str(smoke/'step.json')
    captured([sys.executable,str(ROOT/'observe.py'),str(smoke/'sft.yaml')],stock,env,smoke/'sft.log')
    event('SMOKE',{'global_step':json.loads((smoke/'step.json').read_text())['global_step']})
    shutil.rmtree(smoke)
    # Require ID *and mask* equivalence over all training and test rows before sharing the official tokenizer.
    reference={}
    for label,tok in [('weights',model),('official',tokenizer)]:
        run=ROOT/('check-'+label);run.mkdir()
        run_bake(stock,tok,run,sample)
        reference[label]=digest(run/'prepared')
        shutil.rmtree(run)
        event('PREFLIGHT',dict(label=label,outputs=reference[label]))
    tok=tokenizer if reference['weights']==reference['official'] else model
    event('TOKENIZER',dict(selected=TOKENIZER if tok==tokenizer else WEIGHTS,equivalent=reference['weights']==reference['official']))
    records=[]
    for repeat,side in enumerate(ORDER):
        tree=stock if side=='stock' else final
        run=ROOT/f'run-{repeat}-{side}';run.mkdir()
        env=environment(tree,run)
        (run/'sft.yaml').write_text(yaml.safe_dump(sft_config(model,run)))
        stepfile=run/'step.json'; env['TRIAL_STEP']=str(stepfile)
        event('START',dict(launch=repeat+1,side=side))
        start=time.monotonic_ns()
        run_bake(tree,tok,run,sample)
        baked=time.monotonic_ns()
        captured([sys.executable,str(ROOT/'observe.py'),str(run/'sft.yaml')],tree,env,run/'sft.log')
        result=json.loads(stepfile.read_text()); stopped=result.pop('stopped_ns')
        actual=digest(run/'prepared')
        assert actual==reference['weights']
        result.update(launch=repeat+1,side=side,seconds=(stopped-start)/1e9,prepare_s=(baked-start)/1e9,
                      trainer_start_to_update_s=(stopped-baked)/1e9,output=actual)
        event('RESULT',result)
        records.append(result)
        shutil.rmtree(run)
    assert len(records)==6
    event('COMPLETE',dict(launches=len(records),sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()))

if __name__=='__main__':
    main()
