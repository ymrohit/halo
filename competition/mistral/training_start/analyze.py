"""Turn private HF logs into a compact, verified local result. No credentials are stored."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

parser=argparse.ArgumentParser()
parser.add_argument('log',type=Path)
parser.add_argument('job_id')
parser.add_argument('out',type=Path)
args=parser.parse_args()
events={}
for line in args.log.read_text().splitlines():
    if line.startswith('STARTUP_'):
        tag,payload=line.split(' ',1)
        events.setdefault(tag.removeprefix('STARTUP_'),[]).append(json.loads(payload))
records=events.get('RESULT',[])
assert len(records)==6 and events.get('COMPLETE')
assert hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()==events['COMPLETE'][0]['sha256']
assert [r['side'] for r in records]==['stock','final','final','stock','stock','final']
assert all(r['global_step']==1 and math.isfinite(r['loss']) and r['parameter_change']['max_abs_delta']>0 for r in records)
assert all(r['output']==records[0]['output'] for r in records)
assert len({r['parameter_change']['before_sha256'] for r in records})==1
pairs=[]
for idx in range(0,len(records),2):
    a,b=records[idx:idx+2]
    base,head=(a,b) if a['side']=='stock' else (b,a)
    pairs.append({'stock_s':base['seconds'],'final_s':head['seconds'],'saved_s':base['seconds']-head['seconds']})
by_side={side:{metric:median(r[metric] for r in records if r['side']==side) for metric in ['seconds','prepare_s','trainer_start_to_update_s']} for side in ['stock','final']}
before=by_side['stock']['seconds']
after=by_side['final']['seconds']
summary={'elapsed_reduction_pct':100*(before-after)/before,'raw_to_update_speedup':before/after,'median_paired_saving_s':median(p['saved_s'] for p in pairs),'pairs_favoring_final':sum(p['saved_s']>0 for p in pairs),'step_one_loss_equal':len({r['loss'] for r in records})==1,'updated_parameter_equal':len({r['parameter_change']['after_sha256'] for r in records})==1}
result={'job_id':args.job_id,'job_url':'https://huggingface.co/jobs/YMRohit/'+args.job_id,'image':'public.ecr.aws/whitecircle/halo:'+('hopper' if 'H200' in events['HARDWARE'][0]['gpu'] else 'blackwell')+'-1.3.0','stock_commit':'2e91de0e3aab1387d608845ecc3ec119c7924775','final_commit':'5e8c004a7cb95dfb177d3723f7e3f6e520e7b1a2','hardware':events['HARDWARE'][0],'assets':events['ASSETS'][0],'tokenizer':events['TOKENIZER'][0],'preflight':events['PREFLIGHT'],'runs':records,'paired':pairs,'side_medians':by_side,'summary':summary}
args.out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({'summary':summary,'medians':by_side,'paired':pairs}))
