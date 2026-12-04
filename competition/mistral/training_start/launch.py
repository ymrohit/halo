"""Submit the replay using authenticated hf CLI, with source changes in a Job secret."""
import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import tempfile
import zlib

here=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--repo', type=Path, required=True)
parser.add_argument('--name', default='halo-ministral-training-start')
parser.add_argument('--timeout',default='32m')
parser.add_argument('--flavor', choices=('rtx-pro-6000','h200'), default='rtx-pro-6000')
args=parser.parse_args()
with tempfile.TemporaryDirectory() as scratch:
    bundle=Path(scratch)/'commits.bundle'
    # A scratch ref makes this portable to a fresh clone with the measured commit in its history.
    # Only two commits are packed; the source repository and its refs are untouched.
    bare=Path(scratch)/'replay.git'
    subprocess.run(['git','init','--quiet','--bare',str(bare)],check=True)
    objects=subprocess.check_output(['git','-C',str(args.repo),'rev-parse','--path-format=absolute','--git-path','objects'],text=True).strip()
    bundle_env=dict(os.environ,GIT_ALTERNATE_OBJECT_DIRECTORIES=objects)
    alias='refs/heads/halo-tokenizer-bounded-20261203'
    subprocess.run(['git','-C',str(bare),'update-ref',alias,'5e8c004a7cb95dfb177d3723f7e3f6e520e7b1a2'],check=True,env=bundle_env)
    subprocess.run(['git','-C',str(bare),'bundle','create',str(bundle),alias,'^2e91de0e3aab1387d608845ecc3ec119c7924775'],check=True,env=bundle_env)
    package={name:base64.b64encode(data).decode() for name,data in [('commits.bundle',bundle.read_bytes()),('worker.py',(here/'worker.py').read_bytes()),('observe.py',(here/'observe.py').read_bytes())]}
    env=dict(os.environ,HALO_TRIAL=base64.b64encode(zlib.compress(json.dumps(package).encode())).decode())
    bootstrap="""import base64,json,os,pathlib,subprocess,sys,tempfile,zlib
with tempfile.TemporaryDirectory(prefix='halo-start-') as d:
 p=pathlib.Path(d)
 for k,v in json.loads(zlib.decompress(base64.b64decode(os.environ.pop('HALO_TRIAL')))).items():
  (p/k).write_bytes(base64.b64decode(v))
 subprocess.run([sys.executable,'-u',str(p/'worker.py')],cwd=p,check=True)
"""
    arch='hopper' if args.flavor=='h200' else 'blackwell'
    image=f'public.ecr.aws/whitecircle/halo:{arch}-1.3.0'
    subprocess.run(['hf','jobs','run','--detach','--quiet','--flavor',args.flavor,'--attempts','1','--timeout',args.timeout,'--name',args.name,'--secrets','HALO_TRIAL',image,'python','-u','-c',bootstrap],env=env,check=True)
