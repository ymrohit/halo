"""Replay a supplemental measurement contained in a verified source ZIP on one H200."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main(archive, replay_manifest, work_disk, local_repo=None):
    record=json.loads(replay_manifest.read_text())
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=record["archive_sha256"]:
        raise ValueError("Supplemental source archive hash differs")
    with tempfile.TemporaryDirectory(prefix="halo-gptoss-cache-",dir=work_disk) as tmp:
        root=Path(tmp).resolve()
        stock,candidate=root/"stock",root/"candidate"
        subprocess.run(["git","init","-q",str(stock)],check=True)
        source=str(local_repo.resolve()) if local_repo else "https://github.com/whitecircle/halo.git"
        subprocess.run(["git","-C",str(stock),"fetch","-q","--depth","1",source,record["base_commit"]],check=True)
        subprocess.run(["git","-C",str(stock),"checkout","-q","--detach",record["base_commit"]],check=True)
        subprocess.run(["git","-C",str(stock),"worktree","add","-q","--detach",str(candidate),"HEAD"],check=True)
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                target=(root/name).resolve()
                if not target.is_relative_to(root) or not name.startswith(("candidate/","harness/")):
                    raise ValueError(name)
                target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(z.read(name))
        subprocess.run(["git","-C",str(candidate),"add","-A"],check=True)
        subprocess.run(["git","-C",str(candidate),"-c","user.name=Halo replay","-c","user.email=replay@localhost","commit","-qm","Supplemental runtime snapshot"],check=True)
        env={**os.environ,"HF_HOME":str(root/"hub"),"PYTHONDONTWRITEBYTECODE":"1","PYTHONUNBUFFERED":"1",
             "TOKENIZERS_PARALLELISM":"false","HF_HUB_DISABLE_PROGRESS_BARS":"1","WANDB_DISABLED":"true"}
        subprocess.run([sys.executable,"-u",str(root/"harness/worker.py"),str(stock),str(candidate),str(root/"scratch"),
                        "--pairs","1","--budget-seconds",str(record["worker_budget_seconds"])],cwd=root,env=env,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    here=Path(__file__).resolve().parent
    p.add_argument("--archive",type=Path,default=here/"source.zip")
    p.add_argument("--manifest",type=Path,default=here/"replay.json")
    p.add_argument("--work-disk",type=Path,required=True,help="Parent directory on a large ephemeral disk")
    p.add_argument("--local-repo",type=Path,help="Optional checked-out repository containing the pinned stock commit")
    a=p.parse_args()
    main(a.archive,a.manifest,a.work_disk,a.local_repo)
