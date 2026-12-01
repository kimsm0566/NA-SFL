"""Freeze-checked Phase1 verification -> smoke -> exactly20R, GPU0 only."""
from datetime import datetime,timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
SRC=Path('/workspace/HSFL/src')
UUID='GPU-7d535c37-129f-638e-71e0-06eeae4751f5'

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(p)
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def preserve():
    for rel,h in read(ROOT/'canonical_before.json').items():assert sha(SRC/rel)==h,rel
    for rel,h in read(ROOT/'source_sha256.json').items():assert sha(ROOT/'source'/rel)==h,rel
    for rel,h in read(ROOT/'input_sha256.json').items():assert sha(ROOT/rel)==h,rel
    old=module('phase1_old_preserve',SRC/'results/20261114_fedoptima_5h_gpu0/launch.py')
    counts=old.preserve()
    counts.update(canonical_phase1_base=len(read(ROOT/'canonical_before.json')),phase1_frozen_source=len(read(ROOT/'source_sha256.json')))
    return counts

def guard():
    history=[]
    for attempt in range(3):
        gpu=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-gpu=uuid,utilization.gpu,memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip()
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        history.append(dict(gpu=gpu,apps=apps,utc=datetime.now(timezone.utc).isoformat()))
        uuid,util,free,total=[v.strip() for v in gpu.split(',')]
        if uuid!=UUID or float(free)<float(total)*.8 or any(l.split(',')[0].strip()==UUID for l in apps.splitlines()):
            dump(ROOT/'guard.json',history);raise RuntimeError('GPU0 occupied; no external wait or fallback')
        if float(util)==0:dump(ROOT/'guard.json',history);return
        if attempt<2:time.sleep(1)
    dump(ROOT/'guard.json',history);raise RuntimeError('GPU0 nonzero utilization after bounded residual check')

def run(stage):
    preservation=preserve();guard()
    entry=ROOT/'source/phase1_difficulty/run_exp_main.py'
    command=[sys.executable,'-u',str(entry),'verify' if stage=='verification' else 'train','--output',str(ROOT/stage)]
    if stage=='smoke':command+=['--smoke','--rounds','1']
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=UUID,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'mpl_cache'))
    with (ROOT/f'{stage}.log').open('x') as log:
        child=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state=dict(status='running',stage=stage,manager_pid=os.getpid(),child_pid=child.pid,
            command=command,started_utc=datetime.now(timezone.utc).isoformat(),gpu=0,gpu_uuid=UUID,preservation=preservation)
        dump(ROOT/'status.json',state);dump(ROOT/f'{stage}_launch.json',state)
        code=child.wait()
    if code!=0:raise RuntimeError(f'{stage} exited{code}; see {stage}.log')
    if stage=='verification':assert read(ROOT/stage/'verification.json')['status']=='passed'
    else:
        result=read(ROOT/stage/'status.json');assert result['status']=='completed'
        assert result['completed_rounds']==(1 if stage=='smoke' else 20)
        assert result['total_samples']==(2560 if stage=='smoke' else 600000)
        assert result['jobs']==(20 if stage=='smoke' else 4800)
        for name in ('training_accuracy.csv','auxiliary_metrics_per_round.csv','auxiliary_metrics_per_client.csv',
            'sample_difficulty_probe.csv','hard_sample_recall.csv','gradient_alignment.csv'):
            assert (ROOT/stage/name).is_file(),name
        assert read(ROOT/stage/'difficulty_summary.json')['same_sd_pre_update_logits_verified']
    return preservation

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():raise RuntimeError('fresh manager only; never implicit resume/duplicate')
    try:
        run('verification');run('smoke');run('main')
        proof=preserve();summary=read(ROOT/'main/summary.json')
        dump(ROOT/'completion_review.json',dict(status='passed',preservation=proof,main=summary))
        dump(ROOT/'status.json',dict(status='completed',stage='finished',finished_utc=datetime.now(timezone.utc).isoformat(),summary=summary,preservation=proof))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()))
        raise

if __name__=='__main__':main()
