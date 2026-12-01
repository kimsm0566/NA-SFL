"""Guarded verification -> four2R smoke -> four fresh20R -> compare/audit."""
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

ROOT=Path(__file__).resolve().parents[2];SRC=Path('/workspace/HSFL/src')
UUID='GPU-7d535c37-129f-638e-71e0-06eeae4751f5'
MODES=('full','random','entropy','local_ce')
def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
def dump(p,v):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(p)
def preserve():
    for name,base in (('source_sha256.json',ROOT/'source'),('input_sha256.json',ROOT),('canonical_before.json',SRC),('phase1_before.json',SRC)):
        for rel,h in read(ROOT/name).items():assert sha(base/rel)==h,(name,rel)
    spec=importlib.util.spec_from_file_location('phase2_old_preservation',SRC/'results/20261114_fedoptima_5h_gpu0/launch.py')
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    return dict(legacy=legacy.preserve(),phase1_files=len(read(ROOT/'phase1_before.json')),source_files=len(read(ROOT/'source_sha256.json')))
def guard(stage):
    history=[]
    for attempt in range(3):
        gpu=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-gpu=uuid,utilization.gpu,memory.free,memory.total','--format=csv,noheader,nounits'],text=True).strip()
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        history.append(dict(gpu=gpu,apps=apps,utc=datetime.now(timezone.utc).isoformat()))
        (ROOT/'guards').mkdir(exist_ok=True);dump(ROOT/'guards'/f'{stage}.json',history)
        uuid,util,free,total=[v.strip() for v in gpu.split(',')]
        if uuid!=UUID or float(free)<float(total)*.8 or any(l.split(',')[0].strip()==UUID for l in apps.splitlines()):raise RuntimeError('GPU0 occupied; no external wait/fallback')
        if float(util)==0:return
        if attempt<2:time.sleep(1)
    raise RuntimeError('GPU0 nonzero utilization after bounded residual check')
def run(stage,mode=None):
    proof=preserve();guard(stage)
    output=ROOT/'verification' if stage=='verification' else ROOT/('smoke' if stage.startswith('smoke_') else 'main')/mode
    command=[sys.executable,'-u',str(ROOT/'source/phase2_selective/run_exp_main.py'),'verify' if stage=='verification' else 'train','--output',str(output)]
    if mode:command+=['--mode',mode]
    if stage.startswith('smoke_'):command+=['--smoke','--rounds','2']
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=UUID,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'mpl_cache'))
    output.parent.mkdir(parents=True,exist_ok=True)
    with (ROOT/f'{stage}.log').open('x') as log:
        child=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state=dict(status='running',stage=stage,mode=mode,manager_pid=os.getpid(),child_pid=child.pid,command=command,
            started_utc=datetime.now(timezone.utc).isoformat(),gpu=0,gpu_uuid=UUID,preservation=proof)
        dump(ROOT/'status.json',state);dump(ROOT/f'{stage}_launch.json',state);code=child.wait()
    if code:raise RuntimeError(f'{stage} exited{code}; see {stage}.log')
    state=read(output/('verification.json' if stage=='verification' else 'status.json'))
    assert state['status']==('passed' if stage=='verification' else 'completed')
    if mode:assert state['completed_rounds']==(2 if stage.startswith('smoke_') else 20)
def compare(group,rounds):
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'mpl_cache'))
    with (ROOT/f'{group}_report.log').open('x') as log:
        code=subprocess.call([sys.executable,'-u',str(ROOT/'source/phase2_selective/report.py'),'--folder',str(ROOT/group)],cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT)
        if code:raise RuntimeError(f'{group} report failed')
        code=subprocess.call([sys.executable,'-u',str(ROOT/'source/phase2_selective/audit.py'),'--folder',str(ROOT/group),'--rounds',str(rounds)],cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT)
        if code:raise RuntimeError(f'{group} audit failed')
def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():raise RuntimeError('no duplicate or implicit resume')
    try:
        run('verification')
        for mode in MODES:run('smoke_'+mode,mode)
        compare('smoke',2);dump(ROOT/'smoke_verified.json',dict(status='passed',preservation=preserve()))
        for mode in MODES:run('main_'+mode,mode)
        dump(ROOT/'status.json',dict(status='reporting',stage='main_comparison',completed_modes=list(MODES),manager_pid=os.getpid()))
        compare('main',20);proof=preserve()
        dump(ROOT/'completion_review.json',dict(status='passed',preservation=proof,comparison=read(ROOT/'main/comparison/comparison.json')))
        dump(ROOT/'status.json',dict(status='completed',stage='finished',completed_modes=list(MODES),finished_utc=datetime.now(timezone.utc).isoformat(),preservation=proof))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise

if __name__=='__main__':main()
