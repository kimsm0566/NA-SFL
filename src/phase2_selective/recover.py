"""Reuse three completed policies; run only the never-started Local CE policy."""
from datetime import datetime,timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('phase2_recovery_core',ROOT/'source/phase2_selective/launch.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
def preserve():
    result=core.preserve()
    before=core.read(ROOT/'original_before.json')
    for rel,info in before.items():
        path=ROOT.parent/rel;assert path.stat().st_size==info['bytes'] and core.sha(path)==info['sha256'],rel
    result['original_phase2_files']=len(before)
    return result
def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():raise RuntimeError('no duplicate or implicit resume')
    try:
        assert core.read(ROOT/'source_sha256.json')==core.read(ROOT.parent/'source_sha256.json')
        assert core.read(ROOT.parent/'verification/verification.json')['status']=='passed'
        assert core.read(ROOT.parent/'smoke/comparison/verification.json')['status']=='passed'
        for mode in ('full','random','entropy'):
            s=core.read(ROOT/'main'/mode/'status.json');assert s['status']=='completed' and s['completed_rounds']==20
        proof=preserve();core.dump(ROOT/'verification_reused.json',dict(status='passed',source82_identical=True,
            numerical_cuda_gate_reused=True,all_smoke_reused=True,completed20R_reused=['full','random','entropy'],preservation=proof))
        stage='main_local_ce';core.guard(stage)
        command=[sys.executable,'-u',str(ROOT/'admission_wrapper.py'),'train','--output',str(ROOT/'main/local_ce'),'--mode','local_ce']
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=core.UUID,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'mpl_cache'))
        with (ROOT/'main_local_ce.log').open('x') as log:
            child=subprocess.Popen(command,cwd=core.SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            state=dict(status='running',stage=stage,mode='local_ce',manager_pid=os.getpid(),child_pid=child.pid,command=command,
                started_utc=datetime.now(timezone.utc).isoformat(),gpu=0,gpu_uuid=core.UUID,preservation=proof)
            core.dump(ROOT/'status.json',state);core.dump(ROOT/'main_local_ce_launch.json',state);code=child.wait()
        if code:raise RuntimeError(f'Local CE exited{code}; see main_local_ce.log')
        s=core.read(ROOT/'main/local_ce/status.json');assert s['status']=='completed' and s['completed_rounds']==20
        core.dump(ROOT/'status.json',dict(status='reporting',stage='main_comparison',manager_pid=os.getpid()))
        core.compare('main',20);proof=preserve()
        core.dump(ROOT/'completion_review.json',dict(status='passed',preservation=proof,comparison=core.read(ROOT/'main/comparison/comparison.json')))
        core.dump(ROOT/'status.json',dict(status='completed',stage='finished',completed_modes=list(core.MODES),finished_utc=datetime.now(timezone.utc).isoformat(),preservation=proof))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        core.dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise
if __name__=='__main__':main()
