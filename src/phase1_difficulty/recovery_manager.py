"""Recovered Phase1 manager: preserve failed input, full-round gate, fresh20R."""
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
SRC=Path('/workspace/HSFL/src')
spec=importlib.util.spec_from_file_location('phase1_core_manager',ROOT/'source/phase1_difficulty/launch.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)

def preserve():
    counts=core.preserve()
    for rel,info in core.read(ROOT/'original_before.json').items():
        p=ROOT.parent/rel
        assert p.stat().st_size==info['bytes'] and core.sha(p)==info['sha256'],rel
    counts['original_failed_and_smoke_files']=len(core.read(ROOT/'original_before.json'))
    return counts

def full_smoke():
    preserve();core.guard()
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=core.UUID,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'mpl_cache'))
    with (ROOT/'smoke_full.log').open('x') as log:
        child=subprocess.Popen([sys.executable,'-u',str(ROOT/'run_full_smoke.py')],cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        core.dump(ROOT/'status.json',dict(status='running',stage='smoke_full',manager_pid=os.getpid(),child_pid=child.pid,started_utc=datetime.now(timezone.utc).isoformat()))
        code=child.wait()
    assert code==0,'full smoke failed; see smoke_full.log'
    summary=core.read(ROOT/'smoke_full/status.json')
    assert summary['status']=='completed' and summary['completed_rounds']==1 and summary['jobs']==240 and summary['total_samples']==30000
    assert (ROOT/'smoke_full/native.log').read_text().count('live_async server_step=')>=4
    original=core.read(ROOT.parent/'verification/verification.json');assert original['status']=='passed'
    core.dump(ROOT/'verification_reused.json',dict(original_cuda=original,reason='only periodic logger connection changed; full round verifies 50/100/150/200 branch',source_delta=core.read(ROOT/'source_delta.json'),preservation=preserve()))

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():raise RuntimeError('no duplicate or implicit resume')
    try:
        full_smoke();core.run('main')
        preservation=preserve();summary=core.read(ROOT/'main/summary.json')
        core.dump(ROOT/'completion_review.json',dict(status='passed',main=summary,preservation=preservation))
        core.dump(ROOT/'status.json',dict(status='completed',stage='finished',summary=summary,preservation=preservation,finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        core.dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise
if __name__=='__main__':main()
