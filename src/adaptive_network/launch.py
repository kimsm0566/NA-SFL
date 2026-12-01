"""Locked CUDA0 manager: controls, actual-clock smokes, then fresh7x20R."""
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase25_selective.admission import UUID,admit
from phase25_selective.launch import preserve
from phase1_difficulty.train import dump,sha
ROOT=Path(__file__).resolve().parents[2];SRC=Path('/workspace/HSFL/src')
def read(p):return json.loads(Path(p).read_text())
def call(stage,command,gpu=False):
    proof=preserve();env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=UUID if gpu else '',PYTHONDONTWRITEBYTECODE='1',
        OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'mpl_cache'),PYTHONPATH=str(ROOT/'source'))
    if gpu:os.environ['CUDA_VISIBLE_DEVICES']=UUID;admit(ROOT/'guards'/f'{stage}.json')
    with (ROOT/f'{stage}.log').open('x') as log:
        child=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state=dict(status='running',stage=stage,manager_pid=os.getpid(),child_pid=child.pid,command=command,
            started_utc=datetime.now(timezone.utc).isoformat(),preservation=proof)
        dump(ROOT/'status.json',state);dump(ROOT/f'{stage}_launch.json',state)
        code=child.wait()
    if code:raise RuntimeError(f'{stage} exit{code}; see stage log')
def audit(group,rounds,variants):
    call('audit_'+group+'_'+''.join(variants),[sys.executable,'-u',str(ROOT/'source/adaptive_network/audit.py'),
        '--folder',str(ROOT/group),'--rounds',str(rounds),'--variants',*variants])
def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicate or implicit resume'
    try:
        call('controls',[sys.executable,'-m','pytest','-q','-p','no:cacheprovider',str(ROOT/'source/adaptive_sd/test_controls.py'),str(ROOT/'source/adaptive_network/test_network.py')])
        for group,rounds in [('smoke',3),('main',20)]:
            (ROOT/group).mkdir()
            for variant in 'ABCDEFG':
                command=[sys.executable,'-u',str(ROOT/'source/adaptive_sd/run_exp_main.py'),'train','--output',str(ROOT/group/variant),
                    '--variant',variant,'--seed','42','--rounds',str(rounds),'--settings',str(ROOT/'inputs/settings.json'),'--system-json',str(ROOT/'inputs/system.json')]
                if group=='smoke':command+=['--smoke']
                call(group+'_'+variant,command,True)
                assert read(ROOT/group/variant/'status.json')['status']=='completed'
                audit(group,rounds,[variant])
            audit(group,rounds,list('ABCDEFG'))
            call(group+'_report',[sys.executable,'-u',str(ROOT/'source/adaptive_sd/report.py'),'--folder',str(ROOT/group)])
            result=read(ROOT/group/'comparison/comparison.json')
            for artifact in result['artifacts'].values():
                for item in artifact.values():assert sha(ROOT/group/'comparison'/item['path'])==item['sha256']
            dump(ROOT/(group+'_verified.json'),dict(status='passed',preservation=preserve(),rounds=rounds,variants=list('ABCDEFG')))
        dump(ROOT/'completion_review.json',dict(status='passed',preservation=preserve(),main_runs=7,main_rounds=140,main_jobs=33600,
            original_visits=4200000,checkpoint=False,no_automatic_followup=True,matched_virtual_clock=True))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),main_runs=7,rounds_each=20))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise
if __name__=='__main__':main()
