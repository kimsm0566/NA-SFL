"""Freeze-checked implementation gates and short smokes; no20R/200R auto-run."""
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
    proof=preserve();env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=UUID if gpu else '',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
        MPLCONFIGDIR=str(ROOT/'mpl_cache'),PYTHONPATH=str(ROOT/'source'))
    if gpu:
        os.environ['CUDA_VISIBLE_DEVICES']=UUID;admit(ROOT/'guards'/f'{stage}.json')
    with (ROOT/f'{stage}.log').open('x') as log:
        child=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state=dict(status='running',stage=stage,manager_pid=os.getpid(),child_pid=child.pid,command=command,
            started_utc=datetime.now(timezone.utc).isoformat(),preservation=proof)
        dump(ROOT/'status.json',state);dump(ROOT/f'{stage}_launch.json',state);code=child.wait()
    if code:raise RuntimeError(f'{stage} failed exit{code}; see log')

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():raise RuntimeError('No duplicate or implicit resume')
    try:
        call('controls',[sys.executable,'-m','pytest','-q','-p','no:cacheprovider',str(ROOT/'source/adaptive_sd/test_controls.py')])
        call('cuda_verification',[sys.executable,'-u',str(ROOT/'source/adaptive_sd/run_exp_main.py'),'verify','--output',str(ROOT/'verification')],True)
        assert read(ROOT/'verification/verification.json')['status']=='passed'
        for name in [*'ABCDEFG','E_budget_stress']:
            command=[sys.executable,'-u',str(ROOT/'source/adaptive_sd/run_exp_main.py'),'train','--output',str(ROOT/'smoke'/name),
                '--variant',name[0],'--seed','42','--smoke','--rounds','3']
            if name=='E_budget_stress':command+=['--settings',str(ROOT/'inputs/stress_entropy_threshold1.json')]
            call('smoke_'+name,command,True)
            assert read(ROOT/'smoke'/name/'status.json')['status']=='completed'
        call('smoke_audit',[sys.executable,'-u',str(ROOT/'source/adaptive_sd/audit.py'),'--folder',str(ROOT/'smoke')])
        call('smoke_report',[sys.executable,'-u',str(ROOT/'source/adaptive_sd/report.py'),'--folder',str(ROOT/'smoke')])
        result=read(ROOT/'smoke/comparison/comparison.json');audit=read(ROOT/'smoke/audit.json')
        for group in result['artifacts'].values():
            for item in group.values():assert sha(ROOT/'smoke/comparison'/item['path'])==item['sha256']
        proof=preserve()
        dump(ROOT/'completion_review.json',dict(status='passed',preservation=proof,cuda_cases=len(read(ROOT/'verification/verification.json')['cases']),
            smoke_runs=8,smoke_rounds_per_run=3,main20_or200rounds_launched=False,
            audit=audit,diagnostic_plot_types=len(result['artifacts']),standard_plot_types=4,
            virtual_full_learning_scenario_tested=False,virtual_executor_cuda_mechanics_tested=True,
            time_balancing_or_tta_efficacy_proven=False,default_network_compute_simulation=False))
        dump(ROOT/'status.json',dict(status='implementation_and_smoke_verified',finished_utc=datetime.now(timezone.utc).isoformat(),preservation=proof,
            main_training_launched=False,convergence_or_tta_improvement_proven=False))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise

if __name__=='__main__':main()
