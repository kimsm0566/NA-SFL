"""Reuse all completed CUDA runs; fix only CPU CSV precision auditing."""
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT=Path(__file__).resolve().parent;SRC=Path('/workspace/HSFL/src')
sys.path.insert(0,str(ROOT/'source'))
from phase25_selective.launch import preserve as base_preserve
from phase1_difficulty.train import dump,sha
def read(p):return json.loads(Path(p).read_text())
def preserve():
    proof=base_preserve()
    for rel,h in read(ROOT/'original_before.json').items():assert sha(SRC/rel)==h,rel
    proof['original_failed_bundle_files']=len(read(ROOT/'original_before.json'))
    return proof
def call(stage,script,*args):
    proof=preserve();env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'mpl_cache'),PYTHONPATH=str(ROOT/'source'))
    with (ROOT/f'{stage}.log').open('x') as log:
        child=subprocess.Popen([sys.executable,'-u',str(ROOT/'source/adaptive_sd'/script),*args],cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT)
        dump(ROOT/'status.json',dict(status='running',stage=stage,manager_pid=os.getpid(),child_pid=child.pid,preservation=proof));code=child.wait()
    if code:raise RuntimeError(stage+' failed; see log')

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():raise RuntimeError('fresh recovery only')
    try:
        if (ROOT/'smoke/audit.json').exists():
            assert read(ROOT/'smoke/audit.json')['status']=='passed'
        else:call('smoke_audit','audit.py','--folder',str(ROOT/'smoke'))
        call('smoke_report','report.py','--folder',str(ROOT/'smoke'))
        audit=read(ROOT/'smoke/audit.json');result=read(ROOT/'smoke/comparison/comparison.json')
        figures=audit['standard_figure_files']
        for group in result['artifacts'].values():
            for item in group.values():assert sha(ROOT/'smoke/comparison'/item['path'])==item['sha256'];figures+=1
        proof=preserve();gate=read(ROOT/'verification/verification.json')
        dump(ROOT/'completion_review.json',dict(status='passed',preservation=proof,cuda_cases=len(gate['cases']),smoke_runs=8,
            smoke_rounds_per_run=3,smoke_jobs=480,smoke_original_visits=61440,
            audit=audit,diagnostic_plot_types=len(result['artifacts']),figure_files=figures,
            original_training_unchanged=True,csv_round_trip_precision_and_json_bool_conversion_only=True,new_gpu_training_or_evaluation=False,
            main20_or200rounds_launched=False,default_network_compute_simulation=False,
            virtual_full_learning_scenario_tested=False,virtual_executor_cuda_mechanics_tested=True,
            time_balancing_or_tta_efficacy_proven=False))
        dump(ROOT/'status.json',dict(status='implementation_and_smoke_verified',finished_utc=datetime.now(timezone.utc).isoformat(),
            preservation=proof,main_training_launched=False,new_gpu_training_or_evaluation=False,convergence_or_tta_improvement_proven=False))
    except BaseException:
        error=traceback.format_exc();(ROOT/'exception.log').write_text(error);dump(ROOT/'status.json',dict(status='failed',error=error));raise

if __name__=='__main__':main()
