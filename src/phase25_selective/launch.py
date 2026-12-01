"""Frozen manager: validation, Step1 mixing, then two independent seeds."""
from datetime import datetime,timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase25_selective.admission import UUID,admit
from phase1_difficulty.train import sha,dump

ROOT=Path(__file__).resolve().parents[2];SRC=Path('/workspace/HSFL/src')
def read(p):return json.loads(Path(p).read_text())
def preserve():
    for name,base in [('source_sha256.json',ROOT/'source'),('input_sha256.json',ROOT),('previous_before.json',SRC)]:
        for rel,h in read(ROOT/name).items():assert sha(base/rel)==h,(name,rel)
    spec=importlib.util.spec_from_file_location('phase25_legacy',SRC/'results/20261114_fedoptima_5h_gpu0/launch.py')
    legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
    return dict(source_files=len(read(ROOT/'source_sha256.json')),previous_files=len(read(ROOT/'previous_before.json')),legacy=legacy.preserve())

def call(stage,command,gpu=False):
    proof=preserve();env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=UUID if gpu else '',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MPLCONFIGDIR=str(ROOT/'mpl_cache'),PYTHONPATH=str(ROOT/'source'))
    if gpu:
        os.environ['CUDA_VISIBLE_DEVICES']=UUID
        admit(ROOT/'guards'/f'{stage}.json')
    with (ROOT/f'{stage}.log').open('x') as log:
        child=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state=dict(status='running',stage=stage,manager_pid=os.getpid(),child_pid=child.pid,command=command,
            started_utc=datetime.now(timezone.utc).isoformat(),preservation=proof)
        dump(ROOT/'status.json',state);dump(ROOT/f'{stage}_launch.json',state);code=child.wait()
    if code:raise RuntimeError(f'{stage} failed exit{code}; see its log')

def run(seed,mode,smoke=False):
    group=ROOT/('smoke' if smoke else 'main')/f'seed{seed}';group.mkdir(parents=True,exist_ok=True);out=group/mode
    command=[sys.executable,'-u',str(ROOT/'source/phase25_selective/run_exp_main.py'),'train','--output',str(out),'--seed',str(seed),'--mode',mode]
    if smoke:command+=['--smoke','--rounds','2']
    call(f'{"smoke" if smoke else "main"}_s{seed}_{mode}',command,True)
    result=read(out/'status.json');assert result['status']=='completed' and result['completed_rounds']==(2 if smoke else 20)

def audit(seed,modes,smoke=False):
    group='smoke' if smoke else 'main'
    call(f'audit_{group}_s{seed}',[sys.executable,'-u',str(ROOT/'source/phase25_selective/audit.py'),
        '--folder',str(ROOT/group/f'seed{seed}'),'--seed',str(seed),'--rounds','2' if smoke else '20','--modes',*modes])

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():raise RuntimeError('No duplicate or implicit resume')
    try:
        call('controls',[sys.executable,'-m','pytest','-q','-p','no:cacheprovider',str(ROOT/'source/phase25_selective/test_controls.py')])
        call('cuda_verification',[sys.executable,'-u',str(ROOT/'source/phase25_selective/run_exp_main.py'),'verify','--output',str(ROOT/'verification')],True)
        assert read(ROOT/'verification/verification.json')['status']=='passed'
        for mode in ('mix80','mix50'):run(42,mode,True)
        audit(42,['mix80','mix50'],True)
        dump(ROOT/'smoke_verified.json',dict(status='passed',preservation=preserve()))
        for mode in ('mix80','mix50'):run(42,mode)
        audit(42,['full','random','entropy','mix80','mix50'])
        call('select_step1_winner',[sys.executable,'-u',str(ROOT/'source/phase25_selective/report.py'),'--root',str(ROOT),'--choose'])
        winner=read(ROOT/'step1_selection.json')['winner'];modes=['full','random','entropy',winner]
        for seed in (43,44):
            for mode in modes:run(seed,mode,True)
            audit(seed,modes,True)
            for mode in modes:run(seed,mode)
            audit(seed,modes)
        call('final_report',[sys.executable,'-u',str(ROOT/'source/phase25_selective/report.py'),'--root',str(ROOT)])
        comparison=read(ROOT/'comparison/comparison.json');assert comparison['status']=='completed'
        # Seeds must genuinely vary both data partitions and base/Aux initialization.
        anchors=[ROOT/'main'/f'seed{s}'/'full' for s in (42,43,44)]
        assert len({sha(p/'partition.json') for p in anchors})==3
        assert len({sha(p/'initial_model_hashes.json') for p in anchors})==3
        proof=preserve()
        dump(ROOT/'completion_review.json',dict(status='passed',preservation=proof,all_seeds_differ_in_partition_and_initialization=True,
            main_runs=13,new_training_runs=10,reused_training_runs=3,all_main_rounds=20,figure_files=comparison['main_figure_files'],
            phase3_default_policy=comparison['phase3_default_policy'],step1_winner=winner,checkpoint=False))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),preservation=proof,
            step1_winner=winner,phase3_default_policy=comparison['phase3_default_policy'],main_runs=13))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise

if __name__=='__main__':main()
