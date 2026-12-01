"""Run only Mix50 seeds43/44, audit against old peers, regenerate all15."""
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
MODES=('full','random','entropy','mix80','mix50')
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

def run(seed,smoke):
    group=ROOT/('smoke' if smoke else 'main')/f'seed{seed}';output=group/'mix50'
    command=[sys.executable,'-u',str(ROOT/'source/phase25_selective/run_exp_main.py'),'train','--mode','mix50','--seed',str(seed),'--output',str(output)]
    if smoke:command+=['--smoke','--rounds','2']
    call(f'{"smoke" if smoke else "main"}_s{seed}_mix50',command,True)
    state=read(output/'status.json');assert state['status']=='completed' and state['completed_rounds']==(2 if smoke else 20)

def audit(seed,smoke):
    group='smoke' if smoke else 'main'
    call(f'audit_{group}_s{seed}',[sys.executable,'-u',str(ROOT/'source/phase25_selective/audit.py'),
        '--folder',str(ROOT/group/f'seed{seed}'),'--seed',str(seed),'--rounds','2' if smoke else '20','--modes',*MODES])

def finish_check():
    comparison=read(ROOT/'comparison/comparison.json');assert comparison['status']=='completed'
    assert comparison['main_experiments']==15 and all(r['n_seeds']==3 for r in comparison['policy_summary'])
    figures=0
    for group in comparison['artifacts'].values():
        for item in group.values():assert sha(ROOT/'comparison'/item['path'])==item['sha256'];figures+=1
    for seed in (42,43,44):
        assert read(ROOT/'main'/f'seed{seed}'/'audit.json')['status']=='passed'
        for mode in MODES:
            folder=ROOT/'main'/f'seed{seed}'/mode;state=read(folder/'status.json')
            assert state['status']=='completed' and state['completed_rounds']==20
            for group in read(folder/'standard_plots/four_plot_manifest.json')['artifacts'].values():
                for item in group.values():assert sha(folder/item['path'])==item['sha256'];figures+=1
    for rel,h in read(ROOT/'comparison/raw_results_sha256.json').items():assert sha(ROOT/rel)==h,rel
    assert figures==comparison['main_figure_files']==138
    return dict(status='passed',main_runs=15,new_runs=2,reused_runs=13,all_rounds=20,figure_files=figures,
        preservation=preserve(),phase3_default_policy=comparison['phase3_default_policy'],no_additional_followup_training=True)

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():raise RuntimeError('No duplicate or implicit resume')
    try:
        gate=read(ROOT/'verification/verification.json');assert gate['status']=='passed'
        assert any(c['mode']=='mix50' and c['batch_size']==56 for c in gate['partial_unscaled_checks'])
        dump(ROOT/'reused_cuda_verification.json',dict(status='passed',reason='identical99 training dependencies; prior Mix50 numerical gate B128/B56 reused',preservation=preserve()))
        for seed in (43,44):run(seed,True);audit(seed,True)
        dump(ROOT/'smoke_verified.json',dict(status='passed',seeds=[43,44],all_five_modes_comparable=True,preservation=preserve()))
        for seed in (43,44):run(seed,False);audit(seed,False)
        call('extended_report',[sys.executable,'-u',str(ROOT/'source/phase25_mix50_extension/report.py'),'--root',str(ROOT)])
        proof=finish_check();dump(ROOT/'completion_review.json',proof)
        call('publish_report',[sys.executable,'-u',str(ROOT/'source/phase25_mix50_extension/publish.py')])
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),main_runs=15,new_runs=2,
            phase3_default_policy=proof['phase3_default_policy'],preservation=preserve()))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise

if __name__=='__main__':main()
