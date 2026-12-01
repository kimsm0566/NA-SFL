"""Fresh12run CUDA0 pipeline: controls, exact D0 gates, each-seed smokes,20R."""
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
ROOT=Path(__file__).resolve().parents[2];SRC=Path('/workspace/HSFL/src');OLD=SRC/'results/20261118_adaptive_sd_network'
def read(p):return json.loads(Path(p).read_text())
def call(stage,command,gpu=False):
    proof=preserve();env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=UUID if gpu else '',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
        MPLCONFIGDIR=str(ROOT/'mpl_cache'),PYTHONPATH=str(ROOT/'source'))
    if gpu:os.environ['CUDA_VISIBLE_DEVICES']=UUID;admit(ROOT/'guards'/f'{stage}.json')
    with (ROOT/f'{stage}.log').open('x') as log:
        child=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state=dict(status='running',stage=stage,manager_pid=os.getpid(),child_pid=child.pid,command=command,started_utc=datetime.now(timezone.utc).isoformat(),preservation=proof)
        dump(ROOT/'status.json',state);dump(ROOT/f'{stage}_launch.json',state);code=child.wait()
    if code:raise RuntimeError(f'{stage} exit{code}; see stage log')
def audit(group,seed,rounds,policies):
    call(f'audit_{group}_s{seed}_'+''.join(policies),[sys.executable,'-u',str(ROOT/'source/phase_d/audit.py'),
        '--folder',str(ROOT/group/f'seed{seed}'),'--rounds',str(rounds),'--variants',*policies])
def equivalence(group):
    call('d0_equivalence_'+group,[sys.executable,'-u',str(ROOT/'source/phase_d/equivalence.py'),
        '--new',str(ROOT/group/'seed42/D0'),'--old',str(OLD/group/'D'),'--output',str(ROOT/f'd0_{group}_equivalence.json')])
def report(group,seed=None):
    folder=ROOT/group/(f'seed{seed}' if seed else '')
    cmd=[sys.executable,'-u',str(ROOT/'source/phase_d/report.py'),'--folder',str(folder)]
    if seed is None:cmd+=['--final']
    call('report_'+group+(f'_s{seed}' if seed else '_all'),cmd)
    for group_ in read(folder/'comparison/comparison.json')['artifacts'].values():
        for item in group_.values():assert sha(folder/'comparison'/item['path'])==item['sha256']
def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicates or implicit resume'
    try:
        call('controls',[sys.executable,'-m','pytest','-q','-p','no:cacheprovider',str(ROOT/'source/phase_d/test_controls.py'),
            str(ROOT/'source/adaptive_sd/test_controls.py'),str(ROOT/'source/adaptive_network/test_network.py')])
        call('d0_cuda',[sys.executable,'-u',str(ROOT/'source/phase_d/run.py'),'verify','--output',str(ROOT/'verification_d0')],True)
        call('gradient_cuda',[sys.executable,'-u',str(ROOT/'source/adaptive_sd/run_exp_main.py'),'verify','--output',str(ROOT/'verification_gradient')],True)
        for seed in (42,43,44):
            for group,rounds in [('smoke',3),('main',20)]:
                folder=ROOT/group/f'seed{seed}';folder.mkdir(parents=True)
                for k in ('D0','D1','D2','D3'):
                    cmd=[sys.executable,'-u',str(ROOT/'source/phase_d/run.py'),'train','--output',str(folder/k),'--variant',k,'--seed',str(seed),
                        '--rounds',str(rounds),'--settings',str(ROOT/'inputs/settings.json'),'--system-json',str(ROOT/'inputs/system.json')]
                    if group=='smoke':cmd+=['--smoke']
                    call(f'{group}_s{seed}_{k}',cmd,True)
                    audit(group,seed,rounds,[k])
                    if seed==42 and k=='D0':equivalence(group)
                audit(group,seed,rounds,['D0','D1','D2','D3']);report(group,seed)
                dump(ROOT/f'{group}_seed{seed}_verified.json',dict(status='passed',preservation=preserve(),rounds=rounds))
            # Separate data/model seeds must really differ; policies within each seed audited identical.
            if seed!=42:
                for name in ('partition.json','initial_model_hashes.json'):assert sha(ROOT/'main/seed42/D0'/name)!=sha(ROOT/'main'/f'seed{seed}/D0'/name)
        report('main')
        dump(ROOT/'completion_review.json',dict(status='passed',preservation=preserve(),main_runs=12,rounds=240,jobs=57600,original_visits=7200000,
            d0_original_exact=read(ROOT/'d0_main_equivalence.json'),checkpoint=False,automatic_followup=False))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),seeds=[42,43,44],policies=['D0','D1','D2','D3'],rounds_each=20))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise
if __name__=='__main__':main()
