"""GPU0: controls/CUDA, five smokes, then five independent100R runs."""
from pathlib import Path
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from phase25_selective.admission import UUID,admit

ROOT=Path(__file__).resolve().parents[2]
SRC=Path('/workspace/HSFL/src')
FRESH=('B0','B1','B2','CAP15','CAP10')
ALL=('B0','B1','B2','MAX','CAP15','CAP10')
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def preserve():
    for name,base in [('source_sha256.json',ROOT/'source'),('input_sha256.json',ROOT)]:
        for rel,h in read(ROOT/name).items():assert sha(base/rel)==h,(name,rel)
    for p,h in read(ROOT/'protected_sha256.json').items():assert sha(Path(p))==h,p
    return dict(source_files=len(read(ROOT/'source_sha256.json')),protected_files=len(read(ROOT/'protected_sha256.json')))

def call(stage,command,gpu=False):
    proof=preserve();env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=UUID if gpu else '',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
        MPLCONFIGDIR=str(ROOT/'mpl'),TMPDIR=str(ROOT/'tmp'),PYTHONPATH=str(ROOT/'source'))
    if gpu:os.environ['CUDA_VISIBLE_DEVICES']=UUID;admit(ROOT/'guards'/f'{stage}.json')
    with (ROOT/(stage+'.log')).open('x') as log:
        p=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        state=dict(status='running',stage=stage,manager_pid=os.getpid(),child_pid=p.pid,command=command,started_utc=datetime.now(timezone.utc).isoformat(),preservation=proof)
        dump(ROOT/'status.json',state);dump(ROOT/(stage+'_launch.json'),state)
        # Check durable completed rows rather than transient status pulses.
        highwater=0;progress=time.monotonic()
        output=Path(command[command.index('--output')+1]) if '--output' in command else None
        while p.poll() is None:
            if output is not None and (output/'rounds.json').exists():
                try:n=len(read(output/'rounds.json'))
                except (json.JSONDecodeError,OSError):n=highwater
                if n>highwater:highwater=n;progress=time.monotonic()
                if time.monotonic()-progress>1800:
                    p.terminate();p.wait(timeout=30);raise RuntimeError('30min without durable round progress: '+stage)
            time.sleep(3)
        if p.returncode:raise RuntimeError(f'{stage} exit{p.returncode}; see log')

def audit(group,n,methods):
    call('audit_'+group+'_'+'_'.join(methods),[sys.executable,'-u',str(ROOT/'source/budget_mitigation/audit.py'),'--folder',str(ROOT/group/'seed42'),'--rounds',str(n),'--variants',*methods])
def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicate or implicit resume'
    (ROOT/'tmp').mkdir();(ROOT/'mpl').mkdir()
    try:
        call('controls',[sys.executable,'-m','pytest','-q','-p','no:cacheprovider',str(ROOT/'source/budget_mitigation/test_controls.py'),str(ROOT/'source/max_sd/test_controls.py'),str(ROOT/'source/phase_d/test_controls.py'),str(ROOT/'source/adaptive_sd/test_controls.py'),str(ROOT/'source/adaptive_network/test_network.py')])
        call('cuda_numerics',[sys.executable,'-u',str(ROOT/'source/adaptive_sd/run_exp_main.py'),'verify','--output',str(ROOT/'verification')],True)
        # Replaying the reused MAX verifies wrapper equivalence on actual100R.
        audit('main',100,['MAX']);audit('smoke',3,['MAX'])
        for group,n in [('smoke',3),('main',100)]:
            for method in FRESH:
                output=ROOT/group/'seed42'/method
                cmd=[sys.executable,'-u',str(ROOT/'source/budget_mitigation/run.py'),'--output',str(output),'--variant',method,'--seed','42','--rounds',str(n),
                    '--settings',str(ROOT/'inputs/settings.json'),'--system-json',str(ROOT/'inputs/system.json')]
                if group=='smoke':cmd+=['--smoke']
                call(group+'_'+method,cmd,True)
                audit(group,n,[method])
            audit(group,n,list(ALL))
            call(group+'_report',[sys.executable,'-u',str(ROOT/'source/budget_mitigation/report.py'),'--folder',str(ROOT/group/'seed42')])
            report=read(ROOT/group/'seed42/comparison/report.json')
            for name,h in report['artifacts'].items():assert sha(ROOT/group/'seed42/comparison/plots'/name)==h
            dump(ROOT/(group+'_verified.json'),dict(status='passed',rounds=n,preservation=preserve()))
        dump(ROOT/'completion_review.json',dict(status='passed',fresh_runs=5,reused_runs=1,fresh_rounds=500,reused_rounds=100,
            fresh_jobs=120000,original_visits=15000000,preservation=preserve(),E2_executed=False,E3_implemented=False,automatic_followup=False))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),seed=42,rounds_each=100,fresh_methods=list(FRESH),reused=['MAX']))
    except BaseException:
        error=traceback.format_exc();(ROOT/'exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise
if __name__=='__main__':main()
