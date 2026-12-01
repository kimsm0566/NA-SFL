"""Bounded three-smoke then three-fresh100R manager. No retries/resume."""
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
ROOT=Path(__file__).resolve().parents[2]
SRC=Path('/workspace/HSFL/src')
UUID='GPU-7d535c37-129f-638e-71e0-06eeae4751f5'


def dump(p,x):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');t.replace(p)
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def preserve():
    for name,base in [('source_sha256.json',ROOT/'source'),('input_sha256.json',ROOT)]:
        for rel,h in read(ROOT/name).items():assert sha(base/rel)==h,(name,rel)
    for rel,h in read(ROOT/'protected_sha256.json').items():assert sha(Path(rel))==h,rel
    return True


def call(stage,command,gpu=False,output=None):
    preserve()
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=UUID if gpu else '',PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=str(ROOT/'source'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
        MPLCONFIGDIR=str(ROOT/'mpl'),TMPDIR=str(ROOT/'tmp'))
    if gpu:
        subprocess.run([sys.executable,'-c',
            'from phase25_selective.admission import admit; admit('+repr(str(ROOT/(stage+'_admission.json')))+')'],
            cwd=SRC,env=env,check=True,stdout=subprocess.DEVNULL)
    with (ROOT/(stage+'.log')).open('x') as log:
        p=subprocess.Popen(command,cwd=SRC,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        dump(ROOT/'status.json',dict(status='running',stage=stage,manager_pid=os.getpid(),child_pid=p.pid,
             started_utc=datetime.now(timezone.utc).isoformat(),output=str(output) if output else None))
        highwater=0;progress=time.monotonic()
        while p.poll() is None:
            if output and (output/'rounds.json').exists():
                try:n=len(read(output/'rounds.json'))
                except (OSError,json.JSONDecodeError):n=highwater
                if n>highwater:highwater=n;progress=time.monotonic()
                if time.monotonic()-progress>1800:
                    p.terminate();p.wait(timeout=30);raise RuntimeError('30min without durable round progress')
            time.sleep(3)
        if p.returncode:raise RuntimeError(f'{stage} exit{p.returncode}; see log')
    preserve()


def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicate or implicit resume'
    (ROOT/'tmp').mkdir();(ROOT/'mpl').mkdir()
    py=sys.executable;source=ROOT/'source'
    try:
        call('controls',[py,'-m','pytest','-q','-p','no:cacheprovider',str(source/'early_exit_d/test_controls.py'),
             str(source/'max_sd/test_controls.py'),str(source/'adaptive_network/test_network.py'),'-k','not cuda'])
        call('cuda_evaluation',[py,'-m','pytest','-q','-p','no:cacheprovider',str(source/'early_exit_d/test_controls.py'),'-k','cuda'],True)
        call('cuda_learning',[py,'-u',str(source/'adaptive_sd/run_exp_main.py'),'verify','--output',str(ROOT/'verification')],True)
        for group,n in [('smoke',3),('main',100)]:
            for method in ['A0','A1','A2']:
                output=ROOT/group/'seed42'/method
                command=[py,'-u',str(source/'early_exit_d/run.py'),'--output',str(output),
                    '--variant',method,'--rounds',str(n),'--seed','42','--settings',str(ROOT/'inputs/settings.json'),
                    '--system-json',str(ROOT/'inputs/system.json')]
                if group=='smoke':command+=['--smoke']
                call(group+'_'+method,command,True,output)
                call('audit_'+group+'_'+method,[py,'-u',str(source/'early_exit_d/audit.py'),str(output),str(n)])
            call('report_'+group,[py,'-u',str(source/'early_exit_d/report.py'),str(ROOT/group)])
            dump(ROOT/(group+'_verified.json'),dict(status='passed',rounds=n,source_preserved=preserve()))
        dump(ROOT/'completion_review.json',dict(status='passed',fresh_rounds=300,original_visits=9000000,
            server_jobs=72000,primary='Early-Exit',extra_training=False,protected_preserved=preserve()))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),rounds_each=100,methods=['A0','A1','A2']))
    except BaseException:
        error=traceback.format_exc();(ROOT/'exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise


if __name__=='__main__':main()
