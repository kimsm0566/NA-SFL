"""Sequential smoke(3R) then main(100R) on GPU0 for the methods in inputs/policy.json.
No retry/resume/extra seed. AL-A0 smoke is checked against v2 smoke V2-A0 first."""
from pathlib import Path
import csv
import fcntl
import json
import os
import sys
import traceback
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from early_exit_d.launch import call,preserve,dump
ROOT=Path(__file__).resolve().parents[2]
V2_SMOKE=Path('/workspace/HSFL/src/results/20261128_nasfl_v2_gpu0/smoke/seed42/V2-A0/round_metrics.csv')
SKIP={'actual_wall_clock_time','actual_training_wall_s','actual_evaluation_wall_s','method','misalignment_ratio','server_on_local_accuracy_mean'}

def reproduces(out):
    a=list(csv.DictReader(V2_SMOKE.open()));b=list(csv.DictReader((out/'round_metrics.csv').open()))
    assert len(a)==len(b)
    for x,y in zip(a,b):
        for k in x:
            if k not in SKIP:assert x[k]==y[k],(k,x[k],y[k])
    return True

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicate/retry/resume'
    (ROOT/'tmp').mkdir();(ROOT/'mpl').mkdir();s=ROOT/'source';py=sys.executable;os.environ['HSFL_AUX_ARCH']='MLP128'
    methods=json.loads((ROOT/'inputs/policy.json').read_text())['methods']
    try:
        call('controls',[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'nasfl_align_20261130/tests.py')])
        for group,n in [('smoke',3),('main',100)]:
            for method in methods:
                out=ROOT/group/'seed42'/method
                command=[py,'-u',str(s/'nasfl_align_20261130/train.py'),'--method',method,'--rounds',str(n),'--output',str(out)]
                if group=='smoke':command+=['--smoke']
                call(group+'_'+method,command,True,out)
                if group=='smoke' and method=='AL-A0':dump(ROOT/'smoke_reproduction.json',dict(status='passed' if reproduces(out) else 'failed'))
            dump(ROOT/(group+'_verified.json'),dict(status='passed',rounds_each=n,methods=methods,preserved=preserve()))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),methods=methods,rounds_each=100))
    except BaseException:
        error=traceback.format_exc();(ROOT/'exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise

if __name__=='__main__':main()
