from pathlib import Path
import fcntl
import json
import os
import sys
import traceback
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from early_exit_d.launch import call,preserve,dump
from nasfl_v2_20261128.config import METHODS
ROOT=Path(__file__).resolve().parents[2]

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicate/retry/resume'
    (ROOT/'tmp').mkdir();(ROOT/'mpl').mkdir();s=ROOT/'source';py=sys.executable;os.environ['HSFL_AUX_ARCH']='MLP128'
    try:
        call('controls',[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'nasfl_v2_20261128/tests.py'),'-k','not cuda'])
        call('cuda_controls',[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'nasfl_v2_20261128/tests.py'),'-k','cuda'],True)
        for group,n in [('smoke',3),('main',100)]:
            for method in METHODS:
                out=ROOT/group/'seed42'/method
                command=[py,'-u',str(s/'nasfl_v2_20261128/train.py'),'--method',method,'--rounds',str(n),'--output',str(out)]
                if group=='smoke':command+=['--smoke']
                call(group+'_'+method,command,True,out)
                call('audit_'+group+'_'+method,[py,'-u',str(s/'nasfl_v2_20261128/audit.py'),str(out),str(n)])
                call('checkpoint_'+group+'_'+method,[py,'-u',str(s/'nasfl_v2_20261128/replay.py'),str(out)],True)
            call('report_'+group,[py,'-u',str(s/'nasfl_v2_20261128/report.py'),str(ROOT),group])
            dump(ROOT/(group+'_verified.json'),dict(status='passed',rounds_each=n,methods=list(METHODS),preserved=preserve()))
        dump(ROOT/'completion_review.json',dict(status='passed',rounds=600,original_visits=18000000,Test_predictions=6000000,
            primary='Full-Server',preserved=preserve(),automatic_followup=False))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),methods=list(METHODS),rounds_each=100))
    except BaseException:
        error=traceback.format_exc();(ROOT/'exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise

if __name__=='__main__':main()
