"""One bounded fresh100R after CPU/CUDA/smoke gates. Never auto-retry."""
from pathlib import Path
from datetime import datetime,timezone
import fcntl
import json
import os
import sys
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from early_exit_d.launch import call,preserve,dump
ROOT=Path(__file__).resolve().parents[2]

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicate/retry/resume'
    (ROOT/'tmp').mkdir();(ROOT/'mpl').mkdir();py=sys.executable;s=ROOT/'source'
    os.environ['HSFL_AUX_ARCH']='MLP128'
    try:
        call('controls',[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'training_threshold/test_controls.py'),
            str(s/'early_exit_d/test_controls.py'),str(s/'lightweight_aux/test_controls.py'),'-k','not cuda'])
        call('cuda_evaluation',[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'early_exit_d/test_controls.py'),'-k','cuda'],True)
        # Unchanged core training/optimizer numerical verification is reused by SHA.
        for group,n in [('smoke',3),('main',100)]:
            out=ROOT/group/'seed42/MLP128'
            command=[py,'-u',str(s/'lightweight_aux/run.py'),'--architecture','MLP128','--output',str(out),
                '--rounds',str(n),'--settings',str(ROOT/'inputs/settings.json'),'--system-json',str(ROOT/'inputs/system_MLP128.json')]
            if group=='smoke':command+=['--smoke']
            call(group+'_MLP128',command,True,out)
            call('audit_'+group,[py,'-u',str(s/'training_threshold/audit.py'),str(out),str(n)])
            call('checkpoint_replay_'+group,[py,'-u',str(s/'lightweight_aux/replay_checkpoint.py'),str(out)],True)
            call('report_'+group,[py,'-u',str(s/'training_threshold/report.py'),str(ROOT),group,str(n)])
            dump(ROOT/(group+'_verified.json'),dict(status='passed',rounds=n,preserved=preserve()))
        dump(ROOT/'completion_review.json',dict(status='passed',fresh_rounds=100,original_visits=3000000,
            paired_Test_predictions=1000000,evaluation_thresholds=[.05,.5],baseline_reused=True,
            preserved=preserve(),automatic_followup=False))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),
            training_threshold=.05,evaluation_thresholds=[.05,.5],rounds=100))
    except BaseException:
        error=traceback.format_exc();(ROOT/'exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise

if __name__=='__main__':main()
