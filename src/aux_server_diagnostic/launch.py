"""One authorized fresh A2 100R, bounded checks first; never resume/retry."""
from pathlib import Path
import sys
import fcntl
import json
import os
import traceback
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from early_exit_d.launch import call,preserve,dump

ROOT=Path(__file__).resolve().parents[2]


def main():
    lock=(ROOT/'diagnostic_manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicate or implicit resume'
    (ROOT/'tmp').mkdir();(ROOT/'mpl').mkdir()
    py=sys.executable;s=ROOT/'source'
    try:
        call('controls',[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'aux_server_diagnostic/test_controls.py'),
            str(s/'early_exit_d/test_controls.py'),'-k','not cuda'])
        call('cuda_evaluation',[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'early_exit_d/test_controls.py'),'-k','cuda'],True)
        # Core learning files are byte-identical to the verified original A2.
        for group,n in [('smoke',3),('main',100)]:
            output=ROOT/group/'seed42/A2'
            command=[py,'-u',str(s/'early_exit_d/run.py'),'--output',str(output),'--variant','A2',
                '--rounds',str(n),'--seed','42','--settings',str(ROOT/'inputs/settings.json'),
                '--system-json',str(ROOT/'inputs/system.json')]
            if group=='smoke':command+=['--smoke']
            call(group+'_A2',command,True,output)
            call('audit_'+group,[py,'-u',str(s/'aux_server_diagnostic/audit.py'),str(output),str(n)])
            call('report_'+group,[py,'-u',str(s/'aux_server_diagnostic/report.py'),str(output),str(n)])
            dump(ROOT/(group+'_verified.json'),dict(status='passed',rounds=n,preserved=preserve()))
        dump(ROOT/'completion_review.json',dict(status='passed',fresh_rounds=100,paired_test_predictions=1000000,
            original_A2_replay=True,preserved=preserve(),automatic_followup=False))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),method='A2',rounds=100))
    except BaseException:
        error=traceback.format_exc();(ROOT/'diagnostic_exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise


if __name__=='__main__':main()
