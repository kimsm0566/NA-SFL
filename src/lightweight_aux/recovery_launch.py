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
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicate/resume'
    (ROOT/'tmp').mkdir();(ROOT/'mpl').mkdir();py=sys.executable;s=ROOT/'source'
    try:
        assert json.loads((ROOT/'reused_verification.json').read_text())['status']=='passed'
        call('report_smoke',[py,'-u',str(s/'lightweight_aux/report.py'),str(ROOT/'smoke'),'3'])
        dump(ROOT/'smoke_verified.json',dict(status='passed',reused_rounds=6,learning_repeated=False,preserved=preserve()))
        for m in ['MLP128','Linear']:
            os.environ['HSFL_AUX_ARCH']=m;output=ROOT/'main/seed42'/m
            command=[py,'-u',str(s/'lightweight_aux/run.py'),'--architecture',m,'--output',str(output),
                '--rounds','100','--settings',str(ROOT/'inputs/settings.json'),'--system-json',str(ROOT/'inputs'/f'system_{m}.json')]
            call('main_'+m,command,True,output)
            call('audit_main_'+m,[py,'-u',str(s/'lightweight_aux/audit.py'),str(output),'100',m])
            call('paired_report_main_'+m,[py,'-u',str(s/'aux_server_diagnostic/report.py'),str(output),'100'])
            call('checkpoint_replay_main_'+m,[py,'-u',str(s/'lightweight_aux/replay_checkpoint.py'),str(output)],True)
        call('report_main',[py,'-u',str(s/'lightweight_aux/report.py'),str(ROOT/'main'),'100'])
        dump(ROOT/'completion_review.json',dict(status='passed',fresh_rounds=200,original_visits=6000000,
            paired_Test_predictions=2000000,residual_reused=True,smoke_reused=True,preserved=preserve(),automatic_followup=False))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),methods=['MLP128','Linear'],rounds_each=100))
    except BaseException:
        error=traceback.format_exc();(ROOT/'exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise


if __name__=='__main__':main()
