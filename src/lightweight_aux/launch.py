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
    lock=(ROOT/'lightweight_manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'status.json').exists(),'No duplicate or implicit resume'
    (ROOT/'tmp').mkdir();(ROOT/'mpl').mkdir();py=sys.executable;s=ROOT/'source'
    try:
        call('controls',[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'lightweight_aux/test_controls.py'),
            str(s/'early_exit_d/test_controls.py'),str(s/'adaptive_network/test_network.py'),'-k','not cuda'])
        for m in ['MLP128','Linear']:
            os.environ['HSFL_AUX_ARCH']=m
            call('cuda_detach_'+m,[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'lightweight_aux/test_controls.py'),'-k','cuda'],True)
            call('cuda_eval_'+m,[py,'-m','pytest','-q','-p','no:cacheprovider',str(s/'early_exit_d/test_controls.py'),'-k','cuda'],True)
            call('cuda_learning_'+m,[py,'-u',str(s/'adaptive_sd/run_exp_main.py'),'verify','--output',str(ROOT/('verification_'+m))],True)
        for group,n in [('smoke',3),('main',100)]:
            for m in ['MLP128','Linear']:
                os.environ['HSFL_AUX_ARCH']=m
                output=ROOT/group/'seed42'/m
                command=[py,'-u',str(s/'lightweight_aux/run.py'),'--architecture',m,'--output',str(output),
                    '--rounds',str(n),'--settings',str(ROOT/'inputs/settings.json'),
                    '--system-json',str(ROOT/'inputs'/f'system_{m}.json')]
                if group=='smoke':command+=['--smoke']
                call(group+'_'+m,command,True,output)
                call('audit_'+group+'_'+m,[py,'-u',str(s/'lightweight_aux/audit.py'),str(output),str(n),m])
                call('paired_report_'+group+'_'+m,[py,'-u',str(s/'aux_server_diagnostic/report.py'),str(output),str(n)])
                call('checkpoint_replay_'+group+'_'+m,[py,'-u',str(s/'lightweight_aux/replay_checkpoint.py'),str(output)],True)
            call('report_'+group,[py,'-u',str(s/'lightweight_aux/report.py'),str(ROOT/group),str(n)])
            dump(ROOT/(group+'_verified.json'),dict(status='passed',rounds=n,preserved=preserve()))
        dump(ROOT/'completion_review.json',dict(status='passed',fresh_rounds=200,original_visits=6000000,
            paired_Test_predictions=2000000,residual_reused=True,preserved=preserve(),automatic_followup=False))
        dump(ROOT/'status.json',dict(status='completed',finished_utc=datetime.now(timezone.utc).isoformat(),methods=['MLP128','Linear'],rounds_each=100))
    except BaseException:
        error=traceback.format_exc();(ROOT/'exception.log').write_text(error)
        dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise


if __name__=='__main__':main()
