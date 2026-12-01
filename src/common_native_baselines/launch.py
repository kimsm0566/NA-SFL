"""One GPU1 queue: bounded checks, two smoke runs, then exactly two fresh200R runs."""
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from common import B, GPU, admit, durable_progress, frozen, protected, read, save


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9))).isoformat()


def child(command, output=None):
    admit()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,PYTHONDONTWRITEBYTECODE='1',
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',
             PYTHONUNBUFFERED='1',TMPDIR=str(B/'tmp'),MPLCONFIGDIR=str(B/'mpl'))
    log=B/'verification.log' if output is None else output.parent/(output.name+'.log')
    with log.open('w') as stream:
        process=subprocess.Popen(command,cwd='/workspace/HSFL/src',env=env,stdout=stream,
                                 stderr=subprocess.STDOUT,start_new_session=True)
        save(B/'current_process.json',dict(pid=process.pid,argv=command,started_at_kst=now()))
        highwater=0; heartbeat=time.monotonic()
        while process.poll() is None:
            time.sleep(2)
            count=durable_progress(output) if output else 0
            if count>highwater:
                highwater=count; heartbeat=time.monotonic()
            if time.monotonic()-heartbeat>1800:
                os.killpg(process.pid,signal.SIGTERM)
                try: process.wait(timeout=30)
                except subprocess.TimeoutExpired: os.killpg(process.pid,signal.SIGKILL); process.wait()
                raise RuntimeError('30min without a new durable round; stopped, no retry')
    if process.returncode:
        raise RuntimeError('child exited '+str(process.returncode)+'; see '+str(log))


def audit(output,smoke):
    rows=read(output/'rounds.json'); summary=read(output/'summary.json')
    expected=2 if smoke else 200
    assert summary['status']=='completed' and len(rows)==expected
    assert [x['round'] for x in rows]==list(range(1,expected+1))
    expected_samples=2560 if smoke else 30000
    assert all(x['actual_samples']==expected_samples for x in rows)
    assert sum(x['actual_samples'] for x in rows)==summary['actual_samples']
    system=read(B/'inputs/system.json')
    for rid in range(1,expected+1):
        raw=output/'rounds'/f'{rid:03d}'
        jobs=read(raw/'jobs.json')
        assert read(raw/'system.json')['links']==system['round_links'][str(rid)]
        assert len(jobs)==(20 if smoke else 240)
        assert sum(x['samples'] for x in jobs)==expected_samples
        assert all(0<=x['sd_receive_complete_s']<=x['server_start_s']<=x['server_end_s']<x['client_complete_s'] for x in jobs)
    for name in ('accuracy_vs_round','accuracy_vs_time','representative_round_timeline','maximum_queue_snapshot'):
        assert all((output/'standard_plots'/(name+ext)).exists() for ext in ('.png','.pdf'))
    frozen(); protected()
    save(output/'completion_audit.json',dict(status='passed',rounds=expected,
        common_trace_and_sample_visits=True,source_and_protected_files_unchanged=True,
        virtual_clock_separate_from_actual=True))
    return summary


def common_inputs(first,second,rounds):
    assert read(first/'partition.json')==read(second/'partition.json')==read(B/'inputs/partition.json')
    assert read(first/'initial_model_hashes.json')==read(second/'initial_model_hashes.json')
    for rid in range(1,rounds+1):
        def signatures(path):
            return {(x['client_id'],x['local_batch_index']):
                    (x['sample_ids'],x['labels'],x['input_sha256'])
                    for x in read(path/'rounds'/f'{rid:03d}'/'jobs.json')}
        assert signatures(first)==signatures(second)


def compare_plots(outputs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    target=B/'comparison_plots'; target.mkdir()
    for xkey,name,label in (('round','accuracy_vs_round','Round'),
                           ('elapsed_wall_s','accuracy_vs_time','Cumulative virtual training + aggregation time (s)')):
        fig,ax=plt.subplots(figsize=(8,4.8))
        for method,out in outputs.items():
            rows=read(out/'rounds.json')
            ax.plot([x[xkey] for x in rows],[x['test_accuracy'] for x in rows],label=method)
        ax.set(xlabel=label,ylabel='Test accuracy (%)',title='CIFAR10 Dirichlet alpha0.1 | common10x3000 | GPU1')
        ax.legend(); ax.grid(alpha=.25);fig.tight_layout()
        for ext in ('png','pdf'):fig.savefig(target/(name+'.'+ext),dpi=180)
        plt.close(fig)


def main():
    frozen(); protected()
    if (B/'manager_process.json').exists(): raise RuntimeError('manager already launched; no duplicate')
    save(B/'manager_process.json',dict(pid=os.getpid(),started_at_kst=now(),automatic_retry=False))
    state=dict(status='running',stage='numerical_verification',manager_pid=os.getpid(),started_at_kst=now(),
               planned_methods=['MergeSFL','HSFL'],planned_main_rounds=400,completed_main=[])
    save(B/'status.json',state)
    runner=Path(__file__).parent
    try:
        reused = read(B/'reuse_preparation.json') if (B/'reuse_preparation.json').exists() else None
        if reused:
            assert reused['verified_plot_only_learning_equivalence']
            assert read(B/'verification/numerical_checks.json')['status']=='passed'
        else:
            child([sys.executable,'-u',str(runner/'verify.py')])
        outputs={}
        for method in ('MergeSFL','HSFL'):
            state['stage']='smoke_'+method;save(B/'status.json',state)
            out=B/'smoke'/method
            if out.exists():
                assert reused and method=='MergeSFL'
                assert read(out/'summary.json')['status']=='completed'
                from run import plot
                rows=read(out/'rounds.json')
                jobs=[x for row in rows for x in read(out/'rounds'/f"{row['round']:03d}"/'jobs.json')]
                plot(out,rows,jobs,method,'completed SMOKE; reused after report-only repair')
            else:
                child([sys.executable,'-u',str(runner/'run.py'),'--method',method,'--output',str(out),'--smoke'],out)
            audit(out,True);outputs[method]=out
        common_inputs(outputs['MergeSFL'],outputs['HSFL'],2)
        # Compare common input identity with the still-running GPU0 scenario, read-only.
        reference=Path('/workspace/HSFL/src/results/20261120_max_sd_r100/main/seed42/D0/rounds/01/jobs.json')
        native={(x['client_id'],x['local_batch_index']):x for x in read(reference)}
        for method,out in outputs.items():
            for x in read(out/'rounds/001/jobs.json'):
                y=native[x['client_id'],x['local_batch_index']]
                assert x['sample_ids']==y['sample_ids'] and x['labels']==y['labels'] and x['input_sha256']==y['input_sha256']
        save(B/'smoke_gate.json',dict(status='passed',both_methods=True,numerical_verification=True,
             same_partition_initial_model_and_augmented_batches=True,GPU0_R1_inputs_exact=True,
             total_smoke_rounds=4,total_smoke_visits=10240))
        outputs={}
        for method in ('MergeSFL','HSFL'):
            state['stage']='main_'+method;save(B/'status.json',state)
            out=B/'main'/method
            child([sys.executable,'-u',str(runner/'run.py'),'--method',method,'--output',str(out)],out)
            summary=audit(out,False);outputs[method]=out
            state['completed_main'].append(dict(method=method,summary=summary));save(B/'status.json',state)
        common_inputs(outputs['MergeSFL'],outputs['HSFL'],200)
        compare_plots(outputs)
        frozen();protected()
        state.update(status='completed',stage='finished',finished_at_kst=now(),
                     common_inputs_exact_all200R=True,additional_training_scheduled=False)
        save(B/'completion_review.json',dict(status='passed',common_inputs_all200R=True,
             source_and_protected_files_unchanged=True,methods=state['completed_main']))
    except BaseException:
        state.update(status='failed',error=traceback.format_exc(),failed_at_kst=now(),automatic_retry=False)
        (B/'manager_exception.log').write_text(state['error'])
        traceback.print_exc()
    finally:
        save(B/'status.json',state)


if __name__=='__main__': main()
