"""Exactly two fresh200R experiments, after numerical and smoke gates."""
import os
import sys
import traceback
from pathlib import Path
from common import B,frozen,protected,read,save,sha
from launch import child,now,compare_plots


def audit(output,smoke):
    rows=read(output/'rounds.json');summary=read(output/'summary.json')
    expected=2 if smoke else 200
    assert summary['status']=='completed' and len(rows)==expected
    method=summary['method'];system=read(B/'inputs/system.json')
    predicted=read(B/'verification'/(method+'_control200.json'))
    profiles=read(output/'operation_profiles.json')
    partition=read(B/'inputs/partition.json')['ids']
    for rid,row in enumerate(rows,1):
        assert row['round']==rid and row['adaptation_enabled']
        raw=output/'rounds'/f'{rid:03d}';plan=read(raw/'plan.json');jobs=read(raw/'jobs.json')
        for key in ('selected_clients','batch_sizes','cuts','server_shares_flops_s','decision'):
            assert plan[key]==predicted[rid-1][key],(rid,key)
        assert read(raw/'system.json')['links']==system['round_links'][str(rid)]
        for x in jobs:
            cid=x['client_id'];m=profiles[str(x['cut'])]
            assert len(x['sample_ids'])==len(x['labels'])==x['samples']
            assert set(x['sample_ids'])<=set(partition[cid])
            assert x['activation_bytes']==x['gradient_bytes']==x['samples']*m['activation_bytes']
            assert x['sd_payload_bytes']==(0 if x['full_local'] else x['samples']*(m['activation_bytes']+8))
            if x['full_local']:
                assert x['client_complete_s']>x['client_compute_start_s'] and 'server_start_s' not in x
            else:assert 0<=x['sd_receive_complete_s']<=x['server_start_s']<=x['server_end_s']<x['client_complete_s']
        assert row['actual_samples']==sum(x['samples'] for x in jobs)
        if method=='HSFL':
            assert sum(row['server_shares_flops_s'].values())<=20e12*(1+1e-12)
            if not smoke:
                assert row['actual_samples']==30000
                for cid in range(10):
                    actual=[i for x in jobs if x['client_id']==cid for i in x['sample_ids']]
                    assert len(actual)==len(set(actual))==3000 and set(actual)==set(partition[cid])
        else:
            steps=2 if smoke else read(B/'inputs/adaptive_policy.json')['MergeSFL']['tau']
            assert row['actual_samples']==steps*sum(row['batch_sizes'].values())
            assert plan['decision']['kl']<=.05+1e-12
            for x in jobs:
                assert x['client_learning_rate']==row['base_learning_rate']*row['batch_sizes'][str(x['client_id'])]/128
    for name in ('accuracy_vs_round','accuracy_vs_time','representative_round_timeline','maximum_queue_snapshot'):
        assert all((output/'standard_plots'/(name+ext)).exists() for ext in ('.png','.pdf'))
    assert sum(x['actual_samples'] for x in rows)==summary['actual_samples']
    frozen();protected()
    save(output/'completion_audit.json',dict(status='passed',rounds=expected,
        all_plans_equal_preflight=True,actual_ids_shapes_bytes_and_clocks=True,source_and_old_results_unchanged=True))
    return summary


def common_inputs(outputs):
    for out in outputs.values():
        assert read(out/'partition.json')==read(B/'inputs/partition.json')
    first,second=outputs.values()
    assert read(first/'initial_model_hashes.json')==read(second/'initial_model_hashes.json')


def main():
    frozen();protected()
    if (B/'manager_process.json').exists():raise RuntimeError('manager already launched; no duplicate')
    save(B/'manager_process.json',dict(pid=os.getpid(),started_at_kst=now(),automatic_retry=False))
    state=dict(status='running',stage='verification',started_at_kst=now(),manager_pid=os.getpid(),
        planned_main_rounds=400,completed_main=[],paper_adaptation=True)
    save(B/'status.json',state);runner=Path(__file__).parent
    try:
        # The separately completed verification is an immutable gate, never retrained.
        for file in ('numerical_checks.json','control_checks.json'):
            assert read(B/'verification'/file)['status']=='passed'
        outputs={}
        for method in ('MergeSFL','HSFL'):
            state['stage']='smoke_'+method;save(B/'status.json',state)
            out=B/'smoke'/method
            child([sys.executable,'-u',str(runner/'paper_run.py'),'--method',method,'--output',str(out),'--smoke'],out)
            audit(out,True);outputs[method]=out
        common_inputs(outputs)
        save(B/'smoke_gate.json',dict(status='passed',both_methods=True,rounds=4,
            visits=sum(read(x/'summary.json')['actual_samples'] for x in outputs.values()),
            identical_pool_initial_model_trace=True,variable_batches_and_visits_intentional=True,
            numerical_and_200_round_control_constraints_passed=True))
        outputs={}
        for method in ('MergeSFL','HSFL'):
            state['stage']='main_'+method;save(B/'status.json',state)
            out=B/'main'/method
            child([sys.executable,'-u',str(runner/'paper_run.py'),'--method',method,'--output',str(out)],out)
            summary=audit(out,False);outputs[method]=out
            state['completed_main'].append(dict(method=method,summary=summary));save(B/'status.json',state)
        common_inputs(outputs);compare_plots(outputs);frozen();protected()
        state.update(status='completed',stage='finished',finished_at_kst=now(),additional_training_scheduled=False)
        save(B/'completion_review.json',dict(status='passed',methods=state['completed_main'],
            common_pool_initial_model_trace=True,paper_adaptation=True,exact_author_reproduction_claimed=False))
    except BaseException:
        state.update(status='failed',error=traceback.format_exc(),failed_at_kst=now(),automatic_retry=False)
        (B/'manager_exception.log').write_text(state['error']);traceback.print_exc()
    finally:save(B/'status.json',state)


if __name__=='__main__':main()
