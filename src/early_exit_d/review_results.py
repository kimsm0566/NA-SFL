"""Model-free independent review of completed 300R; no training/evaluation."""
from pathlib import Path
import hashlib
import json
import math
import pandas as pd


def main():
    root=Path('/workspace/HSFL/src/results/20261124_early_exit_new_d_attempt02')
    out=root/'result_review_20261125';out.mkdir(exist_ok=False)
    read=lambda p:json.loads(p.read_text())
    assert read(root/'status.json')['status']=='completed'
    assert read(root/'completion_review.json')['status']=='passed'
    for name,base in [('source_sha256.json',root/'source'),('input_sha256.json',root)]:
        for rel,h in read(root/name).items():assert hashlib.sha256((base/rel).read_bytes()).hexdigest()==h
    for rel,h in read(root/'protected_sha256.json').items():
        assert hashlib.sha256(Path(rel).read_bytes()).hexdigest()==h
    plots=0
    for rel,h in read(root/'main/comparison/manifest.json').items():
        assert hashlib.sha256((root/'main/comparison'/rel).read_bytes()).hexdigest()==h
        plots+=rel.endswith(('.png','.pdf'))
    summary=pd.read_csv(root/'main/comparison/summary.csv')
    results={};ttas=[]
    for method in ['A0','A1','A2']:
        run=root/'main/seed42'/method
        a=pd.read_csv(run/'training_accuracy.csv',float_precision='round_trip')
        tx=pd.read_csv(run/'sd_transmission_per_round.csv',float_precision='round_trip')
        sy=pd.read_csv(run/'system_rounds.csv',float_precision='round_trip')
        assert list(a['round'])==list(range(1,101))
        cumulative=0.
        for rid in range(1,101):
            ee=read(run/'rounds'/f'{rid:02d}'/'early_exit.json')
            rows=ee['clients'];s=ee['system'];r=a.iloc[rid-1]
            for key in ['total','accepted','routed','accepted_correct','routed_correct','local_correct','server_correct']:
                assert sum(x[key] for x in rows)==s[key]==int(r[key])
            assert s['total']==s['accepted']+s['routed']==10000
            expected=100*(s['accepted_correct']+s['routed_correct'])/10000
            assert expected==s['early_exit_accuracy']==r.early_exit_accuracy
            t=sy.iloc[rid-1]
            cumulative+=t.round_completion_time+t.fedavg_time+t.model_upload_time+t.model_broadcast_time
            assert math.isclose(cumulative,r.cumulative_training_fedavg_s,rel_tol=1e-10)
        sr=summary[summary.method==method].iloc[0]
        for value,expected in [(a.early_exit_accuracy.iloc[-1],sr.final_early_exit),
            (a.early_exit_accuracy.tail(10).mean(),sr.last10_early_exit),
            (tx.sd_upload_bytes.sum()/1e9,sr.sd_GB),(cumulative,sr.virtual_s)]:
            assert math.isclose(value,expected,rel_tol=1e-12)
        last=a.tail(10)
        results[method]=dict(summary=sr.to_dict(),
            last10_accepted_local_accuracy=100*last.accepted_correct.sum()/last.accepted.sum(),
            last10_routed_server_accuracy=100*last.routed_correct.sum()/last.routed.sum(),
            last10_local_only_accuracy=last.local_only_accuracy.mean(),
            final_offload_ratio=float(a.server_offloading_ratio.iloc[-1]),
            mean_round_virtual_s=cumulative/100,
            actual_training_fedavg_s=float((a.actual_training_wall_s+a.actual_fedavg_wall_s).sum()),
            last20_server_idle_fraction=float(sy.server_idle_fraction.tail(20).mean()),
            last20_mean_waiting_jobs=float(sy.mean_waiting_jobs.tail(20).mean()),
            last20_slow_straggler_fraction=float((sy.slowest_client_id.tail(20)<3).mean()))
        for target in [50,60,65,70,75,80,85]:
            for stable in [1,3]:
                hits=[i for i in range(101-stable) if (a.early_exit_accuracy.iloc[i:i+stable]>=target).all()]
                i=hits[0] if hits else None
                ttas.append(dict(method=method,target=target,consecutive=stable,
                    round=i+1 if i is not None else None,
                    virtual_s=float(a.cumulative_training_fedavg_s.iloc[i]) if i is not None else None,
                    confirmation_round=i+stable if i is not None else None))
    for method in ['A1','A2']:
        old=results['A0']['summary'];new=results[method]['summary']
        results[method]['vs_A0']=dict(time_reduction_percent=100*(1-new['virtual_s']/old['virtual_s']),
            sd_reduction_percent=100*(1-new['sd_GB']/old['sd_GB']),
            sync_idle_reduction_percent=100*(1-new['last20_mean_sync_idle']/old['last20_mean_sync_idle']),
            completion_gap_reduction_percent=100*(1-new['last20_completion_gap']/old['last20_completion_gap']),
            last10_early_exit_delta_pp=new['last10_early_exit']-old['last10_early_exit'])
    pd.DataFrame(ttas).to_csv(out/'early_exit_tta_extended.csv',index=False)
    review=dict(status='passed',rounds_reviewed=300,comparison_plot_files=plots,
        source_inputs_protected_preserved=True,methods=results,
        caveat='single seed; A1 changes extra budget, floor and applied-value EMA together; network-straggler setting, not persistent server queue')
    (out/'review.json').write_text(json.dumps(review,indent=2,allow_nan=False))
    print(json.dumps(review,indent=2))
    print(pd.DataFrame(ttas).query('target>=70').to_string(index=False))


if __name__=='__main__':main()
