"""Completed-run descriptive class coverage and auxiliary comparisons only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

MODES=('full','random','entropy','local_ce')
def read(p):return json.loads(Path(p).read_text())
def longest(values):
    peak=current=0
    for v in values:
        current=current+1 if v else 0;peak=max(peak,current)
    return peak
def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [clean(v) for v in value]
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value):return None
    return value

def main(root):
    root=Path(root);assert read(root/'status.json')['status']=='completed'
    out=root/'post_analysis';out.mkdir(exist_ok=False)
    assert read(root/'main/comparison/verification.json')['status']=='passed'
    classes=[];clients=[];summary={};global_classes=[]
    for mode in MODES:
        folder=root/'main'/mode
        c=pd.read_csv(folder/'selected_class_distribution.csv');c=c[c['round']>=2]
        hist=c.groupby('label')[['full_count','selected_count']].sum()
        for label,g in hist.iterrows():
            global_classes.append(dict(mode=mode,label=int(label),original_visits=int(g.full_count),selected_visits=int(g.selected_count),
                original_class_share=float(g.full_count/hist.full_count.sum()),selected_class_share=float(g.selected_count/hist.selected_count.sum()),
                retention=float(g.selected_count/g.full_count)))
        sampling=pd.read_csv(folder/'sampling_metrics.csv');sampling=sampling[sampling['round']>=2]
        aux=pd.read_csv(folder/'auxiliary_accuracy.csv')
        for (cid,label),g in c.groupby(['client_id','label']):
            full=int(g.full_count.sum());selected=int(g.selected_count.sum())
            if full==0:continue
            zero=g.sort_values('round').selected_count.eq(0)
            classes.append(dict(mode=mode,client_id=int(cid),label=int(label),original_visits=full,selected_visits=selected,
                actual_class_retention=selected/full,local_train_class_fraction=float(g.local_train_class_fraction.iloc[0]),
                zero_selection_rounds=int(zero.sum()),longest_zero_selection_streak=longest(zero),never_selected_after_warmup=selected==0))
        for cid,g in aux.groupby('client_id'):
            sm=sampling[sampling.client_id==cid];denom=int(g.high_confidence_visits.sum())
            clients.append(dict(mode=mode,client_id=int(cid),online_auxiliary_accuracy=float(np.average(g.local_accuracy,weights=g.samples)),
                last5_auxiliary_accuracy=float(g[g['round']>=16].local_accuracy.mean()),
                online_auxiliary_ce=float(np.average(g.local_ce,weights=g.samples)),
                online_auxiliary_entropy=float(np.average(g.entropy,weights=g.samples)),
                high_confidence_visits=denom,high_confidence_wrong_visits=int(g.high_confidence_wrong_visits.sum()),
                high_confidence_error_rate=float(g.high_confidence_wrong_visits.sum()/denom) if denom else None,
                mean_batch_class_coverage=float(sm.mean_batch_class_coverage.mean()),
                mean_round_class_total_variation=float(sm.selection_class_total_variation.mean()),
                client_rounds_with_missing_present_classes=int((sm.present_classes_not_selected>0).sum())))
        head=aux;high=int(head.high_confidence_visits.sum())
        summary[mode]=dict(auxiliary_online_accuracy=float(np.average(head.local_accuracy,weights=head.samples)),
            auxiliary_last5_accuracy=float(head[head['round']>=16].local_accuracy.mean()),
            auxiliary_ce=float(np.average(head.local_ce,weights=head.samples)),
            high_confidence_error_rate=float(head.high_confidence_wrong_visits.sum()/high) if high else None,
            mean_batch_class_coverage=float(sampling.mean_batch_class_coverage.mean()),
            mean_round_class_total_variation=float(sampling.selection_class_total_variation.mean()),
            selected_ce=float(sampling.selected_ce.mean()),unselected_ce=float(sampling.unselected_ce.mean()),
            selected_entropy=float(sampling.selected_entropy.mean()),unselected_entropy=float(sampling.unselected_entropy.mean()))
    classes=pd.DataFrame(classes);classes.to_csv(out/'class_retention_after_warmup.csv',index=False)
    pd.DataFrame(clients).to_csv(out/'auxiliary_client_summary.csv',index=False)
    group_rows=[]
    for mode in MODES:
        own=classes[classes['mode']==mode]
        summary[mode]['observed_client_class_pairs']=len(own)
        never=own[own.never_selected_after_warmup]
        summary[mode]['client_class_pairs_never_selected_after_warmup']=never[['client_id','label','original_visits','selected_visits','local_train_class_fraction']].to_dict('records')
        summary[mode]['maximum_zero_selection_streak']=int(own.longest_zero_selection_streak.max())
        for name,g in (('rare_below_5_percent',own[own.local_train_class_fraction<.05]),
                       ('middle_5_to_20_percent',own[(own.local_train_class_fraction>=.05)&(own.local_train_class_fraction<.2)]),
                       ('common_at_least_20_percent',own[own.local_train_class_fraction>=.2])):
            group_rows.append(dict(mode=mode,group=name,client_class_pairs=len(g),original_visits=int(g.original_visits.sum()),
                selected_visits=int(g.selected_visits.sum()),retention=float(g.selected_visits.sum()/g.original_visits.sum())))
    pd.DataFrame(group_rows).to_csv(out/'class_retention_by_local_share.csv',index=False)
    pd.DataFrame(global_classes).to_csv(out/'global_class_distribution_after_warmup.csv',index=False)
    phase1=Path('/workspace/HSFL/src/results/20261115_phase1_aux_difficulty/recovery_02/main')
    reference=next(v for v in read(phase1/'difficulty_summary.json')['all_visit_metrics'] if v['auxiliary_type']=='B')
    accuracy={m:pd.read_csv(root/'main'/m/'training_accuracy.csv') for m in MODES}
    stage=[];warmup_orders={}
    for mode,a in accuracy.items():
        jobs=read(root/'main'/mode/'rounds/01/jobs.json')
        order=[j['job_id'] for j in sorted(jobs,key=lambda j:j['service_seq'])]
        warmup_orders[mode]=dict(first10=order[:10],service_order_sha256=hashlib.sha256(json.dumps(order,separators=(',',':')).encode()).hexdigest())
        for label,g in (('warmup_R1',a[a['round']==1]),('early_R2_5',a[a['round'].between(2,5)]),
                        ('middle_R6_10',a[a['round'].between(6,10)]),('late_R11_20',a[a['round'].between(11,20)])):
            stage.append(dict(mode=mode,stage=label,mean_test_accuracy=float(g.server_test_accuracy.mean()),mean_test_loss=float(g.test_loss.mean())))
    pd.DataFrame(stage).to_csv(out/'test_accuracy_by_stage.csv',index=False)
    result=clean(dict(status='passed',descriptive_only=True,seed=42,
        limitations='No IID or local-backbone-loss control; cannot infer causality, significance or necessity of local backbone loss.',
        conditions=summary,class_share_retention=group_rows,global_class_distribution=global_classes,
        phase1_residual_reference=reference,warmup_service_orders=warmup_orders,
        analysis_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        phase1_comparison_scope='same protocol family; independent FCFS trajectory, Phase2 Full is the matched reference',
        warmup_test_accuracy_range=[float(min(a.server_test_accuracy.iloc[0] for a in accuracy.values())),float(max(a.server_test_accuracy.iloc[0] for a in accuracy.values()))]))
    (out/'selection_summary.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    (out/'post_analysis.py').write_bytes(Path(__file__).read_bytes())
    files=[*sorted((root/'main/comparison').glob('*.*')),*sorted(out.glob('*.csv'))]
    (out/'analysis_sha256.json').write_text(json.dumps({str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2,sort_keys=True)+'\n')
    raw={}
    for mode in MODES:
        folder=root/'main'/mode
        paths=[*sorted(folder.glob('*.csv')),*sorted((folder/'auxiliary_samples').glob('*.npz')),
               *sorted(folder.glob('rounds/*/jobs.json')),*sorted(folder.glob('rounds/*/server_inputs.json'))]
        for p in paths:
            h=hashlib.sha256()
            with p.open('rb') as f:
                for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
            raw[str(p.relative_to(root))]=dict(sha256=h.hexdigest(),bytes=p.stat().st_size)
    (out/'raw_results_sha256.json').write_text(json.dumps(raw,indent=2,sort_keys=True)+'\n')
    print(json.dumps(result,allow_nan=False))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);main(p.parse_args().root)
