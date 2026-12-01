"""Read-only smoke audit of causal plans, original inputs and actual payloads."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from phase25_selective import runtime
from adaptive_sd.selection import indices,counts

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit(folder):
    folder=Path(folder);same_initial=None;same_partition=None;same_inputs=None;results={};max_score_error=0.;figures=0
    for root in sorted(folder.iterdir()):
        if not root.is_dir() or not (root/'training_accuracy.csv').exists():continue
        state=read(root/'status.json');assert state['status']=='completed' and state['completed_rounds']==3
        cfg=read(root/'config.json');settings=cfg['adaptive_sd']['settings'];runtime.configure(cfg['seed'])
        initial=read(root/'initial_model_hashes.json');partition=read(root/'partition.json')
        if same_initial is None:same_initial=initial;same_partition=partition
        else:assert initial==same_initial and partition==same_partition
        # Preserve the exact doubles serialized by csv.DictWriter, matching
        # JSON plans without weakening an equality assertion or changing data.
        control=pd.read_csv(root/'controller_rounds.csv',float_precision='round_trip')
        decision=pd.read_csv(root/'controller_decisions.csv',float_precision='round_trip')
        own_inputs={};selected_total=0
        for rid in (1,2,3):
            plan=read(root/f'plan_round{rid:02d}.json');assert plan['round']==rid and plan['observed_through_round']==rid-1
            if rid==1:assert plan['rates']==[1.]*10
            raw=root/'rounds'/f'{rid:02d}';jobs=read(raw/'jobs.json');actual={tuple(s['job_id']):s for s in read(raw/'server_inputs.json')}
            assert len(jobs)==len(actual)==20
            with np.load(root/'auxiliary_samples'/f'round{rid:02d}.npz') as samples:
                normalized=np.clip(samples['entropy'].astype(float)/math.log(10),0.,1.)
                for cid in range(10):
                    mask=samples['client_id']==cid;row=control[(control['round']==rid)&(control.client_id==cid)].iloc[0]
                    assert int(mask.sum())==row.total_sd_count==256
                    high=int((normalized[mask]>settings['entropy_threshold']).sum())
                    assert high==row.high_entropy_count and np.isclose(row.high_entropy_ratio,high/256)
                    assert row.a_i==plan['a'][cid] and row.b_global==plan['b'] and np.isclose(row.r_i,plan['rates'][cid])
                    obs=decision[(decision.observed_round==rid)&(decision.client_id==cid)].iloc[0]
                    assert obs.applies_to_round==rid+1 and obs.time_raw==row.client_completion_time
                    if settings['time_balancing'] and settings['adaptive_sd_enabled']:
                        assert np.isclose(obs.a_raw,obs.a_previous*(obs.time_reference/obs.time_ema)**settings['time_balance_eta'])
                        assert settings['a_min']-1e-12<=obs.a_applied<=1
                        assert abs(obs.a_applied-obs.a_previous)<=settings['max_a_change_per_round']+1e-10
                    if rid<3:
                        future=read(root/f'plan_round{rid+1:02d}.json')
                        if settings['time_balancing']:assert np.isclose(future['a'][cid],obs.a_applied)
                        if settings['global_reduction']:assert np.isclose(future['b'],obs.b_applied)
                if settings['global_reduction']:
                    group=decision[decision.observed_round==rid]
                    mean=control[control['round']==rid].high_entropy_ratio.mean()
                    assert np.allclose(group.b_raw,mean+settings['rho'])
            with np.load(root/'auxiliary_samples'/f'round{rid:02d}.npz') as r:
                logits=r['logits'].astype(float);from scipy.special import logsumexp
                logp=logits-logsumexp(logits,axis=1,keepdims=True);p=np.exp(logp)
                calculated=-(p*np.log(np.maximum(p,1e-12))).sum(1)
                err=float(np.max(np.abs(calculated-r['entropy'])));max_score_error=max(max_score_error,err);assert err<5e-5
                for offset,j in enumerate(jobs):
                    key=tuple(j['job_id']);cid,bid=key[1:];mask=(r['client_id']==cid)&(r['local_batch_index']==bid);n=int(mask.sum())
                    expected=indices(r['entropy'][mask],plan['rates'][cid],plan['policy'],key,fraction=settings['entropy_fraction'])
                    assert expected.tolist()==j['selected_indices'] and r['label'][mask][expected].tolist()==j['transmitted_labels']
                    assert np.flatnonzero(r['selected'][mask]).tolist()==expected.tolist()
                    m=len(expected);s=actual[key]
                    assert j['samples']==n==128 and j['server_samples']==s['samples']==m and s['shape']==[m,128,16,16]
                    assert j['activation_bytes']==j['gradient_bytes']==s['sd_bytes']==s['gradient_bytes']==m*131072
                    assert j['gradient_scale_to_local_mean']==1. and j['gradient_mode']=='server' and j['auxiliary_updated']
                    assert j['server_version_before']==(rid-1)*20+offset and j['server_version_after']==(rid-1)*20+offset+1
                    assert j['plan_observed_through_round']==rid-1
                    own_inputs[key]=(j['sample_ids'],j['labels'],j['input_sha256'])
                    selected_total+=m
        if same_inputs is None:same_inputs=own_inputs
        else:assert own_inputs==same_inputs,'augmentation or original batch changed between variants'
        if state['variant'] in ('C','E','F','G'):
            p2=read(root/'plan_round02.json');assert p2['b']==1. and max(p2['rates'])>min(p2['rates'])
        if state['variant'] in ('D','E','F','G'):assert decision[decision.observed_round==2].budget_active.all()
        if root.name=='E_budget_stress':assert read(root/'plan_round03.json')['b']<1
        t=pd.read_csv(root/'sd_transmission_per_round.csv');assert int(t.selected_samples.sum())==selected_total==state['total_server_samples']
        assert int(t.original_samples.sum())==7680 and int(t.sd_upload_bytes.sum())==selected_total*131072
        for group in read(root/'standard_plots/four_plot_manifest.json')['artifacts'].values():
            for item in group.values():assert sha(root/item['path'])==item['sha256'];figures+=1
        results[root.name]=dict(status='passed',original_visits=7680,jobs=60,server_samples=selected_total,clock=state['clock'])
    assert set(results)==set('ABCDEFG')|{'E_budget_stress'}
    proof=dict(status='passed',runs=results,raw_entropy_score_max_error=max_score_error,within_seed_inputs_initialization_and_partition_equal=True,
        previous_round_only_plans_verified=True,round3_budget_activation_verified=True,strict_full_visit_entropy_verified=True,
        dynamic_indices_actual_server_shapes_and_bytes_verified=True,standard_figure_files=figures,no_gpu_model_execution=True)
    out=folder/'audit.json'
    if out.exists():raise RuntimeError('no audit overwrite')
    out.write_text(json.dumps(proof,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(proof),flush=True)
    return proof

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);args=p.parse_args();audit(args.folder)
