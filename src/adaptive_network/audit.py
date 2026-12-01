"""Independent raw-payload, timing, feedback-causality and matched-input audit."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from adaptive_network.network import for_round
from adaptive_sd.controller import Controller,Settings,Observation
from adaptive_sd.selection import indices
from phase25_selective import runtime
from utils.na_sfl_standard_plots import queue_profile

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-8),(a,b)
def audit(folder,rounds,variants):
    folder=Path(folder);results={};anchor=None;input_anchor=None;first_round=None;entropy_error=0.
    for name in variants:
        root=folder/name;state=read(root/'status.json');assert state['status']=='completed' and state['completed_rounds']==rounds and state['clock']=='virtual'
        cfg=read(root/'config.json');s=cfg['adaptive_sd']['system'];settings=Settings(**cfg['adaptive_sd']['settings']);runtime.configure(42)
        signature=(read(root/'partition.json'),read(root/'initial_model_hashes.json'),s)
        if anchor is None:anchor=signature
        else:assert signature==anchor
        control=pd.read_csv(root/'controller_rounds.csv',float_precision='round_trip');decision=pd.read_csv(root/'controller_decisions.csv',float_precision='round_trip')
        acc=pd.read_csv(root/'training_accuracy.csv',float_precision='round_trip');system_rows=pd.read_csv(root/'system_rounds.csv',float_precision='round_trip')
        replay=Controller(10,settings,'virtual');own_inputs={};total=0;cumulative=0.;job_count=20 if state['smoke'] else 240;visits=256 if state['smoke'] else 3000
        assert len(acc)==rounds and len(control)==rounds*10
        for rid in range(1,rounds+1):
            plan=replay.start_round(rid);saved=read(root/f'plan_round{rid:02d}.json')
            assert json.loads(json.dumps(asdict(plan)))==saved
            rs=for_round(s,rid);raw=root/'rounds'/f'{rid:02d}';assert read(raw/'resolved_system.json')==rs
            jobs=read(raw/'jobs.json');actual={tuple(x['job_id']):x for x in read(raw/'server_inputs.json')}
            assert len(jobs)==len(actual)==job_count
            observations={};waits=[];busy=0.
            with np.load(root/'auxiliary_samples'/f'round{rid:02d}.npz') as data:
                logits=data['logits'].astype(float);lp=logits-logsumexp(logits,axis=1,keepdims=True)
                ent=-(np.exp(lp)*np.log(np.maximum(np.exp(lp),1e-12))).sum(1)
                entropy_error=max(entropy_error,float(np.max(np.abs(ent-data['entropy']))));assert entropy_error<5e-5
                normalized=np.clip(data['entropy'].astype(float)/math.log(10),0,1)
                for cid in range(10):
                    mask=data['client_id']==cid;assert int(mask.sum())==visits
                    row=control[(control['round']==rid)&(control.client_id==cid)].iloc[0];own=[j for j in jobs if j['client_id']==cid]
                    complete=max(j['client_complete_s'] for j in own);q=sum(j['server_start_s']-j['sd_receive_complete_s'] for j in own)
                    high=int((normalized[mask]>settings.entropy_threshold).sum());assert high==row.high_entropy_count and row.total_sd_count==visits
                    close(row.client_completion_time,complete);close(row.queue_waiting_time,q);close(row.high_entropy_ratio,high/visits)
                    close(row.a_i,plan.a[cid]);close(row.b_global,plan.b);close(row.r_i,plan.rates[cid]);assert row.clock=='virtual'
                    observations[cid]=Observation(visits,float(data['entropy'][mask].astype(float).sum()),high,complete,q,'virtual')
                for offset,j in enumerate(jobs):
                    key=tuple(j['job_id']);cid,bid=key[1:];mask=(data['client_id']==cid)&(data['local_batch_index']==bid)
                    n=int(mask.sum());assert n==(56 if not state['smoke'] and bid==23 else 128)
                    ix=indices(data['entropy'][mask],plan.rates[cid],plan.policy,key,fraction=settings.entropy_fraction);m=len(ix)
                    assert ix.tolist()==j['selected_indices']==np.flatnonzero(data['selected'][mask]).tolist()
                    assert data['label'][mask][ix].tolist()==j['transmitted_labels']
                    inp=actual[key];assert inp['samples']==j['server_samples']==m and inp['shape']==[m,128,16,16]
                    assert j['samples']==n and j['activation_bytes']==j['gradient_bytes']==inp['sd_bytes']==inp['gradient_bytes']==m*131072
                    assert j['server_version_before']==(rid-1)*job_count+offset and j['server_version_after']==(rid-1)*job_count+offset+1
                    assert j['gradient_mode']=='server' and j['gradient_scale_to_local_mean']==1. and j['auxiliary_updated'] and j['plan_observed_through_round']==rid-1
                    close(j['sd_receive_complete_s']-j['sd_send_start_s'],m*131080*8/(rs['links'][cid]['ul_mbps']*1e6))
                    close(j['gradient_received_s']-j['server_end_s'],m*131072*8/(rs['links'][cid]['dl_mbps']*1e6))
                    close(j['server_end_s']-j['server_start_s'],(3*m*537896970+14*10498570)/(20e12))
                    close(j['modeled_client_compute_s'],(3*n*578060288+3*n*151587338+14*(296714+675392))/(1.5e12))
                    assert j['server_start_s']+1e-8>=j['sd_receive_complete_s']
                    if offset:assert j['server_start_s']+1e-8>=jobs[offset-1]['server_end_s']
                    own_inputs[key]=(j['sample_ids'],j['labels'],j['input_sha256']);total+=m
                    waits.append((j['sd_receive_complete_s'],j['server_start_s']));busy+=j['server_end_s']-j['server_start_s']
            replay.finish_round(rid,observations)
            horizon=max(j['client_complete_s'] for j in jobs);queue=queue_profile(waits,horizon)
            sr=system_rows[system_rows['round']==rid].iloc[0]
            close(sr.round_completion_time,horizon);close(sr.server_busy_s,busy);close(sr.mean_waiting_jobs,queue['mean_depth'])
            close(sr.queue_nonempty_fraction,sum(x['end']-x['start'] for x in queue['segments'] if x['depth']>0)/horizon)
            tx=pd.read_csv(root/'sd_transmission_per_round.csv',float_precision='round_trip');tr=tx[tx['round']==rid].iloc[0]
            per_client_bytes=int(tr.model_upload_bytes)//10
            close(sr.model_upload_time,max(per_client_bytes*8/(r['ul_mbps']*1e6) for r in rs['links']))
            close(sr.model_broadcast_time,max(per_client_bytes*8/(r['dl_mbps']*1e6) for r in rs['links']))
            cumulative+=horizon+sr.model_upload_time+sr.fedavg_time+sr.model_broadcast_time
            close(acc.iloc[rid-1].cumulative_training_fedavg_s,cumulative)
            close(acc.iloc[rid-1].cumulative_simulated_training_fedavg_s,cumulative)
        if input_anchor is None:input_anchor=own_inputs;first_round=acc.iloc[0][['server_test_accuracy','test_loss','cumulative_training_fedavg_s']].to_dict()
        else:
            assert own_inputs==input_anchor
            assert acc.iloc[0][['server_test_accuracy','test_loss','cumulative_training_fedavg_s']].to_dict()==first_round
        assert state['total_server_samples']==total and state['total_original_samples']==rounds*visits*10
        figures=0
        for group in read(root/'standard_plots/four_plot_manifest.json')['artifacts'].values():
            for item in group.values():assert sha(root/item['path'])==item['sha256'];figures+=1
        assert figures==8
        results[name]=dict(status='passed',rounds=rounds,jobs=rounds*job_count,original_visits=rounds*visits*10,server_samples=total,figure_files=figures)
    out=folder/('audit_'+''.join(variants)+'.json');assert not out.exists()
    result=dict(status='passed',runs=results,maximum_raw_entropy_error=entropy_error,matched_initialization_partition_inputs_and_round_trace=True,
        common_round1_accuracy_and_timing=True,causal_controller_replayed=True,virtual_transfer_service_compute_and_model_transfer_costs_verified=True,
        full_visit_entropy_selected_labels_shapes_bytes_versions_verified=True,queue_independently_reintegrated=True,no_gpu_execution=True)
    out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n');print(json.dumps(result),flush=True)
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);p.add_argument('--rounds',type=int,required=True);p.add_argument('--variants',nargs='+',default=list('ABCDEFG'))
    args=p.parse_args();audit(args.folder,args.rounds,args.variants)
