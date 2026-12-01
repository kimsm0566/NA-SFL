"""Independent CPU audit of all real inputs, ranks, budgets and tensor bytes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.special import logsumexp

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def expected_indices(mode,seed,rid,job,ce,entropy):
    n=len(ce)
    if mode=='full' or rid==1:return np.arange(n)
    m=math.ceil(n/5)
    percent={'random':0,'entropy':100,'mix80':80,'mix50':50}[mode]
    t=(percent*m+50)//100
    top=np.argsort(-entropy,kind='stable')[:t]
    if t==m:return np.sort(top)
    namespace='phase2_sampling' if mode=='random' else 'phase25_'+mode
    key=':'.join(map(str,(seed,namespace,*job))).encode()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))
    remaining=np.array([i for i in range(n) if i not in set(top)],dtype=np.int64)
    return np.sort(np.r_[top,rng.choice(remaining,m-t,replace=False)])

def audit(folder,seed,rounds,modes):
    folder=Path(folder);common_inputs=None;common_init=None;common_part=None;result={};max_error=0.;figures=0
    for mode in modes:
        root=folder/mode;state=read(root/'status.json')
        assert state['status']=='completed' and state['completed_rounds']==rounds
        cfg=read(root/'config.json');assert cfg['seed']==seed and cfg['network'] is cfg['compute_model'] is None
        initial=read(root/'initial_model_hashes.json');partition=read(root/'partition.json')
        if seed==42:
            anchor=Path('/workspace/HSFL/src/results/20261115_phase2_selective_sd/recovery_01/main/full')
            assert initial==read(anchor/'initial_model_hashes.json') and partition==read(anchor/'partition.json')
        if common_init is None:common_init=initial;common_part=partition
        else:assert initial==common_init and partition==common_part
        visits=0;selected_total=0;mode_inputs={};raw_hashes={};orders=[]
        for rid in range(1,rounds+1):
            raw=root/'rounds'/f'{rid:02d}';jobs=read(raw/'jobs.json');inputs=read(raw/'server_inputs.json')
            expected_jobs=20 if rounds==2 else 240
            assert len(jobs)==len(inputs)==expected_jobs
            real={tuple(s['job_id']):s for s in inputs};orders.append([j['job_id'] for j in jobs])
            with np.load(root/'auxiliary_samples'/f'round{rid:02d}.npz') as r:
                logits=r['logits'].astype(float);lp=logits-logsumexp(logits,axis=1,keepdims=True);p=np.exp(lp)
                assert np.array_equal(r['prediction'],logits.argmax(1))
                expected={'ce':-lp[np.arange(len(p)),r['label']],'entropy':-(p*np.log(np.maximum(p,1e-12))).sum(1),'confidence':p.max(1)}
                for key,v in expected.items():
                    error=float(np.max(np.abs(v-r[key])));max_error=max(max_error,error);assert error<5e-5
                for offset,j in enumerate(jobs):
                    job=tuple(j['job_id']);cid,bid=job[1:];mask=(r['client_id']==cid)&(r['local_batch_index']==bid)
                    n=int(mask.sum());m=n if mode=='full' or rid==1 else math.ceil(n/5)
                    chosen=np.flatnonzero(r['selected'][mask]);expected=expected_indices(mode,seed,rid,job,r['ce'][mask],r['entropy'][mask])
                    assert np.array_equal(chosen,expected) and len(chosen)==m
                    assert r['sample_id'][mask].tolist()==j['sample_ids'] and r['label'][mask].tolist()==j['labels']
                    assert chosen.tolist()==j['selected_indices'] and j['transmitted_labels']==r['label'][mask][chosen].tolist()
                    s=real[job];b=m*131072
                    assert s['shape']==[m,128,16,16] and s['dtype']=='torch.float32' and s['samples']==j['server_samples']==m
                    assert s['sd_bytes']==s['gradient_bytes']==j['activation_bytes']==j['gradient_bytes']==b
                    assert j['gradient_mode']=='server' and j['gradient_scale_to_local_mean']==1. and j['sd_loss_weight']==1.
                    assert j['prototype_used'] is False and j['auxiliary_updated']
                    assert j['server_version_before']==(rid-1)*expected_jobs+offset and j['server_version_after']==(rid-1)*expected_jobs+offset+1
                    assert j['client_version_after']==j['client_version_before']+1
                    assert all(v['target_s']==0 for v in j['client_phase_padding'].values())
                    mode_inputs[job]=(j['sample_ids'],j['labels'],j['input_sha256'])
                    visits+=n;selected_total+=m
                if rounds==20:
                    for cid in range(10):assert set(r['sample_id'][r['client_id']==cid])==set(partition['ids'][cid])
            for name in ('jobs.json','server_inputs.json','server_batches.json'):raw_hashes[str((raw/name).relative_to(root))]=sha(raw/name)
        if common_inputs is None:common_inputs=mode_inputs
        else:assert common_inputs==mode_inputs,'Within-seed data/order/augmentation mismatch'
        expected_original=5120 if rounds==2 else 600000
        expected_selected=expected_original if mode=='full' else (3080 if rounds==2 else 145900)
        assert visits==state['total_original_samples']==expected_original
        assert selected_total==state['total_server_samples']==expected_selected
        transmissions=pd.read_csv(root/'sd_transmission_per_round.csv');byclient=pd.read_csv(root/'sd_transmission_per_client.csv')
        assert set(transmissions.seed)=={seed} and int(transmissions.selected_samples.sum())==int(byclient.selected_samples.sum())==selected_total
        assert int(transmissions.sd_upload_bytes.sum())==int(transmissions.gradient_download_bytes.sum())==selected_total*131072
        classes=pd.read_csv(root/'selected_class_distribution.csv')
        assert set(classes.seed)=={seed} and int(classes.full_count.sum())==visits and int(classes.selected_count.sum())==selected_total
        for group in read(root/'standard_plots/four_plot_manifest.json')['artifacts'].values():
            for item in group.values():assert sha(root/item['path'])==item['sha256'];figures+=1
        result[mode]=dict(original_visits=visits,server_samples=selected_total,jobs=len(mode_inputs),raw_sha256=raw_hashes,
            full_service_order_sha256=hashlib.sha256(json.dumps(orders).encode()).hexdigest(),warmup_service_order=orders[0])
    proof=dict(status='passed',seed=seed,rounds=rounds,modes=list(modes),conditions=result,raw_score_max_error=max_error,
        original_inputs_partition_initial_models_augmentation_exact_within_seed=True,indices_labels_real_shapes_bytes_verified=True,
        figure_files_verified=figures,score_ties='original position',tta_evaluated=False)
    target=folder/'audit.json'
    if target.exists():raise RuntimeError('Do not overwrite audit')
    target.write_text(json.dumps(proof,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in proof.items() if k!='conditions'}),flush=True)
    return proof

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folder',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--rounds',type=int,choices=[2,20],required=True);p.add_argument('--modes',nargs='+',required=True)
    a=p.parse_args();audit(a.folder,a.seed,a.rounds,a.modes)
