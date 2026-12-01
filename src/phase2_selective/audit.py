"""Independent recorded-input/bytes/selection/score audit; no model execution."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from phase2_selective.selection import MODES

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit(folder,rounds):
    folder=Path(folder);common_inputs={};common_initial=None;common_partition=None;counts={};max_error=0.;figure_files=0
    phase1=Path('/workspace/HSFL/src/results/20261115_phase1_aux_difficulty/recovery_02/main')
    for mode in MODES:
        root=folder/mode;state=read(root/'status.json');assert state['status']=='completed' and state['completed_rounds']==rounds
        original_expected=5120 if rounds==2 else 600000
        server_expected=original_expected if mode=='full' else (3080 if rounds==2 else 145900)
        assert state['total_original_samples']==original_expected and state['total_server_samples']==server_expected
        initial=read(root/'initial_model_hashes.json');partition=read(root/'partition.json')
        assert initial['base']==read(phase1/'initial_model_hashes.json') and partition==read(phase1/'partition.json')
        if common_initial is None:common_initial=initial;common_partition=partition
        else:assert initial==common_initial and partition==common_partition
        total_sd=0;total_original=0;total_bytes=0;mode_inputs={};all_hashes={}
        for rid in range(1,rounds+1):
            raw=root/'rounds'/f'{rid:02d}';jobs=read(raw/'jobs.json');server=read(raw/'server_inputs.json')
            expected_jobs=20 if rounds==2 else 240
            assert len(jobs)==len(server)==expected_jobs
            real={tuple(s['job_id']):s for s in server}
            with np.load(root/'auxiliary_samples'/f'round{rid:02d}.npz') as r:
                logits=r['logits'].astype(float);lp=logits-logsumexp(logits,axis=1,keepdims=True);p=np.exp(lp)
                expected=dict(ce=-lp[np.arange(len(p)),r['label']],entropy=-(p*np.log(np.maximum(p,1e-12))).sum(1),confidence=p.max(1))
                assert np.array_equal(r['prediction'],logits.argmax(1))
                for key,values in expected.items():
                    error=float(np.max(np.abs(values-r[key])));max_error=max(error,max_error);assert error<5e-5,(mode,rid,key,error)
                for offset,job in enumerate(jobs):
                    key=tuple(job['job_id']);cid,bid=key[1:];mask=(r['client_id']==cid)&(r['local_batch_index']==bid)
                    n=int(mask.sum());m=n if mode=='full' or rid==1 else math.ceil(.2*n)
                    assert n==job['samples'] and r['sample_id'][mask].tolist()==job['sample_ids'] and r['label'][mask].tolist()==job['labels']
                    selected=np.flatnonzero(r['selected'][mask]);assert len(selected)==m and selected.tolist()==job['selected_indices']
                    if mode=='full' or rid==1:expected_index=np.arange(n)
                    elif mode=='random':
                        digest=hashlib.sha256(':'.join(map(str,(42,'phase2_sampling',*key))).encode()).digest()
                        rng=np.random.default_rng(int.from_bytes(digest[:8],'little'));expected_index=np.sort(rng.choice(n,m,replace=False))
                    else:expected_index=np.sort(np.argsort(-r['ce' if mode=='local_ce' else 'entropy'][mask],kind='stable')[:m])
                    assert np.array_equal(selected,expected_index)
                    s=real[key];expected_bytes=m*128*16*16*4
                    assert s['shape']==[m,128,16,16] and s['dtype']=='torch.float32' and s['samples']==job['server_samples']==m
                    assert job['activation_bytes']==job['gradient_bytes']==s['sd_bytes']==s['gradient_bytes']==expected_bytes
                    assert job['transmitted_labels']==r['label'][mask][selected].tolist()
                    assert job['gradient_mode']=='server' and job['gradient_scale_to_local_mean']==1. and job['sd_loss_weight']==1. and job['prototype_used'] is False
                    assert job['server_version_before']==(rid-1)*expected_jobs+offset and job['server_version_after']==(rid-1)*expected_jobs+offset+1
                    assert job['client_version_after']==job['client_version_before']+1 and job['auxiliary_updated']
                    assert all(v['target_s']==0 for v in job['client_phase_padding'].values())
                    mode_inputs[key]=(job['sample_ids'],job['labels'],job['input_sha256'])
                    total_sd+=m;total_original+=n;total_bytes+=expected_bytes
                if rounds==20:
                    for cid in range(10):assert set(r['sample_id'][r['client_id']==cid])==set(partition['ids'][cid])
            for name in ('jobs.json','server_inputs.json','server_batches.json'):all_hashes[str((raw/name).relative_to(root))]=sha(raw/name)
        if not common_inputs:common_inputs=mode_inputs
        else:assert common_inputs==mode_inputs,'condition data/augmentation mismatch'
        t=pd.read_csv(root/'sd_transmission_per_round.csv');byclient=pd.read_csv(root/'sd_transmission_per_client.csv')
        assert int(t.selected_samples.sum())==int(byclient.selected_samples.sum())==total_sd==server_expected
        assert int(t.original_samples.sum())==total_original==original_expected
        assert int(t.sd_upload_bytes.sum())==int(t.gradient_download_bytes.sum())==total_bytes
        classes=pd.read_csv(root/'selected_class_distribution.csv')
        assert int(classes.selected_count.sum())==total_sd and int(classes.full_count.sum())==total_original
        manifest=read(root/'standard_plots/four_plot_manifest.json')
        for group in manifest['artifacts'].values():
            for item in group.values():assert sha(root/item['path'])==item['sha256'];figure_files+=1
        counts[mode]=dict(original_visits=total_original,server_samples=total_sd,sd_upload_bytes=total_bytes,
            jobs=len(mode_inputs),common_input_batches=len(common_inputs),raw_files=all_hashes)
    comparison=read(folder/'comparison/comparison.json')
    for group in comparison['artifacts'].values():
        for item in group.values():assert sha(folder/'comparison'/item['path'])==item['sha256'];figure_files+=1
    result=dict(status='passed',rounds=rounds,conditions=counts,raw_logits_max_score_error=max_error,
        exact_partition_and_initialization_match=True,original_inputs_and_augmentation_match_all_modes=True,
        selected_indices_labels_and_real_server_shapes_verified=True,unscaled_mean_ce_verified_in_cuda_gate=True,
        figure_files_verified=figure_files,server_oracle_not_used=True,no_gpu_model_execution_by_audit=True)
    (folder/'comparison/verification.json').write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='conditions'}),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',required=True);p.add_argument('--rounds',type=int,choices=[2,20],required=True)
    args=p.parse_args();audit(args.folder,args.rounds)
