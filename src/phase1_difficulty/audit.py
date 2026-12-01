"""Post-run checks from CPU-stored logits/metadata only; no model execution."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import spearmanr

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')

def main(root):
    root=Path(root);out=root/'post_analysis';out.mkdir(exist_ok=False)
    status=read(root/'status.json');assert status['status']=='completed'
    summary=read(root/'main/summary.json');assert summary['completed_rounds']==20 and summary['total_samples']==600000 and summary['jobs']==4800
    for name,base in (('source_sha256.json',root/'source'),('input_sha256.json',root)):
        for rel,h in read(root/name).items():assert sha(base/rel)==h,rel
    df=pd.read_csv(root/'main/sample_difficulty_probe.csv')
    assert len(df)==600000 and not df.duplicated(['round','client_id','sample_id']).any()
    training=pd.read_csv(root/'main/training_accuracy.csv');assert len(training)==20
    total=0;maximum_error=0.;input_hashes={};first_jobs={}
    partition=read(root/'main/partition.json')['ids']
    for rid in range(1,21):
        g=df[df['round']==rid].reset_index(drop=True)
        assert len(g)==30000 and set(g.client_id)==set(range(10))
        raw=root/'main/rounds'/f'{rid:02d}'/'jobs.json';jobs=read(raw)
        assert len(jobs)==240 and Counter(j['samples'] for j in jobs)=={128:230,56:10}
        assert sum(j['correct'] for j in jobs)==int((g.server_prediction==g.label).sum())
        expected_before=(rid-1)*240
        for offset,j in enumerate(jobs):
            assert j['server_version_before']==expected_before+offset and j['server_version_after']==expected_before+offset+1
            assert j['gradient_bytes']==j['activation_bytes'] and j['gradient_mode']=='server'
            if rid==1:first_jobs[tuple(j['job_id'])]=j
        input_hashes[str(raw)]=dict(sha256=sha(raw),bytes=raw.stat().st_size)
        with np.load(root/'main/logits'/f'round{rid:02d}.npz') as logits:
            for column in ('round','client_id','local_batch_index','sample_id','label'):
                assert np.array_equal(logits[column],g[column].to_numpy()),column
            for tag,prefix in (('A','aux_a'),('B','aux_b'),('S','server')):
                values=logits[tag+'_logits'].astype(np.float64);labels=logits['label']
                assert np.array_equal(values.argmax(1),g[prefix+'_prediction'].to_numpy())
                lp=values-logsumexp(values,axis=1,keepdims=True);prob=np.exp(lp)
                expected=dict(ce=-lp[np.arange(len(labels)),labels],entropy=-(prob*lp).sum(1),confidence=prob.max(1))
                for key,value in expected.items():
                    error=float(np.max(np.abs(value-g[prefix+'_'+key].to_numpy())))
                    maximum_error=max(error,maximum_error);assert error<5e-5,(tag,key,rid,error)
        for cid in range(10):
            own=g[g.client_id==cid];assert set(own.sample_id)==set(partition[cid])
        total+=len(g)
    # Full smoke/main use the same per-client inputs even though physical FCFS
    # interleaving need not be identical across the two independent processes.
    smoke=read(root/'smoke_full/rounds/01/jobs.json')
    for j in smoke:
        peer=first_jobs[tuple(j['job_id'])]
        for key in ('sample_ids','labels','input_sha256'):assert j[key]==peer[key]
    assert read(root/'smoke_full/initial_model_hashes.json')==read(root/'main/initial_model_hashes.json')
    gradient=pd.read_csv(root/'main/gradient_alignment.csv')
    assert len(gradient)==12900 and set(gradient['round'])=={1,5,10,15,20}
    for (rid,cid,aux),rows in gradient.groupby(['round','client_id','auxiliary_type']):
        assert set(rows.local_batch_index)=={0} and len(rows)==129
        own=df[(df['round']==rid)&(df.client_id==cid)&(df.local_batch_index==0)]
        assert set(rows.sample_id.dropna().astype(int))==set(own.sample_id)
    costs=read(root/'main/auxiliary_execution.json')
    assert len(costs['heads'])==20 and all(v['steps']==480 for v in costs['heads'].values())
    figures=0
    for folder in ('standard_plots','difficulty_plots'):
        name='four_plot_manifest.json' if folder=='standard_plots' else 'manifest.json'
        for group in read(root/'main'/folder/name)['artifacts'].values():
            for info in group.values():assert sha(root/'main'/info['path'])==info['sha256'];figures+=1
    assert figures==26
    result=dict(status='passed',samples=total,server_client_steps=4800,
        score_max_absolute_error_against_raw_logits=maximum_error,
        raw_logits_three_heads_verified=True,original_partition_reused=True,
        gradient_rows=len(gradient),gradient_scope='12800 BN-coupled sample slices +100 whole-batch',
        auxiliary_steps_per_client_per_type=480,full_smoke_main_common_input_batches=240,
        no_gradient_estimation_or_training_selection=True,figure_files_verified=figures,
        no_new_gpu_training_or_evaluation=True,checkpoint_saved=False)
    dump(out/'raw_jobs_sha256.json',input_hashes)
    # Compact descriptive A/B and CE/entropy results for the human report.
    aggregate=read(root/'main/difficulty_summary.json');rounds=pd.read_csv(root/'main/auxiliary_metrics_per_round.csv')
    clients=pd.read_csv(root/'main/auxiliary_metrics_per_client.csv')
    # Independently check the primary statistic from all 4,800 minibatches.
    totals={aux:dict(hard=0,ce_hits=0,entropy_hits=0,rhos=[]) for aux in ('A','B')}
    cold={aux:dict(hard=0,ce_hits=0,entropy_hits=0,rhos=[]) for aux in ('A','B')}
    for (rid,cid,bid),g in df.groupby(['round','client_id','local_batch_index'],sort=True):
        ids=g.sample_id.to_numpy();k=int(np.ceil(.2*len(g)))
        hard=set(np.lexsort((ids,-g.server_ce.to_numpy()))[:k])
        for aux,prefix in (('A','aux_a'),('B','aux_b')):
            ce=set(np.lexsort((ids,-g[prefix+'_ce'].to_numpy()))[:k])
            entropy=set(np.lexsort((ids,-g[prefix+'_entropy'].to_numpy()))[:k])
            rho=float(spearmanr(g[prefix+'_ce'],g.server_ce).statistic)
            for target in ([totals[aux],cold[aux]] if rid==1 and bid==0 else [totals[aux]]):
                target['hard']+=k;target['ce_hits']+=len(hard&ce);target['entropy_hits']+=len(hard&entropy)
                if np.isfinite(rho):target['rhos'].append(rho)
    compact=lambda v:dict(hard_samples=v['hard'],hard_recall_ce=v['ce_hits']/v['hard'],
        hard_recall_entropy=v['entropy_hits']/v['hard'],ce_spearman_mean_within_minibatch=float(np.mean(v['rhos'])))
    primary={aux:compact(v) for aux,v in totals.items()}
    for row in aggregate['all_visit_metrics']:
        for key in ('hard_recall_ce','hard_recall_entropy','ce_spearman_mean_within_minibatch'):
            assert abs(row[key]-primary[row['auxiliary_type']][key])<1e-12,(row['auxiliary_type'],key)
    gradient_trend=[]
    for (rid,aux,scope),g in gradient.groupby(['round','auxiliary_type','scope']):
        valid=g.cosine.dropna()
        gradient_trend.append(dict(round=int(rid),auxiliary_type=aux,scope=scope,rows=len(g),
            mean_cosine=float(valid.mean()),negative_cosine_ratio=float((valid<0).mean()),median_norm_ratio=float(g.norm_ratio.median())))
    client_comparison=clients.pivot(index='client_id',columns='auxiliary_type',values='hard_recall_ce')
    round_comparison=rounds.pivot(index='round',columns='auxiliary_type',values='hard_recall_ce')
    costs_summary={}
    for aux in ('A','B'):
        heads=[v for key,v in costs['heads'].items() if key.endswith('_'+aux)]
        steps=sum(v['steps'] for v in heads)
        costs_summary[aux]=dict(parameters_per_client=heads[0]['parameters'],steps=steps,
            mean_forward_cuda_ms=sum(v['forward_cuda_s'] for v in heads)/steps*1000,
            mean_backward_step_cuda_ms=sum(v['backward_step_cuda_s'] for v in heads)/steps*1000,
            gradient_probe_cuda_s=sum(v['gradient_probe_cuda_s'] for v in heads),
            scope='Shared-GPU CUDA event spans; not isolated throughput')
    trend={}
    for aux in ('A','B'):
        own=rounds[rounds.auxiliary_type==aux]
        trend[aux]={label:{col:float(sub[col].mean()) for col in ('ce_spearman_mean_within_minibatch','hard_recall_ce','hard_recall_entropy','local_accuracy')}
            for label,sub in (('first5',own[own['round']<=5]),('last5',own[own['round']>=16]))}
    dump(out/'report_metrics.json',dict(all_visit=aggregate['all_visit_metrics'],gradient=aggregate['gradient'],trend=trend,
        primary_independently_verified=primary,cold_start_round1_batch0_per_client={aux:compact(v) for aux,v in cold.items()},
        gradient_per_round=gradient_trend,auxiliary_cost=costs_summary,
        b_ce_recall_better_clients=int((client_comparison.B>client_comparison.A).sum()),
        b_ce_recall_better_rounds=int((round_comparison.B>round_comparison.A).sum()),
        ce_beats_entropy_client_aux_pairs=int((clients.hard_recall_ce>clients.hard_recall_entropy).sum()),
        final_server_test_accuracy=float(training.server_test_accuracy.iloc[-1]),
        best_server_test_accuracy=float(training.server_test_accuracy.max()),
        best_server_test_round=int(training.loc[training.server_test_accuracy.idxmax(),'round']),
        training_fedavg_wall_s=float(training.cumulative_training_fedavg_s.iloc[-1])))
    result['all_minibatch_recall_and_spearman_independently_verified']=True
    result['audit_source_sha256']=sha(Path(__file__))
    (out/'audit.py').write_bytes(Path(__file__).read_bytes())
    files=[root/'main/sample_difficulty_probe.csv',root/'main/gradient_alignment.csv',*sorted((root/'main/logits').glob('*.npz'))]
    dump(out/'raw_diagnostics_sha256.json',{str(p.relative_to(root)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files})
    dump(out/'verification.json',result)
    print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True)
    main(p.parse_args().root)
