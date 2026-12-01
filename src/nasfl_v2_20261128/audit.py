from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from nasfl_v2_20261128.config import METHODS
from nasfl_v2_20261128.selection import budgets

def read(p):return json.loads(p.read_text())

def audit(run,n):
    cfg=read(run/'config.json');name=cfg['nasfl_v2']['method'];method=METHODS[name]
    root=run.parents[2];s=read(root/'inputs/system.json');df=pd.read_csv(run/'round_metrics.csv')
    clients=pd.read_csv(run/'client_metrics.csv');ec=pd.read_csv(run/'test_client_accuracy.csv');classes=pd.read_csv(run/'test_class_accuracy.csv')
    assert len(df)==n and len(clients)==n*10 and read(run/'summary.json')['status']=='completed'
    assert df['round'].tolist()==list(range(1,n+1))
    assert np.allclose(df.virtual_cumulative_time,np.cumsum(df.virtual_round_time),atol=1e-7,rtol=1e-12)
    sizes=[128,128] if n==3 else [128]*23+[56];reference=Path('/workspace/HSFL/src/results/20261126_mlp128_train005_gpu0')/('smoke' if n==3 else 'main')/'seed42/MLP128'
    previous_monitor_ids=None
    for rid in range(1,n+1):
        plan=read(run/f'plan_round{rid:03d}.json');events=read(run/'rounds'/f'{rid:03d}'/'events.json');jobs=events['jobs']
        assert plan['observed_through_round']==rid-1
        expected_links=[dict(ul_mbps=10. if i<3 else 50. if i<7 else 100.,dl_mbps=10. if i<3 else 50. if i<7 else 100.) for i in range(10)] if rid==1 else s['round_links'][str(rid-1)]
        assert plan['prediction_links']==expected_links
        assert plan['predicted_round_time']<=plan['target_round_time']+1e-9
        old=read(reference/'rounds'/f'{rid:02d}'/'jobs.json');oldmap={(x['client_id'],x['job_id'][2]):x for x in old}
        for cid in range(10):
            own=[j for j in jobs if j['client_id']==cid];counts,monitor=budgets(plan['final'][cid],sizes)
            assert sum(x['samples'] for x in own)==sum(sizes)
            assert sum(x['selected_samples'] for x in own)==sum(counts)
            assert sum(x['monitoring_samples'] for x in own)==(0 if method['coupled'] else sum(monitor))
            for j in own:
                old=oldmap[cid,j['batch_id']]
                assert j['input_sha256']==old['input_sha256'] and j['sample_ids']==old['sample_ids'] and j['labels']==old['labels']
                assert j['selected_samples']==j['monitoring_samples']+j['hard_samples']+j['random_easy_samples']
                assert j['server_start_s']>=j['sd_receive_complete_s'] and j['server_queue_wait_s']>=0
                if not method['coupled']:assert j['gradient_download_bytes']==j['server_gradient_bytes']==0
                if not method['mkd'] and not method['coupled']:
                    assert j['server_logit_download_bytes']==j['download_bytes']==j['cache_hits']==0
                if rid<=2:assert j['kd_a2s_count']==j['kd_s2a_count']==0 and j['selected_samples']==j['samples']
                if not method['coupled']:
                    ac=np.asarray(j['monitor_aux_ce']);sc=np.asarray(j['monitor_server_ce'])
                    assert len(ac)==len(sc)==len(j['monitor_ids'])==j['monitoring_samples']
            if not method['coupled']:
                monitoring=read(run/'rounds'/f'{rid:03d}'/'monitoring.json')[cid]
                expected=sum(np.maximum(np.asarray(j['monitor_server_ce'])-np.asarray(j['monitor_aux_ce']),0).sum() for j in own)
                assert math.isclose(monitoring['gap_sum'],expected,rel_tol=2e-6,abs_tol=2e-5)
        ordered=sorted([j for j in jobs if j['server_samples']],key=lambda j:j['server_start_s'])
        arrivals=[(j['sd_receive_complete_s'],j['client_id'],j['batch_id']) for j in ordered]
        assert arrivals==sorted(arrivals)
        assert all(b['server_start_s']>=a['server_end_s'] for a,b in zip(ordered,ordered[1:]))
        assert events['training_time']>=max(j['server_end_s'] for j in jobs)
        if not method['coupled']:
            with np.load(run/'rounds'/f'{rid:03d}'/'selection.npz') as z:
                assert len(z['sample_id'])==10*sum(sizes)
                for cid in range(10):
                    mask=z['client_id']==cid;assert len(np.unique(z['sample_id'][mask]))==sum(sizes)
                    assert int(z['selected'][mask].sum())==sum(j['selected_samples'] for j in jobs if j['client_id']==cid)
        with np.load(run/'test_predictions'/f'round{rid:03d}.npz') as z:
            assert len(z['label'])==np.unique(z['sample_id']).size==10000
            sc=z['server_logits'].argmax(1)==z['label'];row=df.iloc[rid-1]
            assert abs(sc.mean()*100-row.server_only_accuracy)<1e-9
            if not method['coupled']:
                ac=z['auxiliary_logits'].argmax(1)==z['label'];route=z['entropy']>.5
                assert abs(ac.mean()*100-row.local_only_accuracy)<1e-9
                assert abs(np.where(route,sc,ac).mean()*100-row.early_exit_accuracy)<1e-9
            assert int(ec[ec['round']==rid].server_correct.sum())==int(sc.sum())
            assert int(classes[classes['round']==rid].server_correct.sum())==int(sc.sum())
    report=dict(status='passed',method=name,rounds=n,original_input_augmentation_exact=True,FCFS_exact=True,
        counts_and_monitoring_weighted_gap=True,gradient_return=method['coupled'],no_future_network_trace=True,
        Test_predictions=n*10000,original_visits=n*10*sum(sizes))
    (run/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(report)

if __name__=='__main__':
    import sys
    audit(Path(sys.argv[1]),int(sys.argv[2]))
