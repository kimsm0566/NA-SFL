"""Independent raw-counter and controller replay before subsequent training."""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from adaptive_sd.controller import Settings, Observation
from early_exit_d.controller import Controller
from early_exit_d.evaluation import aggregate
from adaptive_sd.selection import indices


def read(p): return json.loads(p.read_text())
def close(a,b): assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-9),(a,b)


def audit(root, expected):
    cfg=read(root/'config.json')
    method=cfg['adaptive_sd']['variant'];settings=Settings(**cfg['adaptive_sd']['settings'])
    c=Controller(10,settings,'virtual',method)
    a=pd.read_csv(root/'training_accuracy.csv',float_precision='round_trip')
    assert a['round'].tolist()==list(range(1,expected+1))
    assert read(root/'summary.json')['status']=='completed'
    reference=read(root.parents[2]/'inputs/test_partition.json')
    assert read(root/'test_partition.json')==reference
    client=pd.read_csv(root/'controller_rounds.csv',float_precision='round_trip')
    tx=pd.read_csv(root/'sd_transmission_per_round.csv',float_precision='round_trip')
    for rid in range(1,expected+1):
        plan=c.start_round(rid);saved=read(root/f'plan_round{rid:02d}.json')
        assert saved['policy']==plan.policy
        assert saved['rates']==list(plan.rates) and saved['a']==list(plan.a)
        raw=root/'rounds'/f'{rid:02d}'
        ee=read(raw/'early_exit.json');counts=aggregate(ee['clients'])
        assert counts==ee['system'] and counts['total']==10000
        assert ee['partition_sha256']==reference['indices_sha256']
        assert ee['evaluation_state_unchanged']
        row=a[a['round']==rid].iloc[0]
        for key,value in counts.items():
            if value is None: assert pd.isna(row[key])
            else: close(row[key],value)
        # Ordering/batching may perturb floating logits, not systematic decisions.
        assert abs(row.full_server_accuracy-row.server_test_accuracy)<=.05
        with np.load(root/'auxiliary_samples'/f'round{rid:02d}.npz') as x:
            h=np.clip(x['entropy'].astype(float)/math.log(10),0,1);ids=x['client_id']
        stats=c.observe(rid,{i:h[ids==i] for i in range(10)})
        cr=client[client['round']==rid].sort_values('client_id')
        observations={}
        for i,r in enumerate(cr.itertuples()):
            close(r.a_i,plan.a[i]);close(r.r_i,plan.rates[i]);close(r.d1_proposed_budget,c.applied_budgets[i])
            observations[i]=Observation(r.total_sd_count,float(h[ids==i].sum()*math.log(10)),
                stats[i]['high_entropy_count'],r.client_completion_time,r.queue_waiting_time,'virtual')
            assert r.applied_extra_budget==0 and pd.isna(r.applied_cap)
        c.finish_round(rid,observations)
        jobs=read(raw/'jobs.json')
        assert len(jobs)==(20 if expected==3 else 240)
        assert sum(j['server_samples'] for j in jobs)==int(tx[tx['round']==rid].iloc[0].selected_samples)
        if method=='A2':
            with np.load(root/'auxiliary_samples'/f'round{rid:02d}.npz') as x:
                # The full saved selection masks are audited against stable top-k per job.
                for j in jobs:
                    cid=j['client_id'];bid=j['job_id'][2]
                    mask=(x['client_id']==cid)&(x['local_batch_index']==bid)
                    assert int(mask.sum())==j['samples']
                    chosen=indices(x['entropy'][mask],plan.rates[cid],'entropy_only',j['job_id'])
                    assert np.flatnonzero(x['selected'][mask]).tolist()==chosen.tolist()
        if method=='A0':
            old=Path('/workspace/HSFL/src/results/20261121_budget_straggler_mitigation')/('smoke' if expected==3 else 'main')/'seed42/MAX'
            oldacc=pd.read_csv(old/'training_accuracy.csv',float_precision='round_trip').iloc[rid-1]
            close(row.server_test_accuracy,oldacc.server_test_accuracy)
            close(row.cumulative_training_fedavg_s,oldacc.cumulative_training_fedavg_s)
    result=dict(status='passed',method=method,rounds=expected,primary='Early-Exit',
                old_A0_full_server_replay='exact accuracy and virtual time' if method=='A0' else None)
    (root/'audit.json').write_text(json.dumps(result,indent=2))
    print(result)


if __name__=='__main__':
    import sys
    audit(Path(sys.argv[1]),int(sys.argv[2]))
