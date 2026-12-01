from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from lightweight_aux.audit import audit as architecture_audit
from training_threshold.metrics import rows

OLD=Path('/workspace/HSFL/src/results/20261125_lightweight_aux_gpu1_attempt03/recovery_01')
def read(p):return json.loads(p.read_text())

def audit(run,n):
    architecture_audit(run,n,'MLP128')
    cfg=read(run/'config.json');assert cfg['adaptive_sd']['settings']['entropy_threshold']==.05
    group='smoke' if n==3 else 'main';ref=OLD/group/'seed42/MLP128'
    assert read(run/'initial_model_hashes.json')==read(ref/'initial_model_hashes.json')
    assert read(run/'partition.json')==read(ref/'partition.json')
    assert read(run/'test_partition.json')==read(ref/'test_partition.json')
    assert cfg['adaptive_sd']['system']==read(ref/'config.json')['adaptive_sd']['system']
    dual=pd.read_csv(run/'dual_evaluation.csv',float_precision='round_trip')
    assert len(dual)==n*22
    decisions=pd.read_csv(run/'controller_decisions.csv',float_precision='round_trip')
    for rid in range(1,n+1):
        with np.load(run/'test_predictions'/f'round{rid:03d}.npz') as x:
            expected=rows(x,rid)
            actual=dual[dual['round']==rid].to_dict('records')
            for a,b in zip(actual,expected):
                for k,v in b.items():
                    if v is None:assert pd.isna(a[k])
                    else:assert math.isclose(a[k],v,abs_tol=1e-10,rel_tol=1e-10),(k,a[k],v)
            if rid<=2:
                with np.load(ref/'test_predictions'/f'round{rid:03d}.npz') as old:
                    for k in ['auxiliary_logits','server_logits','entropy','sample_id','client_id']:
                        assert np.array_equal(x[k],old[k]),(rid,k)
        now=read(run/'rounds'/f'{rid:02d}'/'jobs.json')
        old=read(ref/'rounds'/f'{rid:02d}'/'jobs.json')
        mapping={tuple(j['job_id']):j for j in old}
        for j in now:
            q=mapping[tuple(j['job_id'])]
            for k in ['input_sha256','sample_ids','labels']:assert j[k]==q[k],(rid,k)
        assert read(run/'rounds'/f'{rid:02d}'/'resolved_system.json')==read(ref/'rounds'/f'{rid:02d}'/'resolved_system.json')
        with np.load(run/'auxiliary_samples'/f'round{rid:02d}.npz') as x:
            h=np.clip(x['entropy'].astype(float)/math.log(10),0,1)
            for cid in range(10):
                mask=x['client_id']==cid
                d=decisions[(decisions.observed_round==rid)&(decisions.client_id==cid)].iloc[0]
                assert d.threshold==.05 and math.isclose(d.b_raw,float((h[mask]>.05).mean()),abs_tol=1e-12)
    result=dict(status='passed',rounds=n,architecture='MLP128',original_inputs_augmentation_trace_exact=True,
        initial_all_models_exact=True,first_two_round_logits_exact=True,
        dual_evaluation_integer_decomposition=True,configured_train_threshold=.05,
        original_visits=2560*n if n==3 else 30000*n,paired_Test_predictions=10000*n)
    (run/'threshold_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

if __name__=='__main__':
    import sys
    audit(Path(sys.argv[1]),int(sys.argv[2]))
