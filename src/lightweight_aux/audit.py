from pathlib import Path
import json
import numpy as np
import pandas as pd
from early_exit_d.audit import audit as base_audit
from lightweight_aux.complexity import complexity


def audit(run,n,name):
    base_audit(run,n)
    root=run.parents[2]
    reference=Path('/workspace/HSFL/src/results/20261124_early_exit_new_d_attempt02/main/seed42/A2')
    assert json.loads((run/'partition.json').read_text())==json.loads((reference/'partition.json').read_text())
    initial=json.loads((run/'initial_model_hashes.json').read_text())
    assert initial['base']==json.loads((reference/'initial_model_hashes.json').read_text())['base']
    cost=complexity(name)
    cfg=json.loads((run/'config.json').read_text());s=cfg['adaptive_sd']['system']
    assert cfg['auxiliary_architecture']==name
    assert s['auxiliary_forward_flops_per_sample']==cost['forward_flops_per_sample']
    assert s['auxiliary_params']==cost['parameters']
    row_tables=[]
    for rid in range(1,n+1):
        with np.load(run/'test_predictions'/f'round{rid:03d}.npz') as x:
            assert len(x['label'])==10000 and np.unique(x['sample_id']).size==10000
            ac=x['auxiliary_prediction']==x['label'];sc=x['server_prediction']==x['label'];low=x['entropy']<=.5
            sys=json.loads((run/'rounds'/f'{rid:02d}'/'early_exit.json').read_text())['system']
            assert int((ac&low).sum())==sys['accepted_correct'] and int((sc&~low).sum())==sys['routed_correct']
            assert (x['auxiliary_logits'].argmax(1)==x['auxiliary_prediction']).all()
        jobs=json.loads((run/'rounds'/f'{rid:02d}'/'jobs.json').read_text())
        for j in jobs:
            B=j['samples'];expected=((1+s['backward_multiplier'])*B*(s['client_forward_flops_per_sample']+s['auxiliary_forward_flops_per_sample'])+s['adam_flops_per_param']*(s['client_params']+s['auxiliary_params']))/1.5e12
            assert abs(j['modeled_client_compute_s']-expected)<1e-10
    memory=json.loads((run/'auxiliary_memory.json').read_text())
    assert all(r['parameter_bytes']==4*cost['parameters'] for r in memory['clients'])
    assert all(r['optimizer_state_tensor_bytes']>=8*cost['parameters'] for r in memory['clients'])
    report=dict(status='passed',architecture=name,rounds=n,common_data_initial_backbone_server_exact=True,
        auxiliary_cost_charged_once_per_full_original_batch=True,paired_Test_samples=n*10000)
    (run/'architecture_audit.json').write_text(json.dumps(report,indent=2));print(report)


if __name__=='__main__':
    import sys
    audit(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
