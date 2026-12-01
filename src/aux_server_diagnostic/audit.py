from pathlib import Path
import json
import numpy as np
import pandas as pd
from early_exit_d.audit import audit as original_audit


def audit(run,rounds):
    original_audit(run,rounds)
    old=Path('/workspace/HSFL/src/results/20261124_early_exit_new_d_attempt02')/('smoke' if rounds==3 else 'main')/'seed42/A2'
    current=pd.read_csv(run/'training_accuracy.csv',float_precision='round_trip')
    reference=pd.read_csv(old/'training_accuracy.csv',float_precision='round_trip')
    for name in ['server_test_accuracy','early_exit_accuracy','local_only_accuracy','server_offloading_ratio','cumulative_training_fedavg_s','server_samples']:
        assert np.allclose(current[name],reference[name],rtol=0,atol=1e-9),name
    for rid in range(1,rounds+1):
        now=json.loads((run/'rounds'/f'{rid:02d}'/'early_exit.json').read_text())
        prev=json.loads((old/'rounds'/f'{rid:02d}'/'early_exit.json').read_text())
        assert now['global_backbone_sha256']==prev['global_backbone_sha256']
        assert now['auxiliary_sha256']==prev['auxiliary_sha256']
        with np.load(run/'test_predictions'/f'round{rid:03d}.npz') as x:
            assert len(x['label'])==10000 and len(np.unique(x['sample_id']))==10000
            ac=x['auxiliary_prediction']==x['label'];sc=x['server_prediction']==x['label']
            low=x['entropy']<=.5
            assert np.array_equal(low,x['accepted'])
            assert np.allclose(x['entropy'],(-np.sum((p:=np.exp(x['auxiliary_logits']-x['auxiliary_logits'].max(1,keepdims=True)))/p.sum(1,keepdims=True)*np.log(np.maximum(p/p.sum(1,keepdims=True),1e-12)),axis=1))/np.log(10),atol=2e-6)
            assert (ac&low).sum()==now['system']['accepted_correct']
            assert (sc&~low).sum()==now['system']['routed_correct']
            assert sum(int(mask.sum()) for mask in [ac&sc,ac&~sc,~ac&sc,~ac&~sc])==10000
    assert (run/'final_inference_checkpoint.pt').is_file()
    result=dict(status='passed',rounds=rounds,original_A2_accuracy_clock_model_hashes_exact=True,paired_Test_samples=rounds*10000)
    (run/'paired_audit.json').write_text(json.dumps(result,indent=2));print(result)


if __name__=='__main__':
    import sys
    audit(Path(sys.argv[1]),int(sys.argv[2]))
