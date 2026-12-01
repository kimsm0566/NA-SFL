"""Reconstruct final inference models and reproduce the saved Test logits."""
from pathlib import Path
import json
import numpy as np
import torch
from phase25_selective.admission import admit


def replay(run):
    admit(run/'checkpoint_replay_admission.json')
    from adaptive_sd.train import attach,build_owner
    from adaptive_sd.controller import Settings
    from phase25_selective import runtime
    from data.na_sfl_data import load_local_cifar10
    from early_exit_d.evaluation import evaluate
    from utils.na_sfl_async_resources import close_async_resources
    runtime.configure(42)
    checkpoint=torch.load(run/'final_inference_checkpoint.pt',map_location='cpu',weights_only=False)
    cfg=json.loads((run/'config.json').read_text());dest=run/'checkpoint_replay';dest.mkdir(exist_ok=False)
    settings=Settings(**checkpoint['settings'])
    owner=attach(build_owner(cfg,dest),settings)
    try:
        for node in owner.clients:
            node.model.load_state_dict(checkpoint['global_client'])
            node.observer.load_state_dict(checkpoint['auxiliary'][node.client_id])
        owner.server.model.load_state_dict(checkpoint['server'])
        rid=checkpoint['round'];(dest/'rounds'/f'{rid:02d}').mkdir(parents=True)
        data=load_local_cifar10(cfg['data_path'])
        metrics=evaluate(owner,data[2],data[3],checkpoint['test_partition'],rid,dest)
        original=json.loads((run/'rounds'/f'{rid:02d}'/'early_exit.json').read_text())['system']
        assert metrics==original
        with np.load(run/'test_predictions'/f'round{rid:03d}.npz') as a,np.load(dest/'test_predictions'/f'round{rid:03d}.npz') as b:
            errors={}
            for key in a.files:
                if key.endswith('logits') or key=='entropy':
                    delta=float(np.max(np.abs(a[key]-b[key])));assert delta<=2e-6,(key,delta);errors[key]=delta
                else:assert np.array_equal(a[key],b[key]),key
        report=dict(status='passed',round=rid,Test_samples=10000,integer_metrics_exact=True,max_tensor_errors=errors)
        (dest/'review.json').write_text(json.dumps(report,indent=2));print(report)
    finally:close_async_resources(owner)


if __name__=='__main__':
    import sys
    replay(Path(sys.argv[1]))
