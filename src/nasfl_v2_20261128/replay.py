from pathlib import Path
import json
import os
import numpy as np
import torch
from phase25_selective.admission import admit
from phase1_difficulty.train import dump
from nasfl_v2_20261128.train import owner_for
from nasfl_v2_20261128.config import METHODS
from nasfl_v2_20261128.evaluation import evaluate
from utils.sflv2 import sflv2_fp32
from utils.na_sfl_async_resources import close_async_resources

def replay(run):
    admit();os.environ['HSFL_AUX_ARCH']='MLP128'
    checkpoint=torch.load(run/'final_inference_checkpoint.pt',map_location='cpu',weights_only=False)
    method=checkpoint['method'];rid=checkpoint['round'];dest=run/'checkpoint_replay';dest.mkdir(exist_ok=False)
    owner=owner_for(checkpoint['config'],dest,METHODS[method]['coupled'])
    try:
        for node in owner.clients:
            node.model.load_state_dict(checkpoint['global_client'])
            if not METHODS[method]['coupled']:node.observer.load_state_dict(checkpoint['auxiliary'][node.client_id])
        owner.server.model.load_state_dict(checkpoint['server'])
        from data.na_sfl_data import load_local_cifar10
        data=load_local_cifar10(checkpoint['config']['data_path'])
        with sflv2_fp32():metrics,_,_=evaluate(owner,data,checkpoint['test_partition'],METHODS[method]['coupled'],dest,rid)
        expected=json.loads((run/'summary.json').read_text())['final']
        assert all(v==expected[k] for k,v in metrics.items())
        with np.load(run/'test_predictions'/f'round{rid:03d}.npz') as a,np.load(dest/'test_predictions'/f'round{rid:03d}.npz') as b:
            errors={}
            for key in a.files:
                if 'logits' in key or key=='entropy':
                    error=float(np.max(np.abs(a[key]-b[key]))) if a[key].size else 0.
                    assert error<=2e-6,(key,error);errors[key]=error
                else:assert np.array_equal(a[key],b[key]),key
        dump(dest/'review.json',dict(status='passed',method=method,round=rid,integer_metrics_exact=True,max_errors=errors));print(metrics)
    finally:close_async_resources(owner)

if __name__=='__main__':
    import sys
    replay(Path(sys.argv[1]))
