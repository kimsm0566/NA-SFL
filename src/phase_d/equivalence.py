"""Exact D0 seed42 saved-output comparison against completed original D."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def check(new,old,output):
    new,old=Path(new),Path(old)
    for name in ('partition.json','initial_model_hashes.json','initial_evaluation.json'):
        assert json.loads((new/name).read_text())==json.loads((old/name).read_text()),name
    a=pd.read_csv(new/'training_accuracy.csv',float_precision='round_trip');b=pd.read_csv(old/'training_accuracy.csv',float_precision='round_trip')
    assert len(a)==len(b)
    cols=['round','server_test_accuracy','test_loss','auxiliary_accuracy','auxiliary_ce','auxiliary_entropy','original_samples','server_samples','server_steps','client_steps','cumulative_training_fedavg_s','cumulative_simulated_training_fedavg_s']
    assert np.array_equal(a[cols].values,b[cols].values)
    for rid in range(1,len(a)+1):
        assert json.loads((new/f'plan_round{rid:02d}.json').read_text())==json.loads((old/f'plan_round{rid:02d}.json').read_text())
        for name in ('jobs.json','server_inputs.json','resolved_system.json'):
            assert json.loads((new/'rounds'/f'{rid:02d}'/name).read_text())==json.loads((old/'rounds'/f'{rid:02d}'/name).read_text()),(rid,name)
        with np.load(new/'auxiliary_samples'/f'round{rid:02d}.npz') as x,np.load(old/'auxiliary_samples'/f'round{rid:02d}.npz') as y:
            assert set(x.files)==set(y.files)
            for key in x.files:assert np.array_equal(x[key],y[key]),(rid,key)
    result=dict(status='passed',rounds=len(a),exact_d0_oldD_plans_threshold05_payload_jobs_server_inputs_raw_aux_logits_selected_indices_test_loss_accuracy_virtual_time=True)
    p=Path(output);assert not p.exists();p.write_text(json.dumps(result,indent=2)+'\n');print(result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--new',required=True);p.add_argument('--old',required=True);p.add_argument('--output',required=True);a=p.parse_args();check(a.new,a.old,a.output)
