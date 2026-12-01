"""Average the Aux like the Backbone: sample-weighted, BN stats included, Adam reset."""
import torch
from models.model import average_states
from utils.sflv2 import _optimizer
from nasfl_align_20261130.modules import fixed_keys

def average_auxiliaries(clients,weights,optimizer_config):
    states=[{k:v.detach().cpu().clone() for k,v in n.observer.state_dict().items()} for n in clients]
    fixed=fixed_keys(states[0])
    for s in states[1:]:
        for k in fixed:assert torch.equal(s[k],states[0][k]),k
    averaged=average_states([{k:v for k,v in s.items() if k not in fixed} for s in states],weights)
    averaged.update({k:states[0][k] for k in fixed})
    for n in clients:
        n.observer.load_state_dict(averaged,strict=True)
        n.observer_optimizer=_optimizer(n.observer,optimizer_config)
    return dict(keys=len(averaged),fixed_keys=fixed,weights=list(weights))
