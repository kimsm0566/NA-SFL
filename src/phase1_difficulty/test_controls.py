"""Model-free checks of diagnostic budgets, ranks, ties and configuration."""
import ast
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from phase1_difficulty.analyze import rank_top,rho,batch_probe,recall_group

@pytest.mark.parametrize('n,k',[(128,26),(56,12),(10,2),(8,2)])
def test_top_budget_and_random_expectation(n,k):
    scores=np.arange(n,dtype=float)
    g=pd.DataFrame(dict(sample_id=np.arange(n),server_ce=scores,
        aux_a_ce=scores,aux_b_ce=-scores,aux_a_entropy=scores,aux_b_entropy=-scores,
        round=1,client_id=0,local_batch_index=0))
    b=batch_probe(g)
    assert b['k']==k and b['aux_a_ce_hits']==k and b['aux_b_ce_hits']==0
    assert b['random_expected_recall']==k/n
    assert b['random_hits'].min()>=0 and b['random_hits'].max()<=k
    assert recall_group([b],'aux_a_ce')[0]==1.
    assert np.array_equal(b['random_hits'],batch_probe(g)['random_hits'])

def test_rank_ties_use_sample_id():
    assert rank_top([1,1,1],[8,3,5],2).tolist()==[1,2]

@pytest.mark.parametrize('scores',[[1,float('nan')],[float('inf'),1]])
def test_nonfinite_ranking_rejected(scores):
    with pytest.raises(ValueError):rank_top(scores,[0,1],1)

def test_constant_spearman_is_unmeasured():
    assert rho([1,1],[1,2]) is None
    assert rho([1],[1]) is None
    assert rho([1,2,3],[3,2,1])==-1.

def test_source_uses_original_server_forward_once():
    code=(Path(__file__).parent/'probe.py').read_text()
    tree=ast.parse(code)
    server=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ProbeServer')
    assert 'super().process(job_id,activation,labels,return_cut_gradient=True)' in ast.unparse(server).replace(' ','')
    assert 'requires_grad_(diagnose)' in code and 'autograd.grad(loss,leaf,retain_graph=True)' in code

def test_phase1_config_forbids_simulation_and_sampling(tmp_path):
    from phase1_difficulty.train import config
    c=config(tmp_path)
    assert (c['model'],c['cut'],c['n_clients'],c['samples_per_client'],c['batch_size'],c['rounds'])==('resnet18_cifar',2,10,3000,128,20)
    assert c['compute_model'] is c['network'] is None and not any(c['client_compute_seconds'].values())
    assert c['method']=='splitfedv2' and c['aux_client_count']==0 and not c['auxiliary_fedavg']
    assert c['server_policy']=='individual' and c['seed']==42 and c['dirichlet_alpha']==.1
