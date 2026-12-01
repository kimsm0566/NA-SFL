"""Model-free budgets/ranking/RNG and fixed-configuration controls."""
import numpy as np
import pytest
from phase2_selective.selection import indices,MODES

@pytest.mark.parametrize('n,k',[(128,26),(56,12)])
@pytest.mark.parametrize('mode',MODES)
def test_warmup_and_budget(n,k,mode):
    ce=np.arange(n,dtype=float);ent=ce[::-1].copy()
    assert np.array_equal(indices(mode,1,(1,0,0),ce,ent),np.arange(n))
    chosen=indices(mode,2,(2,0,0),ce,ent)
    assert len(chosen)==(n if mode=='full' else k)
    assert np.all(np.diff(chosen)>0) and chosen.min()>=0 and chosen.max()<n
    labels=np.arange(n)%10
    assert labels[chosen].tolist()==[int(labels[i]) for i in chosen]
    if mode=='local_ce':assert np.array_equal(chosen,np.arange(n-k,n))
    if mode=='entropy':assert np.array_equal(chosen,np.arange(k))

def test_ties_and_stateless_random():
    v=np.zeros(128);before=np.random.get_state()
    assert np.array_equal(indices('local_ce',2,(2,1,0),v,v),np.arange(26))
    a=indices('random',2,(2,1,0),v,v);b=indices('random',2,(2,1,0),v,v)
    assert np.array_equal(a,b) and not np.array_equal(a,indices('random',2,(2,2,0),v,v))
    after=np.random.get_state();assert before[0]==after[0] and np.array_equal(before[1],after[1]) and before[2:]==after[2:]

@pytest.mark.parametrize('bad',[[float('nan')],[float('inf')],[]])
def test_bad_scores(bad):
    with pytest.raises(ValueError):indices('local_ce',2,(2,0,0),bad,bad)

def test_config(tmp_path):
    from phase2_selective.train import config
    c=config(tmp_path,'local_ce')
    assert c['network'] is c['compute_model'] is None and c['method']=='splitfedv2'
    assert (c['n_clients'],c['samples_per_client'],c['batch_size'],c['rounds'],c['cut'])==(10,3000,128,20,2)
    assert c['dirichlet_alpha']==.1 and c['seed']==42 and c['server_policy']=='individual'
    assert not c['auxiliary_fedavg'] and c['phase2']['warmup_rounds']==1 and c['phase2']['server_gradient_scaling']==1.
