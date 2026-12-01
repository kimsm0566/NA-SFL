"""Model-free budget, random-isolation and original-policy regression gates."""
import hashlib
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from phase25_selective import runtime
from phase25_selective.selection import MODES, budgets, indices

@pytest.mark.parametrize('n,expected', [(128, (26,21,5,13,13)), (56, (12,10,2,6,6))])
def test_mixing(n, expected):
    m,t80,r80,t50,r50=expected
    assert budgets('mix80',n,2)==(m,t80,r80)
    assert budgets('mix50',n,2)==(m,t50,r50)
    entropy=np.arange(n,dtype=float)[::-1];ce=np.zeros(n)
    for mode,t in [('mix80',t80),('mix50',t50)]:
        chosen=indices(mode,2,(2,4,7),ce,entropy)
        assert len(chosen)==len(set(chosen))==m
        assert set(range(t)) <= set(chosen)
        assert len(set(chosen)-set(range(t)))==m-t
        assert np.array_equal(chosen,np.sort(chosen))
        assert np.array_equal(indices(mode,1,(1,4,7),ce,entropy),np.arange(n))

@pytest.mark.parametrize('n',[128,56])
@pytest.mark.parametrize('mode',MODES)
def test_global_rng_independent(n,mode):
    before=np.random.get_state();a=indices(mode,2,(2,1,3),np.zeros(n),np.ones(n))
    after=np.random.get_state()
    assert all(np.array_equal(x,y) for x,y in zip(before,after))
    np.random.seed(998);np.random.random(500)
    assert np.array_equal(a,indices(mode,2,(2,1,3),np.zeros(n),np.ones(n)))

def test_original_seed42_exact():
    runtime.configure(42)
    path=Path('/workspace/HSFL/src/results/20261115_phase2_selective_sd/recovery_01/source/phase2_selective/selection.py')
    spec=importlib.util.spec_from_file_location('old_phase2_selection',path);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    rng=np.random.default_rng(91)
    for n in (128,56):
        ce,ent=rng.random(n),rng.random(n)
        for rid in (1,2,20):
            for cid in range(10):
                for mode in ('full','random','entropy'):
                    job=(rid,cid,3)
                    assert np.array_equal(indices(mode,rid,job,ce,ent),old.indices(mode,rid,job,ce,ent))
    digest=hashlib.sha256(':'.join(map(str,(42,'aux_initialization',3,'B'))).encode()).digest()
    assert runtime.seed('aux_initialization',3,'B')==int.from_bytes(digest[:8],'little')%(2**63-1)

@pytest.mark.parametrize('value',[42,43,44])
def test_seed_config(value):
    runtime.configure(value)
    from phase25_selective.train import config
    cfg=config('/tmp/phase25_metadata_only','mix80',2)
    assert cfg['seed']==value and cfg['network'] is cfg['compute_model'] is None
    ce=np.zeros(128);ent=np.ones(128)
    first=indices('random',2,(2,3,0),ce,ent)
    runtime.configure(42 if value!=42 else 43)
    assert not np.array_equal(first,indices('random',2,(2,3,0),ce,ent))
    runtime.configure(42)

def test_invalid():
    with pytest.raises(ValueError):runtime.configure(45)
    with pytest.raises(ValueError):indices('local_ce',2,(2,0,0),[0.],[0.])
    with pytest.raises(ValueError):indices('mix80',2,(2,0,0),[0.],[np.nan])
