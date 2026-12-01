from collections import Counter
import pytest
from utils.na_sfl_ratio_policy import ceil_count, StratifiedSampler, sample_loss_weights, uniform_indices

def test_ceil_partial_and_no_extra_scaling():
    assert [ceil_count(b,q) for b,q in [(128,.1),(56,.1),(56,.2),(128,1)]] == [13,6,12,128]
    for value in [0,-.1,1.1,float('nan'),True]:
        with pytest.raises(ValueError): ceil_count(128,value)

def test_exact_budget_capacity_and_dedicated_randomness():
    labels=[0]*80+[1]*30+[2]*15+[3]*3
    sampler=StratifiedSampler(42)
    indices=sampler.select(labels,13,(2,0,0))
    assert len(indices)==len(set(indices))==13
    assert set(labels[i] for i in indices)=={0,1,2,3}
    assert Counter(labels[i] for i in indices)=={0:7,1:3,2:2,3:1}
    assert indices==StratifiedSampler(42).select(labels,13,(2,0,0))
    assert sampler.select(labels,128,(2,0,1))==list(range(128))

def test_missing_class_rotation_and_capacity():
    sampler=StratifiedSampler(2)
    covered=[]
    for k in range(3): covered.extend(sampler.select([0,1,2,3,4,5],2,(2,0,k)))
    assert set(covered)==set(range(6))
    assert len(sampler.select([0,1,1,1],3,(2,0,3)))==3

def test_weight_mass_full_and_missing():
    assert sample_loss_weights([0,1],[8,2],[0,0,1])==pytest.approx([.4,.4,.2])
    assert sample_loss_weights([0,1],[8,2],[0,0])==pytest.approx([.4,.4])
    assert sample_loss_weights([0,1],[2,1],[0,0,1])==pytest.approx([1/3]*3)
    with pytest.raises(ValueError): sample_loss_weights([0,1],[1,2],[0,0])

def test_uniform_reproducibility_and_boundaries():
    assert len(uniform_indices(56,.2,42,(2,0,0)))==12
    assert uniform_indices(128,.3,42,(2,0,0))==uniform_indices(128,.3,42,(2,0,0))
    assert uniform_indices(56,1,42,(2,0,0))==list(range(56))
