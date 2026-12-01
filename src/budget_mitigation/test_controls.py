import math
import numpy as np
import pytest
from adaptive_sd.controller import Settings,Observation
from max_sd.controller import Controller as Original
from budget_mitigation.controller import Controller,METHODS,CAPS

@pytest.mark.parametrize('method',METHODS)
def test_hundred_round_independent_updates_and_resolution(method):
    cfg=Settings().variant('E');c=Controller(10,cfg,'virtual',method);old=Original(10,cfg,'virtual','D1')
    for rid in range(1,101):
        p=c.start_round(rid);ref=old.start_round(rid)
        if method=='MAX':assert p==ref
        for i in range(10):
            target=1. if rid<=2 or method=='B0' else p.a[i] if method=='B1' else c.applied_budgets[i] if method=='B2' else max(p.a[i],c.applied_budgets[i])
            if rid>=3 and method in CAPS and i<3:target=min(target,CAPS[method])
            assert p.rates[i]==target and .1<=target<=1
            assert .2<=c.applied_budgets[i]<=1
        x={i:np.r_[np.full(10+i,.8 if rid<40 else .7),np.full(90-i,.1)] for i in range(10)}
        stats=c.observe(rid,x);assert stats==old.observe(rid,x)
        obs={i:Observation(100,float(x[i].sum()),stats[i]['high_entropy_count'],2.+i*(.5 if rid%2 else 1.),0.,'virtual') for i in range(10)}
        rows=c.finish_round(rid,obs);refs=old.finish_round(rid,obs)
        for i in range(10):
            for k in ('a_raw','a_applied','b_raw','b_ema','b_applied'):assert rows[i][k]==refs[i][k]
            for B in (128,56):assert 1<=math.ceil(B*p.rates[i])<=B
        if method=='MAX':assert c.time.a==old.time.a and c.rates==old.rates

def test_cap_applied_after_max_and_not_to_internal_D():
    c=Controller(10,Settings().variant('E'),'virtual','CAP10')
    assert c.resolve(2,[.1]*10,[.2]*10)==(1.,)*10
    assert c.resolve(3,[.9]*10,[.2]*10)==(.1,.1,.1,.9,.9,.9,.9,.9,.9,.9)

def test_invalid_policy_rejected():
    with pytest.raises(ValueError):Controller(10,Settings().variant('E'),'virtual','E3')

def test_stable_tta_records_window_start_and_not_confirmation():
    import pandas as pd
    from budget_mitigation.report import tta
    a=pd.DataFrame(dict(round=list(range(1,8)),server_test_accuracy=[70,69,70,71,72,69,75],cumulative_training_fedavg_s=[10,20,30,40,50,60,70]))
    assert tta(a,70,1)==dict(reached=True,round=1,virtual_s=10.,confirmation_round=1)
    assert tta(a,70,3)==dict(reached=True,round=3,virtual_s=30.,confirmation_round=5)
    assert tta(a,75,3)['reached'] is False
