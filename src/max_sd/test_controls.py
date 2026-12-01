"""Model-free independent checks of max feedback, warmup and budget scope."""
import math
import numpy as np
import pytest
from adaptive_sd.controller import Settings,Observation
from phase_d.controller import Controller as DOnly
from max_sd.controller import Controller

@pytest.mark.parametrize('policy',['D0','D1','D2','D3'])
def test_independent_twenty_round_recurrence(policy):
    cfg=Settings().variant('E');c=Controller(10,cfg,'virtual',policy)
    ref=DOnly(10,cfg.variant('D'),'virtual',policy);a=[1.]*10
    for rid in range(1,21):
        p=c.start_round(rid);b=ref.start_round(rid)
        assert p.a==tuple(a)
        assert p.rates==tuple(max(x,y) for x,y in zip(a,b.rates))
        if rid<=2:assert p.rates==(1.,)*10
        arrays={i:np.r_[np.full(20+i,.8 if rid<8 else .3),np.full(80-i,.05)] for i in range(10)}
        stats=c.observe(rid,arrays);assert stats==ref.observe(rid,arrays)
        times=[1.+i*(.7 if rid%2 else .3) for i in range(10)]
        obs={i:Observation(100,float(arrays[i].sum()),stats[i]['high_entropy_count'],times[i],0.,'virtual') for i in range(10)}
        rows=c.finish_round(rid,obs);old=ref.finish_round(rid,obs)
        for i in range(10):
            raw=a[i]*math.sqrt(min(times)/times[i])
            a[i]=min(max(raw,max(.1,a[i]-.1)),min(1.,a[i]+.1))
            assert rows[i]['a_applied']==a[i]
            for key in ('b_raw','b_ema','b_applied','threshold'):
                assert rows[i][key]==old[i][key]
            assert .2<=p.rates[i]<=1.
    assert a[0]==1. and a[-1]<.2

def test_exact_max_and_budget_recovery():
    c=Controller(2,Settings().variant('E'),'virtual','D1')
    for rid in range(1,8):
        c.start_round(rid)
        x={0:np.full(100,.1),1:np.full(100,.1)}
        s=c.observe(rid,x)
        c.finish_round(rid,{i:Observation(100,10.,s[i]['high_entropy_count'],1.+i,0.,'virtual') for i in range(2)})
    c.time.a=[.3,.8];c.rates=[.6,.4]
    p=c.start_round(8)
    assert p.rates==(.6,.8)
    assert p.rates!=(.18,.32)
