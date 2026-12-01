import numpy as np
import pytest
from adaptive_sd.controller import Settings,Controller as Legacy,Observation
from phase_d.controller import Controller
from phase_d.otsu import analyze,CENTERS,EDGES
CFG=Settings().variant('D')
def feed(c,rid,arrays):
    stats=c.observe(rid,{i:np.asarray(x,dtype=float) for i,x in enumerate(arrays)})
    obs={i:Observation(len(x),float(np.asarray(x).sum()),stats[i]['high_entropy_count'],float(i+1),0.,'virtual') for i,x in enumerate(arrays)}
    return c.finish_round(rid,obs),obs
@pytest.mark.parametrize('values',[[.01]*100+[.9]*100,list(np.linspace(0,1,301)),[.1,.2,.3,.7,.9]*40])
def test_otsu_independent_brute(values):
    a=analyze(values);hist=np.histogram(values,bins=EDGES)[0];scores=[]
    for cut in range(256):
        n0=hist[:cut+1].sum();n1=hist[cut+1:].sum()
        if not n0 or not n1:scores.append(-np.inf);continue
        m0=(hist[:cut+1]*CENTERS[:cut+1]).sum()/n0;m1=(hist[cut+1:]*CENTERS[cut+1:]).sum()/n1
        scores.append((n0/len(values))*(n1/len(values))*(m0-m1)**2)
    best=np.max(scores);ties=np.flatnonzero(np.isclose(scores,best,rtol=0,atol=1e-14))
    assert np.isclose(a['threshold'],CENTERS[ties[0]]) and not a['fallback']
@pytest.mark.parametrize('v',[.1,.5,.9])
def test_fallback_low_high(v):
    a=analyze([v]*200);assert a['fallback'] and a['threshold']==.5
    assert int((np.array([v]*200)>a['threshold']).sum())==(200 if v>.5 else 0)
@pytest.mark.parametrize('values',[[],[np.nan],[np.inf],[-.01],[1.01],[[.1,.2]]])
def test_invalid(values):
    with pytest.raises(ValueError):analyze(values)
def test_nearly_constant_and_one_bin():
    assert analyze([.1,.1+1e-10])['fallback']
    assert analyze([.1001,.1002])['fallback']
def test_d0_exact_legacy_all20rounds():
    old=Legacy(10,CFG,'virtual');new=Controller(10,CFG,'virtual','D0')
    for rid in range(1,21):
        assert old.start_round(rid)==new.start_round(rid)
        arrays=[np.r_[np.full((rid*i*7)%101,.8),np.full(101-(rid*i*7)%101,.2)] for i in range(10)]
        rows,obs=feed(new,rid,arrays);expected=old.finish_round(rid,obs)
        for a,b in zip(rows,expected):assert all(a[k]==v for k,v in b.items())
@pytest.mark.parametrize('policy',['D0','D1','D2','D3'])
def test_warmup_causality_bounds(policy):
    c=Controller(10,CFG,'virtual',policy)
    for rid in range(1,21):
        plan=c.start_round(rid)
        assert plan.observed_through_round==rid-1 and all(.2<=r<=1 for r in plan.rates)
        if rid<=2:assert plan.rates==(1.,)*10
        with pytest.raises(ValueError):c.start_round(rid+1)
        arrays=[np.r_[np.full(50,.1+.001*rid),np.full(50,.9-.01*rid)] for _ in range(10)]
        rows,_=feed(c,rid,arrays)
        for row in rows:
            assert abs(row['b_applied']-row['b_previous'])<=.1+1e-12
            if rid==1:assert row['b_ema'] is None and not row['budget_active']
            if rid==2:assert row['b_ema']==row['b_raw'] and row['budget_active']
@pytest.mark.parametrize('policy',['D1','D2','D3'])
def test_client_independence(policy):
    c=Controller(10,CFG,'virtual',policy)
    for rid in range(1,12):
        plan=c.start_round(rid);arrays=[np.full(100,.9 if i==0 else .1) for i in range(10)];feed(c,rid,arrays)
    assert plan.rates[0]==1. and plan.rates[1]==pytest.approx(.2)
def test_dynamic_vs_reference_threshold():
    cs=[Controller(10,CFG,'virtual',p) for p in ('D2','D3')];thresholds=[]
    for rid in range(1,4):
        current=[]
        for c in cs:
            c.start_round(rid);arrays=[np.r_[np.full(50,.2/rid),np.full(50,.9/rid)] for _ in range(10)]
            st=c.observe(rid,dict(enumerate(arrays)));current.append(st[0]['threshold'])
            obs={i:Observation(100,1.,st[i]['high_entropy_count'],1.,0.,'virtual') for i in range(10)};c.finish_round(rid,obs)
        thresholds.append(current)
    assert thresholds[0][0]==thresholds[0][1] and thresholds[2][0]<thresholds[0][0] and thresholds[2][1]==thresholds[0][1]
def test_budget_ema_recovery():
    c=Controller(10,CFG,'virtual','D1')
    history=[]
    for rid in range(1,22):
        plan=c.start_round(rid);history.append(plan.rates[0]);feed(c,rid,[np.full(100,.1 if rid<12 else .9) for _ in range(10)])
    assert min(history)<.3 and history[-1]>min(history)
