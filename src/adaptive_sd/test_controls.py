"""Model-free regression, causality and guard tests; never CPU model learning."""
from dataclasses import FrozenInstanceError,replace
import math
import numpy as np
import pytest
from adaptive_sd.controller import Controller,Settings,Observation,TimeBalancer,GlobalBudget
from adaptive_sd.selection import counts,indices
from phase25_selective.selection import indices as old_indices
from phase25_selective import runtime

def obs(times=(1.,2.,4.),high=(5,5,5),clock='wall'):
    return {cid:Observation(10,7.,high[cid],time,0.,clock) for cid,time in enumerate(times)}

def test_round_sequence_causal_and_delayed_global():
    cfg=Settings(time_balance_eta=1.,max_a_change_per_round=1.,max_budget_change_per_round=.1,budget_ema_alpha=1.)
    c=Controller(3,cfg);p1=c.start_round(1);assert p1.rates==(1.,1.,1.) and p1.b==1.
    with pytest.raises(FrozenInstanceError):p1.b=.1
    with pytest.raises(ValueError):c.start_round(2)
    with pytest.raises(ValueError):c.finish_round(1,{0:obs()[0]})
    c.finish_round(1,obs(high=(0,0,0)));p2=c.start_round(2)
    assert p2.rates==(1.,.5,.25) and p2.b==1. and p2.observed_through_round==1
    c.finish_round(2,obs(high=(0,0,0)));p3=c.start_round(3)
    assert p2.b==1. and p2.rates==(1.,.5,.25)  # Old plans are not mutated.
    assert p3.b==pytest.approx(.9) and p3.rates[0]==pytest.approx(.9)

def test_global_budget_recovery_and_monotone_ablation():
    cfg=Settings(budget_ema_alpha=1.,max_budget_change_per_round=.1)
    for recover in (True,False):
        b=GlobalBudget(replace(cfg,allow_budget_recovery=recover));row=b.update([0.,0.],3)
        assert row['b_raw']==.2 and row['b_clipped']==.2 and b.b==pytest.approx(.9)
        b.update([1.,1.],4)
        assert b.b==pytest.approx(1. if recover else .9)

def test_smoothing_floors_and_factor_recovery():
    c=Settings(time_ema_alpha=.5,max_a_change_per_round=.1,allow_factor_recovery=True,factor_recovery_patience=1)
    a=TimeBalancer(2,c);r=a.update([1.,100.],[0,0])
    assert a.a==[1.,.9] and r[1]['a_raw']==pytest.approx(.1)
    for _ in range(30):a.update([1.,100.],[0,0])
    assert a.a[1]>=c.a_min and a.floor_streak[1]>0
    a.ema=[1.,1.];r=a.update([1.,1.],[0,2])
    assert r[1]['factor_restored'] and a.a[1]>.1

def test_entropy_uses_round_visits_and_no_clock_mixing():
    c=Controller(2,Settings());c.start_round(1)
    bad={0:Observation(100,50.,50,1.,0.),1:Observation(10,5.,10,2.,0.,'virtual')}
    with pytest.raises(ValueError):c.finish_round(1,bad)
    bad[1]=replace(bad[1],clock='wall');rows=c.finish_round(1,bad)
    assert rows[0]['high_entropy_ratio']==.5 and rows[1]['high_entropy_ratio']==1.
    assert rows[0]['b_raw']==pytest.approx(.95)

@pytest.mark.parametrize('n',[128,56])
@pytest.mark.parametrize('rate',[.1,.2,.37,.99,1.])
def test_variable_selection_counts_no_duplicate(n,rate):
    for policy in ('mix80','entropy_only','random_only'):
        entropy=np.linspace(0,1,n);m,top,r=counts(n,rate,policy)
        chosen=indices(entropy,rate,policy,(2,0,0))
        assert len(chosen)==len(set(chosen))==math.ceil(rate*n)==m
        assert np.array_equal(chosen,np.sort(chosen))
        assert set(np.argsort(-entropy,kind='stable')[:top])<=set(chosen)
        assert len(set(chosen)-set(np.argsort(-entropy,kind='stable')[:top]))==r

@pytest.mark.parametrize('seed',[42,43,44])
def test_fixed_point_two_control_equivalence_and_rng(seed):
    runtime.configure(seed);rng=np.random.default_rng(91)
    for n in (128,56):
        ent=rng.random(n);state=np.random.get_state()
        for policy,old in [('mix80','mix80'),('entropy_only','entropy'),('random_only','random')]:
            for cid in range(10):
                job=(2,cid,2)
                assert np.array_equal(indices(ent,.2,policy,job),old_indices(old,2,job,np.zeros(n),ent))
        assert all(np.array_equal(x,y) for x,y in zip(state,np.random.get_state()))
    runtime.configure(42)

def test_half_up_and_strict_entropy_threshold():
    assert counts(128,.2)==(26,21,5) and counts(56,.2)==(12,10,2)
    assert counts(128,1/128)==(1,1,0)
    assert int((np.array([.4,.5,.6])>.5).sum())==1

@pytest.mark.parametrize('variant',list('ABCDEFG'))
def test_ablations(variant):
    cfg=Settings().variant(variant);c=Controller(3,cfg);c.start_round(1);c.finish_round(1,obs());p=c.start_round(2)
    if variant=='A':assert p.rates==(1.,1.,1.)
    if variant=='B':assert p.rates==(.2,.2,.2)
    if variant in ('C','E','F','G'):assert p.rates[0]>p.rates[-1] and p.b==1.
    if variant=='D':assert p.rates==(1.,1.,1.)

@pytest.mark.parametrize('changes',[{'r_min':0.},{'a_min':2.},{'budget_start_round':1},{'time_balance_eta':float('nan')},{'backbone_aux_loss_enabled':True},{'server_gradient_enabled':False}])
def test_invalid_settings(changes):
    with pytest.raises(ValueError):Settings(**changes)

def test_existing_virtual_fcfs_callbacks_and_clock():
    from adaptive_sd.reference_engine import JobSpec,simulate_round
    calls=[]
    class Trace:
        def begin_group(self,rows,now):assert len(rows)==1
        def forward(self,row):calls.append(('forward',row['client_id'],row['batch_id']))
        def server(self,row):calls.append(('server',row['client_id'],row['batch_id']))
        def backward(self,row):calls.append(('backward',row['client_id'],row['batch_id']))
        def optimizer(self,rows,now):calls.append(('step',rows[0]['client_id'],rows[0]['batch_id']))
    specs=[JobSpec(cid,bid,128,0,'fast',.1,.1,.01,.3,1024,1024,10,20,0.) for cid in range(3) for bid in range(2)]
    r=simulate_round(specs,'v5',executor=Trace());jobs=sorted(r['jobs'],key=lambda j:j['server_version_before'])
    assert len(calls)==24 and [j['client_id'] for j in jobs[:3]]==[0,1,2]
    assert all(j['upload_end']<=j['server_processing_start']<=j['server_processing_end']<=j['download_end'] for j in jobs)
    assert r['metrics']['queue_time_weighted_average']>0
