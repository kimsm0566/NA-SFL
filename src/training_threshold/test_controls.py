import math
import numpy as np
import pytest
from adaptive_sd.controller import Settings,Observation
from early_exit_d.controller import Controller
from training_threshold.metrics import rows

def test_d_threshold_and_c_ema_causality():
    for tau in [.05,.5]:
        cfg=Settings(entropy_threshold=tau).variant('E');c=Controller(10,cfg,policy='A2')
        for rid in range(1,101):
            plan=c.start_round(rid)
            if rid<=2:assert plan.rates==(1.,)*10
            assert plan.policy=='entropy_only' and all(.1<=v<=1 for v in plan.rates)
            x=np.array([0.,.05,.1,.5,.6,1.])
            e={i:x for i in range(10)};stats=c.observe(rid,e)
            expected=int((x>tau).sum())
            assert all(s['threshold']==tau and s['high_entropy_count']==expected for s in stats)
            obs={i:Observation(len(x),float(x.sum()*math.log(10)),expected,10.+i,0.,'virtual') for i in range(10)}
            d=c.finish_round(rid,obs)
            for r in d:
                assert r['b_raw']==expected/len(x)
                if rid>=2:
                    assert r['b_ema']==pytest.approx(.7*r['b_previous']+.3*r['b_raw'])
                    assert abs(r['b_applied']-r['b_previous'])<=.10000000001
                    assert r['next_transmission_ratio']==max(r['a_applied'],r['b_applied'])

def test_dual_threshold_boundary_joint_micro_and_rng():
    n=10;labels=np.zeros(n,int)
    aux=np.zeros((n,10));server=np.zeros((n,10))
    aux[:,0]=1;server[:,0]=1
    aux[1,0]=0;aux[1,1]=2
    server[2,0]=0;server[2,1]=2
    x=dict(auxiliary_logits=aux,server_logits=server,label=labels,
           entropy=np.array([.05,.1,.2,.5,.6,.7,.8,.9,.95,1.]),client_id=np.arange(10))
    state=np.random.get_state();r=rows(x,1);after=np.random.get_state()
    assert np.array_equal(state[1],after[1])
    low,high=[v for v in r if v['client_id']==-1]
    assert low['accepted']==1 and high['accepted']==4
    assert low['server_corrects_aux_errors']==low['server_breaks_aux_correct']==1
    assert low['ee_correct']==9 and high['ee_correct']==9
    assert any(v['accepted_local_accuracy'] is None for v in r)
    assert any(v['routed_server_accuracy'] is None for v in r)
