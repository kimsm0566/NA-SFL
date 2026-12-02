"""pytest -q fedoptima_vt_20261202/tests.py  (GPU-free except where noted)."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pytest
import torch
from fedoptima_vt_20261202.config import V2_INPUTS,SETTINGS,FEDOPTIMA_ROOT
from fedoptima_vt_20261202.cost import Costs,profile_auxiliary
from fedoptima_vt_20261202.events import Simulator,NullExecutor,counter_batch,fedasync_alpha


def _system():return json.loads((V2_INPUTS/'system.json').read_text())


def _sim(rounds=3,executor=None):
    s=_system();c=Costs(s,profile_auxiliary());x=executor or NullExecutor()
    return Simulator(c,x,sizes=SETTINGS['sizes'],rounds=rounds,max_round_link=len(s['round_links'])),x


def test_event_order_determinism():
    a,xa=_sim();b,xb=_sim();ha=a.run();hb=b.run()
    assert a.trace==b.trace and xa.log==xb.log
    assert json.dumps(ha,sort_keys=True)==json.dumps(hb,sort_keys=True)
    times=[t for t,_ in a.trace];assert times==sorted(times)


def test_visit_accounting():
    sim,_=_sim(rounds=5);h=sim.run()
    for k,r in enumerate(h,1):
        assert 30000*k<=r['cumulative_visits']<30000*k+128
        assert sum(r['visits'])==r['cumulative_visits']-(h[k-2]['cumulative_visits'] if k>1 else 0)
    # one aggregation per client epoch (24 iterations = 3000 samples)
    assert sum(r['aggregations'] for r in h)<=sum(sum(r['epochs_done']) for r in h)


def test_counter_scheduler_fairness():
    buffers=[[['a',0,128]],[['b',0,128]],[['c',0,56]],[]];counter=[300,128,56,0]
    parts=counter_batch(buffers,counter,128)
    # min counter with data first (client 2: 56), then client 1 (128) for the remaining 72
    assert [(c,o,n) for c,_,o,n in parts]==[(2,0,56),(1,0,72)]
    assert buffers[1]==[['b',72,56]] and buffers[2]==[] and buffers[0]==[['a',0,128]]
    assert counter_batch([[['x',0,100]]],[0],128) is None
    # tie on counter -> lowest client id (list.index(min))
    parts=counter_batch([[['a',0,128]],[['b',0,128]]],[5,5],128);assert parts[0][0]==0


def test_fedasync_weights():
    assert fedasync_alpha(0)==(.9,1) and fedasync_alpha(4)==(.9,1)
    a,s=fedasync_alpha(5);assert s==pytest.approx(1/11) and a==pytest.approx(.9/11)
    a,s=fedasync_alpha(9);assert s==pytest.approx(1/51)
    from fedoptima_vt_20261202.learning import fedasync_merge
    g={'w':torch.zeros(3),'n':torch.tensor(10)};l={'w':torch.ones(3),'n':torch.tensor(20)}
    m=fedasync_merge(g,l,.9);assert torch.allclose(m['w'],torch.full((3,),.9)) and m['n'].item()==19 and m['n'].dtype==torch.int64


def test_server_and_credit_invariants():
    sim,x=_sim(rounds=2);h=sim.run()
    for r in h:
        assert sum(r['sd_consumed'])==r['server_steps']*128==r['server_samples']
        assert all(u>=0 for u in r['sd_uploaded'])
    # credit: never more than one SD upload of a client queued/in flight
    assert max(sim.sd_inflight)<=1


def test_aux_matches_reference():
    sys.path.insert(0,str(FEDOPTIMA_ROOT))
    from hsfl.model_data import AuxiliaryNetwork as Ref,make_models
    from fedoptima_vt_20261202.modules import AuxiliaryNetwork,initial_auxiliary
    assert [tuple(v.shape) for v in Ref().state_dict().values()]==[tuple(v.shape) for v in AuxiliaryNetwork().state_dict().values()]
    ref=make_models()['auxiliary_net'].state_dict();mine=initial_auxiliary(42).state_dict()
    assert all(torch.equal(ref[k],mine[k]) for k in ref)


def test_costs():
    s=_system();c=Costs(s,profile_auxiliary())
    assert c.sd_bytes(128)==128*131072+24+17*128
    assert c.server_step_s(128)>0 and c.aggregation_s()>0
    assert c.model_bytes()>s['client_model_state_bytes']


def test_stop_virtual_time_and_trace_cycling():
    s=_system();c=Costs(s,profile_auxiliary());x=NullExecutor()
    sim=Simulator(c,x,sizes=SETTINGS['sizes'],rounds=10**6,max_round_link=len(s['round_links']),stop_time=60.)
    h=sim.run();assert h[-1]['virtual_cumulative_time']>=60. and h[-2]['virtual_cumulative_time']<60. and h[-1]['final']
    sim.visits=30000*150-1;assert sim.link_round()==50  # round 150 -> trace 50
    # first 100 rounds identical to a plain 100-round run
    a,_=_sim(rounds=3);b=Simulator(c,NullExecutor(),sizes=SETTINGS['sizes'],rounds=10**6,max_round_link=100,stop_time=1e9)
    b.rounds=3;ha=a.run();hb=b.run()
    assert [r['virtual_cumulative_time'] for r in ha]==[r['virtual_cumulative_time'] for r in hb]
