import pytest
from simulation.engine import JobSpec,simulate_round
from utils.na_sfl_ratio_model import fit_link,search_ratios,wire_sizes

def test_affine_fit_and_no_double_latency():
    fit=fit_link([100,200,400],[.11,.21,.41],[.12,.22,.42])
    assert fit['seconds_per_byte']==pytest.approx(.001)
    assert fit['fixed_s']==pytest.approx(.01)
    assert fit['tail_s']==pytest.approx(.01)

def test_direction_specific_sender_and_delivery():
    spec=lambda bid:JobSpec(0,bid,2,1,'slow',0,0,0,0,10,10,8,8,0,
                           upload_fixed_s=1,download_fixed_s=2,uplink_tail_s=3,downlink_tail_s=4)
    result=simulate_round([spec(0),spec(1)],'v6')
    j=result['jobs']
    assert j[1]['upload_start']==pytest.approx(j[0]['upload_serialization_end'])
    assert j[0]['upload_end']-j[0]['upload_serialization_end']==pytest.approx(3)
    assert j[0]['download_end']-j[0]['download_serialization_end']==pytest.approx(4)

def test_exhaustive_nonmonotone_does_not_assume_baseline_feasible():
    def predict(q):
        slow=q[0]; duration=10 if slow==.2 else 20
        return {'completion':{0:duration,1:10},'round_time':duration,'max_wait':0}
    got=search_ratios([0,1],[0],[.1,.2,.3],{0:[56],1:[56]},predict,.03)
    assert got['status']=='feasible' and got['q'][0]==.2
    assert got['objective']==12 and got['evaluations']==3

def test_infeasible_falls_back_with_truthful_constraint():
    predict=lambda q:{'completion':{0:20,1:10},'round_time':20,'max_wait':0}
    got=search_ratios([0,1],[0],[.1,.2],{0:[128],1:[128]},predict,.03)
    assert got['status']=='infeasible_on_grid' and got['q'][0]==.1
    assert got['constraint_satisfied'] is False

def test_wire_count_contains_proto_only_on_slow_and_header():
    row={'run_id':'test','round':1,'client_id':0,'batch_index':0,'samples':128,'proto_class_ids':[0,1]}
    sizes=wire_sizes(row,13,[128,16,16],True,42)
    assert sizes[0]>15*131072 and sizes[1]>15*131072
    fast=wire_sizes(row,128,[128,16,16],False,42)
    assert fast[0]>128*131072 and fast[0]<129*131072
