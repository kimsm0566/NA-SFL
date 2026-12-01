from utils.na_sfl_ratio_model import search_round_budget,network_scenarios

def test_slow_bottleneck_baseline_is_feasible():
    predict=lambda q,s:{'completion':{0:20 if q[0]==.1 else 20.5,1:10},'round_time':20 if q[0]==.1 else 20.5,'max_wait':0}
    plan=search_round_budget([0,1],[0],[.1,.2],{0:[128],1:[128]},predict,[{'name':'one'}],.03)
    assert plan['q'][0]==.2 and plan['constraint_satisfied']
    assert plan['scenario_baselines'][0]['round_time']==20
    assert plan['scenario_baselines'][0]['time_budget_s']==20.6

def test_same_scenario_baselines_are_used_for_all_constraints():
    def predict(q,s):
        fast=10 if s['name']=='small' else 100
        slow=.9*fast if q[0]==.1 else (11 if fast==10 else 102)
        return {'completion':{0:slow,1:fast},'round_time':max(slow,fast),'max_wait':0}
    plan=search_round_budget([0,1],[0],[.1,.2],{0:[128],1:[128]},predict,[{'name':'small'},{'name':'large'}],.03)
    assert plan['q'][0]==.1
    assert plan['candidates'][1]['feasible'] is False
    assert [r['round_time'] for r in plan['scenario_baselines']]==[10,100]

def test_balance_gap_precedes_round_time_on_equal_integer_count():
    def predict(q,s):
        slow=4 if q[0]==.1 else 9
        return {'completion':{0:slow,1:10},'round_time':10,'max_wait':0}
    plan=search_round_budget([0,1],[0],[.1,.2],{0:[2],1:[2]},predict,[{'name':'one'}],.03)
    assert plan['q'][0]==.2 and plan['objective']==1 and plan['balance_gap_s']==1

def test_scenarios_are_deterministic_bounded_and_client_generic():
    config={'n_clients':4,'slow_client_ids':[2],'network':{'fast_uplink_mbps':100,'fast_downlink_mbps':80,'slow_uplink_mbps':7,'slow_downlink_mbps':13,'round_rate_variation':.1,'rate_seed':9}}
    scenarios=network_scenarios(config,2)
    assert scenarios==network_scenarios(config,2) and len(scenarios)>=9
    for scenario in scenarios:
        for cid,rates in scenario['rates'].items():
            base=(7,13) if cid==2 else (100,80)
            assert .9*base[0]-1e-9<=rates['uplink_mbps']<=1.1*base[0]+1e-9
            assert .9*base[1]-1e-9<=rates['downlink_mbps']<=1.1*base[1]+1e-9
