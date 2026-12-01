import pytest
from utils.na_sfl_config import load_config
from utils.na_sfl_ratio_runtime import RatioController,fallback_plan,CalibrationIntegrityError
from utils.na_sfl_ratio_model import network_scenarios,control_plan

def config(**opts):
    return load_config('configs/na_sfl_pipeline_c.yaml',{'sd_ratio_optimization':{'enabled':True,**opts}})

def test_control_policy_and_separate_class_aware_loss():
    c=config(strategy='calibration_control')
    assert c['sd_ratio_optimization']['strategy']=='calibration_control'
    c=load_config('configs/na_sfl_pipeline_c.yaml',{'sd_ratio_optimization':{'enabled':True},'class_aware_sampling':{'enabled':True,'loss_normalization':'mean'}})
    assert c['class_aware_sampling']['loss_normalization']=='mean'
    with pytest.raises(ValueError):config(strategy='unknown')

def test_measured_scenario_center_no_double_scaling():
    c=config();measured={i:{'ul_mbps':7.+i,'dl_mbps':13.+i} for i in range(10)}
    scenarios=network_scenarios(c,2,measured=measured)
    assert scenarios[0]['rates'][0]=={'uplink_mbps':7.,'downlink_mbps':13.}
    assert scenarios[0]['rate_multipliers'][0]=={'uplink':1.,'downlink':1.}
    for s in scenarios:
        assert .9-1e-9<=s['rate_multipliers'][5]['uplink']<=1.1+1e-9

def test_fallback_and_control_are_truthful_base_plans():
    c=config();plan=fallback_plan(c,RuntimeError('calibration unavailable'))
    assert plan['q'][0]==.1 and plan['q'][1]==1.
    assert plan['fallback_reason']=='RuntimeError: calibration unavailable'
    assert plan['constraint_satisfied'] is None
    pred=lambda q,s:{'completion':{0:12.,1:10.},'round_time':12.,'max_wait':.3,'mean_wait':.1}
    p=control_plan([0,1],[0],{0:[128,56],1:[128,56]},pred,[{'name':'one'}],.03)
    assert p['objective']==19 and p['q'][0]==.1 and p['status']=='calibration_control'

def test_recoverable_plan_failure_falls_back_but_integrity_error_is_fatal():
    p=RatioController(config(),None)
    def broken(*args):raise RuntimeError('invalid timings')
    p._calibrate_and_plan=broken
    payload=p.initialize_plan(None,{},[])
    assert p.plan['status']=='fallback' and payload['plan']['fallback_reason'].startswith('RuntimeError:')
    def corrupt(*args):raise CalibrationIntegrityError('live state changed')
    p._calibrate_and_plan=corrupt
    with pytest.raises(CalibrationIntegrityError):p.initialize_plan(None,{},[])

def test_initial_prediction_failure_recovers_but_frozen_plan_stays_fixed(monkeypatch):
    p=RatioController(config(),None)
    p.plan={'q':{cid:(.3 if cid in [0,5] else 1.) for cid in range(10)}}
    p.calibration={'bad':'calibration'}
    def fail(*args,**kwargs):raise ValueError('invalid realized prediction')
    monkeypatch.setattr('utils.na_sfl_ratio_model.predict_round',fail)
    p.set_round(1)
    assert p.plan['q'][0]==.1 and p.calibration is None and p.last_prediction is None
    assert p.plan['fallback_reason']=='ValueError: invalid realized prediction'
    p.plan={'q':{cid:(.3 if cid in [0,5] else 1.) for cid in range(10)}};p.calibration={'bad':'calibration'}
    with pytest.raises(CalibrationIntegrityError):p.set_round(2)
    assert p.plan['q'][0]==.3

def test_valid_imported_fallback_shares_q_and_hash_without_calibration(tmp_path):
    import json,hashlib
    path=tmp_path/'fallback.json';identity={'known':'contract'}
    c=config(reuse_plan_path=str(path));p=RatioController(c,None)
    plan=fallback_plan(c,ValueError('timing fit'))
    path.write_text(json.dumps({'identity':identity,'plan':plan,'calibration':None,'server_probe':{'wall_s':None}}))
    p._identity=lambda *args:identity
    payload=p.initialize_plan(None,{'training_wall_s_debug_only':5},[])
    assert p.plan['q'][0]==.1 and p.calibration is None
    assert payload['server_probe']['reused_plan_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert payload['identity']==identity

def test_missing_import_provenance_is_fatal(tmp_path):
    path=tmp_path/'invalid.json';path.write_text('{}')
    p=RatioController(config(reuse_plan_path=str(path)),None);p._identity=lambda *args:{'known':'contract'}
    with pytest.raises(CalibrationIntegrityError):p.initialize_plan(None,{},[])

def test_malformed_probe_provenance_is_fatal(tmp_path):
    import json
    path=tmp_path/'bad_probe.json';c=config(reuse_plan_path=str(path));identity={'known':'contract'}
    path.write_text(json.dumps({'identity':identity,'plan':fallback_plan(c,ValueError('timing')),'calibration':None,'server_probe':None}))
    p=RatioController(c,None);p._identity=lambda *args:identity
    with pytest.raises(CalibrationIntegrityError):p.initialize_plan(None,{},[])

def test_nonfinite_baseline_never_becomes_feasible():
    from utils.na_sfl_ratio_model import search_round_budget
    for value in [float('inf'),float('nan'),0.]:
        pred=lambda q,s:{'completion':{0:value,1:value},'round_time':value,'max_wait':0.}
        with pytest.raises(ValueError):search_round_budget([0,1],[0],[.1,.2],{0:[128],1:[128]},pred,[{'name':'one'}],.03)

def test_integrity_guard_checks_even_when_probe_raises():
    from utils.na_sfl_ratio_runtime import checked_state
    state=['before']
    with pytest.raises(CalibrationIntegrityError):
        with checked_state(lambda:state[0]):
            state[0]='corrupted'
            raise ValueError('recoverable probe failure')
    with pytest.raises(ValueError):
        with checked_state(lambda:state[0]):raise ValueError('state unchanged')
