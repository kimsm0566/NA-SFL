import pytest
from utils.na_sfl_config import load_config
from utils.na_sfl_ratio_runtime import validate_options,RatioController

def test_opt_in_config_preserves_old_defaults():
    c=load_config('configs/na_sfl_pipeline_c.yaml')
    assert c['sd_ratio_optimization']['enabled'] is False
    enabled=load_config('configs/na_sfl_pipeline_c.yaml',{'sd_ratio_optimization':{'enabled':True},'class_aware_sampling':{'enabled':True}})
    assert enabled['sd_ratio_optimization']['ratio_candidates']==[round(i/100,2) for i in range(10,101,5)]
    assert enabled['prototype']['alignment_weight_beta']==.1

def test_invalid_options_and_resume_guard():
    for opts in [{'q_min':0},{'ratio_candidates':[.1,.1]},{'tolerance_fraction':-.1},{'enabled':1},{'max_evaluations':0}]:
        with pytest.raises(ValueError): validate_options({'sd_ratio_optimization':opts,'class_aware_sampling':{}})

def test_full_calibration_then_fixed_plan_boundary():
    c=load_config('configs/na_sfl_pipeline_c.yaml',{'sd_ratio_optimization':{'enabled':True}})
    policy=RatioController(c,None)
    policy.set_round(1)
    assert policy.ratios=={cid:1. for cid in range(10)}
    with pytest.raises(RuntimeError): policy.set_round(2)
    policy.plan={'q':{cid:(.3 if cid in [0,5] else 1.) for cid in range(10)}}
    policy.set_round(2)
    assert policy.ratios[0]==.3 and policy.ratios[1]==1.
    policy.set_round(9)
    assert policy.ratios[0]==.3
