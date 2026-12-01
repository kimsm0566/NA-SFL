"""Literal FLOPs/unit contracts for actual learning time padding."""
from pathlib import Path
import sys
import copy
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def compute():
    from utils.na_sfl_compute import build_compute_config
    return build_compute_config()


def test_canonical_profile_and_capability_trace_are_shared_with_simulation(compute):
    from simulation.scenario import load_config, compute_trace
    assert compute['client_tflops'] == [r['compute_tflops'] for r in compute_trace(load_config(), 10)]
    assert compute['client_forward_flops_per_sample'] == 578060288
    assert compute['server_forward_flops_per_sample'] == 537896970
    assert compute['client_params'] == 675392
    assert compute['server_params'] == 10498570


def test_actual_learning_targets_have_literal_flops_units_and_one_adam(compute):
    from utils.na_sfl_compute import client_target, server_target
    c = {**compute, 'client_tflops': [1.] * 10}
    assert client_target(c, 0, 'forward', 128) == pytest.approx(578060288 * 128 / 1e12)
    assert client_target(c, 0, 'backward', 56, optimizer_steps=1) == pytest.approx((2 * 578060288 * 56 + 14 * 675392) / 1e12)
    assert client_target(c, 0, 'backward', 0, optimizer_steps=1) == pytest.approx(14 * 675392 / 1e12)
    assert server_target(c, 128) == pytest.approx((3 * 537896970 * 128 + 14 * 10498570) / 20e12)
    assert server_target(c, 64, optimizer_steps=0) == pytest.approx(3 * 537896970 * 64 / 20e12)
    assert client_target(c, 0, 'auxiliary', 56, auxiliary_forward_flops_per_sample=1000, auxiliary_params=20) == pytest.approx((3 * 56 * 1000 + 14 * 20) / 1e12)


def test_opt_in_targets_replace_legacy_pacing_and_respect_client_identity(compute):
    from utils.na_sfl_batch import phase_targets
    c = {'batch_size': 128, 'compute_model': {**compute, 'client_tflops': [1., 2.] + [1.5] * 8},
         'client_compute_seconds': {'forward': 0., 'backward': 0., 'auxiliary': 0.}}
    first = phase_targets(c, 128, 'server', client_id=0)
    second = phase_targets(c, 128, 'server', client_id=1)
    assert first['forward'] == pytest.approx(2 * second['forward'])
    assert first['forward'] == pytest.approx(.073991716864)
    assert first['backward'] == pytest.approx((2 * 578060288 * 128 + 14 * 675392) / 1e12)
    assert first['auxiliary'] == 0.


@pytest.mark.parametrize('bad', [{'server_tflops': 0.}, {'backward_multiplier': float('nan')},
                                  {'client_tflops': [1.] * 9}, {'client_tflops': [False] * 10},
                                  {'model_id': 'vgg5'}, {'client_params': -1}])
def test_invalid_resolved_timing_profile_is_rejected(compute, bad):
    from utils.na_sfl_compute import validate_compute_config
    with pytest.raises(ValueError):
        validate_compute_config({**copy.deepcopy(compute), **bad}, n_clients=10)


def test_legacy_padding_behavior_is_preserved_without_opt_in():
    from utils.na_sfl_batch import phase_targets
    assert phase_targets({'batch_size': 128, 'client_compute_seconds': {'forward': .3, 'backward': .6, 'auxiliary': .1}},
                         64, 'server') == {'forward': .15, 'backward': .3, 'auxiliary': .05}
