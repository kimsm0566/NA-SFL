"""The opt-in comparison policy must finish its visit-round cap, even above70%."""
import importlib.util
from pathlib import Path

import pytest


def control_class():
    path = Path(__file__).parents[1] / 'reference_external/FedOptima/hsfl/control.py'
    spec = importlib.util.spec_from_file_location('fedoptima_fixed_control', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ExperimentControl


def test_fixed_round_cap_disables_rolling_stop_and_wall_cap_is_optional():
    current = [0.]
    control = control_class()(max_wall_s=None, max_rounds=100, clock=lambda:current[0])
    control.start()
    for index in range(100):
        control.record_visits(0, 30000)
        assert control.evaluation_due()
        current[0] += 18001
        control.record_evaluation(10000, 10000)
        assert control.poll_stop() is (index == 99)
    state = control.snapshot()
    assert state['reason'] == 'fixed_round_cap'
    assert state['max_rounds'] == 100 and state['max_wall_s'] is None
    assert state['latest10mean'] == '100'
    assert len(state['evaluations']) == 100
    assert not control.evaluation_due()
    control.record_visits(0, 128)  # Successful in-flight work remains accounted.
    with pytest.raises(RuntimeError, match='round cap'):
        control.record_evaluation(10000, 10000)


def test_fixed_cap_retains_an_explicit_watchdog_timeout():
    current = [0.]
    control = control_class()(max_wall_s=20, max_rounds=100, clock=lambda:current[0])
    control.start()
    current[0] = 20.
    assert control.poll_stop()
    assert control.snapshot()['reason'] == 'wall_time_limit'


@pytest.mark.parametrize('max_rounds', [0, -1, True, 1.5])
def test_fixed_cap_rejects_invalid_rounds(max_rounds):
    with pytest.raises((ValueError, TypeError)):
        control_class()(max_rounds=max_rounds)
