"""Timing scenario contracts: shared traces, real class cardinality, fixed data."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_default_capacity_preserves_twenty_percent_slow_and_uniform_capability():
    from simulation.scenario import load_config, compute_trace
    c = load_config()
    rows = compute_trace(c, 50)
    assert len(rows) == 50
    assert [r['client_id'] for r in rows if r['client_type'] == 'slow'] == list(range(0, 50, 5))
    assert all(1 <= r['compute_tflops'] <= 2 for r in rows)
    assert rows[:10] == compute_trace(c, 10)


def test_network_prefix_matches_existing_rate_trace_and_is_method_independent():
    from simulation.scenario import load_config, network_trace
    from utils.na_sfl_network import round_link_rates, NETWORK_DEFAULTS
    c = load_config()
    want = round_link_rates({**NETWORK_DEFAULTS, 'round_rate_variation': .1, 'rate_seed': 42}, 10)
    actual = network_trace(c, 10, 10)
    assert [{k: r[k] for k in ('client_id', 'uplink_mbps', 'downlink_mbps')} for r in actual] == want
    assert actual == network_trace(c, 50, 10)[:10]


def test_capacity_uses_actual_virtual_batch_class_counts_and_optional_partial():
    from simulation.scenario import load_config, workload_trace
    c = load_config(overrides={'batches_per_client': 2, 'last_batch_size': 56})
    trace = workload_trace(c, 10, 1)
    assert len(trace) == 20
    assert [r['samples'] for r in trace[:2]] == [128, 56]
    assert sum(r['samples'] for r in trace) == 1840
    assert all(sum(r['class_counts']) == r['samples'] for r in trace)
    assert all(r['proto_count'] == len(r['class_ids']) for r in trace)
    assert any(r['proto_count'] < 10 for r in trace)
    assert trace == workload_trace(c, 10, 1)


def test_dataset_fixed_preserves_all_unique_ids_with_unequal_quotas_and_partial():
    from simulation.scenario import load_config, workload_trace
    labels = np.arange(103, dtype=np.int64) % 10
    c = load_config(overrides={'dataset_mode': 'dataset_fixed', 'total_samples': 103,
                               'batch_size': 8, 'last_batch_size': 8})
    trace = workload_trace(c, 10, 1, labels=labels)
    ids = [i for r in trace for i in r['sample_ids']]
    assert len(ids) == len(set(ids)) == 103
    assert set(ids) == set(range(103))
    sizes = [sum(r['samples'] for r in trace if r['client_id'] == i) for i in range(10)]
    assert sorted(sizes) == [10] * 7 + [11] * 3
    assert any(r['samples'] < 8 for r in trace)
    for r in trace:
        assert r['proto_count'] == len(set(labels[r['sample_ids']].tolist()))


def test_homogeneous_values_and_backward_sensitivity_are_validated():
    from simulation.scenario import load_config, compute_trace
    for f in (1., 1.5, 2.):
        c = load_config(overrides={'client_compute': {'mode': 'homogeneous', 'tflops': f}})
        assert {r['compute_tflops'] for r in compute_trace(c, 10)} == {f}
    for value in (1.5, 2., 3.):
        assert load_config(overrides={'backward_multiplier': value})['backward_multiplier'] == value


@pytest.mark.parametrize('bad', [
    {'client_counts': [11]}, {'server_compute': {'tflops': 0}},
    {'backward_multiplier': float('nan')}, {'client_compute_seconds': {'forward': .3}},
    {'dataset_mode': 'learning'}, {'network': {'round_rate_variation': 1.}},
    {'batch_size': 128, 'last_batch_size': 129}, {'rounds': 0},
])
def test_bad_config_rejected_instead_of_silently_adding_pacing(bad):
    from simulation.scenario import load_config
    with pytest.raises(ValueError):
        load_config(overrides=bad)
