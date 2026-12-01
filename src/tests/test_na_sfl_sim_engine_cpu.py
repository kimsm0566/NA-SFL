"""Hand-derived timing contracts for the CPU-only FLOPs event simulator."""
from dataclasses import FrozenInstanceError, replace

import pytest


def job(client=0, batch=0, **overrides):
    from simulation.engine import JobSpec
    values = dict(client_id=client, batch_id=batch, samples=128, proto_count=3,
                  client_type='fast', forward_s=1., backward_s=3., optimizer_s=.5,
                  server_s=2., upload_bytes=125000, download_bytes=125000,
                  uplink_mbps=1., downlink_mbps=1., propagation_s=.5)
    values.update(overrides)
    return JobSpec(**values)


def run(specs, algorithm='v5'):
    from simulation.engine import simulate_round
    return simulate_round(specs, algorithm)


def test_v5_hand_timeline_distinguishes_serialization_and_full_receipt():
    result = run([job()])
    row, = result['jobs']
    expected = dict(client_forward_start=0., client_forward_end=1., upload_start=1.,
                    upload_serialization_end=2., upload_end=2.5,
                    server_queue_arrival=2.5, server_processing_start=2.5,
                    server_processing_end=4.5, download_start=4.5,
                    download_serialization_end=5.5, download_end=6.,
                    client_backward_start=6., client_backward_end=9.,
                    client_optimizer_start=9., client_optimizer_end=9.5)
    assert {key: row[key] for key in expected} == expected
    metrics = result['metrics']
    assert metrics['round_train_time'] == 9.5
    assert metrics['server_busy_seconds'] == 2.
    assert metrics['server_idle_seconds'] == 7.5
    assert metrics['queue_max_depth'] == 0
    assert metrics['queue_area'] == 0.
    assert metrics['queue_empty_time_ratio'] == 1.
    client, = result['clients']
    assert client['client_forward_busy'] == 1.
    assert client['client_backward_busy'] == 3.
    assert client['client_optimizer_busy'] == .5
    assert client['client_upload_wait'] == 1.5
    assert client['client_gradient_wait'] == 3.5
    assert client['client_compute_idle'] == 5.
    assert client['client_round_end_wait'] == 0.


def test_two_independent_links_fcfs_ties_and_exact_queue_integral():
    result = run([job(1, client_type='slow'), job(0)])
    first, second = result['jobs']
    assert [first['upload_start'], second['upload_start']] == [1., 1.]
    assert [first['server_processing_start'], second['server_processing_start']] == [2.5, 4.5]
    assert [first['client_optimizer_end'], second['client_optimizer_end']] == [9.5, 11.5]
    metrics = result['metrics']
    assert metrics['round_train_time'] == 11.5
    assert metrics['server_busy_seconds'] == 4.
    assert metrics['server_idle_seconds'] == 7.5
    assert metrics['queue_area'] == 2.
    assert metrics['total_queue_wait'] == 2.
    assert metrics['mean_queue_wait_per_job'] == 1.
    assert metrics['queue_max_depth'] == 1
    assert metrics['queue_time_weighted_average'] == pytest.approx(2 / 11.5)
    assert metrics['queue_empty_time_ratio'] == pytest.approx(9.5 / 11.5)
    assert metrics['queue_0_or_1_time_ratio'] == 1.
    assert metrics['fast_completion_time'] == 9.5
    assert metrics['slow_completion_time'] == 11.5
    assert result['clients'][0]['client_round_end_wait'] == 2.
    assert [(s['start'], s['end'], s['depth']) for s in result['queue_segments']] == [
        (0., 2.5, 0), (2.5, 4.5, 1), (4.5, 11.5, 0)]


def test_three_simultaneous_receipts_have_two_waiters_and_exact_shallow_ratio():
    result = run([job(c) for c in range(3)])
    metrics = result['metrics']
    # Arrivals 2.5; service starts 2.5/4.5/6.5; final client ends 13.5.
    # Queue depth is 2 for two seconds, then 1 for two seconds.
    assert metrics['queue_max_depth'] == 2
    assert metrics['round_train_time'] == 13.5
    assert metrics['queue_area'] == metrics['total_queue_wait'] == 6.
    assert metrics['queue_empty_time_ratio'] == pytest.approx(9.5 / 13.5)
    assert metrics['queue_0_or_1_time_ratio'] == pytest.approx(11.5 / 13.5)


def test_v6_hand_timeline_overlaps_forward_and_upload_and_partitions_idle():
    specs = [job(batch=b, forward_s=1., backward_s=1., optimizer_s=.5,
                 server_s=1., upload_bytes=250000, download_bytes=62500) for b in range(2)]
    result = run(specs, 'v6')
    first, second = result['jobs']
    assert [(r['client_forward_start'], r['client_forward_end']) for r in result['jobs']] == [(0., 1.), (1., 2.)]
    assert [(r['upload_start'], r['upload_serialization_end'], r['upload_end'])
            for r in result['jobs']] == [(1., 3., 3.5), (3., 5., 5.5)]
    assert [(r['client_backward_start'], r['client_backward_end']) for r in result['jobs']] == [(5.5, 6.5), (7.5, 8.5)]
    assert [r['client_optimizer_end'] for r in result['jobs']] == [9., 9.]
    assert [r['gradient_scale'] for r in result['jobs']] == [.5, .5]
    assert [r['client_version_before'] for r in result['jobs']] == [0, 0]
    assert [r['client_version_after'] for r in result['jobs']] == [1, 1]
    assert [r['client_optimizer_executed'] for r in result['jobs']] == [False, True]
    assert result['metrics']['client_updates'] == 1
    assert result['metrics']['server_updates'] == 2
    assert result['metrics']['forward_upload_overlap_seconds'] == 1.
    assert result['metrics']['max_inflight'] == 2
    client, = result['clients']
    assert client['client_forward_busy'] == 2.
    assert client['client_backward_busy'] == 2.
    assert client['client_optimizer_busy'] == .5
    assert client['client_upload_wait'] == 3.5
    assert client['client_gradient_wait'] == 1.
    assert client['client_compute_idle'] == 4.5


def test_sender_releases_at_last_bit_before_payload_arrival():
    result = run([job(batch=b, forward_s=0., backward_s=0., optimizer_s=0.,
                      server_s=0., propagation_s=10.) for b in range(2)], 'v6')
    first, second = result['jobs']
    assert first['upload_serialization_end'] == 1.
    assert first['upload_end'] == 11.
    assert second['upload_start'] == 1.
    assert second['upload_end'] == 12.


def test_server_does_not_wait_for_serialized_gradient_downloads():
    result = run([job(batch=b, forward_s=0., backward_s=0., optimizer_s=0.,
                      server_s=1., upload_bytes=0, download_bytes=1250000,
                      propagation_s=0.) for b in range(2)], 'v6')
    first, second = result['jobs']
    assert (first['server_processing_start'], first['server_processing_end']) == (0., 1.)
    assert (second['server_processing_start'], second['server_processing_end']) == (1., 2.)
    assert (first['download_start'], first['download_serialization_end']) == (1., 11.)
    assert (second['download_start'], second['download_serialization_end']) == (11., 21.)
    assert result['metrics']['round_train_time'] == 21.


def test_eager_gradient_cannot_start_backward_before_both_forwards():
    result = run([job(batch=0, forward_s=1., backward_s=2., optimizer_s=1.,
                      server_s=0., upload_bytes=0, download_bytes=0, propagation_s=0.),
                  job(batch=1, forward_s=10., backward_s=2., optimizer_s=1.,
                      server_s=0., upload_bytes=0, download_bytes=0, propagation_s=0.)], 'v6')
    first, second = result['jobs']
    assert first['download_end'] == 1.
    assert second['client_forward_end'] == 11.
    assert first['client_backward_start'] == 11.
    assert second['client_backward_start'] == 13.
    assert second['client_optimizer_end'] == 16.


def test_available_gradients_can_be_consumed_before_an_earlier_batch_reply():
    result = run([job(batch=0, forward_s=0., backward_s=1., server_s=0.,
                      upload_bytes=0, download_bytes=0, propagation_s=5.),
                  job(batch=1, forward_s=0., backward_s=1., server_s=0.,
                      upload_bytes=0, download_bytes=0, propagation_s=0.)], 'v6')
    first, second = result['jobs']
    assert second['client_backward_start'] == 0.
    assert first['client_backward_start'] == 10.
    assert first['client_optimizer_executed'] is True
    assert second['client_optimizer_executed'] is False


def test_completion_arrival_tie_dispatches_oldest_without_phantom_queue_depth():
    result = run([job(c, forward_s=float(c + 1), backward_s=0., optimizer_s=0.,
                      server_s=(2., 3., 1.)[c], upload_bytes=0,
                      download_bytes=0, propagation_s=0.) for c in range(3)])
    assert [r['server_processing_start'] for r in result['jobs']] == [1., 3., 6.]
    assert result['metrics']['queue_area'] == 4.
    assert result['metrics']['queue_max_depth'] == 1
    assert result['metrics']['round_train_time'] == 7.
    assert result['metrics']['server_busy_seconds'] == 6.


@pytest.mark.parametrize('algorithm,updates,inflight', [('v5', 3, 1), ('v6', 2, 2)])
def test_partial_odd_groups_preserve_samples_versions_and_singleton_scale(algorithm, updates, inflight):
    result = run([job(batch=b, samples=(128, 128, 56)[b], proto_count=(3, 1, 2)[b])
                  for b in range(3)], algorithm)
    assert [r['samples'] for r in result['jobs']] == [128, 128, 56]
    assert [r['proto_count'] for r in result['jobs']] == [3, 1, 2]
    assert result['metrics']['sample_visits'] == 312
    assert result['metrics']['client_updates'] == updates
    assert result['metrics']['max_inflight'] == inflight
    if algorithm == 'v6':
        assert [r['group_id'] for r in result['jobs']] == [0, 0, 1]
        assert [r['group_size'] for r in result['jobs']] == [2, 2, 1]
        assert [r['gradient_scale'] for r in result['jobs']] == [.5, .5, 1.]
        assert [r['client_version_before'] for r in result['jobs']] == [0, 0, 1]
        assert result['jobs'][2]['client_forward_start'] == result['jobs'][1]['client_optimizer_end']


@pytest.mark.parametrize('algorithm,updates', [('v5', 9), ('v6', 6)])
def test_zero_duration_chains_drain_without_phantom_queue_or_division_by_zero(algorithm, updates):
    result = run([job(c, b, forward_s=0., backward_s=0., optimizer_s=0., server_s=0.,
                      upload_bytes=0, download_bytes=0, propagation_s=0.)
                  for c in range(3) for b in range(3)], algorithm)
    assert result['metrics']['round_train_time'] == 0.
    assert result['metrics']['client_updates'] == updates
    assert result['metrics']['server_updates'] == 9
    assert result['metrics']['queue_area'] == 0.
    assert result['metrics']['queue_max_depth'] == 0
    assert result['metrics']['queue_empty_time_ratio'] == 1.
    assert all(r['client_optimizer_end'] == 0. for r in result['jobs'])


@pytest.mark.parametrize('count,algorithm,updates', [(10, 'v5', 240), (10, 'v6', 120),
                                                    (50, 'v5', 1200), (50, 'v6', 600)])
def test_round_counts_resource_nonoverlap_and_idle_partition(count, algorithm, updates):
    specs = [job(c, b, client_type='slow' if c % 5 == 0 else 'fast',
                 forward_s=.003 + c * .00001, backward_s=.006, optimizer_s=.001,
                 server_s=.0008, upload_bytes=320, download_bytes=320,
                 propagation_s=.005) for c in range(count) for b in range(24)]
    result = run(specs, algorithm)
    metrics = result['metrics']
    assert metrics['job_count'] == count * 24
    assert metrics['server_updates'] == count * 24
    assert metrics['client_updates'] == updates
    assert metrics['total_ul_bytes'] == metrics['total_dl_bytes'] == count * 24 * 320
    assert metrics['server_busy_seconds'] + metrics['server_idle_seconds'] == pytest.approx(metrics['round_train_time'])
    assert metrics['queue_area'] == pytest.approx(metrics['total_queue_wait'])
    service = sorted(result['jobs'], key=lambda r: r['server_processing_start'])
    assert all(a['server_processing_end'] <= b['server_processing_start']
               for a, b in zip(service, service[1:]))
    for client in result['clients']:
        rows = [r for r in result['jobs'] if r['client_id'] == client['client_id']]
        for prefix in ('upload', 'download'):
            ordered = sorted(rows, key=lambda r: r[prefix + '_start'])
            assert all(a[prefix + '_serialization_end'] <= b[prefix + '_start']
                       for a, b in zip(ordered, ordered[1:]))
        assert client['max_inflight'] <= (1 if algorithm == 'v5' else 2)
        busy = sum(client[k] for k in ('client_forward_busy', 'client_backward_busy', 'client_optimizer_busy'))
        idle = sum(client[k] for k in ('client_upload_wait', 'client_gradient_wait', 'client_round_end_wait'))
        assert busy + idle == pytest.approx(metrics['round_train_time'])
        assert client['client_compute_idle'] == pytest.approx(idle)


def test_canonical_order_is_deterministic_for_unsorted_input():
    specs = [job(c, b) for c in range(3) for b in range(3)]
    assert run(specs, 'v6') == run(list(reversed(specs)), 'v6')


def test_frozen_jobs_and_empty_round():
    spec = job()
    with pytest.raises(FrozenInstanceError):
        spec.forward_s = 5.
    result = run([])
    assert result['jobs'] == result['clients'] == result['queue_segments'] == []
    assert result['metrics']['round_train_time'] == 0.


def test_round_id_is_propagated_to_every_job_and_not_used_as_local_model_version():
    from simulation.engine import simulate_round
    result = simulate_round([job(batch=b) for b in range(3)], 'v6', round_id=7)
    assert result['round_id'] == 7
    assert [r['round_id'] for r in result['jobs']] == [7, 7, 7]
    assert [r['client_version_before'] for r in result['jobs']] == [0, 0, 1]


@pytest.mark.parametrize('field,value', [('forward_s', -1.), ('backward_s', float('nan')),
    ('optimizer_s', float('inf')), ('server_s', -1.), ('propagation_s', -1.),
    ('uplink_mbps', 0.), ('downlink_mbps', float('inf')), ('upload_bytes', -1),
    ('download_bytes', 1.5), ('samples', 0), ('proto_count', 129),
    ('client_id', -1), ('batch_id', True), ('client_type', 'unknown')])
def test_rejects_invalid_job_fields(field, value):
    with pytest.raises(ValueError):
        run([replace(job(), **{field: value})])


def test_rejects_duplicate_noncontiguous_batches_and_invalid_algorithm_or_round():
    from simulation.engine import simulate_round
    for specs in ([job(), job()], [job(batch=1)], [job(), job(batch=2)],
                  [job(), job(batch=1, client_type='slow')]):
        with pytest.raises(ValueError):
            run(specs)
    with pytest.raises(ValueError):
        run([job()], 'v7')
    with pytest.raises(ValueError):
        simulate_round([job()], 'v5', round_id=0)
