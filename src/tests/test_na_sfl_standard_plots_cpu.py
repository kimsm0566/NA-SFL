"""CPU event arithmetic and artifact checks; no model or CUDA operations."""
import copy
import importlib
import json

import pytest


def plots():
    return importlib.import_module('utils.na_sfl_standard_plots')


def test_queue_coalesces_ties_and_ignores_zero_length_waits():
    profile = plots().queue_profile([(1, 2), (2, 3), (2, 2), (2, 4), (4, 4)], horizon=5)
    assert profile['peak'] == 2
    assert profile['area_job_seconds'] == pytest.approx(4)
    assert profile['mean_depth'] == pytest.approx(.8)
    assert profile['segments'] == [
        {'start': 0., 'end': 1., 'depth': 0},
        {'start': 1., 'end': 2., 'depth': 1},
        {'start': 2., 'end': 3., 'depth': 2},
        {'start': 3., 'end': 4., 'depth': 1},
        {'start': 4., 'end': 5., 'depth': 0},
    ]


def test_queue_rejects_invalid_observations_instead_of_clipping_them():
    with pytest.raises(ValueError):
        plots().queue_profile([(3, 2)])
    with pytest.raises(ValueError):
        plots().queue_profile([(0, float('nan'))])
    with pytest.raises(ValueError):
        plots().queue_profile([(1, 3)], horizon=2)
    assert plots().queue_profile([], horizon=2)['peak'] == 0


def test_representative_round_uses_training_median_then_round_number():
    rounds = [{'round': 4, 'training_wall_s_debug_only': 12, 'test_accuracy': 99},
              {'round': 2, 'training_wall_s_debug_only': 10, 'worker_drain_elapsed_s': 100},
              {'round': 1, 'training_wall_s_debug_only': 8},
              {'round': 3, 'training_wall_s_debug_only': 14}]
    assert plots().select_representative_round(rounds)['round'] == 2
    assert plots().select_representative_round([]) is None


def _rounds():
    return [{'round': r, 'test_accuracy': acc, 'elapsed_wall_s': elapsed,
             'training_wall_s_debug_only': duration, 'worker_drain_elapsed_s': duration}
            for r, acc, elapsed, duration in [(1, 20, 11, 10), (2, 30, 20, 8), (3, 40, 33, 12)]]


def _jobs():
    return [dict(round=1, client_id=cid, local_batch_index=0,
                 sd_receive_complete_s=receipt, enqueue_s=enqueue, dequeue_s=dequeue,
                 server_start_s=start, server_end_s=end)
            for cid, receipt, enqueue, dequeue, start, end in
            [(1, 1, 1.05, 1.1, 1.2, 4), (0, 2, 2.1, 4.1, 4.2, 5), (2, 3, 3.1, 5.1, 5.2, 6)]]


def test_render_writes_four_pairs_and_actual_fifo_snapshot_without_mutation(tmp_path):
    rounds, jobs = _rounds(), _jobs()
    original = copy.deepcopy((rounds, jobs))
    manifest = plots().render_standard_four(tmp_path, rounds, jobs, slow_client_ids=[0], method_label='Synthetic')
    assert (rounds, jobs) == original
    assert manifest['representative_round']['round'] == 1
    assert manifest['representative_round']['last_fast_receipt_s'] == 3
    assert manifest['representative_round']['last_slow_receipt_s'] == 2
    snapshot = manifest['maximum_queue_snapshot']
    assert snapshot['queue_definition'] == 'actual_fifo'
    assert snapshot['peak_waiting_jobs'] == 2
    assert 3.1 <= snapshot['time_s'] < 4  # peak FIFO and observed service overlap
    assert [j['client_id'] for j in snapshot['processing_jobs']] == [1]
    assert [j['client_id'] for j in snapshot['waiting_jobs']] == [0, 2]
    profile = manifest['queue_by_round'][0]
    assert profile['receipt_to_service']['area_job_seconds'] == pytest.approx(4.6)
    assert profile['actual_fifo']['area_job_seconds'] == pytest.approx(4.05)
    for name in ['accuracy_vs_round', 'accuracy_vs_time', 'representative_round_timeline', 'maximum_queue_snapshot']:
        for extension in ['png', 'pdf']:
            output = tmp_path / 'standard_plots' / f'{name}.{extension}'
            assert output.is_file() and output.stat().st_size > 1000
    assert json.loads((tmp_path / 'standard_plots' / 'four_plot_manifest.json').read_text()) == manifest


def test_missing_deque_is_unmeasured_and_observation_windows_are_explicit(tmp_path):
    jobs = _jobs()
    for job in jobs:
        del job['enqueue_s']
        del job['dequeue_s']
    manifest = plots().render_standard_four(tmp_path, _rounds(), jobs,
        event_scope='asynchronous_observation_windows')
    assert manifest['event_scope'] == 'asynchronous_observation_windows'
    assert manifest['queue_by_round'][0]['actual_fifo']['status'] == 'unmeasured'
    assert manifest['queue_by_round'][0]['actual_fifo']['peak'] is None
    assert manifest['maximum_queue_snapshot']['queue_definition'] == 'receipt_to_service'
    assert manifest['maximum_queue_snapshot']['peak_waiting_jobs'] == 2


def test_empty_jobs_and_zero_waits_do_not_create_a_phantom_peak(tmp_path):
    jobs = [dict(round=1, client_id=0, local_batch_index=0,
                 sd_receive_complete_s=1, enqueue_s=1, dequeue_s=1,
                 server_start_s=1, server_end_s=2)]
    manifest = plots().render_standard_four(tmp_path / 'zero', _rounds(), jobs)
    assert manifest['maximum_queue_snapshot']['peak_waiting_jobs'] == 0
    assert manifest['maximum_queue_snapshot']['waiting_jobs'] == []
    empty = plots().render_standard_four(tmp_path / 'empty', [], [])
    assert empty['representative_round'] is None
    assert empty['maximum_queue_snapshot'] is None


def test_counter_scheduler_uses_sample_buffer_and_separate_wire_arrivals(tmp_path):
    rounds = [dict(round=1, test_accuracy=25, elapsed_wall_s=5, training_wall_s_debug_only=5)]
    arrivals = [dict(round=1, client_id=0, sd_receive_complete_s=1, samples=256),
                dict(round=1, client_id=1, sd_receive_complete_s=2, samples=256)]
    jobs = [dict(round=1, service_id='s0', server_start_s=1.5, server_end_s=2.8,
                 origins=[{'client_id': 0, 'samples': 128}], samples=128),
            dict(round=1, service_id='s1', server_start_s=3, server_end_s=4,
                 origins=[{'client_id': 0, 'samples': 128}], samples=128)]
    trace = dict(unit='SD samples', discipline='counter_scheduler', windows=[dict(round=1,
        right_censored=True, segments=[
            dict(start=0, end=1, depth=0, by_client={}),
            dict(start=1, end=1.5, depth=256, by_client={'0': 256}),
            dict(start=1.5, end=2, depth=128, by_client={'0': 128}),
            dict(start=2, end=3, depth=384, by_client={'0': 128, '1': 256}),
            dict(start=3, end=5, depth=256, by_client={'1': 256})])])
    before = copy.deepcopy((rounds, arrivals, jobs, trace))
    manifest = plots().render_standard_four(tmp_path, rounds, jobs, arrival_jobs=arrivals,
        queue_trace=trace, slow_client_ids=[0], event_scope='asynchronous_observation_windows')
    assert (rounds, arrivals, jobs, trace) == before
    snapshot = manifest['maximum_queue_snapshot']
    assert snapshot['queue_definition'] == 'counter_scheduler'
    assert snapshot['queue_unit'] == 'SD samples' and snapshot['peak_depth'] == 384
    assert snapshot['buffered_samples_by_client'] == {'0': 128, '1': 256}
    assert [j['service_id'] for j in snapshot['processing_jobs']] == ['s0']
    assert manifest['representative_round']['last_fast_receipt_s'] == 2
    assert manifest['representative_round']['last_slow_receipt_s'] == 1
    buffer = manifest['queue_by_round'][0]['sample_buffer']
    assert buffer['area_sample_seconds'] == pytest.approx(1088)
    assert buffer['final_depth'] == 256 and buffer['right_censored'] is True
    assert 'receipt_to_service' not in manifest['queue_by_round'][0]


def test_partial_trailing_async_window_can_contain_the_global_peak(tmp_path):
    rounds = [dict(round=1, test_accuracy=20, elapsed_wall_s=1, training_wall_s_debug_only=1)]
    trace = dict(unit='SD samples', discipline='counter_scheduler', windows=[
        dict(round=1, right_censored=True, segments=[dict(start=0, end=1, depth=0, by_client={})]),
        dict(round=2, right_censored=True, is_partial=True,
             segments=[dict(start=0, end=.5, depth=512, by_client={'0': 512})])])
    manifest = plots().render_standard_four(tmp_path, rounds, [], arrival_jobs=[], queue_trace=trace,
        event_scope='asynchronous_observation_windows')
    assert manifest['maximum_queue_snapshot']['round'] == 2
    assert manifest['maximum_queue_snapshot']['peak_depth'] == 512
    assert manifest['maximum_queue_snapshot']['is_partial_window'] is True
    assert manifest['representative_round']['round'] == 1
    assert manifest['observation_window_count'] == 2


def test_peak_snapshot_prefers_real_service_overlap_when_first_peak_is_idle(tmp_path):
    jobs = [dict(round=1, client_id=cid, local_batch_index=0,
                 sd_receive_complete_s=receipt, enqueue_s=receipt, dequeue_s=start,
                 server_start_s=start, server_end_s=end)
            for cid, receipt, start, end in [(0, 0, 1, 1.5), (1, 1.6, 3, 3.5), (2, 1.5, 1.5, 2.5)]]
    manifest = plots().render_standard_four(tmp_path, _rounds(), jobs)
    snapshot = manifest['maximum_queue_snapshot']
    assert snapshot['peak_waiting_jobs'] == 1
    assert snapshot['time_s'] == pytest.approx(2.05)
    assert [j['client_id'] for j in snapshot['processing_jobs']] == [2]
    assert [j['client_id'] for j in snapshot['waiting_jobs']] == [1]
