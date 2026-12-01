"""Public simulation dispatch and persisted numerical artifacts."""
import csv
import gzip
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_single_entrypoint_simulation_help_does_not_require_training_arguments():
    result = subprocess.run([sys.executable, str(ROOT / 'run_exp_main.py'), 'simulate', '--help'],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert '--server-tflops' in result.stdout
    assert 'timing-only' in result.stdout.lower()


def test_smoke_outputs_exact_counts_costs_and_identical_paired_traces(tmp_path, monkeypatch):
    import torch
    from simulation.cli import main
    def forbidden(*a, **kw):
        raise AssertionError('timing-only simulation must not initialize CUDA')
    monkeypatch.setattr(torch.cuda, 'init', forbidden)
    dest = tmp_path / 'simulation'
    main(['--smoke-test', '--models', 'vgg5', '--result-path', str(dest), '--no-plots'])
    status = json.loads((dest / 'status.json').read_text())
    assert status['status'] == 'completed'
    assert status['result_type'] == 'timing_only_simulation'
    rounds = list(csv.DictReader((dest / 'round_metrics.csv').open()))
    assert len(rounds) == 2
    assert {r['algorithm'] for r in rounds} == {'v5', 'v6'}
    assert {r['workload_sha256'] for r in rounds}.__len__() == 1
    assert {r['network_sha256'] for r in rounds}.__len__() == 1
    assert {int(r['job_count']) for r in rounds} == {20}
    assert sorted(int(r['client_updates']) for r in rounds) == [10, 20]
    assert all('accuracy' not in r and 'tta' not in r for r in rounds)
    with gzip.open(dest / 'job_events.csv.gz', 'rt') as stream:
        events = list(csv.DictReader(stream))
    assert len(events) == 40
    for row in events:
        expected = float(row['server_job_flops']) / (float(row['server_tflops']) * 1e12)
        actual = float(row['server_processing_end']) - float(row['server_processing_start'])
        assert actual == pytest.approx(expected, abs=1e-12)
    manifest = json.loads((dest / 'manifest.json').read_text())
    assert 'job_events.csv.gz' in manifest['artifact_sha256']


def test_output_reuse_is_rejected_before_any_file_changes(tmp_path):
    from simulation.cli import main
    dest = tmp_path / 'existing'
    dest.mkdir()
    keep = dest / 'keep.txt'
    keep.write_text('unchanged')
    with pytest.raises(FileExistsError):
        main(['--smoke-test', '--models', 'vgg5', '--result-path', str(dest), '--no-plots'])
    assert sorted(p.name for p in dest.iterdir()) == ['keep.txt']
    assert keep.read_text() == 'unchanged'


def test_explicit_server_override_replaces_sensitivity_matrix(tmp_path):
    from simulation.cli import main
    dest = tmp_path / 'small'
    main(['--models', 'vgg5', '--client-counts', '10', '--rounds', '1',
          '--batches-per-client', '1', '--server-tflops', '10',
          '--result-path', str(dest), '--no-plots'])
    rows = list(csv.DictReader((dest / 'round_metrics.csv').open()))
    assert len(rows) == 2
    assert {float(r['server_tflops']) for r in rows} == {10.}


def test_unequal_round_horizons_use_wall_time_weighting_for_idle_and_queue_ratios():
    from simulation.artifacts import summarize
    shared = dict(model_id='vgg5', algorithm='v6', client_count=10, server_tflops=20.,
                  client_compute_tflops=1.5, dataset_mode='capacity_stress', backward_multiplier=2.,
                  job_count=1, total_ul_bytes=100, total_dl_bytes=100, max_queue_wait=0)
    idle = dict(round_train_time=1., server_busy_seconds=0., server_idle_seconds=1.,
                server_idle_percent=100., server_utilization=0., queue_max_depth=0, queue_area=0.,
                queue_mean_depth=0., queue_empty_time_ratio=1., queue_0_or_1_time_ratio=1.,
                total_queue_wait=0., mean_queue_wait_per_job=0.,
                fast_client_idle_percent=100., slow_client_idle_percent=100.)
    busy = dict(round_train_time=9., server_busy_seconds=9., server_idle_seconds=0.,
                server_idle_percent=0., server_utilization=1., queue_max_depth=2, queue_area=18.,
                queue_mean_depth=2., queue_empty_time_ratio=0., queue_0_or_1_time_ratio=0.,
                total_queue_wait=18., mean_queue_wait_per_job=18.,
                fast_client_idle_percent=0., slow_client_idle_percent=0.)
    row, = summarize([{**shared, **idle}, {**shared, **busy}])
    assert row['queue_empty_time_ratio'] == pytest.approx(.1)
    assert row['queue_0_or_1_time_ratio'] == pytest.approx(.1)
    assert row['queue_mean_depth'] == pytest.approx(1.8)
    assert row['server_utilization'] == pytest.approx(.9)
    assert row['fast_client_idle_percent'] == pytest.approx(10.)
    assert row['slow_client_idle_percent'] == pytest.approx(10.)
    assert row['server_idle_percent'] == pytest.approx(10.)


def test_smoke_rejects_fixed_dataset_instead_of_silently_ignoring_batch_limit(tmp_path):
    from simulation.cli import main
    with pytest.raises(ValueError, match='capacity_stress'):
        main(['--smoke-test', '--dataset-mode', 'dataset_fixed', '--result-path', str(tmp_path / 'bad')])
    assert not (tmp_path / 'bad').exists()
