"""Sequential GPU0 experiment using existing learning engines and real TCP.

The supervisor initializes no CUDA context. Each isolated child exposes only
GPU0, runs one method, exits and releases its network/GPU before the next.
"""
from copy import deepcopy
import argparse
import ast
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

import yaml

from utils.deit_artifacts import json_file, csv_file
from utils.na_sfl_compute import build_compute_config
from utils.na_sfl_config import DEFAULTS, load_config
from utils.na_sfl_network import NETWORK_DEFAULTS, rate_scenario
from utils.sflv2_metrics import sha256, snapshot_sources, check_sources_unchanged, seal_manifest


SRC = Path(__file__).resolve().parents[1]
GPU0 = 'GPU-7d535c37-129f-638e-71e0-06eeae4751f5'
METHODS = ('splitfedv2', 'v6_sd100', 'fedoptima', 'pipar')


def now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def build_settings(rounds=100):
    if type(rounds) is not int or rounds < 1:
        raise ValueError('positive round count required')
    return {'gpu_uuid': GPU0, 'device': 0, 'rounds': rounds, 'seed': 42,
            'model': 'resnet18_cifar', 'cut': 2, 'n_clients': 10,
            'samples_per_client': 3000, 'batch_size': 128, 'dirichlet_alpha': .1,
            'optimizer': 'adam', 'lr': .001, 'weight_decay': .0005,
            'compute_model': build_compute_config(),
            'network': {**NETWORK_DEFAULTS, 'round_rate_variation': .1, 'rate_seed': 42},
            'v6_variant': 'no Prototype; full SD100%; CE1; two full-batch graphs/one Client update',
            'pipar_variant': 'fixed cut2/depth2; microbatch128->64x2,56->28x2; both halves FedAvg',
            'termination': '100 epochs for barrier methods; 100x30000 completed local visits for FedOptima',
            'precision': 'FP32/TF32 off; one shared physical GPU, own Client CUDA streams',
            'timing_limitation': 'actual GPU/host phase wall is a lower bound on FLOPs/FLOPS targets; overruns recorded'}


def na_input(settings, method, *, rounds, result_path):
    if method not in METHODS[:2]:
        raise ValueError('not a native NA method')
    changes = dict(method='splitfedv2' if method == 'splitfedv2' else 'na_sfl_pipeline_sd_only',
                   rounds=rounds, seed=42, device=0, aux_client_count=0, server_policy='individual',
                   target_accuracy=70, network=deepcopy(settings['network']),
                   compute_model=deepcopy(settings['compute_model']),
                   client_compute_seconds={'forward': 0., 'backward': 0., 'auxiliary': 0.},
                   result_path=str(result_path))
    config = load_config(overrides=changes)
    return {key: config[key] for key in DEFAULTS}


def prepare(root, settings):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    (root / 'inputs').mkdir()
    (root / 'logs').mkdir()
    (root / 'worker_results').mkdir()
    json_file(root / 'settings.json', settings)
    json_file(root / 'network_scenario.json', rate_scenario(settings['network'], settings['rounds']))
    for method in METHODS[:2]:
        for stage, rounds in [('smoke', 2), ('main', settings['rounds'])]:
            c = na_input(settings, method, rounds=rounds, result_path=root / stage / method)
            (root / 'inputs' / f'{method}_{stage}.yaml').write_text(yaml.safe_dump(c, sort_keys=False))
    json_file(root / 'status.json', {'status': 'prepared', 'updated_at': now(), 'gpu_uuid': GPU0,
                                    'order': list(METHODS), 'rounds': settings['rounds']})


def accuracy_summary(rows, excluded_initial_evaluation_s=0.):
    values = [float(r.get('test_accuracy', r.get('accuracy'))) for r in rows]
    raw_elapsed = [float(r.get('elapsed_wall_s', r.get('elapsed_s'))) for r in rows]
    elapsed = [t - excluded_initial_evaluation_s for t in raw_elapsed]
    if not values:
        raise ValueError('no official Test evaluations')
    return {'completed_rounds': len(values), 'final_accuracy': values[-1],
            'best_accuracy': max(values), 'last10_accuracy': sum(values[-10:]) / min(10, len(values)),
            'training_through_evaluation_s': elapsed[-1],
            'raw_training_through_evaluation_s': raw_elapsed[-1],
            'excluded_initial_evaluation_s': excluded_initial_evaluation_s,
            'first_ge70_s': next((t for a, t in zip(values, elapsed) if a >= 70), None)}


def runtime_settings(settings):
    """Pass only the shared runtime contract, excluding supervisor metadata."""
    return {k: deepcopy(settings[k]) for k in ('gpu_uuid', 'rounds', 'compute_model', 'network')}


def validate_round_count(method, smoke, count, main_rounds):
    valid = count >= 2 if smoke and method == 'fedoptima' else count == (2 if smoke else main_rounds)
    if not valid:
        raise RuntimeError(f'{method} has unexpected completed evaluation count{count}')


def stop_owned_child(child):
    """Interrupt only this supervisor's child and await its network cleanup."""
    if child is None or child.poll() is not None:
        return
    child.send_signal(signal.SIGINT)
    try:
        child.wait(timeout=90)
    except subprocess.TimeoutExpired:
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=15)


def _native_jobs(run):
    result = []
    with (run / 'job_timings.csv').open() as stream:
        for raw in csv.DictReader(stream):
            row = {}
            for k, v in raw.items():
                try:
                    row[k] = ast.literal_eval(v)
                except (ValueError, SyntaxError):
                    row[k] = v
            result.append(row)
    return result


def _union(intervals):
    end, total = None, 0.
    for a, b in sorted(intervals):
        if end is None or a >= end:
            total += max(0., b - a)
        elif b > end:
            total += b - end
        end = max(end if end is not None else b, b)
    return total


def native_idle(run):
    jobs = _native_jobs(run)
    rounds = read(run / 'round_metrics.json')
    totals = dict(training_wall_s=0., server_busy_wall_s=0., server_cuda_model_busy_s=0.,
                  fast_client_busy_s=0., slow_client_busy_s=0., target_overrun_count=0, target_phase_count=0)
    for raw in rounds:
        own = [j for j in jobs if j['round'] == raw['round']]
        horizon = raw['training_wall_s_debug_only']
        totals['training_wall_s'] += horizon
        totals['server_busy_wall_s'] += _union((j['server_start_s'], j['server_end_s']) for j in own)
        totals['server_cuda_model_busy_s'] += sum(sum(j['cuda_time_s'].get(k, 0.) or 0. for k in
                  ('server_forward', 'server_backward', 'server_optimizer')) for j in own)
        for cid in range(10):
            cr = [j for j in own if j['client_id'] == cid]
            intervals = [(j['client_forward_start_s'], j['activation_ready_s']) for j in cr]
            intervals += [(j['client_backward_start_s'], j.get('client_compute_done_s', j['client_complete_s'])) for j in cr]
            totals['slow_client_busy_s' if cid in (0, 5) else 'fast_client_busy_s'] += _union(intervals)
        for j in own:
            pads = list(j.get('client_phase_padding', {}).values())
            if isinstance(j.get('server_phase_padding'), dict):
                pads.append(j['server_phase_padding'])
            for p in pads:
                if p.get('target_s', 0.) > 0:
                    totals['target_phase_count'] += 1
                    totals['target_overrun_count'] += p.get('overrun_s', 0.) > 0
    t = totals['training_wall_s']
    return {**totals, 'server_service_idle_percent': 100 * (1 - totals['server_busy_wall_s'] / t),
            'server_cuda_model_idle_percent': 100 * (1 - totals['server_cuda_model_busy_s'] / t),
            'fast_client_compute_idle_percent': 100 * (1 - totals['fast_client_busy_s'] / (8 * t)),
            'slow_client_compute_idle_percent': 100 * (1 - totals['slow_client_busy_s'] / (2 * t)),
            'idle_scope': 'training only; Client padded F/B/Adam union, Server service/CUDA separately; not physical GPU utilization'}


def audit_native(run, method, rounds):
    summary = read(run / 'summary.json')
    raw = read(run / 'round_metrics.json')
    jobs = _native_jobs(run)
    if (summary['completed_rounds'] != rounds or summary['samples_seen'] != 30000 * rounds
            or summary['server_samples_seen'] != 30000 * rounds or summary['server_updates'] != 240 * rounds
            or summary['auxiliary_heads'] != 0 or len(jobs) != 240 * rounds):
        raise RuntimeError('native full-SD visit/step/round invariant failed')
    expected_client = 240 if method == 'splitfedv2' else 120
    if any(r['client_updates'] != expected_client or r['aux_updates'] for r in raw):
        raise RuntimeError('native Client step/aux invariant failed')
    if any(j.get('job_kind', 'SD_JOB') != 'SD_JOB' or j.get('proto_class_ids') or j.get('proto_counts') for j in jobs):
        raise RuntimeError('Prototype work leaked into full-SD condition')
    for j in jobs:
        if j['activation_bytes'] != j['samples'] * 128 * 16 * 16 * 4:
            raise RuntimeError('not all raw smashed data was transmitted')
    metadata = read(run / 'network/network_metadata.json')
    if not metadata['closed'] or metadata.get('cleanup_errors'):
        raise RuntimeError('network did not close cleanly')
    return summary


def worker(args):
    def interrupted(signum, frame):
        # Raising in the main thread runs the existing actor/network finally
        # blocks; default SIGTERM would bypass that cleanup.
        raise KeyboardInterrupt(f'owned experiment interrupted by signal{signum}')
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    settings = read(args.settings)
    if settings['gpu_uuid'] != GPU0 or os.environ.get('CUDA_VISIBLE_DEVICES') != GPU0:
        raise RuntimeError('four-way learning must expose only physical GPU0 UUID')
    method, root = args.worker, Path(args.result_path).resolve()
    rounds = 2 if args.smoke_test else settings['rounds']
    if method in METHODS[:2]:
        from mpi4py import MPI
        from utils.option import parse_args
        from utils.na_sfl_run import run_na_sfl
        stage = 'smoke' if args.smoke_test else 'main'
        config = Path(args.settings).parent / 'inputs' / f'{method}_{stage}.yaml'
        command = ['--config', str(config), '--result-path', str(root), '--device', '0']
        if args.smoke_test:
            command += ['--smoke-test']
        native_args = parse_args(command)
        summary, run = run_na_sfl(native_args, MPI.COMM_WORLD)
        audit_native(run, method, rounds)
        rows = read(run / 'round_metrics.json')
        initial, partition, data = summary['initial_model_hashes'], summary['partition_sha256'], summary['data_sha256']
        supplemental = native_idle(run)
    elif method == 'fedoptima':
        external = SRC / 'reference_external/FedOptima'
        sys.path.insert(0, str(external / '.hsfl_deps'))
        sys.path.insert(0, str(external))
        from hsfl.runtime import run as run_fedoptima
        summary = run_fedoptima(result_path=root, smoke=args.smoke_test, settings=runtime_settings(settings))
        run = root
        rows = read(run / 'round_metrics.json')
        initial = read(run / 'initial_models.json')
        identity = read(run / 'data_identity.json')
        partition, data = identity['partition_sha256'], identity['data_sha256']
        supplemental = {'idle_scope': 'asynchronous local training; compute_events.json preserves per-phase work; no barrier idle invented'}
        if not summary.get('network_closed') or summary.get('gpu_uuid') != GPU0:
            raise RuntimeError('FedOptima wrong GPU or open network')
    else:
        from utils.pipar_runtime import run as run_pipar
        summary = run_pipar(result_path=root, settings=runtime_settings(settings), smoke=args.smoke_test)
        run = root
        rows = read(run / 'round_metrics.json')
        initial = read(run / 'initial_models.json')
        identity = read(run / 'data_identity.json')
        partition, data = identity['partition_sha256'], identity['data_sha256']
        supplemental = {'idle_scope': 'per-job/phase event records; aggregate only measured intervals'}
    validate_round_count(method, args.smoke_test, len(rows), settings['rounds'])
    excluded = summary['initial_evaluation']['evaluation_wall_s'] if method in METHODS[:2] else 0.
    record = {'method': method, 'run_dir': str(run), 'gpu_uuid': GPU0, 'stage': 'smoke' if args.smoke_test else 'main',
              'initial_model_hashes': {k: initial[k] for k in ('client', 'server')},
              'partition_sha256': partition, 'data_sha256': data,
              **accuracy_summary(rows, excluded_initial_evaluation_s=excluded), **supplemental}
    json_file(args.record_file, record)
    return record


def validate_identities(records):
    for field in ('initial_model_hashes', 'partition_sha256', 'data_sha256'):
        if any(r[field] != records[0][field] for r in records):
            raise RuntimeError('four-way input identity mismatch: ' + field)


def comparison_report(root, records):
    json_file(root / 'comparison.json', records)
    # csv_file supports union fields in heterogeneous per-method records.
    columns = sorted({k for r in records for k in r})
    csv_file(root / 'comparison.csv', [{k: r.get(k) for k in columns} for r in records])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for rec in records:
        rows = read(Path(rec['run_dir']) / 'round_metrics.json')
        acc = [float(r.get('test_accuracy', r.get('accuracy'))) for r in rows]
        axes[0].plot([r['round'] for r in rows], acc, label=rec['method'])
        axes[1].plot([(r.get('elapsed_wall_s', r.get('elapsed_s')) - rec['excluded_initial_evaluation_s']) / 3600
                     for r in rows], acc, label=rec['method'])
    for ax, xlabel in zip(axes, ('Round (FedOptima:30k local visits)', 'Measured wall, initial-only Test excluded (hours)')):
        ax.set(xlabel=xlabel, ylabel='Official Test accuracy (%)');ax.grid(alpha=.2);ax.legend()
    fig.suptitle('GPU0 actual learning · assumed FLOPs/FLOPS phase targets · independent links ±10%')
    fig.tight_layout()
    fig.savefig(root / 'accuracy_comparison.png', dpi=170)
    fig.savefig(root / 'accuracy_comparison.pdf')
    plt.close(fig)


def supervise(root, settings):
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'supervisor interrupted by signal{signum}')
    signal.signal(signal.SIGTERM, interrupted)
    prepare(root, settings)
    sources = snapshot_sources(root)
    original_registry = sha256(SRC / 'results/checkpoint_registry.json')
    completed, smoke_records = [], []
    pid = os.getpid()
    started = now()
    child = None
    def status(**extra):
        json_file(root / 'status.json', {'status': 'running', 'pid': pid, 'gpu_uuid': GPU0,
                  'started_at': started, 'updated_at': now(), 'order': list(METHODS),
                  'completed_methods': [r['method'] for r in completed], **extra})
    try:
        for stage in ('smoke', 'main'):
            for method in METHODS:
                check_sources_unchanged(sources)
                destination = root / stage / method
                destination.parent.mkdir(exist_ok=True)
                record = root / 'worker_results' / f'{stage}_{method}.json'
                command = [sys.executable, '-u', str(SRC / 'run_exp_main.py'), 'four-methods', '--worker', method,
                           '--settings', str(root / 'settings.json'), '--result-path', str(destination),
                           '--record-file', str(record)]
                if stage == 'smoke':
                    command.append('--smoke-test')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU0, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
                with (root / 'logs' / f'{stage}_{method}.log').open('w') as log:
                    child = subprocess.Popen(command, cwd=SRC, env=env, stdout=log, stderr=subprocess.STDOUT)
                    status(active_stage=stage, active_method=method, child_pid=child.pid,
                           active_result_path=str(destination), active_log=str(root / 'logs' / f'{stage}_{method}.log'))
                    while child.poll() is None:
                        time.sleep(5)
                    if child.returncode:
                        raise RuntimeError(f'{stage}/{method} exited{child.returncode}; see its log')
                result = read(record)
                if stage == 'smoke':
                    smoke_records.append(result)
                    if sha256(SRC / 'results/checkpoint_registry.json') != original_registry:
                        raise RuntimeError('Smoke changed pre-existing checkpoint retention registry')
                    validate_identities(smoke_records)
                else:
                    validate_identities(smoke_records[:1] + [result])
                    completed.append(result)
                    comparison_report(root, completed)
                status(active_stage=stage, active_method=method, child_pid=None)
            if stage == 'smoke':
                json_file(root / 'smoke_passed.json', {'records': smoke_records,
                    'source_sha256': sources, 'registry_unchanged': True, 'gpu_uuid': GPU0})
        check_sources_unchanged(sources)
        status(status='completed', completed=True, active_stage=None, active_method=None, child_pid=None)
        seal_manifest(root, sources, kind='four_method_gpu0_actual_learning')
    except BaseException as error:
        stop_owned_child(child)
        (root / 'exception.log').write_text(traceback.format_exc())
        status(status='failed', completed=False, error=str(error), child_pid=None)
        raise
    return root


def main(argv=None):
    p = argparse.ArgumentParser(description='Four methods, actual CUDA learning sequentially on physical GPU0')
    p.add_argument('--result-path', required=True)
    p.add_argument('--rounds', type=int, default=100)
    p.add_argument('--worker', choices=METHODS)
    p.add_argument('--settings')
    p.add_argument('--record-file')
    p.add_argument('--smoke-test', action='store_true')
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args(argv)
    if args.worker:
        if not args.settings or not args.record_file:
            p.error('worker requires --settings and --record-file')
        return worker(args)
    root = Path(args.result_path).resolve()
    if not root.is_relative_to(SRC / 'results'):
        raise ValueError('comparison output must be inside src/results')
    settings = build_settings(args.rounds)
    if args.prepare_only:
        prepare(root, settings)
        return root
    return supervise(root, settings)
