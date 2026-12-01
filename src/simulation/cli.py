"""Explicit CPU timing-only subcommand of the existing experiment entrypoint."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import yaml

from simulation.scenario import build_round_inputs, load_config, stable_hash


def parser():
    p = argparse.ArgumentParser(description='HASFL-style timing-only FLOPs/FLOPS simulation; no training, CUDA or accuracy result')
    p.add_argument('--config')
    p.add_argument('--result-path')
    p.add_argument('--smoke-test', action='store_true', help='one simulated round, N10, two mini-batches, Server20')
    p.add_argument('--models', nargs='+')
    p.add_argument('--algorithms', nargs='+', choices=['v5', 'v6'])
    p.add_argument('--client-counts', nargs='+', type=int)
    p.add_argument('--server-tflops', nargs='+', type=float)
    p.add_argument('--client-mode', choices=['homogeneous', 'heterogeneous'])
    p.add_argument('--client-tflops', type=float, help='homogeneous Client capability assumption')
    p.add_argument('--backward-multiplier', type=float)
    p.add_argument('--rounds', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--batches-per-client', type=int)
    p.add_argument('--last-batch-size', type=int)
    p.add_argument('--dataset-mode', choices=['capacity_stress', 'dataset_fixed'])
    p.add_argument('--total-samples', type=int)
    p.add_argument('--data-path')
    p.add_argument('--rate-variation', type=float)
    p.add_argument('--seed', type=int)
    p.add_argument('--no-plots', action='store_true', help='tables and event logs only')
    return p


def _config(args):
    overrides = {}
    if args.smoke_test:
        overrides.update(rounds=1, client_counts=[10], batches_per_client=2,
                         server_capacities_tflops=[20.], server_compute={'tflops': 20.})
    for key in ('models', 'algorithms', 'client_counts', 'result_path', 'backward_multiplier', 'rounds',
                'batch_size', 'batches_per_client', 'last_batch_size', 'dataset_mode', 'total_samples', 'data_path', 'seed'):
        value = getattr(args, key)
        if value is not None:
            overrides[key] = value
    if args.batch_size is not None and args.last_batch_size is None:
        overrides['last_batch_size'] = args.batch_size
    if args.server_tflops is not None:
        overrides.update(server_capacities_tflops=args.server_tflops,
                         server_compute={'tflops': args.server_tflops[-1]})
    if args.client_mode is not None:
        overrides['client_compute'] = {'mode': args.client_mode}
    if args.client_tflops is not None:
        overrides.setdefault('client_compute', {}).update(mode='homogeneous', tflops=args.client_tflops)
    if args.rate_variation is not None:
        overrides['network'] = {'round_rate_variation': args.rate_variation}
    return load_config(args.config, overrides)


def main(argv=None):
    args = parser().parse_args(argv)
    config = _config(args)
    if args.smoke_test and config['dataset_mode'] != 'capacity_stress':
        raise ValueError('--smoke-test requires capacity_stress; use explicit counts/rounds for dataset_fixed')
    root = Path(config['result_path']).resolve()
    root.mkdir(parents=True, exist_ok=False)
    # Imported only in this explicit branch; the training parser stays unchanged.
    from simulation.artifacts import (Tables, append_result, json_file, make_plots, profile_rows,
                                      summarize, write_manifest)
    from simulation.engine import simulate_round
    from simulation.profiles import profile_model
    started = time.perf_counter()
    base_status = {'result_type': 'timing_only_simulation', 'config_sha256': stable_hash(config),
                   'real_training': False, 'gpu_used': False}
    json_file(root / 'status.json', {**base_status, 'status': 'running'})
    (root / 'config.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    import platform
    import numpy
    import torch
    json_file(root / 'environment.json', {'python': platform.python_version(), 'torch': torch.__version__,
              'numpy': numpy.__version__, 'pyyaml': yaml.__version__, 'device': 'CPU/meta only',
              'cuda_context_created_by_simulation': False})
    tables = Tables(root)
    all_rounds, representatives, saved_traces = [], {}, set()
    try:
        profiles = {m: profile_model(m, batch_sizes=sorted(set([1, 56, 128, config['batch_size'], config['last_batch_size']])))
                    for m in config['models']}
        if any(p['unsupported_operations'] for p in profiles.values()):
            raise RuntimeError('unsupported structural FLOPs operation; see model inventory')
        json_file(root / 'model_profiles.json', profiles)
        tables.append('model_profiles.csv', profile_rows(profiles, config))
        for model in config['models']:
            for n in config['client_counts']:
                for cap in config['server_capacities_tflops']:
                    for rid in range(1, config['rounds'] + 1):
                        inputs = build_round_inputs(config, profiles[model], n, rid, cap)
                        trace_key = n, rid
                        if trace_key not in saved_traces:
                            tables.append('workload_trace.csv.gz', [{'client_count': n, 'round_id': rid, **r}
                                                                   for r in inputs['workload']])
                            tables.append('network_trace.csv', [{'client_count': n, 'round_id': rid, **r}
                                                               for r in inputs['network']])
                            if rid == 1:
                                tables.append('compute_trace.csv', [{'client_count': n, **r} for r in inputs['compute']])
                            saved_traces.add(trace_key)
                        for algo in config['algorithms']:
                            result = simulate_round(inputs['specs'], algo, round_id=rid)
                            meta = {'model_id': model, 'algorithm': algo, 'client_count': n, 'server_tflops': cap,
                                    'client_compute_tflops': sum(c['compute_tflops'] for c in inputs['compute']) / n,
                                    'dataset_mode': config['dataset_mode'], 'seed': config['seed'], 'round_id': rid,
                                    'backward_multiplier': config['backward_multiplier'],
                                    **{k: inputs[k] for k in ('workload_sha256', 'compute_sha256', 'network_sha256')}}
                            all_rounds.append(append_result(tables, meta, result, inputs))
                            if n == max(config['client_counts']) and cap == min(config['server_capacities_tflops']) and rid == 1:
                                representatives[model, algo] = {'meta': meta, 'result': result}
                print(f'{model}: N{n} timing simulation complete', flush=True)
        summary = summarize(all_rounds)
        tables.append('system_summary.csv', summary)
        json_file(root / 'system_summary.json', summary)
        tables.close()
        if not args.no_plots:
            make_plots(root, summary, representatives, config)
        json_file(root / 'status.json', {**base_status, 'status': 'completed',
                   'case_count': len(summary), 'simulated_round_count': len(all_rounds),
                   'simulated_job_count': sum(r['job_count'] for r in all_rounds),
                   'execution_wall_seconds': time.perf_counter() - started,
                   'scope': 'drained training phase only; FedAvg/model exchange/evaluation excluded',
                   'communication': 'typed tensor bytes / assumed link rate + RTT/2; packet overhead excluded'})
        write_manifest(root)
        print(str(root), flush=True)
    except BaseException as exc:
        tables.close()
        json_file(root / 'status.json', {**base_status, 'status': 'failed', 'error': str(exc),
                                       'execution_wall_seconds': time.perf_counter() - started})
        raise
    return root
