"""CPU tables and scientific figures for the timing-only event simulation."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys


CAPTION = ('HASFL-style FLOPs/FLOPS simulation · Assumed compute capability · Timing-only result')


def json_file(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class Tables:
    """Incremental compressed Job/trace tables; no entire matrix in memory."""
    def __init__(self, path):
        self.path = Path(path)
        self.streams, self.writers = {}, {}

    def append(self, name, rows):
        for row in rows:
            if name not in self.writers:
                path = self.path / name
                stream = gzip.open(path, 'wt', newline='') if name.endswith('.gz') else path.open('w', newline='')
                self.streams[name] = stream
                self.writers[name] = csv.DictWriter(stream, fieldnames=list(row))
                self.writers[name].writeheader()
            clean = {k: json.dumps(v, separators=(',', ':')) if isinstance(v, (list, tuple, dict)) else v
                     for k, v in row.items()}
            self.writers[name].writerow(clean)

    def close(self):
        for stream in self.streams.values():
            stream.close()


def profile_rows(profiles, config):
    from simulation.profiles import job_cost
    rows = []
    for p in profiles.values():
        for batch in p['batches']:
            b = batch['samples']
            # Reference table only: real jobs use workload's observed class count.
            classes = min(b, 10)
            fast = job_cost(p, b, classes, 'fast', backward_multiplier=config['backward_multiplier'],
                            adam_flops_per_param=config['adam_flops_per_param'], sample_ratio=config['sample_ratio'])
            slow = job_cost(p, b, classes, 'slow', backward_multiplier=config['backward_multiplier'],
                            adam_flops_per_param=config['adam_flops_per_param'], sample_ratio=config['sample_ratio'])
            for client_tflops in (1., 1.5, 2.):
                rows.append({k: p[k] for k in ('model_id', 'cut_layer', 'total_params', 'client_params', 'server_params')} | {
                    'samples': b, 'reference_classes': classes, 'sd_shape': batch['boundary_shape'],
                    'sd_bytes': batch['sd_bytes'], 'client_forward_flops': batch['client_forward_flops'],
                    'client_backward_flops': batch['client_forward_flops'] * config['backward_multiplier'],
                    'server_forward_flops': batch['server_forward_flops'],
                    'server_backward_flops': batch['server_forward_flops'] * config['backward_multiplier'],
                    'client_compute_tflops': client_tflops, 'server_compute_tflops': config['server_compute']['tflops'],
                    'client_forward_time': batch['client_forward_flops'] / (client_tflops * 1e12),
                    'client_backward_time': batch['client_forward_flops'] * config['backward_multiplier'] / (client_tflops * 1e12),
                    'fast_job_service_time': fast['server_job_flops'] / (config['server_compute']['tflops'] * 1e12),
                    'slow_job_service_time': slow['server_job_flops'] / (config['server_compute']['tflops'] * 1e12),
                    'fast_ul_bytes': fast['upload_bytes'], 'slow_ul_bytes': slow['upload_bytes'],
                    'flops_source': 'meta structural graph; backward and optimizer approximations',
                })
    return rows


def append_result(tables, meta, result, inputs):
    metrics = {**meta, **result['metrics']}
    metrics['queue_wait_mean'] = metrics['mean_queue_wait_per_job']
    tables.append('round_metrics.csv', [metrics])
    tables.append('client_metrics.csv.gz', [{**meta, **c} for c in result['clients']])
    costs = {(c['client_id'], c['batch_id']): c for c in inputs['costs']}
    tables.append('job_events.csv.gz', [
        {**meta, **j, **{k: v for k, v in costs[j['client_id'], j['batch_id']].items() if k != 'details'}}
        for j in result['jobs']])
    tables.append('queue_segments.csv.gz', [{**meta, **s} for s in result['queue_segments']])
    return metrics


def summarize(rounds):
    groups = {}
    for row in rounds:
        key = tuple(row[k] for k in ('model_id', 'algorithm', 'client_count', 'server_tflops'))
        groups.setdefault(key, []).append(row)
    results = []
    for _, rows in groups.items():
        first = rows[0]
        row = {k: first[k] for k in ('model_id', 'algorithm', 'client_count', 'server_tflops',
                                    'client_compute_tflops', 'dataset_mode', 'backward_multiplier')}
        for k, value in first.items():
            if k in row or k in ('round_id', 'seed') or not isinstance(value, (int, float)):
                continue
            row[k] = math.fsum(r[k] for r in rows) / len(rows)
        horizon = math.fsum(r['round_train_time'] for r in rows)
        row.update(rounds=len(rows), queue_max_depth=max(r['queue_max_depth'] for r in rows),
                   max_queue_wait=max(r['max_queue_wait'] for r in rows),
                   queue_time_weighted_average=sum(r['queue_area'] for r in rows) / horizon,
                   queue_mean_depth=sum(r['queue_area'] for r in rows) / horizon,
                   server_idle_percent=100 * sum(r['server_idle_seconds'] for r in rows) / horizon,
                   mean_queue_wait_per_job=sum(r['total_queue_wait'] for r in rows) / sum(r['job_count'] for r in rows),
                   simulated_train_time_all_rounds=horizon,
                   total_ul_bytes_all_rounds=sum(r['total_ul_bytes'] for r in rows),
                   total_dl_bytes_all_rounds=sum(r['total_dl_bytes'] for r in rows))
        for field in ('server_utilization', 'queue_empty_time_ratio', 'queue_0_or_1_time_ratio',
                      'fast_client_idle_percent', 'slow_client_idle_percent'):
            row[field] = math.fsum(r[field] * r['round_train_time'] for r in rows) / horizon
        row['queue_wait_mean'] = row['mean_queue_wait_per_job']
        results.append(row)
    return results


def make_plots(path, summary, representatives, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    path = Path(path)
    models = config['models']
    capacities = config['server_capacities_tflops']
    colors = {'v5': '#8a4db5', 'v6': '#147cbb'}
    saved = []

    def finish(fig, name):
        cc, net = config['client_compute'], config['network']
        capability = (f'Client Uniform({cc["min_tflops"]:g},{cc["max_tflops"]:g}) TFLOPS'
                      if cc['mode'] == 'heterogeneous' else f'Client {cc["tflops"]:g} TFLOPS')
        context = (f'{capability}; BW multiplier {config["backward_multiplier"]:g}; '
                   f'Fast {net["fast_ul_mbps"]:g}/{net["fast_dl_mbps"]:g}, '
                   f'Slow {net["slow_ul_mbps"]:g}/{net["slow_dl_mbps"]:g} Mbps UL/DL; '
                   f'round rate variation ±{100 * net["round_rate_variation"]:g}%')
        fig.text(.5, .012, CAPTION + '\n' + context, ha='center', fontsize=8)
        fig.tight_layout(rect=(0, .065, 1, .95))
        for suffix in ('png', 'pdf'):
            target = path / f'{name}.{suffix}'
            fig.savefig(target, dpi=160)
            saved.append(target.name)
        plt.close(fig)

    def grid(metric, label, name, client_idle=False):
        fig, axes = plt.subplots(len(capacities), len(models), figsize=(4 * len(models), 3 * len(capacities)), squeeze=False)
        for ri, cap in enumerate(capacities):
            for ci, model in enumerate(models):
                ax = axes[ri, ci]
                for algo in config['algorithms']:
                    rows = sorted((r for r in summary if r['model_id'] == model and r['algorithm'] == algo
                                   and r['server_tflops'] == cap), key=lambda r: r['client_count'])
                    x = [r['client_count'] for r in rows]
                    if client_idle:
                        for kind, style in (('fast', '-'), ('slow', '--')):
                            ax.plot(x, [r[f'{kind}_client_idle_percent'] for r in rows], style, marker='o',
                                    color=colors[algo], label=f'{algo} {kind}')
                    else:
                        ax.plot(x, [r[metric] for r in rows], '-o', color=colors[algo], label=algo)
                ax.set(title=f'{model} · Server {cap:g} TFLOPS', xlabel='Virtual Clients', ylabel=label)
                ax.grid(alpha=.25)
                ax.legend(fontsize=7)
        fig.suptitle(name.replace('_', ' '))
        finish(fig, name)

    grid('mean_queue_wait_per_job', 'Mean queue wait / Job (s)', '01_queue_wait_vs_clients')
    grid('server_idle_percent', 'Server compute idle (%)', '02_server_idle_vs_clients')
    grid('round_train_time', 'Simulated round training time (s)', '03_round_time_vs_clients')
    grid(None, 'Client compute idle (%)', '04_client_idle_vs_clients', client_idle=True)
    grid('queue_max_depth', 'Maximum waiting Jobs', '05_max_queue_vs_clients')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for algo in config['algorithms']:
        rows = [r for r in summary if r['algorithm'] == algo]
        for model in models:
            rs = [r for r in rows if r['model_id'] == model and r['server_tflops'] == capacities[-1]]
            axes[0].plot([r['client_count'] for r in rs], [r['queue_mean_depth'] for r in rs],
                         '-o' if algo == 'v5' else '--s', label=f'{model}/{algo}')
            axes[1].plot([r['client_count'] for r in rs], [r['server_idle_percent'] for r in rs],
                         '-o' if algo == 'v5' else '--s', label=f'{model}/{algo}')
    for ax, title, ylabel in zip(axes, ('Queue depth', 'Server idle'), ('Time-weighted mean waiting Jobs', 'Idle (%)')):
        ax.set(title=f'{title} · Server {capacities[-1]:g} TFLOPS', xlabel='Virtual Clients', ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend(fontsize=7)
    finish(fig, '06_v5_v6_queue_idle_comparison')
    fig, axes = plt.subplots(len(models), 1, figsize=(12, 2.7 * len(models)), squeeze=False)
    for ax, model in zip(axes[:, 0], models):
        for algo in config['algorithms']:
            record = representatives[(model, algo)]
            segs = record['result']['queue_segments']
            if segs:
                ax.step([s['start'] for s in segs] + [segs[-1]['end']],
                        [s['depth'] for s in segs] + [segs[-1]['depth']], where='post',
                        color=colors[algo], label=algo)
        ax.set(title=f'{model} · N{max(config["client_counts"])} · Server {min(capacities):g} TFLOPS · round1',
               xlabel='Simulated time (s)', ylabel='Waiting Jobs')
        ax.legend()
    finish(fig, '07_model_queue_patterns')
    # Choose the model with the largest backlog rather than silently assuming ResNet18.
    chosen = max(representatives.values(), key=lambda r: (r['result']['metrics']['queue_max_depth'],
                                                          r['result']['metrics']['queue_mean_depth']))
    result, meta = chosen['result'], chosen['meta']
    fig, axes = plt.subplots(3, 1, figsize=(14, 9), sharex=True)
    for kind, color in (('fast', '#147cbb'), ('slow', '#d77824')):
        rows = [j for j in result['jobs'] if j['client_type'] == kind]
        axes[0].scatter([j['server_queue_arrival'] for j in rows], [j['client_id'] for j in rows],
                        s=6, color=color, label=kind)
    axes[0].set(ylabel='Client ID', title='Full SD/HYBRID payload arrival at Server')
    axes[0].legend()
    lines = [[(j['server_processing_start'], 0), (j['server_processing_end'], 0)] for j in result['jobs']]
    axes[1].add_collection(LineCollection(lines, colors='#257350', linewidths=9))
    axes[1].set(ylim=(-1, 1), yticks=[], ylabel='Server busy', title='One FCFS service / optimizer step per Job')
    segs = result['queue_segments']
    axes[2].step([s['start'] for s in segs] + [segs[-1]['end']],
                 [s['depth'] for s in segs] + [segs[-1]['depth']], where='post')
    axes[2].set(xlim=(0, result['metrics']['round_train_time']), xlabel='Simulated time (s)', ylabel='Waiting Jobs')
    fig.suptitle(f'{meta["model_id"]}/{meta["algorithm"]} · N{meta["client_count"]} · Server {meta["server_tflops"]:g} TFLOPS')
    finish(fig, '08_arrival_server_queue_timeline')
    json_file(path / 'representative_case.json', meta)
    return saved


def write_manifest(path):
    root = Path(path)
    src = Path(__file__).parents[1]
    sources = sorted((src / 'simulation').glob('*.py'))
    sources += [src / name for name in ('run_exp_main.py', 'models/model.py', 'models/resnet18.py',
                                       'utils/na_sfl_hybrid.py', 'utils/na_sfl_bn.py', 'data/na_sfl_data.py',
                                       'configs/na_sfl_simulation.yaml')]
    sources += sorted((src / 'tests').glob('test_na_sfl_sim_*_cpu.py'))
    # Reusing the canonical sampling helper imports other existing modules.
    # Capture the actual project import closure, not only direct dependencies.
    for module in tuple(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if not name:
            continue
        source = Path(name).resolve()
        if source.is_relative_to(src) and source.suffix == '.py':
            relative = source.relative_to(src)
            if relative.parts[0] in ('simulation', 'models', 'utils', 'data'):
                sources.append(source)
    sources = sorted(set(sources))
    for source in sources:
        target = root / 'source_snapshot' / source.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
    files = [p for p in root.rglob('*') if p.is_file() and p.name != 'manifest.json']
    json_file(root / 'manifest.json', {
        'result_type': 'timing_only_simulation',
        'artifact_sha256': {str(p.relative_to(root)): file_hash(p) for p in files},
        'source_sha256': {str(p.relative_to(src)): file_hash(p) for p in sources},
    })
