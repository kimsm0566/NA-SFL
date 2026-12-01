"""Reproducible inputs for timing-only simulation; no training or GPU work."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random

import numpy as np
import yaml


DEFAULTS = {
    'models': ['vgg5', 'vgg9', 'resnet20_cifar', 'resnet18_cifar'],
    'algorithms': ['v5', 'v6'], 'client_counts': [10, 20, 30, 40, 50],
    'rounds': 3, 'seed': 42, 'dataset_mode': 'capacity_stress',
    'batch_size': 128, 'batches_per_client': 24, 'last_batch_size': 128,
    'total_samples': 30000, 'dirichlet_alpha': .1, 'data_path': 'datasets',
    'sample_ratio': .1, 'backward_multiplier': 2., 'adam_flops_per_param': 14.,
    'client_compute': {'mode': 'heterogeneous', 'distribution': 'uniform',
                       'min_tflops': 1., 'max_tflops': 2., 'tflops': 1.5},
    'server_compute': {'tflops': 20.}, 'server_capacities_tflops': [5., 10., 20.],
    'network': {'fast_ul_mbps': 100., 'fast_dl_mbps': 100.,
                'slow_ul_mbps': 20., 'slow_dl_mbps': 50., 'rtt_ms': 10.,
                'round_rate_variation': .1, 'rate_seed': 42},
    'result_path': 'results/20261106_hasfl_flops_simulation/capacity_stress',
}


def _merge(base, update, prefix=''):
    for key, value in update.items():
        if key not in base:
            raise ValueError(f'unknown simulation setting: {prefix}{key}')
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f'{prefix}{key} must be a mapping')
            _merge(base[key], value, prefix + key + '.')
        else:
            base[key] = deepcopy(value)


def _number(value, positive=True):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (value > 0 if positive else value >= 0))


def load_config(path=None, overrides=None):
    """Read strict simulation-only YAML. Legacy pacing keys are rejected."""
    c = deepcopy(DEFAULTS)
    if path is not None:
        supplied = yaml.safe_load(Path(path).read_text())
        if not isinstance(supplied, dict):
            raise ValueError('simulation config must be a mapping')
        _merge(c, supplied)
    if overrides:
        _merge(c, overrides)
    model_ids = {'vgg5', 'vgg9', 'resnet20_cifar', 'resnet18_cifar'}
    for key, allowed in (('models', model_ids), ('algorithms', {'v5', 'v6'})):
        if (not isinstance(c[key], list) or not c[key]
                or len(set(c[key])) != len(c[key]) or not set(c[key]) <= allowed):
            raise ValueError(f'invalid {key}')
    if (not isinstance(c['client_counts'], list) or not c['client_counts']
            or any(type(n) is not int or n <= 0 or n % 5 for n in c['client_counts'])
            or len(set(c['client_counts'])) != len(c['client_counts'])):
        raise ValueError('client_counts must be distinct positive multiples of5 (80:20)')
    for key in ('rounds', 'batch_size', 'last_batch_size', 'batches_per_client', 'total_samples'):
        if type(c[key]) is not int or c[key] <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if c['last_batch_size'] > c['batch_size']:
        raise ValueError('last_batch_size must not exceed batch_size')
    if c['dataset_mode'] not in ('capacity_stress', 'dataset_fixed'):
        raise ValueError('dataset_mode must be capacity_stress or dataset_fixed')
    if c['dataset_mode'] == 'dataset_fixed' and c['total_samples'] < max(c['client_counts']):
        raise ValueError('dataset_fixed requires at least one sample per Client')
    if type(c['seed']) is not int or type(c['network']['rate_seed']) is not int:
        raise ValueError('seeds must be integers')
    for key in ('backward_multiplier', 'dirichlet_alpha'):
        if not _number(c[key]):
            raise ValueError(f'{key} must be positive and finite')
    if not _number(c['adam_flops_per_param'], False):
        raise ValueError('adam_flops_per_param must be nonnegative and finite')
    if not _number(c['sample_ratio']) or c['sample_ratio'] > 1:
        raise ValueError('sample_ratio must be in (0,1]')
    cc = c['client_compute']
    if (cc['mode'] not in ('heterogeneous', 'homogeneous') or cc['distribution'] != 'uniform'
            or any(not _number(cc[k]) for k in ('min_tflops', 'max_tflops', 'tflops'))
            or cc['min_tflops'] > cc['max_tflops']):
        raise ValueError('invalid Client compute assumption')
    if not _number(c['server_compute']['tflops']):
        raise ValueError('Server TFLOPS must be positive and finite')
    caps = c['server_capacities_tflops']
    if (not isinstance(caps, list) or not caps or any(not _number(n) for n in caps)
            or len(set(caps)) != len(caps)):
        raise ValueError('invalid Server sensitivity capacities')
    net = c['network']
    if any(not _number(net[k]) for k in ('fast_ul_mbps', 'fast_dl_mbps', 'slow_ul_mbps', 'slow_dl_mbps')):
        raise ValueError('link rates must be positive and finite')
    if not _number(net['rtt_ms'], False):
        raise ValueError('RTT must be nonnegative and finite')
    if not _number(net['round_rate_variation'], False) or net['round_rate_variation'] >= 1:
        raise ValueError('round_rate_variation must be in [0,1)')
    if any(not isinstance(c[k], str) or not c[k] for k in ('data_path', 'result_path')):
        raise ValueError('paths must be nonempty strings')
    return c


def stable_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _seed(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str, parts)).encode()).digest(), 'big')


def compute_trace(config, client_count):
    c = config['client_compute']
    rows = []
    for cid in range(client_count):
        rng = random.Random(_seed('na_sfl_compute_v1', config['seed'], cid))
        rate = c['tflops'] if c['mode'] == 'homogeneous' else rng.uniform(c['min_tflops'], c['max_tflops'])
        rows.append({'client_id': cid, 'client_type': 'slow' if cid % 5 == 0 else 'fast',
                     'compute_tflops': rate})
    return rows


def network_trace(config, client_count, round_id):
    """N10 matches the existing keyed round-rate generator byte for byte."""
    net = config['network']
    rows = []
    for cid in range(client_count):
        kind = 'slow' if cid % 5 == 0 else 'fast'
        row = {'client_id': cid}
        for direction, short in (('uplink', 'ul'), ('downlink', 'dl')):
            rng = random.Random(_seed('na_sfl_round_rates_v1', net['rate_seed'], round_id, cid, direction))
            epsilon = rng.uniform(-net['round_rate_variation'], net['round_rate_variation'])
            row[direction + '_mbps'] = round(net[f'{kind}_{short}_mbps'] * (1 + epsilon), 6)
        rows.append(row)
    return rows


@lru_cache(maxsize=8)
def _local_labels(data_path):
    # Read labels from local CIFAR pickles; their image arrays are discarded.
    import pickle
    root = Path(data_path) / 'cifar10' / 'cifar-10-batches-py'
    targets = []
    for i in range(1, 6):
        with (root / f'data_batch_{i}').open('rb') as stream:
            data = pickle.load(stream, encoding='bytes')
        targets.extend(data[b'labels'])
    return np.asarray(targets, dtype=np.int64)


@lru_cache(maxsize=32)
def _partition_ids(labels_tuple, client_count, total_samples, alpha, seed):
    from data.na_sfl_data import balanced_partitions
    labels = np.asarray(labels_tuple, dtype=np.int64)
    if total_samples > len(labels):
        raise ValueError('total_samples exceeds local CIFAR labels; simulation never downloads data')
    q, rem = divmod(total_samples, client_count)
    parts = balanced_partitions(labels, client_count, q, alpha, seed)
    used = set(np.concatenate(parts).tolist())
    unused = [int(i) for i in np.random.default_rng(seed).permutation(len(labels)) if int(i) not in used]
    for cid in range(rem):
        parts[cid] = np.append(parts[cid], unused[cid])
    return tuple(tuple(map(int, p)) for p in parts)


def workload_trace(config, client_count, round_id, labels=None):
    """Actual class cardinalities; virtual stress and disjoint fixed data differ."""
    fixed = config['dataset_mode'] == 'dataset_fixed'
    if fixed:
        labels = _local_labels(config['data_path']) if labels is None else np.asarray(labels)
        if labels.ndim != 1 or labels.dtype.kind not in 'iu' or np.any((labels < 0) | (labels > 9)):
            raise ValueError('CIFAR labels must be a nonempty integer vector with classes0..9')
        parts = _partition_ids(tuple(labels.tolist()), client_count, config['total_samples'],
                               config['dirichlet_alpha'], config['seed'])
    rows = []
    for cid in range(client_count):
        if fixed:
            rng = np.random.default_rng(_seed('na_sfl_epoch_v1', config['seed'], round_id, cid))
            ordered = rng.permutation(parts[cid])
            batches = [ordered[s:s + config['batch_size']] for s in range(0, len(ordered), config['batch_size'])]
        else:
            prng = np.random.default_rng(_seed('na_sfl_class_distribution_v1', config['seed'], cid))
            probabilities = prng.dirichlet(np.full(10, config['dirichlet_alpha']))
            batches = [None] * config['batches_per_client']
        for bid, sample_ids in enumerate(batches):
            if fixed:
                batch_labels = labels[sample_ids]
            else:
                size = config['last_batch_size'] if bid == len(batches) - 1 else config['batch_size']
                rng = np.random.default_rng(_seed('na_sfl_virtual_labels_v1', config['seed'], round_id, cid, bid))
                batch_labels = rng.choice(10, size=size, p=probabilities)
            classes, counts = np.unique(batch_labels, return_counts=True)
            row = {'client_id': cid, 'batch_id': bid, 'samples': len(batch_labels),
                   'proto_count': len(classes), 'class_ids': classes.tolist(), 'class_counts': counts.tolist(),
                   'label_sha256': stable_hash(batch_labels.tolist())}
            if fixed:
                row['sample_ids'] = sample_ids.tolist()
            rows.append(row)
    return rows


def build_round_inputs(config, profile, client_count, round_id, server_tflops):
    from simulation.engine import JobSpec
    from simulation.profiles import job_cost
    compute = compute_trace(config, client_count)
    network = network_trace(config, client_count, round_id)
    workload = workload_trace(config, client_count, round_id)
    specs, costs = [], []
    for row in workload:
        cid = row['client_id']
        cost = job_cost(profile, row['samples'], row['proto_count'], compute[cid]['client_type'],
                        backward_multiplier=config['backward_multiplier'],
                        adam_flops_per_param=config['adam_flops_per_param'], sample_ratio=config['sample_ratio'])
        cf = compute[cid]['compute_tflops'] * 1e12
        specs.append(JobSpec(client_id=cid, batch_id=row['batch_id'], samples=row['samples'],
                             proto_count=row['proto_count'], client_type=compute[cid]['client_type'],
                             forward_s=cost['client_forward_flops'] / cf,
                             backward_s=cost['client_backward_flops'] / cf,
                             optimizer_s=cost['client_optimizer_flops'] / cf,
                             server_s=cost['server_job_flops'] / (server_tflops * 1e12),
                             upload_bytes=cost['upload_bytes'], download_bytes=cost['download_bytes'],
                             uplink_mbps=network[cid]['uplink_mbps'], downlink_mbps=network[cid]['downlink_mbps'],
                             propagation_s=config['network']['rtt_ms'] / 2000))
        costs.append({'client_id': cid, 'batch_id': row['batch_id'], **cost})
    return {'specs': specs, 'workload': workload, 'compute': compute, 'network': network, 'costs': costs,
            'workload_sha256': stable_hash(workload), 'compute_sha256': stable_hash(compute),
            'network_sha256': stable_hash(network)}
