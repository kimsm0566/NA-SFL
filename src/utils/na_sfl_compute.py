"""FLOPs/FLOPS target durations for opt-in *actual* CUDA learning.

Targets describe assumed independent hardware. Actual shared-GPU operation
times remain a lower bound; padding never accelerates a slower operation.
Model metadata is computed once before training; this module initializes no
CUDA context and allocates no real training tensors.
"""
from copy import deepcopy
from functools import lru_cache
import math


def _positive(value, name, zero=False):
    if (isinstance(value, bool) or not isinstance(value, (float, int))
            or not math.isfinite(value) or (value < 0 if zero else value <= 0)):
        raise ValueError(name + ' must be finite and ' + ('nonnegative' if zero else 'positive'))
    return value


@lru_cache(maxsize=2)
def _model_profile(model_id='resnet18_cifar'):
    from simulation.profiles import profile_model
    return profile_model(model_id)


def build_compute_config(model_id='resnet18_cifar', seed=42, n_clients=10,
                         server_tflops=20., backward_multiplier=2., adam_flops_per_param=14.):
    if model_id not in ('resnet18_cifar','vgg5') or type(seed) is not int or seed < 0 or type(n_clients) is not int or n_clients < 1:
        raise ValueError('actual-learning compute model requires ResNet18 or VGG5 and positive Client count')
    from simulation.scenario import compute_trace, load_config
    p = _model_profile(model_id)
    rates = compute_trace(load_config(overrides={'seed': seed}), n_clients)
    c = {'type': 'hasfl_flops_flops', 'model_id': model_id, 'cut': 2, 'seed': seed,
         'client_tflops': [r['compute_tflops'] for r in rates], 'server_tflops': server_tflops,
         'backward_multiplier': backward_multiplier, 'adam_flops_per_param': adam_flops_per_param,
         **{key: p[key] for key in ('client_forward_flops_per_sample', 'server_forward_flops_per_sample',
                                    'client_params', 'server_params')},
         'flops_convention': deepcopy(p['flops_convention']),
         'timing_policy': 'max(actual phase wall, FLOPs/FLOPS target); synchronize own stream; report overruns',
         'server_capacity_scope': 'one shared resource across all Server models/replicas',
         'hardware_source': 'HASFL Table I assumptions; not measured Xavier or GPU throughput'}
    return validate_compute_config(c, n_clients=n_clients)


def validate_compute_config(c, n_clients=10):
    if not isinstance(c, dict):
        raise ValueError('compute_model must be a resolved mapping')
    c = deepcopy(c)
    if (c.get('type') != 'hasfl_flops_flops' or c.get('model_id') not in ('resnet18_cifar','vgg5') or c.get('cut') != 2
            or type(n_clients) is not int or n_clients < 1):
        raise ValueError('unsupported actual-learning compute model/cut')
    rates = c.get('client_tflops')
    if not isinstance(rates, list) or len(rates) != n_clients:
        raise ValueError('client_tflops must give one capability per Client')
    for rate in rates:
        _positive(rate, 'Client TFLOPS')
    for key in ('server_tflops', 'backward_multiplier', 'client_forward_flops_per_sample', 'server_forward_flops_per_sample'):
        _positive(c.get(key), key)
    _positive(c.get('adam_flops_per_param'), 'adam_flops_per_param', zero=True)
    for key in ('client_params', 'server_params'):
        if type(c.get(key)) is not int or c[key] < 1:
            raise ValueError(key + ' must be a positive parameter count')
    expected = _model_profile(c['model_id'])
    for key in ('client_forward_flops_per_sample','server_forward_flops_per_sample','client_params','server_params'):
        if c[key] != expected[key]:
            raise ValueError('compute profile differs from the actual model: '+key)
    return c


def _samples(value):
    if type(value) is not int or value < 0:
        raise ValueError('samples must be a nonnegative integer')
    return value


def client_target(compute, client_id, phase, samples, *, optimizer_steps=0,
                  auxiliary_forward_flops_per_sample=0., auxiliary_params=0):
    """Seconds at assumed capability; samples0 permits optimizer-only costs.

    Auxiliary includes one Aux Adam and no Client backward. A FedOptima local
    update therefore adds auxiliary target to backward(...,optimizer_steps=1).
    """
    if type(client_id) is not int or not 0 <= client_id < len(compute['client_tflops']):
        raise ValueError('invalid Client identity for compute model')
    _samples(samples)
    if type(optimizer_steps) is not int or optimizer_steps < 0:
        raise ValueError('optimizer_steps must be nonnegative integer')
    forward = samples * compute['client_forward_flops_per_sample']
    if phase == 'forward':
        flops = forward
        if optimizer_steps:
            raise ValueError('Client Forward does not perform optimizer steps')
    elif phase == 'backward':
        flops = compute['backward_multiplier'] * forward + optimizer_steps * compute['adam_flops_per_param'] * compute['client_params']
    elif phase == 'auxiliary':
        _positive(auxiliary_forward_flops_per_sample, 'Aux Forward FLOPs', zero=True)
        _positive(auxiliary_params, 'Aux parameters', zero=True)
        flops = ((1 + compute['backward_multiplier']) * samples * auxiliary_forward_flops_per_sample
                 + compute['adam_flops_per_param'] * auxiliary_params)
    else:
        raise ValueError('unknown Client compute phase')
    return flops / (compute['client_tflops'][client_id] * 1e12)


def server_target(compute, samples, *, optimizer_steps=1):
    _samples(samples)
    if type(optimizer_steps) is not int or optimizer_steps < 0:
        raise ValueError('optimizer_steps must be nonnegative integer')
    flops = ((1 + compute['backward_multiplier']) * samples * compute['server_forward_flops_per_sample']
             + optimizer_steps * compute['adam_flops_per_param'] * compute['server_params'])
    return flops / (compute['server_tflops'] * 1e12)


def server_work_samples(batch):
    """Classifier Forward work; separate from Client visits/prototype counts.

    Bare CE uses the actual transmitted SD count. Prototype jobs additionally
    classify each class mean once. The caller charges one Adam per batch.
    """
    jobs = batch.get('jobs')
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('Server batch must have processed jobs')
    total = 0
    for job in jobs:
        if 'proto_class_ids' in job:
            kind = job.get('job_kind')
            if kind not in ('SD_JOB', 'HYBRID_JOB', 'PROTO_JOB'):
                raise ValueError('unknown prototype work kind')
            sd = job['samples'] if kind == 'SD_JOB' else job['selected_sd_count'] if kind == 'HYBRID_JOB' else 0
            total += _samples(sd) + len(job['proto_class_ids']) + _samples(job.get('pseudo_samples_generated', 0))
        else:
            total += _samples(job['samples'])
    if total < 1:
        raise ValueError('Server work must contain at least one classifier sample')
    return total
