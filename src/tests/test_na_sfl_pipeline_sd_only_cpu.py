"""Pure CPU coverage for the separate full-SD W2 ablation."""
import copy
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F


METHOD = 'na_sfl_pipeline_sd_only'


def test_full_sd_pipeline_config_is_separate_and_has_no_proto_or_aux():
    from utils.na_sfl_config import (load_config, PIPELINE_METHOD, PIPELINE_METHODS,
        PIPELINE_SD_ONLY_METHOD, PROTO_METHODS, NO_AUX_METHODS)
    config = load_config(overrides={'method': METHOD})
    old = load_config(overrides={'method': PIPELINE_METHOD})
    assert PIPELINE_SD_ONLY_METHOD == METHOD and METHOD in PIPELINE_METHODS
    assert METHOD not in PROTO_METHODS and METHOD in NO_AUX_METHODS
    assert config['random_sd'] == {'sample_ratio': 1., 'sample_seed': 42}
    assert config['prototype']['fast_sd_weight'] == 1.
    assert all(config['prototype'][key] == 0. for key in
        ('fast_proto_weight', 'slow_proto_weight', 'alignment_weight_beta'))
    assert config['bn_policy'] == 'shared_original'
    assert config['aux_client_ids'] == []
    assert config['pipeline'] == old['pipeline']
    assert old['random_sd'] == {'sample_ratio': .1, 'sample_seed': 42}
    assert old['prototype']['fast_proto_weight'] == .2
    from utils.option import parse_args
    assert parse_args(['--method', METHOD]).config['method'] == METHOD


def test_disabled_compute_profile_preserves_legacy_learning_contract():
    from utils.na_sfl_train import learning_contract
    old = {'method': 'na_sfl_trainer_sender_pipeline', 'rounds': 100, 'result_path': 'old'}
    assert learning_contract({**old, 'compute_model': None}) == learning_contract(old)


@pytest.mark.parametrize('compute', [None, {'sentinel': True}])
def test_initial_evaluation_duration_excludes_initial_transfer_and_is_opt_in(monkeypatch, compute):
    import numpy as np
    from utils import na_sfl_train as train
    clock = [100.]
    monkeypatch.setattr(train.time, 'perf_counter', lambda: clock[0])
    def rates(round_id): clock[0] = 102.
    def transfer(*args):
        clock[0] = 104.
        return []
    def evaluate(*args):
        clock[0] = 110.
        return 12., 2., None
    class StopBeforeLearning(Exception): pass
    def stop(*args): raise StopBeforeLearning()
    monkeypatch.setattr(train, 'check_sources_unchanged', stop)
    owner = SimpleNamespace(args={'rounds': 1, 'compute_model': compute},
        next_round=0, rounds=[], data_sha256=None, initial_evaluation=None, sources={},
        network=SimpleNamespace(apply_round=rates, transfer_models=transfer),
        _model_packets=lambda: [], _load_model_packets=lambda packets: None, _evaluate=evaluate)
    data = np.zeros(1)
    with pytest.raises(StopBeforeLearning):
        train.NASFLTrainer.run(owner, data, data, data, data, [[0]])
    assert owner.initial_evaluation['elapsed_wall_s'] == 10.
    if compute is None:
        assert 'evaluation_wall_s' not in owner.initial_evaluation
    else:
        assert owner.initial_evaluation['evaluation_wall_s'] == 6.


@pytest.mark.parametrize('change', [{'cut': 1}, {'optimizer': 'sgd'},
    {'client_optimizer': {'optimizer': 'sgd'}}, {'server_optimizer': {'optimizer': 'sgd'}}])
def test_compute_profile_requires_matching_cut_and_adam_work(change):
    from utils.na_sfl_config import load_config
    from utils.na_sfl_compute import build_compute_config
    with pytest.raises(ValueError):
        load_config(overrides={'method': METHOD, 'compute_model': build_compute_config(), **change})


@pytest.mark.parametrize('change', [
    {'random_sd': {'sample_ratio': .2}}, {'prototype': {'fast_proto_weight': .2}},
    {'bn_policy': 'dual_running_stats_shared_affine'}, {'aux_client_count': 1},
    {'pipeline': {'accumulation_batches': 1}}])
def test_full_sd_pipeline_rejects_other_learning_contracts(change):
    from utils.na_sfl_config import load_config
    with pytest.raises(ValueError):
        load_config(overrides={'method': METHOD, **change})


def cpu_models(monkeypatch):
    from utils import sflv2, na_sfl_pipeline
    for module in (sflv2, na_sfl_pipeline):
        monkeypatch.setattr(module, '_model_device', lambda model: torch.device('cpu'))
        monkeypatch.setattr(module, '_timed', lambda device, fn: (fn(), 0.))
    return sflv2, na_sfl_pipeline


@pytest.mark.parametrize('sizes', [(8, 3), (3,)])
def test_full_sd_has_unit_ce_and_equal_whole_batch_mean_step(monkeypatch, sizes):
    from utils.na_sfl_config import load_config
    sflv2, api = cpu_models(monkeypatch)
    config = load_config(overrides={'method': METHOD})
    config.update(optimizer='sgd', lr=.01, weight_decay=0.)
    node = api.PipelineClient(0, nn.Conv2d(1, 3, 1), config)
    reference = copy.deepcopy(node.model)
    server = sflv2.SFLV2Server(nn.Sequential(nn.Conv2d(3, 10, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten()), config)
    monkeypatch.setattr(api, 'make_local_prototypes', lambda *args: pytest.fail('Proto construction'))
    monkeypatch.setattr(api, 'sample_indices', lambda *args: pytest.fail('SD sampling'))
    ids = [(1, 0, i) for i in range(len(sizes))]
    node.begin_group(ids)
    packets, data = [], []
    for job, size in zip(ids, sizes):
        images, labels = torch.randn(size, 1, 2, 2), torch.arange(size) % 3
        begun = node.begin(job, images)
        packet = node.prepare_upload(job, begun, labels)
        assert set(packet) == {'job_kind', 'activation', 'labels', 'prototype_compute_s'}
        assert packet['job_kind'] == 'SD_JOB' and packet['prototype_compute_s'] == 0.
        assert packet['activation'].shape[0] == size
        data.append((images, labels))
        packets.append(packet)
    # Bare CE is computed on each whole batch; no class-mean objective exists.
    for images, labels in data:
        (F.cross_entropy(reference(images).mean((2, 3)), labels) / len(sizes)).backward()
    for job, packet in reversed(list(zip(ids, packets))):
        leaf = packet['activation'].detach().requires_grad_()
        F.cross_entropy(leaf.mean((2, 3)), packet['labels']).backward()
        node.backward_job(job, leaf.grad)
    for value, expected in zip(node.model.parameters(), reference.parameters()):
        torch.testing.assert_close(value.grad, expected.grad)
    before = [v.detach().clone() for v in node.model.parameters()]
    node.step_group()
    assert node.version == 1 and node.pending is None and not hasattr(server, 'memory')
    for old, value in zip(before, node.model.parameters()):
        torch.testing.assert_close(value, old - .01 * value.grad)


def mock_cuda(monkeypatch):
    import torch._dynamo
    class Event:
        def __init__(self, **kwargs): pass
        def record(self, *args): pass
        def synchronize(self): pass
        def query(self): return True
        def elapsed_time(self, other): return 0.
    class Stream:
        cuda_stream = 1
        def __init__(self, **kwargs): pass
        def wait_event(self, event): pass
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'is_current_stream_capturing', lambda: False)
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(torch.cuda, 'Stream', Stream)
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: Stream())
    monkeypatch.setattr(torch.cuda, 'device', lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
    original_to = torch.Tensor.to
    def cpu_to(tensor, *args, **kwargs):
        if args and isinstance(args[0], (str, torch.device)) and str(args[0]).startswith('cuda'):
            return tensor
        return original_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'to', cpu_to)
    monkeypatch.setattr(torch.Tensor, 'record_stream', lambda *args: None)
    original_empty = torch.empty_like
    def cpu_empty(tensor, *args, **kwargs):
        kwargs.pop('pin_memory', None)
        return original_empty(tensor, *args, **kwargs)
    monkeypatch.setattr(torch, 'empty_like', cpu_empty)


@pytest.mark.parametrize('tcp', [False, True])
def test_full_sd_actor_partial_odd_groups_and_client_specific_compute(monkeypatch, tmp_path, tcp):
    from utils import deit_async as engine
    from utils.na_sfl_config import load_config
    mock_cuda(monkeypatch)
    sflv2, api = cpu_models(monkeypatch)
    config = load_config(overrides={'method': METHOD, 'n_clients': 2,
        'slow_client_ids': [0], 'batch_size': 8, 'samples_per_client': 20})
    config['compute_model'] = {'sentinel': True}
    nodes = [api.PipelineClient(cid, nn.Conv2d(1, 3, 1), config) for cid in range(2)]
    server = sflv2.SFLV2Server(nn.Sequential(nn.Conv2d(3, 10, 1),
        nn.AdaptiveAvgPool2d(1), nn.Flatten()), config)
    calls, server_calls = [], []
    def targets(config, samples, mode, client_id=0):
        calls.append((client_id, samples, mode))
        return dict(forward=.001 * (client_id + 1), backward=.005, auxiliary=0.)
    monkeypatch.setattr(engine, 'phase_targets', targets)
    import utils.na_sfl_compute as compute
    def client_target(compute, cid, phase, samples, *, optimizer_steps=0, **kwargs):
        assert phase == 'backward' and samples == 0
        return .003 * optimizer_steps
    def server_target(compute, samples, *, optimizer_steps=1):
        server_calls.append((samples, optimizer_steps))
        return .001
    monkeypatch.setattr(compute, 'client_target', client_target)
    monkeypatch.setattr(compute, 'server_target', server_target)
    network = None
    if tcp:
        import socket
        config['network'] = {'send_buffer_sd': 2}
        network = SimpleNamespace(create_connections=lambda: [socket.socketpair() for _ in nodes])
    owner = SimpleNamespace(args=config, device='cuda:0', clients=nodes, server=server,
        isolated_augmentation=True, run_dir=tmp_path, job_records=[], network=network, _log=lambda text: None)
    def batches(images, labels, partition, round_id, cid):
        for index, size in enumerate((8, 8, 4)):
            yield index, (torch.randn(size, 1, 2, 2), torch.arange(size) % 3,
                          torch.arange(index * 8, index * 8 + size))
    owner._client_batches = batches
    rows = engine.run_async_round(owner, None, None, [list(range(20))] * 2, 1)
    assert sorted(calls) == sorted((cid, size, 'server') for cid in range(2) for size in (8, 8, 4))
    assert sorted(server_calls) == [(4, 1)] * 2 + [(8, 1)] * 4
    assert len(rows) == server.version == 6
    assert [node.version for node in nodes] == [2, 2]
    assert sum(row['client_optimizer_step_performed'] for row in rows) == 4
    for row in rows:
        assert row['prototype_used'] is False and row['sd_loss_weight'] == 1.
        assert row['server_samples'] == row['samples']
        assert row['job_kind'] == 'SD_JOB' and row['prototype_compute_s'] == 0.
        assert row['server_phase_padding']['target_s'] == .001
        assert row['server_end_s'] >= row['server_compute_end_s']
        assert row['gradient_available_s'] >= row['server_end_s']
        expected = .002 + (.003 if row['client_optimizer_step_performed'] else 0.)
        assert row['client_phase_padding']['backward']['target_s'] == pytest.approx(expected)
    assert owner.last_async_boundary['success'] and not torch.cuda.is_initialized()
    import numpy as np
    from utils.na_sfl_train import NASFLTrainer
    assert NASFLTrainer._validate_jobs(owner, rows, [np.arange(20)] * 2, 1) == 6
    if tcp:
        transport = owner.last_async_boundary['transport']
        assert transport['frames_sent'] == transport['frames_received'] == 12
        assert transport['pending_sd'] == transport['pending_gradients'] == 0
