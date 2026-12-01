"""Adapter control boundaries using Python fakes, meta profiles and virtual time.

No real model forward, backward, optimizer update or CUDA allocation runs here.
"""
from collections import Counter
import importlib
import io
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

SRC = Path(__file__).resolve().parents[1]
FEDOPTIMA = SRC / 'reference_external/FedOptima'
for directory in (FEDOPTIMA / '.hsfl_deps', FEDOPTIMA):
    sys.path.insert(0, str(directory))


def runtime():
    return importlib.import_module('hsfl.runtime')


def constructor(monkeypatch, tmp_path, **kwargs):
    module = runtime()
    monkeypatch.setattr(module, 'SRC', tmp_path)
    monkeypatch.setattr(module, 'source_map', lambda:{})
    return module.MatchedExperiment(tmp_path / 'results' / 'new_run', **kwargs)


def test_default_settings_preserve_gpu1_old_pacing_and_stop(monkeypatch, tmp_path):
    experiment = constructor(monkeypatch, tmp_path)
    assert experiment.gpu_uuid == 'GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50'
    assert experiment.compute_model is None
    assert experiment.control.max_rounds is None
    assert experiment.control.max_wall_s == 18000
    assert experiment.config_record['client_compute_seconds'] == {'forward':.3,'backward':.6,'auxiliary':.1}
    assert experiment.config_record['stop']['strict_mean_above'] == 70


def test_optin_settings_are_detached_and_fixed_rounds_replace_old_limits(monkeypatch, tmp_path):
    settings = dict(gpu_uuid='GPU-7d535c37-129f-638e-71e0-06eeae4751f5', rounds=100,
                    compute_model=None, network={'round_rate_variation':.1, 'rate_seed':43})
    experiment = constructor(monkeypatch, tmp_path, settings=settings)
    settings['network']['rate_seed'] = 99
    assert experiment.gpu_uuid == 'GPU-7d535c37-129f-638e-71e0-06eeae4751f5'
    assert experiment.control.max_rounds == 100
    assert experiment.control.max_wall_s is None
    assert experiment.config_record['device'] == 0
    assert experiment.config_record['network']['rate_seed'] == 43
    assert experiment.config_record['network']['send_buffer_sd'] == 1
    assert experiment.config_record['stop']['strict_mean_above'] is None


def test_fixed_main_settings_do_not_shortcircuit_smoke_partial_gates(monkeypatch, tmp_path):
    experiment = constructor(monkeypatch, tmp_path, smoke=True, settings={'rounds':100})
    assert experiment.control.max_rounds is None
    assert experiment.control.max_wall_s == 240
    assert experiment.config_record['stop']['fixed_round_cap'] is None
    assert experiment.config_record['stop']['smoke_min_evaluations'] == 2
    # A high accuracy early in Smoke still cannot stop before all partial gates.
    experiment.control.start()
    for _ in range(10):
        experiment.control.record_visits(0, 30000)
        experiment.control.record_evaluation(10000, 10000)
    assert not experiment.control.poll_stop()


def test_aux_profile_is_canonical_meta_only_and_preserves_cpu_rng():
    before = torch.get_rng_state().clone()
    profile = runtime().profile_auxiliary()
    # Conv 18882560 + BN 57344 + ReLU 8192 + Pool 6144 + Linear 40970.
    assert profile['forward_flops_per_sample'] == 18995210
    assert profile['params'] == 57450
    assert profile['input_shape'] == [1,128,16,16]
    assert profile['output_shape'] == [1,10]
    assert profile['unsupported_operations'] == []
    assert torch.equal(before, torch.get_rng_state())
    assert not torch.cuda.is_initialized()


def test_public_run_forwards_settings_without_launching_gpu(monkeypatch, tmp_path):
    module = runtime()
    observed = {}
    class Experiment:
        def __init__(self, directory, **kwargs):
            observed.update(path=directory, **kwargs)
        def run(self):
            return {'status':'test'}
    monkeypatch.setattr(module, 'MatchedExperiment', Experiment)
    settings = {'rounds':100}
    assert module.run(result_path=tmp_path, smoke=True, settings=settings) == {'status':'test'}
    assert observed == {'path':tmp_path,'smoke':True,'settings':settings}


class VirtualTime:
    def __init__(self):
        self.value = 0.
        self.waits = []
        self.stopped = False
    def clock(self):
        return self.value
    def is_set(self):
        return self.stopped
    def wait(self, amount):
        self.waits.append(amount)
        self.value += amount
        return self.stopped
    def set(self):
        self.stopped = True


class FakeDevice:
    def __init__(self, kind='cuda'):
        self.type = kind
    def __str__(self):
        return self.type + ':0'


class FakeBatch:
    def __init__(self, samples, device='cuda'):
        self.samples = samples
        self.device = FakeDevice(device)
    def __len__(self):
        return self.samples


class FakeNet:
    """Only advances the virtual clock; carries no tensors or model math."""
    def __init__(self, clock, delay=0., device='cuda'):
        self.clock, self.delay = clock, delay
        self.parameter = SimpleNamespace(device=FakeDevice(device))
        self.training = True
        self.calls = 0
    def parameters(self):
        return iter((self.parameter,))
    def forward(self, inputs):
        self.calls += 1
        self.clock.value += self.delay
        return inputs
    def __call__(self, inputs):
        return self.forward(inputs)


class FakeOptimizer:
    def __init__(self):
        self.calls = 0
    def step(self, *args, **kwargs):
        self.calls += 1


def fake_client(clock, client_id, *, forward_delay=0., auxiliary_delay=0.):
    return SimpleNamespace(net=FakeNet(clock, forward_delay),
        auxiliary_net=FakeNet(clock, auxiliary_delay),
        optimiser=FakeOptimizer(), auxiliary_optimiser=FakeOptimizer(),
        config=SimpleNamespace(CLIENT_INDEX=client_id))


def install_virtual_cuda(monkeypatch, module, clock):
    class Event:
        def __init__(self, **kwargs):
            pass
        def record(self, stream):
            self.at = clock.value
        def elapsed_time(self, other):
            return (other.at-self.at)*1000
    monkeypatch.setattr(module.torch.cuda, 'Event', Event)
    monkeypatch.setattr(module.time, 'perf_counter', clock.clock)
    return SimpleNamespace(synchronize=lambda:None)


def minimal_compute_experiment(module, clock):
    experiment = module.MatchedExperiment.__new__(module.MatchedExperiment)
    experiment.compute_model = {'timing':'test'}
    experiment.auxiliary_profile = dict(forward_flops_per_sample=18995210, params=57450)
    experiment.control = module.ExperimentControl(max_wall_s=18000, clock=clock.clock)
    experiment.control.stop_event = clock
    experiment.control.start()
    experiment.client_phase = [Counter() for _ in range(10)]
    experiment.client_steps = [0]*10
    experiment.client_partial = [0]*10
    experiment.server_steps = 0
    experiment.server_serviced = [0]*10
    experiment.server_phase = Counter()
    experiment.compute_records = []
    experiment.compute_lock = threading.Lock()
    experiment.trace_lock = threading.Lock()
    experiment.trace_records = []
    experiment.trace_stream = io.StringIO()
    return experiment


def test_flops_client_targets_charge_both_optimizers_once_at_the_actual_update(monkeypatch):
    module = runtime()
    clock = VirtualTime()
    stream = install_virtual_cuda(monkeypatch, module, clock)
    experiment = minimal_compute_experiment(module, clock)
    calls = []
    def client_target(compute, cid, phase, samples, **kwargs):
        calls.append((cid,phase,samples,kwargs))
        return {'forward':.02,'backward':.03,'auxiliary':.04}[phase]
    monkeypatch.setitem(sys.modules, 'utils.na_sfl_compute', SimpleNamespace(client_target=client_target))
    client = fake_client(clock, 5, forward_delay=.005, auxiliary_delay=.005)
    loader = SimpleNamespace(last_batch_size=56)
    experiment.pace_client(client, loader, stream)
    output = client.net(FakeBatch(56))
    client.auxiliary_net(output)
    client.auxiliary_optimiser.step()
    client.optimiser.step()
    assert calls == [(5,'forward',56,{}), (5,'backward',56,{'optimizer_steps':1}),
        (5,'auxiliary',56,{'optimizer_steps':1,'auxiliary_forward_flops_per_sample':18995210,'auxiliary_params':57450})]
    assert clock.value == pytest.approx(.09)
    assert experiment.control.snapshot()['total_visits'] == 56
    assert experiment.client_steps[5] == 1 and experiment.client_partial[5] == 1
    assert client.optimiser.calls == client.auxiliary_optimiser.calls == 1
    assert experiment.trace_records[0]['event'] == 'client_cuda_verified'
    rows = experiment.compute_records
    assert [row['phase'] for row in rows] == ['forward','aux_backward_steps']
    assert [row['target_s'] for row in rows] == pytest.approx([.02,.07])
    assert sum(row['padding_s'] for row in rows) == pytest.approx(.08)
    assert sum(row['actual_cuda_s'] for row in rows) == pytest.approx(.01)
    assert rows[-1]['client_backward_target_s'] == .03
    assert rows[-1]['auxiliary_target_s'] == .04


def test_one_server_target_is_paid_before_a_successful_job_is_visible(monkeypatch):
    module = runtime()
    clock = VirtualTime()
    stream = install_virtual_cuda(monkeypatch, module, clock)
    experiment = minimal_compute_experiment(module, clock)
    experiment.server_stream = stream
    def server_target(compute, samples, **kwargs):
        assert samples == 56 and kwargs == {'optimizer_steps':1}
        return .05
    monkeypatch.setitem(sys.modules, 'utils.na_sfl_compute', SimpleNamespace(server_target=server_target))
    server = module.MatchedServerModel.__new__(module.MatchedServerModel)
    server.net = FakeNet(clock, .012)
    server.optimiser = FakeOptimizer()
    server.attach(experiment)
    server.pending_samples = [(28,0),(28,5)]
    server.net(FakeBatch(56))
    assert experiment.server_steps == 0
    server.optimiser.step()
    assert clock.value == pytest.approx(.05)
    assert experiment.server_steps == 1
    assert experiment.server_serviced == [28,0,0,0,0,28,0,0,0,0]
    assert len(experiment.compute_records) == 1
    assert experiment.compute_records[0]['role'] == 'server'
    assert experiment.compute_records[0]['padding_s'] == pytest.approx(.038)
    assert experiment.compute_records[0]['actual_cuda_s'] == pytest.approx(.012)
    assert server.optimiser.calls == 1
    assert experiment.trace_records[-1]['event'] == 'service_end'
    assert experiment.trace_records[-1]['service_id'] == 1


def test_compute_overrun_is_recorded_without_extra_delay(monkeypatch):
    module = runtime()
    clock = VirtualTime()
    stream = install_virtual_cuda(monkeypatch, module, clock)
    experiment = minimal_compute_experiment(module, clock)
    monkeypatch.setitem(sys.modules, 'utils.na_sfl_compute', SimpleNamespace(client_target=lambda *args,**kwargs:.01))
    client = fake_client(clock, 0, forward_delay=.04)
    experiment.pace_client(client, SimpleNamespace(last_batch_size=128), stream)
    client.net(FakeBatch(128))
    assert clock.waits == []
    assert experiment.compute_records[0]['overrun_s'] == pytest.approx(.03)


def test_optin_compute_is_validated_and_no_old_fixed_seconds_remain(monkeypatch, tmp_path):
    from utils.na_sfl_compute import build_compute_config
    compute = build_compute_config()
    experiment = constructor(monkeypatch, tmp_path, settings={'rounds':100,'compute_model':compute})
    compute['client_tflops'][0] = 999
    assert experiment.compute_model['client_tflops'][0] < 2
    assert experiment.config_record['client_compute_seconds'] == {'forward':0.,'backward':0.,'auxiliary':0.}
    assert experiment.config_record['auxiliary_compute_profile']['params'] == 57450
    assert experiment.config_record['compute_model']['server_tflops'] == 20
    assert not torch.cuda.is_initialized()


def test_invalid_compute_is_rejected_before_output_directory_creation(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match='compute'):
        constructor(monkeypatch, tmp_path, settings={'compute_model':{}})
    assert not (tmp_path/'results'/'new_run').exists()


def test_runtime_real_compute_api_includes_actual_aux_and_both_adam_costs(monkeypatch):
    from utils.na_sfl_compute import build_compute_config
    module = runtime()
    compute = build_compute_config()
    clock = VirtualTime()
    stream = install_virtual_cuda(monkeypatch, module, clock)
    experiment = minimal_compute_experiment(module, clock)
    experiment.compute_model = compute
    client = fake_client(clock, 3)
    experiment.pace_client(client, SimpleNamespace(last_batch_size=56), stream)
    client.auxiliary_net(client.net(FakeBatch(56)))
    client.auxiliary_optimiser.step()
    client.optimiser.step()
    # Independently derive the whole update's FLOPs: full Client F/B and Adam,
    # plus the canonical author's Aux F/B and its own Adam, once each.
    denominator = compute['client_tflops'][3]*1e12
    expected = (3*56*(compute['client_forward_flops_per_sample']+18995210)
                +14*(compute['client_params']+57450))/denominator
    assert clock.value == pytest.approx(expected)
    assert sum(row['target_s'] for row in experiment.compute_records) == pytest.approx(expected)
    assert client.optimiser.calls == client.auxiliary_optimiser.calls == 1


def test_stopping_during_padding_keeps_a_successful_client_step_and_reason(monkeypatch):
    module = runtime()
    clock = VirtualTime()
    stream = install_virtual_cuda(monkeypatch, module, clock)
    experiment = minimal_compute_experiment(module, clock)
    monkeypatch.setitem(sys.modules,'utils.na_sfl_compute',SimpleNamespace(client_target=lambda *args,**kwargs:.02))
    client = fake_client(clock, 0)
    experiment.pace_client(client, SimpleNamespace(last_batch_size=56),stream)
    client.auxiliary_net(client.net(FakeBatch(56)))
    client.auxiliary_optimiser.step()
    experiment.control.request_stop('fixed_round_cap')
    client.optimiser.step()
    assert experiment.control.snapshot()['reason'] == 'fixed_round_cap'
    assert experiment.control.snapshot()['total_visits'] == 56
    assert experiment.compute_records[-1]['interrupted']
    assert client.optimiser.calls == client.auxiliary_optimiser.calls == 1


@pytest.mark.parametrize('input_device,parameter_device', [('cpu','cuda'), ('cuda','cpu')])
def test_client_cuda_guard_rejects_bad_placement_before_any_work(monkeypatch, input_device, parameter_device):
    module = runtime()
    clock = VirtualTime()
    stream = install_virtual_cuda(monkeypatch, module, clock)
    experiment = minimal_compute_experiment(module, clock)
    client = fake_client(clock, 0)
    client.net.parameter.device = FakeDevice(parameter_device)
    experiment.pace_client(client, SimpleNamespace(last_batch_size=56), stream)
    with pytest.raises(RuntimeError, match='must be CUDA'):
        client.net(FakeBatch(56, input_device))
    assert client.net.calls == 0 and not experiment.compute_records
    assert not experiment.trace_records and clock.value == 0.


def mock_gpu_queries(monkeypatch, module, target_uuid, processes):
    queries = []
    def query(arguments, **kwargs):
        queries.append(arguments)
        if '--query-compute-apps=gpu_uuid,pid,used_gpu_memory' in arguments:
            return SimpleNamespace(stdout=processes)
        assert '--id='+target_uuid in arguments
        return SimpleNamespace(stdout=target_uuid+', NVIDIA RTX A5000, 24000, 1, 23999, 30, 0\n')
    monkeypatch.setattr(module.subprocess, 'run', query)
    # Before the fix the adapter used this separate free/util-only query.
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *args,**kwargs:
        target_uuid+', NVIDIA RTX A5000, 23999, 24000, 0')
    return queries


def test_idle_resident_compute_process_is_rejected_before_cuda_seed(monkeypatch, tmp_path):
    module = runtime()
    gpu0 = 'GPU-7d535c37-129f-638e-71e0-06eeae4751f5'
    experiment = constructor(monkeypatch, tmp_path, settings={'gpu_uuid':gpu0,'rounds':100})
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',gpu0)
    mock_gpu_queries(monkeypatch,module,gpu0,gpu0+', 9123, 1\n')
    monkeypatch.setattr(module.torch.cuda,'is_available',lambda:True)
    monkeypatch.setattr(module.torch.cuda,'device_count',lambda:1)
    def forbidden_seed(*args, **kwargs):
        raise AssertionError('CUDA seed must not run while another process is resident')
    monkeypatch.setattr(module.torch.cuda,'manual_seed',forbidden_seed)
    with pytest.raises(RuntimeError,match='busy'):
        experiment.run()
    guard = __import__('json').loads((experiment.directory/'gpu_guard.json').read_text())
    assert not guard['accepted']
    assert guard['configured_gpu_uuid'] == gpu0
    assert guard['gpu']['utilization_percent'] == 0
    assert guard['gpu']['compute_processes'] == [gpu0+', 9123, 1']
    assert not torch.cuda.is_initialized()


def test_preflight_ignores_other_gpu_processes_and_preserves_default_gpu1(monkeypatch):
    module = runtime()
    gpu1 = 'GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50'
    gpu0 = 'GPU-7d535c37-129f-638e-71e0-06eeae4751f5'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES',gpu1)
    queries = mock_gpu_queries(monkeypatch,module,gpu1,gpu0+', 9123, 1\n')
    guard = module.gpu_preflight(gpu1)
    assert guard['accepted']
    assert guard['configured_gpu_uuid'] == gpu1
    assert guard['gpu']['uuid'] == gpu1
    assert guard['gpu']['compute_processes'] == []
    assert len(queries) == 2
    assert not torch.cuda.is_initialized()
