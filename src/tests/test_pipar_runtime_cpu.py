"""Execute the official PiPAR split loops on small CPU models and real sockets."""
from copy import deepcopy
import socket
import threading

import pytest
import torch
from torch import nn


def adapter():
    try:
        from utils import pipar_runtime
    except ImportError as error:
        pytest.fail('PiPAR runtime is missing: ' + str(error))
    return pipar_runtime


class Loader:
    def __init__(self, cid):
        generator = torch.Generator().manual_seed(42 + cid)
        self.batches = [(torch.randn(n, 3, generator=generator),
                         torch.randint(0, 2, (n,), generator=generator)) for n in (128, 56)]
        self.last_sample_ids = []
        self.epoch = 0
    def __len__(self):
        return len(self.batches)
    def __iter__(self):
        self.epoch += 1
        start = 0
        for inputs, targets in self.batches:
            self.last_sample_ids = list(range(start, start + len(targets)))
            start += len(targets)
            yield inputs, targets


def test_official_loop_definitions_load_without_generic_import_collisions():
    module = adapter()
    loops = module.author_functions()
    assert set(loops) == {'client_train_split', 'server_train_split', 'split_batch', 'get_average_model'}
    for name, function in loops.items():
        assert 'reference_external/PipeLearn/' in function.__code__.co_filename
    for size in (128, 56):
        chunks = list(loops['split_batch'](torch.zeros(size, 3), torch.zeros(size), 2))
        assert [len(x) for x, _ in chunks] == [size // 2] * 2


def test_author_pipeline_matches_microbatch_reference_one_step_and_partial_drain():
    module = adapter()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    client, server = nn.Linear(3, 4), nn.Linear(4, 2)
    expected_client, expected_server = deepcopy(client), deepcopy(server)
    loader = Loader(0)
    optimizers = [torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0005)
                  for model in (expected_client, expected_server)]
    for images, labels in loader.batches:
        for x, y in zip(images.chunk(2), labels.chunk(2)):
            loss = nn.functional.cross_entropy(expected_server(expected_client(x)), y) / 2
            loss.backward()
        for optimizer in optimizers:
            optimizer.step(); optimizer.zero_grad()
    pair = socket.socketpair()
    session = module.EpochSession([client], [server], [loader], [pair],
                                 round_id=1, device='cpu', compute_model=None)
    result = session.run()
    for actual, expected in ((client, expected_client), (server, expected_server)):
        for a, e in zip(actual.parameters(), expected.parameters()):
            assert torch.allclose(a, e, atol=1e-7, rtol=1e-6)
    assert result['client_steps'] == result['server_steps'] == [2]
    assert result['client_visits'] == result['server_visits'] == [184]
    assert result['client_partial_batches'] == [1]
    assert result['microbatch_sizes'] == [[64, 64, 28, 28]]
    assert result['drained'] is True and result['server_peak_concurrency'] == 1
    assert all(x['pending_sends'] == 0 for x in result['wire'])
    a, b = result['wire']
    assert a['wire_sent_bytes'] == b['wire_received_bytes']
    assert b['wire_sent_bytes'] == a['wire_received_bytes']
    assert len(result['jobs']) == 4
    assert [x['sample_ids'] for x in result['jobs']] == [list(range(64)), list(range(64, 128)),
                                                        list(range(128, 156)), list(range(156, 184))]


def test_all_server_replicas_share_one_resource_and_both_halves_are_averaged():
    module = adapter()
    torch.set_num_threads(1)
    clients = [nn.Linear(3, 4) for _ in range(2)]
    servers = [nn.Linear(4, 2) for _ in range(2)]
    expected = []
    for models in (clients, servers):
        expected.append({key: sum(model.state_dict()[key] for model in models) / 2
                         for key in models[0].state_dict()})
    averaged = module.average_halves(clients, servers, weights=[3000, 3000])
    for role, ref in zip(('client', 'server'), expected):
        assert all(torch.allclose(averaged[role][key], value, atol=1e-7, rtol=1e-6) for key, value in ref.items())
    result = module.EpochSession(clients, servers, [Loader(0), Loader(1)],
        [socket.socketpair(), socket.socketpair()], round_id=1, device='cpu', compute_model=None).run()
    assert result['server_peak_concurrency'] == 1
    assert result['client_steps'] == result['server_steps'] == [2, 2]
    assert result['server_total_samples'] == 368


def test_worker_failure_aborts_all_sockets_without_surviving_threads():
    module = adapter()
    class Broken(nn.Linear):
        def forward(self, value):
            raise ValueError('intentional test forward failure')
    session = module.EpochSession([nn.Linear(3, 4)], [Broken(4, 2)], [Loader(0)],
        [socket.socketpair()], round_id=1, device='cpu', compute_model=None)
    with pytest.raises(RuntimeError, match='worker failed'):
        session.run()
    assert all(not thread.is_alive() for thread in session.threads)
    assert all(not comm.sender.is_alive() for comm in session.channels)


@pytest.mark.parametrize('change', [{'rounds': 0}, {'cut': 1}, {'pipeline_depth': 3},
                                   {'gpu_uuid': 'GPU-not-permitted'}])
def test_runtime_settings_reject_unauthorized_comparison_changes(change):
    module = adapter()
    with pytest.raises(ValueError):
        module.validate_settings({'compute_model': {}, **change})


def test_flops_targets_charge_each_microbatch_and_one_adam_per_logical_batch():
    module = adapter()
    from utils.na_sfl_compute import build_compute_config, client_target, server_target
    compute = build_compute_config()
    result = module.EpochSession([nn.Linear(3, 4)], [nn.Linear(4, 2)], [Loader(0)],
        [socket.socketpair()], round_id=1, device='cpu', compute_model=compute).run()
    phases = result['phases']
    expected_client = (client_target(compute, 0, 'forward', 184)
                       + client_target(compute, 0, 'backward', 184, optimizer_steps=2))
    expected_server = server_target(compute, 184, optimizer_steps=2)
    for role, target in [('client', expected_client), ('server', expected_server)]:
        rows = [row for row in phases if row['role'] == role]
        assert sum(row['target_s'] for row in rows) == pytest.approx(target)
        assert sum(row['optimizer_steps'] for row in rows) == 2
    servers = sorted([row for row in phases if row['role'] == 'server'],
                     key=lambda row: row['started_monotonic_s'])
    assert all(a['completed_monotonic_s'] <= b['started_monotonic_s'] for a, b in zip(servers, servers[1:]))


def test_author_provenance_records_exact_source_and_public_runtime_entrypoint():
    module = adapter()
    import hashlib
    from pathlib import Path
    provenance = module.author_provenance()
    assert provenance['commit'] == 'a53421ec62e1617dc9a5af54a9c1ee907004d1ff'
    assert len(provenance['definitions']) == 4
    for item in provenance['definitions']:
        assert hashlib.sha256(item['source'].encode()).hexdigest() == item['extracted_source_sha256']
        assert hashlib.sha256((module.AUTHOR / item['file']).read_bytes()).hexdigest() == item['file_sha256']
    assert callable(getattr(module, 'run', None)), 'public run(result_path, *, settings, smoke=False) is missing'


def test_smoke_final_model_is_validated_then_removed_without_registry_changes(tmp_path, monkeypatch):
    module = adapter()
    record = module.Experiment.__new__(module.Experiment)
    record.directory, record.smoke = tmp_path, True
    record.clients, record.servers = [nn.Linear(3, 4)], [nn.Linear(4, 2)]
    record.optimizers = {role:[torch.optim.Adam(model.parameters())] for role, model in
                         [('client', record.clients[0]), ('server', record.servers[0])]}
    record.config, record.sources, record.rows = {}, {}, []
    result = record.save_final()
    assert result['discarded_after_finite_validation'] is True
    assert not (tmp_path / 'checkpoints/final.pt').exists()
    assert (tmp_path / 'checkpoint_discard.json').is_file()


def test_nonfinite_activation_aborts_before_any_server_update():
    module = adapter()
    class Nonfinite(nn.Linear):
        def forward(self, value):
            return super().forward(value) * float('nan')
    session = module.EpochSession([Nonfinite(3, 4)], [nn.Linear(4, 2)], [Loader(0)],
        [socket.socketpair()], round_id=1, device='cpu', compute_model=None)
    with pytest.raises(RuntimeError, match='nonfinite'):
        session.run()
    assert session.steps['server'] == [0]


def test_per_job_trace_links_actual_activation_and_returned_gradient_to_service():
    module = adapter()
    result = module.EpochSession([nn.Linear(3, 4)], [nn.Linear(4, 2)], [Loader(0)],
        [socket.socketpair()], round_id=1, device='cpu', compute_model=None).run()
    server = [row for row in result['phases'] if row['role'] == 'server' and row['samples']]
    client = [row for row in result['phases'] if row['role'] == 'client' and row['phase'] == 'backward']
    assert [row['job_id'] for row in server] == [row['job_id'] for row in client]
    assert len({tuple(row['job_id']) for row in server}) == 4
    for job in result['jobs']:
        assert job['received_monotonic_s'] <= job['server_start_monotonic_s'] <= job['server_end_monotonic_s']
        assert job['server_end_monotonic_s'] <= job['gradient_received_monotonic_s']
        assert job['gradient_payload_bytes'] == job['samples'] * 4 * 4


def test_persistent_cuda_stream_factory_is_reused_across_rounds_without_cuda_calls(monkeypatch):
    module = adapter()
    calls = []
    class FakeStream:
        def __init__(self, *, device):
            self.cuda_stream = len(calls) + 100
            calls.append(self)
    monkeypatch.setattr(torch.cuda, 'Stream', FakeStream)
    streams = module.make_actor_streams(1, torch.device('cuda:0'))
    assert len(calls) == 2
    for round_id in (1, 2):
        pairs = [socket.socketpair()]
        session = module.EpochSession([nn.Linear(3, 4)], [nn.Linear(4, 2)], [Loader(0)],
            pairs, round_id=round_id, device='cuda:0', compute_model=None, streams=streams)
        assert session.streams is streams
        assert module.actor_stream_ids(session.streams) == {'client': [100], 'server': [101]}
        for hook in session._hooks:
            hook.remove()
        for sock in pairs[0]:
            sock.close()
    assert len(calls) == 2, 'later rounds must not create more CUDA streams'


def test_elapsed_origin_precedes_initial_tcp_distribution(monkeypatch):
    module = adapter()
    from types import SimpleNamespace
    experiment = module.Experiment.__new__(module.Experiment)
    experiment.clients = [nn.Linear(3, 4)]
    experiment.training_started = None
    observations = []
    class Network:
        def transfer_models(self, states, direction, tag):
            observations.append((experiment.training_started, direction, tag))
            return states
    monkeypatch.setattr(torch.cuda, 'current_stream', lambda device: SimpleNamespace(synchronize=lambda: None))
    experiment.distribute_initial(Network())
    assert observations[0][0] is not None
    assert observations[0][1:] == ('download', 'initial_client_distribution')
    assert experiment.initial_distribution_wall_s >= 0


def test_round_peak_reset_and_cpu_trace_stream_identity(monkeypatch):
    module = adapter()
    calls = []
    monkeypatch.setattr(torch.cuda, 'reset_peak_memory_stats', lambda device: calls.append(device))
    experiment = module.Experiment.__new__(module.Experiment)
    experiment.reset_round_peak()
    experiment.reset_round_peak()
    assert calls == [0, 0]
    result = module.EpochSession([nn.Linear(3, 4)], [nn.Linear(4, 2)], [Loader(0)],
        [socket.socketpair()], round_id=1, device='cpu', compute_model=None).run()
    assert result['stream_ids'] == {'client': [None], 'server': [None]}
    assert all('stream_id' in row and row['stream_id'] is None for row in result['phases'])
