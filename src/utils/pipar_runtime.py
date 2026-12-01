"""Measured HSFL environment for the official PipeLearn/PiPAR split loops.

The author's Client.train_split and ServerReplica.train_split definitions are
compiled unchanged from the pinned source, without importing unrelated author
model/profiler packages. Fixed cut2/depth2, canonical models/data, Adam, typed
CPU-frozen TCP, a total serialized Server resource and epoch FedAvg are explicit
environment choices. This is not PiPAR's automatic split/depth optimization.
"""
from __future__ import annotations

import ast
from collections import Counter
from copy import deepcopy
from datetime import datetime
from functools import lru_cache, partial
import hashlib
import json
import os
from pathlib import Path
import queue
import threading
import time
import traceback
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import torch
from torch import nn

from utils.deit_artifacts import atomic_checkpoint, cpu_tree, csv_file, finite_tree, json_file
from utils.na_sfl_artifacts import retain_final_checkpoint
from utils.na_sfl_batch import pace_phase
from utils.na_sfl_network import NETWORK_DEFAULTS, MininetNetwork, validate_network_config
from utils.pipar_control import CancelledTraining, TypedChannel, unpack_content

SRC = Path(__file__).resolve().parents[1]
AUTHOR = SRC / 'reference_external/PipeLearn'
AUTHOR_COMMIT = 'a53421ec62e1617dc9a5af54a9c1ee907004d1ff'
GPU_UUID = 'GPU-7d535c37-129f-638e-71e0-06eeae4751f5'


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_digest(model):
    result = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        value = tensor.detach().cpu().contiguous().numpy()
        result.update(key.encode() + str(value.dtype).encode() + str(value.shape).encode())
        result.update(value.tobytes())
    return result.hexdigest()


def _tensor_digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class _Progress:
    """Output-only replacement for optional tqdm; learning loop is unchanged."""
    def __init__(self, iterable, **kwargs):
        self.iterable = iterable
    def __iter__(self):
        return iter(self.iterable)
    def set_description(self, *args, **kwargs):
        pass
    def set_postfix(self, *args, **kwargs):
        pass


class _Message(SimpleNamespace):
    def __init__(self, title=None, content=None, end=False, **kwargs):
        super().__init__(title=title, content=content, end=end, msg_type='train', **kwargs)


@lru_cache(maxsize=1)
def author_functions():
    """Compile only exact original definitions; avoid generic module collisions."""
    namespace = dict(torch=torch, Message=_Message,
                     tqdm=SimpleNamespace(tqdm=_Progress))
    selected = [('util/util.py', None, 'split_batch', 'split_batch'),
                ('util/util.py', None, 'get_average_model', 'get_average_model'),
                ('node/client.py', 'Client', 'train_split', 'client_train_split'),
                ('node/server_replica.py', 'ServerReplica', 'train_split', 'server_train_split')]
    result = {}
    for relative, cls, name, alias in selected:
        path = AUTHOR / relative
        tree = ast.parse(path.read_text(), filename=str(path))
        scope = tree if cls is None else next(node for node in tree.body
                                               if isinstance(node, ast.ClassDef) and node.name == cls)
        function = next(node for node in scope.body if isinstance(node, ast.FunctionDef) and node.name == name)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), namespace)
        result[alias] = namespace[name]
    return result


def author_provenance():
    selected = [('util/util.py', None, 'split_batch'), ('util/util.py', None, 'get_average_model'),
                ('node/client.py', 'Client', 'train_split'),
                ('node/server_replica.py', 'ServerReplica', 'train_split')]
    definitions = []
    for relative, cls, name in selected:
        path = AUTHOR / relative
        text = path.read_text()
        tree = ast.parse(text)
        scope = tree if cls is None else next(node for node in tree.body
                                               if isinstance(node, ast.ClassDef) and node.name == cls)
        node = next(node for node in scope.body if isinstance(node, ast.FunctionDef) and node.name == name)
        source = ast.get_source_segment(text, node)
        definitions.append(dict(file=relative, class_name=cls, function=name, first_line=node.lineno,
            last_line=node.end_lineno, source=source, extracted_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            file_sha256=_digest(path), unmodified_ast=True))
    return dict(repository='https://github.com/blessonvar/PipeLearn', commit=AUTHOR_COMMIT,
                definitions=definitions, official_files={str(p.relative_to(AUTHOR)):_digest(p)
                    for p in sorted(AUTHOR.rglob('*')) if p.is_file() and '__pycache__' not in p.parts})


def average_halves(clients, servers, weights):
    average = author_functions()['get_average_model']
    return {role: average([cpu_tree(model.state_dict()) for model in models], weights)
            for role, models in (('client', clients), ('server', servers))}


def validate_settings(settings):
    if not isinstance(settings, dict):
        raise ValueError('PiPAR settings must be a mapping')
    allowed = {'compute_model', 'gpu_uuid', 'rounds', 'network', 'seed', 'cut', 'pipeline_depth', 'data_path'}
    if set(settings) - allowed:
        raise ValueError('unknown PiPAR settings')
    result = {**dict(gpu_uuid=GPU_UUID, rounds=100, seed=42, cut=2, pipeline_depth=2,
                  data_path=str(SRC/'datasets')), **settings}
    if (result['gpu_uuid'] != GPU_UUID or type(result['rounds']) is not int or result['rounds'] < 1
            or result['seed'] != 42 or result['cut'] != 2 or result['pipeline_depth'] != 2):
        raise ValueError('PiPAR comparison requires GPU0, seed42, fixed cut2/depth2 and positive rounds')
    from utils.na_sfl_compute import validate_compute_config
    result['compute_model'] = validate_compute_config(result.get('compute_model'))
    result['network'] = validate_network_config(result.get('network', {
        **NETWORK_DEFAULTS, 'round_rate_variation': .1, 'rate_seed': 42}))
    if result['network']['round_rate_variation'] != .1 or result['network']['rate_seed'] != 42:
        raise ValueError('PiPAR comparison requires shared seed42 +/-10% network rates')
    return result


class _Timing:
    def __init__(self, session, cid, role, name='root'):
        self.session, self.cid, self.role, self.name = session, cid, role, name
        self.start_time = self.stop_time = None
        self.started = None

    def break_down(self, name, epoch_index=-1, iter_index=-1):
        return _Timing(self.session, self.cid, self.role, name)

    def set_start_time(self, value):
        self.start_time = value

    def set_stop_time(self, value):
        self.stop_time = value

    def start(self):
        self.start_time = time.time()
        if self.name in ('forward', 'backward', 'update'):
            self.session.phase_start(self)
        self.started = time.perf_counter()
        if self.name in ('forward', 'backward', 'update') and self.session.device.type == 'cuda':
            self.cuda_start = torch.cuda.Event(enable_timing=True)
            self.cuda_end = torch.cuda.Event(enable_timing=True)
            self.cuda_start.record()

    def stop(self):
        if self.started is None:
            return
        if self.name in ('forward', 'backward', 'update'):
            self.session.phase_stop(self)
        self.stop_time = time.time()


class _RecordingLoader:
    def __init__(self, loader, session, cid):
        self.loader, self.session, self.cid = loader, session, cid
    def __len__(self):
        return len(self.loader)
    def __iter__(self):
        for index, (images, labels) in enumerate(self.loader):
            n = len(labels)
            if n < 2 or n % 2:
                raise ValueError('fixed depth2 PiPAR requires even nonempty logical batches')
            ids = list(self.loader.last_sample_ids)
            if len(ids) != n:
                raise ValueError('PiPAR loader did not expose all sample IDs')
            self.session.batches[self.cid] = dict(index=index, samples=n, sample_ids=ids,
                label_values=labels.tolist(), micro_sent=0)
            self.session.client_visits[self.cid] += n
            self.session.client_partial[self.cid] += int(n < 128)
            yield images, labels


class _RuntimeChannel:
    def __init__(self, channel, session, cid, role):
        self.channel, self.session, self.cid, self.role = channel, session, cid, role
    def send(self, message):
        self.channel.send(message)
    def receive(self, expected_title=None):
        message = self.channel.receive()
        if expected_title is not None and message.title != expected_title:
            raise ValueError('PiPAR author message title mismatch')
        if not message.end:
            if self.role == 'server':
                activation, labels = message.content
                # The unchanged author loop calls .to(device) and reads
                # inputs.grad. Reconstruct a leaf ON the target device so .to
                # returns that leaf; no graph spans the TCP boundary.
                message.content[0] = activation.to(self.session.device).detach().requires_grad_(True)
                self.session.samples['server'][self.cid] = len(labels)
            else:
                self.session.samples['client'][self.cid] = len(message.content[0])
        return message


def make_actor_streams(n_clients, device):
    """Allocate one stream per role/Client, once for the complete experiment."""
    device = torch.device(device)
    return {role: [torch.cuda.Stream(device=device) for _ in range(n_clients)]
            if device.type == 'cuda' else [None]*n_clients for role in ('client', 'server')}


def actor_stream_ids(streams):
    return {role:[None if stream is None else int(stream.cuda_stream) for stream in group]
            for role, group in streams.items()}


class EpochSession:
    """Same measured actor path used by the actual CUDA run and CPU tests."""
    def __init__(self, clients, servers, loaders, connections, *, round_id, device,
                 compute_model, optimizers=None, streams=None, worker_timeout_s=600.):
        self.clients, self.servers, self.loaders = clients, servers, loaders
        self.connections, self.round_id = connections, round_id
        self.device, self.compute_model = torch.device(device), compute_model
        n = len(clients)
        if not n or not (len(servers) == len(loaders) == len(connections) == n):
            raise ValueError('one model pair, loader and connection per Client required')
        self.abort, self.lock = threading.Event(), threading.Lock()
        self.worker_timeout_s = worker_timeout_s
        self.threads, self.channels, self.errors, self.events, self.jobs = [], [], queue.Queue(), [], []
        self.batches = [None] * n
        self.current_jobs = {role:[None]*n for role in ('client', 'server')}
        self.job_by_id = {}
        self.samples = {role:[0] * n for role in ('client', 'server')}
        self.steps = {role:[0] * n for role in ('client', 'server')}
        self.client_visits, self.server_visits, self.client_partial = [0]*n, [0]*n, [0]*n
        self.microbatch_sizes = [[] for _ in range(n)]
        self.server_active, self.server_peak = 0, 0
        self.streams = make_actor_streams(n, self.device) if streams is None else streams
        if (set(self.streams) != {'client', 'server'}
                or any(len(self.streams[role]) != n for role in ('client', 'server'))):
            raise ValueError('one persistent stream per role/Client is required')
        self.optimizers = optimizers or {
            role:[torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0005)
                  for model in models] for role, models in (('client', clients), ('server', servers))}
        self._hooks = []
        for cid, model in enumerate(clients):
            self._hooks.append(model.register_forward_pre_hook(
                lambda model, args, cid=cid: self.samples['client'].__setitem__(cid, len(args[0]))))

    def _resource(self):
        while not self.lock.acquire(timeout=.1):
            if self.abort.is_set():
                raise CancelledTraining('server resource cancelled')
        self.server_active += 1
        self.server_peak = max(self.server_peak, self.server_active)

    def _release(self):
        self.server_active -= 1
        self.lock.release()

    def phase_start(self, timing):
        if self.abort.is_set():
            raise CancelledTraining('PiPAR phase cancelled')
        if timing.role == 'server' and timing.name in ('forward', 'update'):
            timing.requested = time.perf_counter()
            self._resource()
        if timing.role == 'server' and timing.name == 'forward':
            self._server_forward = timing

    def _target(self, role, cid, phase, samples):
        if self.compute_model is None:
            return 0.
        from utils.na_sfl_compute import client_target, server_target
        if role == 'server':
            return server_target(self.compute_model, samples, optimizer_steps=int(phase == 'update'))
        return client_target(self.compute_model, cid, 'backward' if phase == 'update' else phase,
                             samples, optimizer_steps=int(phase == 'update'))

    def phase_stop(self, timing):
        role, phase, cid = timing.role, timing.name, timing.cid
        samples = 0 if phase == 'update' else self.samples[role][cid]
        if self.device.type == 'cuda':
            timing.cuda_end.record()
            self.streams[role][cid].synchronize()
            cuda_s = timing.cuda_start.elapsed_time(timing.cuda_end) / 1000
        else:
            cuda_s = None
        if role == 'server' and phase == 'forward':
            timing.cuda_s = cuda_s
            return
        actual_start = timing.started
        if role == 'server' and phase == 'backward':
            start = self._server_forward
            actual_start = start.started
            cuda_s = None if cuda_s is None else cuda_s + start.cuda_s
        target = self._target(role, cid, phase, samples)
        paced = pace_phase(actual_start, target, self.abort)
        row = dict(round=self.round_id, role=role, client_id=cid,
            phase='forward_backward' if role == 'server' and phase == 'backward' else phase,
            samples=samples, optimizer_steps=int(phase == 'update'), cuda_s=cuda_s,
            stream_id=actor_stream_ids(self.streams)[role][cid],
            started_monotonic_s=actual_start, completed_monotonic_s=time.perf_counter(), **paced)
        if role == 'client' and phase == 'forward':
            batch = self.batches[cid]
            row['job_id'] = [self.round_id, cid, batch['index'], batch['micro_sent']]
        else:
            row['job_id'] = self.current_jobs[role][cid]
        if role == 'server' and phase == 'backward':
            self.job_by_id[tuple(row['job_id'])].update(server_start_monotonic_s=actual_start,
                server_end_monotonic_s=row['completed_monotonic_s'])
        if role == 'server':
            owner = self._server_forward if phase == 'backward' else timing
            row['resource_wait_s'] = max(0., actual_start - owner.requested)
            self._release()
        if phase == 'update':
            self.steps[role][cid] += 1
        self.events.append(row)

    def audit(self, cid, role, direction, metadata, tensors):
        if any(tensor.is_floating_point() and not bool(torch.isfinite(tensor).all())
               for tensor in tensors.values()):
            raise ValueError('PiPAR nonfinite actual TCP tensor')
        if metadata['end']:
            return
        content = unpack_content(metadata['content'], tensors)
        if 'GRADIENTS' in metadata['title']:
            gradient, _ = content
            if not isinstance(gradient, torch.Tensor):
                raise ValueError('PiPAR missing cut gradient')
            if direction == 'send' and role == 'server':
                metadata['job_id'] = self.current_jobs['server'][cid]
                self.job_by_id[tuple(metadata['job_id'])].update(
                    gradient_enqueued_monotonic_s=time.perf_counter(),
                    gradient_payload_bytes=gradient.numel()*gradient.element_size(),
                    gradient_sha256=_tensor_digest(gradient))
            elif direction == 'receive' and role == 'client':
                self.current_jobs['client'][cid] = metadata['job_id']
                job = self.job_by_id[tuple(metadata['job_id'])]
                if (metadata['job_id'][:2] != [self.round_id, cid]
                        or _tensor_digest(gradient) != job['gradient_sha256']):
                    raise ValueError('PiPAR actual TCP returned gradient identity mismatch')
                job['gradient_received_monotonic_s'] = time.perf_counter()
            return
        if 'ACTIVATIONS' not in metadata['title']:
            return
        activation, labels = content
        if direction == 'send' and role == 'client':
            batch = self.batches[cid]
            micro = batch['micro_sent']
            if micro >= 2 or len(labels)*2 != batch['samples']:
                raise ValueError('PiPAR microbatch accounting mismatch')
            start = micro * len(labels)
            ids = batch['sample_ids'][start:start + len(labels)]
            if labels.tolist() != batch['label_values'][start:start + len(labels)]:
                raise ValueError('PiPAR microbatch labels changed before send')
            metadata.update(job_id=[self.round_id, cid, batch['index'], micro], sample_ids=ids,
                samples=len(labels), labels_sha256=_tensor_digest(labels), activation_sha256=_tensor_digest(activation))
            batch['micro_sent'] += 1
        elif direction == 'receive' and role == 'server':
            if (len(labels) != metadata['samples'] or len(metadata['sample_ids']) != len(labels)
                    or _tensor_digest(labels) != metadata['labels_sha256']
                    or _tensor_digest(activation) != metadata['activation_sha256']):
                raise ValueError('PiPAR actual TCP activation/labels/IDs mismatch')
            self.server_visits[cid] += len(labels)
            self.microbatch_sizes[cid].append(len(labels))
            self.current_jobs['server'][cid] = metadata['job_id']
            job = dict(job_id=metadata['job_id'], client_id=cid, samples=len(labels),
                sample_ids=metadata['sample_ids'], labels_sha256=metadata['labels_sha256'],
                activation_sha256=metadata['activation_sha256'],
                received_monotonic_s=time.perf_counter())
            self.jobs.append(job)
            self.job_by_id[tuple(metadata['job_id'])] = job

    def _spawn(self, cid, role, function):
        def worker():
            try:
                if self.device.type == 'cuda':
                    with torch.cuda.device(self.device), torch.cuda.stream(self.streams[role][cid]):
                        function()
                else:
                    function()
            except BaseException:
                self.errors.put(traceback.format_exc())
                self.abort.set()
                for pair in self.connections:
                    for sock in pair:
                        try:
                            sock.shutdown(2)
                        except OSError:
                            pass
        thread = threading.Thread(target=worker, name=f'pipar-{role}-{cid}', daemon=True)
        self.threads.append(thread)
        thread.start()

    def run(self):
        functions = author_functions()
        started = time.perf_counter()
        try:
            for cid, pair in enumerate(self.connections):
                for role, sock in zip(('client', 'server'), pair):
                    channel = TypedChannel(sock, abort=self.abort, client_id=cid, side=role,
                        audit=partial(self.audit, cid, role))
                    self.channels.append(channel)
            for cid, (client, server, loader) in enumerate(zip(self.clients, self.servers, self.loaders)):
                config = SimpleNamespace(CLIENT_INDEX=cid, CLIENT_NUM=len(self.clients), BATCH_SIZE=128,
                    PIPE_BATCH_NUM=2, ASYNC_COMM=True, IMMEDIATE_UPDATE=False, ENABLE_VAL=False,
                    EPOCH_NUM=100, AGGREGATION_FREQ=len(loader)+1)
                client_state = SimpleNamespace(net=client, config=config, device=self.device,
                    optimiser=self.optimizers['client'][cid], client_timing=_Timing(self, cid, 'client'),
                    aggregation=lambda *args: None)
                server_state = SimpleNamespace(net=server, config=config, device=self.device,
                    optimiser=self.optimizers['server'][cid], server_timing=_Timing(self, cid, 'server'),
                    client_index=cid, criterion=nn.CrossEntropyLoss(), loss=None, train_loss=[], train_acc=[])
                client_comm = _RuntimeChannel(self.channels[2*cid], self, cid, 'client')
                server_comm = _RuntimeChannel(self.channels[2*cid+1], self, cid, 'server')
                recorded = _RecordingLoader(loader, self, cid)
                self._spawn(cid, 'server', partial(functions['server_train_split'], server_state,
                                                self.round_id-1, None, server_comm))
                self._spawn(cid, 'client', partial(functions['client_train_split'], client_state,
                                                (recorded, None), self.round_id-1, time.time(), client_comm))
            deadline = time.monotonic() + self.worker_timeout_s
            while any(thread.is_alive() for thread in self.threads):
                if not self.errors.empty():
                    raise RuntimeError('PiPAR worker failed:\n' + self.errors.get())
                if time.monotonic() >= deadline:
                    raise TimeoutError('PiPAR epoch workers did not drain')
                for thread in self.threads:
                    thread.join(timeout=.02)
            if not self.errors.empty():
                raise RuntimeError('PiPAR worker failed:\n' + self.errors.get())
            for channel in self.channels:
                channel.finish()
            wire = [channel.stats() for channel in self.channels]
            for cid in range(len(self.clients)):
                a, b = wire[2*cid:2*cid+2]
                if (a['wire_sent_bytes'] != b['wire_received_bytes']
                        or b['wire_sent_bytes'] != a['wire_received_bytes']
                        or self.client_visits[cid] != self.server_visits[cid]
                        or self.steps['client'][cid] != len(self.loaders[cid])
                        or self.steps['server'][cid] != len(self.loaders[cid])):
                    raise RuntimeError('PiPAR epoch counters/actual TCP bytes did not drain')
            return dict(round=self.round_id, client_steps=self.steps['client'], server_steps=self.steps['server'],
                client_visits=self.client_visits, server_visits=self.server_visits,
                client_partial_batches=self.client_partial, microbatch_sizes=self.microbatch_sizes,
                server_total_samples=sum(self.server_visits), server_peak_concurrency=self.server_peak,
                drained=True, wire=wire, phases=self.events, stream_ids=actor_stream_ids(self.streams), jobs=sorted(self.jobs, key=lambda row:row['job_id']),
                wall_s=time.perf_counter()-started)
        finally:
            self.abort.set()
            for channel in self.channels:
                channel.close()
            for thread in self.threads:
                thread.join(timeout=5.)
            for hook in self._hooks:
                hook.remove()
            if any(thread.is_alive() for thread in self.threads):
                raise RuntimeError('PiPAR actor survived epoch cancellation')


def _now():
    return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()


def source_map():
    files = list(AUTHOR.rglob('*'))
    for directory in ('models', 'data', 'utils'):
        files += list((SRC/directory).glob('*.py'))
    files += [SRC/'reference_external/FedOptima/hsfl/model_data.py']
    return {str(p.relative_to(SRC)):_digest(p) for p in sorted(set(files))
            if p.is_file() and '__pycache__' not in p.parts}


class Experiment:
    def __init__(self, result_path, *, settings, smoke=False):
        self.settings = validate_settings(settings)
        self.directory = Path(result_path).resolve()
        if not self.directory.is_relative_to(SRC/'results'):
            raise ValueError('PiPAR output must remain inside src/results')
        self.directory.mkdir(parents=True, exist_ok=False)
        self.smoke, self.rows = smoke, []
        self.sources = source_map()
        self.network = None
        self.training_started = None
        self.config = dict(method='pipar', model='resnet18_cifar', cut=2, seed=42,
            gpu_uuid=GPU_UUID, rounds=2 if smoke else self.settings['rounds'], smoke_test=smoke,
            n_clients=10, samples_per_client=3000, batch_size=128, partial_batch_size=56,
            pipeline_depth=2, microbatch_sizes=[64, 28], loss='mean CE / 2 per equal microbatch',
            immediate_update=False, client_steps_per_logical_batch=1, server_steps_per_logical_batch=1,
            aggregation='equal 3000-sample weights; BOTH Client and Server halves after each drained epoch',
            optimizer='Adam', lr=.001, weight_decay=.0005, betas=[.9,.999], eps=1e-8,
            client_optimizer_policy='persistent per Client across FedAvg; author update/loading semantics',
            server_optimizer_policy='persistent per Server replica across FedAvg; author update/loading semantics',
            server_resource='one total shared 20 TFLOPS, serialize and pace replica F/B and optimizer service',
            automatic_partition_or_depth_search=False, fixed_tuning_limitation='cut2/depth2 is an explicit fixed setting, not automatic PiPAR optimum',
            author_learning_loops='unchanged AST definitions compiled from pinned official PipeLearn files',
            environment_changes=['canonical CIFAR-stem ResNet18/cut2 models and deterministic data',
                'Adam replaces author SGD', 'fixed cut2/depth2', 'actual Mininet TCP with independent UL/DL',
                'CPU-frozen async typed tensor framing replaces author pickle',
                'target-device cut activation leaf reconstruction',
                'total Server FLOPs/FLOPS pacing', 'drained epoch aggregation of both halves',
                'FP32/TF32 off; global test after each epoch; final checkpoint policy'],
            prototype_enabled=False, auxiliary_enabled=False, precision='FP32', tf32=False,
            compute_model=self.settings['compute_model'], network=self.settings['network'])
        json_file(self.directory/'config.json', self.config)
        json_file(self.directory/'author_provenance.json', author_provenance())
        json_file(self.directory/'source_sha256.json', self.sources)
        for relative in self.sources:
            destination = self.directory/'source_snapshot'/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((SRC/relative).read_bytes())
        self.status('preparing')

    def status(self, status='running', **extra):
        result = dict(status=status, completed=status == 'completed', updated_at=_now(),
            pid=os.getpid(), method='pipar', gpu_uuid=GPU_UUID, smoke_test=self.smoke,
            rounds_completed=len(self.rows), latest_evaluation=self.rows[-1] if self.rows else None,
            **extra)
        json_file(self.directory/'status.json', result)
        return result

    def distribute_initial(self, net):
        # The raw elapsed clock includes the real initial Client TCP download.
        self.training_started = time.perf_counter()
        initial = net.transfer_models([cpu_tree(model.state_dict()) for model in self.clients],
                                      'download', 'initial_client_distribution')
        for model, state in zip(self.clients, initial):
            model.load_state_dict(state)
        torch.cuda.current_stream(0).synchronize()
        self.initial_distribution_wall_s = time.perf_counter()-self.training_started

    def reset_round_peak(self):
        torch.cuda.reset_peak_memory_stats(0)

    def evaluate(self):
        started = time.perf_counter()
        client, server = self.clients[0], self.servers[0]
        client.eval(); server.eval()
        correct, total, loss_sum = 0, 0, 0.
        with torch.no_grad():
            for images, labels in self.test_loader:
                images, labels = images.to('cuda:0'), labels.to('cuda:0')
                logits = server(client(images))
                if not bool(torch.isfinite(logits).all()):
                    raise RuntimeError('PiPAR nonfinite evaluation logits')
                correct += int((logits.argmax(1) == labels).sum().item())
                loss_sum += float(nn.functional.cross_entropy(logits, labels, reduction='sum').item())
                total += len(labels)
        torch.cuda.current_stream(0).synchronize()
        if total != 10000:
            raise RuntimeError('PiPAR evaluation missed official Test samples')
        return dict(test_accuracy=100*correct/total, test_loss=loss_sum/total,
                    test_samples=total, evaluation_wall_s=time.perf_counter()-started)

    def save_final(self):
        value = dict(config=self.config, rounds=self.rows, source_sha256=self.sources,
            global_client=cpu_tree(self.clients[0].state_dict()),
            global_server=cpu_tree(self.servers[0].state_dict()),
            clients={cid:dict(model=cpu_tree(model.state_dict()),
                optimizer=cpu_tree(self.optimizers['client'][cid].state_dict()))
                for cid, model in enumerate(self.clients)},
            server_replicas={cid:dict(model=cpu_tree(model.state_dict()),
                optimizer=cpu_tree(self.optimizers['server'][cid].state_dict()))
                for cid, model in enumerate(self.servers)},
            limitation='final drained epoch; exact resume not validated')
        path = self.directory/'checkpoints/final.pt'
        atomic_checkpoint(path, value)
        finite_tree(torch.load(path, map_location='cpu', weights_only=False))
        entry = dict(experiment_id='pipar_'+self.directory.name, run_dir=str(self.directory),
            path=str(path), bytes=path.stat().st_size, sha256=_digest(path), final_saved_at=_now(),
            scope='PiPAR fixed cut2/depth2 both-halves FedAvg final with per-replica Adam states',
            method='pipar', seed=42, aux_client_count=0)
        if self.smoke:
            path.unlink()
            entry['discarded_after_finite_validation'] = True
            json_file(self.directory/'checkpoint_discard.json', entry)
        else:
            # Path, not just leaf name, identifies independently queued runs.
            entry['experiment_id'] = 'pipar_'+self.directory.relative_to(SRC/'results').as_posix().replace('/', '_')
            registry = retain_final_checkpoint(SRC/'results/checkpoint_registry.json', entry, SRC/'results')
            json_file(self.directory/'checkpoint_retention.json', dict(registered=entry, registry=registry))
        return entry

    def run(self):
        from utils.deit_artifacts import gpu_snapshot
        from reference_external.FedOptima.hsfl.model_data import make_models, make_loaders
        launched = time.perf_counter()
        try:
            if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU_UUID:
                raise RuntimeError('PiPAR comparison must expose only physical GPU0 UUID')
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise RuntimeError('PiPAR requires exactly one visible CUDA GPU')
            gpu = gpu_snapshot(0)
            if (gpu['uuid'] != GPU_UUID or gpu['free_bytes']/gpu['total_bytes'] < .8
                    or gpu['utilization_percent'] > 0 or gpu['compute_processes']):
                raise RuntimeError('PiPAR GPU0 is busy or below 80% free memory')
            torch.set_num_threads(2)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.cuda.manual_seed(42)
            models = make_models(seed=42, cut=2)
            self.loaders, self.test_loader, data = make_loaders(seed=42, data_path=self.settings['data_path'])
            json_file(self.directory/'data_identity.json', data)
            json_file(self.directory/'initial_models.json', {key:model_digest(models[key])
                for key in ('complete', 'client', 'server')})
            json_file(self.directory/'environment.json', dict(gpu=gpu, torch=torch.__version__,
                cuda=torch.version.cuda, pid=os.getpid(), single_process=True, client_threads=10,
                server_replica_threads=10, server_concurrency=1))
            self.clients = [deepcopy(models['client']).to('cuda:0') for _ in range(10)]
            self.servers = [deepcopy(models['server']).to('cuda:0') for _ in range(10)]
            del models
            self.optimizers = {role:[torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0005)
                for model in group] for role, group in (('client', self.clients), ('server', self.servers))}
            # Complete all default-stream model initialization before independent
            # per-actor streams use parameters; per-phase pacing never globally syncs.
            torch.cuda.current_stream(0).synchronize()
            self.streams = make_actor_streams(10, torch.device('cuda:0'))
            json_file(self.directory/'cuda_streams.json', dict(
                policy='persistent one Client and one Server stream per Client across all rounds',
                stream_ids=actor_stream_ids(self.streams)))
            totals = dict(client_steps=[0]*10, server_steps=[0]*10, client_visits=[0]*10,
                server_visits=[0]*10, client_partial_batches=[0]*10, wire_sent_bytes=0,
                wire_received_bytes=0, server_peak_concurrency=0)
            with MininetNetwork(self.settings['network'], self.directory/'network', rounds=self.config['rounds']) as net:
                self.network = net
                net.apply_round(1)
                self.distribute_initial(net)
                for round_id in range(1, self.config['rounds']+1):
                    self.status('running', current_round=round_id)
                    net.apply_round(round_id)
                    self.reset_round_peak()
                    pairs = net.create_connections()
                    session = EpochSession(self.clients, self.servers, self.loaders, pairs,
                        round_id=round_id, device='cuda:0', compute_model=self.settings['compute_model'],
                        optimizers=self.optimizers, streams=self.streams)
                    result = session.run()
                    for pair in pairs:
                        net._connections.remove(pair)
                    # Every actor stream has synchronized its completed update.
                    # CPU transfer and loading occur only after all actors drained.
                    aggregated_started = time.perf_counter()
                    upload_started = time.perf_counter()
                    decoded_clients = net.transfer_models([cpu_tree(model.state_dict()) for model in self.clients],
                                                          'upload', f'round_{round_id}_client_upload')
                    upload_s = time.perf_counter()-upload_started
                    average = author_functions()['get_average_model']
                    averaging_started = time.perf_counter()
                    averaged_client = average(decoded_clients, [3000]*10)
                    averaged_server = average([cpu_tree(model.state_dict()) for model in self.servers], [3000]*10)
                    averaging_s = time.perf_counter()-averaging_started
                    download_started = time.perf_counter()
                    decoded = net.transfer_models([averaged_client]*10, 'download', f'round_{round_id}_client_fedavg')
                    for model, state in zip(self.clients, decoded):
                        model.load_state_dict(state)
                    for model in self.servers:
                        model.load_state_dict(averaged_server)
                    torch.cuda.current_stream(0).synchronize()
                    download_s = time.perf_counter()-download_started
                    aggregation_s = time.perf_counter()-aggregated_started
                    # BN integer buffers are averaged and cast by load_state_dict,
                    # exactly as the author does. Equal full-epoch counters agree.
                    evaluation = self.evaluate()
                    if result['client_visits'] != [3000]*10 or result['server_visits'] != [3000]*10:
                        raise RuntimeError('PiPAR epoch missed canonical sample visits')
                    if result['client_steps'] != [24]*10 or result['server_steps'] != [24]*10:
                        raise RuntimeError('PiPAR epoch missed logical batch updates')
                    if result['client_partial_batches'] != [1]*10:
                        raise RuntimeError('PiPAR epoch missed partial batches')
                    for key in ('client_steps', 'server_steps', 'client_visits', 'server_visits', 'client_partial_batches'):
                        totals[key] = [a+b for a,b in zip(totals[key], result[key])]
                    for key in ('wire_sent_bytes', 'wire_received_bytes'):
                        totals[key] += sum(channel[key] for channel in result['wire'])
                    totals['server_peak_concurrency'] = max(totals['server_peak_concurrency'], result['server_peak_concurrency'])
                    row = dict(round=round_id, elapsed_wall_s=time.perf_counter()-self.training_started,
                        training_wall_s=result['wall_s'], aggregation_wall_s=aggregation_s,
                        client_model_upload_wall_s=upload_s, fedavg_averaging_wall_s=averaging_s,
                        client_model_download_and_load_wall_s=download_s, samples=30000,
                        client_updates=sum(result['client_steps']), server_updates=sum(result['server_steps']),
                        client_visits=30000, server_visits=30000, partial_batches=10, microbatches=480,
                        wire_sent_bytes=sum(channel['wire_sent_bytes'] for channel in result['wire']),
                        wire_received_bytes=sum(channel['wire_received_bytes'] for channel in result['wire']),
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved(0), **evaluation)
                    self.rows.append(row)
                    json_file(self.directory/f'rounds/round_{round_id:03d}.json', result)
                    json_file(self.directory/'round_metrics.json', self.rows)
                    csv_file(self.directory/'round_metrics.csv', self.rows)
                    json_file(self.directory/'communication.json', totals)
                    self.status('running', current_round=round_id, **totals)
                    print(f"PiPAR round {round_id}/{self.config['rounds']} Test {row['test_accuracy']:.2f}% "
                          f"wall {row['elapsed_wall_s']:.3f}s", flush=True)
            network = self.network.stats()
            if not network['closed'] or network['cleanup_errors']:
                raise RuntimeError('PiPAR Mininet cleanup did not finish cleanly')
            if any(_digest(SRC/path) != digest for path, digest in self.sources.items()):
                raise RuntimeError('PiPAR source changed while training')
            checkpoint = self.save_final()
            status = self.status('completed', network_closed=True, sources_unchanged=True,
                source_count=len(self.sources), launch_wall_s=time.perf_counter()-launched,
                checkpoint=checkpoint, checkpoint_discarded=self.smoke,
                initial_distribution_wall_s=self.initial_distribution_wall_s,
                stream_ids=actor_stream_ids(self.streams), persistent_actor_streams=True,
                no_prototype=True, no_auxiliary=True, **totals)
            json_file(self.directory/'summary.json', status)
            artifacts = {str(path.relative_to(self.directory)):_digest(path)
                for path in self.directory.rglob('*') if path.is_file()
                and path.name not in ('artifact_manifest.json', 'status.json')}
            json_file(self.directory/'artifact_manifest.json', artifacts)
            return status
        except BaseException:
            detail = traceback.format_exc()
            (self.directory/'exception.log').write_text(detail)
            self.status('failed', traceback=detail,
                network_closed=bool(self.network is not None and self.network.stats()['closed']))
            raise


def run(result_path, *, settings, smoke=False):
    """Run actual GPU0/Mininet PiPAR; caller owns queue and process isolation."""
    return Experiment(result_path, settings=settings, smoke=smoke).run()
