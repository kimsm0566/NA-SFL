"""Frozen common environment and original public learning functions."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

B = Path(__file__).resolve().parents[2]
SOURCE = B / 'source'
ENV = SOURCE / 'environment'
UPSTREAM = SOURCE / 'upstream'
GPU = 'GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50'
sys.path.insert(0, str(ENV))


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def frozen():
    for rel, expected in read(B / 'source_sha256.json').items():
        if sha(SOURCE / rel) != expected:
            raise RuntimeError('frozen source changed: ' + rel)
    for rel, expected in read(B / 'input_sha256.json').items():
        if sha(B / rel) != expected:
            raise RuntimeError('frozen input changed: ' + rel)


def protected():
    for path, expected in read(B / 'protected_sha256.json').items():
        if sha(Path(path)) != expected:
            raise RuntimeError('protected source/input changed: ' + path)


def admit():
    observations = []
    for _ in range(9):
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                       '--format=csv,noheader'], text=True)
        raw = subprocess.check_output(['nvidia-smi', '-i', GPU,
            '--query-gpu=uuid,utilization.gpu,memory.free,memory.total',
            '--format=csv,noheader,nounits'], text=True).strip()
        uuid, util, free, total = [x.strip() for x in raw.split(',')]
        observations.append(raw)
        if uuid != GPU or float(free) < .8 * float(total) or any(
                line.split(',')[0].strip() == GPU for line in apps.splitlines()):
            raise RuntimeError('GPU1 occupied: ' + raw)
        if float(util) == 0:
            return {'gpu': GPU, 'observations': observations, 'GPU0_untouched': True}
        time.sleep(.25)
    raise RuntimeError('GPU1 residual utilization did not clear: ' + repr(observations))


def require_cuda():
    import torch
    if os.environ.get('CUDA_VISIBLE_DEVICES') != GPU:
        raise RuntimeError('expose only physical GPU1 by UUID')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('CUDA required; no CPU fallback')
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device('cuda:0')


def original(relative, name, globs, owner=None):
    """Compile the exact original function AST without importing its MPI/CLI stack."""
    path = UPSTREAM / relative
    tree = ast.parse(path.read_text())
    body = tree.body if owner is None else next(n.body for n in tree.body
                if isinstance(n, ast.ClassDef) and n.name == owner)
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(globs)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace[name]


def public_functions():
    import numpy as np
    import torch
    import torch.nn.functional as F
    accuracy = original('hsfl/utils/metric.py', 'accuracy', {'torch': torch})
    return SimpleNamespace(
        merge=original('mergesfl/training_utils.py', 'merge_and_dispatch', {'torch': torch, 'F': F}),
        control=original('mergesfl/training_utils.py', 'control', {'np': np}),
        bottom_average=original('mergesfl/server.py', 'aggregate_model_dict', {'torch': torch, 'copy': copy}),
        hsfl_server=original('hsfl/modules/clients/SFLClientFedAvg.py', 'server_train',
            {'torch': torch, 'metric': SimpleNamespace(accuracy=accuracy)}, 'SFLClientFedAvg'),
        hsfl_average=original('hsfl/modules/servers/SFLServerFedAvg.py', 'aggregate',
            {'torch': torch, 'copy': copy}, 'SFLServerFedAvg'))


def durable_progress(output):
    """Completed records survive the transient status written at the next round."""
    p = Path(output) / 'rounds.json'
    return len(read(p)) if p.exists() else 0
