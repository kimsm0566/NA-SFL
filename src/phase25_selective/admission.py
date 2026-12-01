"""Strict GPU0 guard with raw evidence and bounded utilization-only recheck."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

UUID = 'GPU-7d535c37-129f-638e-71e0-06eeae4751f5'

def admit(path=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUID:
        raise RuntimeError('Expose only physical GPU0 A5000 UUID')
    trace = []
    for attempt in range(3):
        apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
        gpu = subprocess.check_output(['nvidia-smi', '-i', UUID, '--query-gpu=uuid,utilization.gpu,memory.free,memory.total', '--format=csv,noheader,nounits'], text=True).strip()
        uuid, util, free, total = [x.strip() for x in gpu.split(',')]
        occupied = any(line.split(',')[0].strip() == UUID for line in apps.splitlines())
        valid = uuid == UUID and not occupied and float(free) >= .8 * float(total) and float(util) == 0
        trace.append(dict(utc=datetime.now(timezone.utc).isoformat(), gpu=gpu, compute_apps=apps, accepted=valid))
        proof = dict(status='passed' if valid else 'checking', criteria='UUID/no resident processes/0% utilization/80% free', trace=trace)
        if path:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(json.dumps(proof, indent=2, sort_keys=True)+'\n')
        if valid:
            return proof
        if occupied or uuid != UUID or float(free) < .8 * float(total):
            break
        if attempt < 2:
            time.sleep(1)
    if path:
        proof['status'] = 'failed'
        Path(path).write_text(json.dumps(proof, indent=2, sort_keys=True)+'\n')
    raise RuntimeError('GPU0 admission failed; no external wait or fallback')
