"""Reuse the completed full-round gate; preserve both earlier manager histories."""
from datetime import datetime,timezone
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import traceback
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('phase1_core_manager',ROOT/'source/phase1_difficulty/launch.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)

def preserve():
    counts=core.preserve()
    for key,base in (('original_before.json',ROOT.parent),('recovery01_before.json',ROOT.parent/'recovery_01')):
        for rel,info in core.read(ROOT/key).items():
            p=base/rel;assert p.stat().st_size==info['bytes'] and core.sha(p)==info['sha256'],rel
        counts[key]=len(core.read(ROOT/key))
    return counts

def gate():
    assert core.read(ROOT/'source_sha256.json')==core.read(ROOT.parent/'recovery_01/source_sha256.json')
    status=core.read(ROOT/'smoke_full/status.json')
    assert status['status']=='completed' and status['completed_rounds']==1 and status['jobs']==240 and status['total_samples']==30000
    logs=(ROOT/'smoke_full/native.log').read_text()
    assert 'live_async server_step=100' in logs and 'live_async server_step=200' in logs
    original=core.read(ROOT.parent/'verification/verification.json');assert original['status']=='passed'
    for name in ('standard_plots/four_plot_manifest.json','difficulty_plots/manifest.json'):
        manifest=core.read(ROOT/'smoke_full'/name)
        for group in manifest['artifacts'].values():
            for item in group.values():assert core.sha(ROOT/'smoke_full'/item['path'])==item['sha256']
    core.dump(ROOT/'verification_reused.json',dict(status='passed',source_identical_to_completed_full_smoke=True,
        native_periodic_logs=[100,200],original_cuda=original,preservation=preserve()))

def main():
    lock=(ROOT/'manager.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (ROOT/'status.json').exists():raise RuntimeError('no duplicate or implicit resume')
    try:
        gate();core.run('main')
        summary=core.read(ROOT/'main/summary.json');proof=preserve()
        core.dump(ROOT/'completion_review.json',dict(status='passed',main=summary,preservation=proof))
        core.dump(ROOT/'status.json',dict(status='completed',stage='finished',summary=summary,preservation=proof,finished_utc=datetime.now(timezone.utc).isoformat()))
    except BaseException:
        error=traceback.format_exc();(ROOT/'manager_exception.log').write_text(error)
        core.dump(ROOT/'status.json',dict(status='failed',error=error,utc=datetime.now(timezone.utc).isoformat()));raise
if __name__=='__main__':main()
