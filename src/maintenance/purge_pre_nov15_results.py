"""User-authorized cleanup; dependencies wait for successful R100 completion."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import time
from datetime import datetime,timezone

SRC=Path('/workspace/HSFL/src')
ROOT=Path('/mnt/data/sunmin/HSFL_results/20261121_results_cleanup')
ACTIVE=SRC/'results/20261120_max_sd_r100'

def read(p):return json.loads(p.read_text())
def dump(p,x):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def remove(item):
    p=Path(item['path']);target=p.resolve()
    assert p.parent==SRC/'results' and str(target)==item['target']
    assert target.parent in (SRC/'results',Path('/mnt/data/sunmin/HSFL/src/results'),Path('/mnt/data/sunmin/HSFL_results'))
    if p.is_symlink():
        if target.exists():shutil.rmtree(target) if target.is_dir() else target.unlink()
        p.unlink()
    elif p.is_dir():shutil.rmtree(p)
    else:p.unlink()
    with (ROOT/'deletion_events.jsonl').open('a') as f:
        f.write(json.dumps(dict(name=p.name,target=str(target),status='deleted',utc=datetime.now(timezone.utc).isoformat()))+'\n')

def main():
    lock=(ROOT/'cleanup.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (ROOT/'watcher_status.json').exists(),'No duplicate cleanup'
    extra=read(ROOT/'additional_inventory.json')
    for item in extra:
        assert not item['active_dependency']
        remove(item)
    pending=[x for x in read(ROOT/'inventory.json')['candidates'] if x['active_dependency']]
    state=read(ACTIVE/'status.json');pid=state['manager_pid']
    start=Path(f'/proc/{pid}/stat').read_text().split()[21]
    dump(ROOT/'watcher_status.json',dict(status='waiting_for_successful_r100_completion',watcher_pid=os.getpid(),manager_pid=pid,
        pending_count=len(pending),additional_deleted=len(extra),user_choice='delete dependencies after100R experiment completes'))
    while True:
        state=read(ACTIVE/'status.json')
        proc=Path(f'/proc/{pid}/stat')
        alive=proc.exists() and proc.read_text().split()[21]==start and proc.read_text().split()[2]!='Z'
        if state['status']=='completed' and not alive:break
        if state['status']=='failed' or (not alive and state['status']!='completed'):
            dump(ROOT/'watcher_status.json',dict(status='stopped_without_deleting_dependencies',reason='R100 did not complete successfully',experiment_state=state))
            return
        time.sleep(30)
    assert read(ACTIVE/'completion_review.json')['status']=='passed'
    for k in ('D0','D1','D2','D3'):
        state=read(ACTIVE/'main/seed42'/k/'status.json')
        assert state['status']=='completed' and state['completed_rounds']==100
    for item in pending:remove(item)
    registry=SRC/'results/checkpoint_registry.json'
    with (SRC/'results/checkpoint_registry.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        old=read(registry);dump(ROOT/'checkpoint_registry_before_cleanup.json',old)
        removed_names={x['name'] for x in pending}
        keep=[];removed=[]
        for row in old.get('final_checkpoints',[]):
            p=Path(row['path'])
            try:name=p.relative_to(SRC/'results').parts[0]
            except ValueError:name=None
            (removed if name in removed_names else keep).append(row)
        old['final_checkpoints']=keep;dump(registry,old)
    summary=read(ROOT/'summary.json');summary.update(status='completed',dependent_folders_deleted=len(pending),additional_entries_deleted=len(extra),
        total_deleted=summary['deleted_count']+len(pending)+len(extra),registry_entries_removed=len(removed),finished_utc=datetime.now(timezone.utc).isoformat())
    dump(ROOT/'summary.json',summary);dump(ROOT/'watcher_status.json',summary)

if __name__=='__main__':main()
