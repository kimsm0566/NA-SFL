"""CPU reporting repair; reuse verified smokes, never repeat training gates."""
from pathlib import Path
import hashlib
import json
import shutil

SRC=Path('/workspace/HSFL/src');OLD=SRC/'results/20261125_lightweight_aux_gpu1_attempt03'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')


def main():
    assert json.loads((OLD/'status.json').read_text())['status']=='failed'
    root=OLD/'recovery_01';root.mkdir(exist_ok=False)
    source=root/'source';source.mkdir()
    for rel,h in json.loads((OLD/'source_sha256.json').read_text()).items():
        p=OLD/'source'/rel;assert sha(p)==h
        q=source/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    shutil.copyfile(SRC/'lightweight_aux/report.py',source/'lightweight_aux/report.py')
    shutil.copyfile(SRC/'lightweight_aux/recovery_launch.py',source/'lightweight_aux/recovery_launch.py')
    shutil.copytree(OLD/'inputs',root/'inputs')
    verification={}
    for method in ['MLP128','Linear']:
        run=OLD/'smoke/seed42'/method
        for p in [run/'architecture_audit.json',run/'checkpoint_replay/review.json']:
            assert json.loads(p.read_text())['status']=='passed'
        proof=dict(architecture_audit=json.loads((run/'architecture_audit.json').read_text()),
                   checkpoint_replay=json.loads((run/'checkpoint_replay/review.json').read_text()))
        verification[method]=proof
        dest=root/'smoke/seed42'/method;dest.parent.mkdir(parents=True,exist_ok=True);dest.symlink_to(run,target_is_directory=True)
    # No learning/architecture/evaluation/time files may change for reused evidence.
    changed=[]
    for rel,h in json.loads((OLD/'source_sha256.json').read_text()).items():
        if sha(source/rel)!=h:changed.append(rel)
    assert changed==['lightweight_aux/report.py'],changed
    protected={str(p):sha(p) for p in OLD.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    # Existing upstream protection is carried forward; active output is not involved.
    protected.update(json.loads((OLD/'protected_sha256.json').read_text()))
    dump(root/'protected_sha256.json',protected)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()})
    dump(root/'reused_verification.json',dict(status='passed',smoke_training_repeated=False,proofs=verification,
        changed_previous_files=changed,new_manager='recovery_launch.py runs CPU smoke report then only fresh main100R'))
    names=[str(p.relative_to(root)) for p in (root/'inputs').iterdir()]+['source_sha256.json','protected_sha256.json','reused_verification.json']
    dump(root/'input_sha256.json',{n:sha(root/n) for n in names})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),protected_files=len(protected),reused_smoke_rounds=6))
    print(root)


if __name__=='__main__':main()
