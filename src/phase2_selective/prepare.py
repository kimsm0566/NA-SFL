"""Create an isolated dated bundle on the mounted data disk; never start GPU work."""
import hashlib
import json
from pathlib import Path
import shutil

SRC=Path('/workspace/HSFL/src');NAME='20261115_phase2_selective_sd'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    if root.exists() or root.is_symlink() or physical.exists():raise RuntimeError('fresh bundle only')
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True)
    source=root/'source';source.mkdir();old=SRC/'results/20261115_phase1_aux_difficulty/recovery_02'
    old_manifest=json.loads((old/'source_sha256.json').read_text())
    for rel,h in old_manifest.items():
        origin=old/'source'/rel;assert sha(origin)==h
        target=source/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(origin,target)
    for origin in sorted((SRC/'phase2_selective').iterdir()):
        if origin.is_file() and origin.suffix in ('.py','.md'):
            target=source/'phase2_selective'/origin.name;target.parent.mkdir(exist_ok=True);shutil.copyfile(origin,target)
    inputs=root/'inputs';inputs.mkdir();shutil.copyfile(SRC/'phase2_selective/user_spec.md',inputs/'user_spec.md')
    dump(inputs/'policy.json',dict(phase='Phase2',modes=['full','random','entropy','local_ce'],seed=42,
        rounds=20,smoke_rounds=2,clients=10,samples_per_client=3000,batch_size=128,partial_last_batch=56,
        sd_ratio=.2,warmup_rounds=1,selection_budget='ceil',head='unchanged Phase1 Residual B',
        ratio_optimization=False,server_oracle=False,gradient_scaling=1.,network_simulation=False,compute_simulation=False,
        base_client_updates='only true selected Server mean CE cut-gradient; Client full-batch BN coupling retained',
        auxiliary='full detached batch; persistent independent Client model+Adam; no Aux FedAvg',
        scheduler='native live_async FCFS; independent wall trajectories not identical',checkpoint=False))
    shutil.copyfile(old/'canonical_before.json',root/'canonical_before.json')
    phase1={}
    for base in (SRC/'phase1_difficulty',SRC/'results/20261115_phase1_aux_difficulty'):
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:phase1[str(p.relative_to(SRC))]=sha(p)
    dump(root/'phase1_before.json',phase1)
    manifest={str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()}
    dump(root/'source_sha256.json',manifest)
    names=('inputs/policy.json','inputs/user_spec.md','canonical_before.json','phase1_before.json','source_sha256.json')
    dump(root/'input_sha256.json',{name:sha(root/name) for name in names})
    dump(root/'preparation.json',dict(status='prepared_not_started',source_files=len(manifest),phase1_files_protected=len(phase1),
        unchanged_phase1_frozen_source_files=len(old_manifest),logical_path=str(root),physical_path=str(physical)))
    print(json.dumps(dict(root=str(root),source_files=len(manifest),phase1_files_protected=len(phase1))))
if __name__=='__main__':main()
