"""Create one fresh frozen Phase2.5 bundle and protect all Phase1/2 files."""
from pathlib import Path
import hashlib
import json
import shutil

SRC=Path('/workspace/HSFL/src');NAME='20261115_phase25_entropy_mixing'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')

def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    if root.exists() or root.is_symlink() or physical.exists():raise RuntimeError('Fresh bundle only')
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True)
    source=root/'source';source.mkdir();old=SRC/'results/20261115_phase2_selective_sd/recovery_01'
    old_manifest=json.loads((old/'source_sha256.json').read_text())
    for rel,h in old_manifest.items():
        assert sha(old/'source'/rel)==h
        target=source/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(old/'source'/rel,target)
    for p in sorted((SRC/'phase25_selective').iterdir()):
        if p.is_file() and p.suffix in ('.py','.md'):
            target=source/'phase25_selective'/p.name;target.parent.mkdir(exist_ok=True);shutil.copyfile(p,target)
    inputs=root/'inputs';inputs.mkdir();shutil.copyfile(SRC/'phase25_selective/user_spec.md',inputs/'user_spec.md')
    dump(inputs/'policy.json',dict(phase='Phase2.5',seeds=[42,43,44],rounds=20,warmup_rounds=1,
        seed42_reused=['full','random','entropy'],seed42_new=['mix80','mix50'],additional_seed_modes=['full','random','entropy','step1_winner'],
        winner_rule=['highest last10 Test accuracy','highest final Test accuracy','lowest R2-20 mean ClientRound TV','mix80 on exact tie'],
        selection='ceil(.2B), entropy count round-half-up(exact integer), random from complement without replacement',
        budget128={'mix80':[21,5],'mix50':[13,13]},budget56={'mix80':[10,2],'mix50':[6,6]},
        seed_scope=['partition','base model initialization','batch order','augmentation','Aux initialization','stateless selection RNG'],
        random_namespace='unchanged phase2_sampling for Random; phase25_mix80/phase25_mix50 for mixing',
        bias_rounds='2-20 only; warmup excluded',minority='local present class <5%',majority='local class >=20%',
        std='sample standard deviation ddof=1, n=3 for matched policies; nonwinner seed42 n=1 std null',
        gpu=0,network_simulation=False,compute_simulation=False,tta_evaluated=False,checkpoint=False,
        no_local_ce_training=True,no_network_allocation=True,no_ratio_optimization=True,
        base='Phase2 unchanged retained-graph selected mean-CE gradient; detached full-batch Residual Aux B'))
    protected={}
    for base in (SRC/'phase1_difficulty',SRC/'phase2_selective',SRC/'results/20261115_phase1_aux_difficulty',SRC/'results/20261115_phase2_selective_sd'):
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p.relative_to(SRC))]=sha(p)
    dump(root/'previous_before.json',protected)
    manifest={str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()}
    dump(root/'source_sha256.json',manifest)
    names=('inputs/policy.json','inputs/user_spec.md','previous_before.json','source_sha256.json')
    dump(root/'input_sha256.json',{rel:sha(root/rel) for rel in names})
    (root/'main/seed42').mkdir(parents=True)
    for mode in ('full','random','entropy'):
        origin=old/'main'/mode
        assert json.loads((origin/'status.json').read_text())['status']=='completed'
        (root/'main/seed42'/mode).symlink_to(origin.resolve(),target_is_directory=True)
    dump(root/'preparation.json',dict(status='prepared_not_started',source_files=len(manifest),previous_files=len(protected),phase2_source_unchanged=len(old_manifest),physical_path=str(physical)))
    print(json.dumps(dict(root=str(root),source_files=len(manifest),previous_files=len(protected))))

if __name__=='__main__':main()
