"""Freeze a new implementation bundle; protect all earlier phases and models."""
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import shutil
from adaptive_sd.controller import Settings

SRC=Path('/workspace/HSFL/src');OLD=SRC/'results/20261116_phase25_mix50_seeds';NAME='20261118_adaptive_sd_v1'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')

def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    if root.exists() or root.is_symlink() or physical.exists():raise RuntimeError('fresh bundle only')
    assert json.loads((OLD/'status.json').read_text())['status']=='completed'
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True);source=root/'source';source.mkdir()
    old_manifest=json.loads((OLD/'source_sha256.json').read_text())
    for rel,h in old_manifest.items():
        assert sha(OLD/'source'/rel)==h
        target=source/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(OLD/'source'/rel,target)
    for p in sorted((SRC/'adaptive_sd').iterdir()):
        if p.is_file() and p.suffix in ('.py','.md','.json'):
            target=source/'adaptive_sd'/p.name;target.parent.mkdir(exist_ok=True);shutil.copyfile(p,target)
    upstream={}
    for rel in ('simulation/__init__.py','simulation/models.py','simulation/profiles.py'):
        target=source/rel;target.parent.mkdir(exist_ok=True);shutil.copyfile(SRC/rel,target);upstream[rel]=sha(SRC/rel)
    engine=SRC/'results/20261114_virtual_time_learning/source/simulation/engine.py'
    assert sha(source/'adaptive_sd/reference_engine.py')==sha(engine)
    inputs=root/'inputs';inputs.mkdir();shutil.copyfile(SRC/'adaptive_sd/user_spec.md',inputs/'user_spec.md')
    dump(inputs/'settings_default.json',asdict(Settings()));dump(inputs/'stress_entropy_threshold1.json',dict(entropy_threshold=1.))
    dump(inputs/'policy.json',dict(phase='Adaptive SD v1 implementation verification',seed=42,
        inherited_model='Phase2.5 ResNet18 CIFAR stem/cut2,10x3000,B128,last56,alpha.1',main_default_rounds=20,
        verification_only=True,main_training_launched=False,smoke_variants=list('ABCDEFG'),smoke_rounds=3,smoke_batches_per_client=2,
        additional_functional_case='E_budget_stress tau1 forces high_entropy_count0 to exercise bounded Round3 reduction; not a tuning experiment',
        clock='wall',network_simulation=False,compute_simulation=False,virtual_adapter='optional explicit resolved system; no fabricated rates/default rescaling',
        eta_default=.5,eta_spec_note='Section5 mentions1; recommended initial config inSection10 takes precedence',
        factor_safety='max absolute a change .1; timeEMA1; recovery OFF bydefault',
        global_safety='EMA.3 initialized at first active update; max absolute b change .1; recovery ON',
        profiling_rounds=1,budget_start_round=3,thresholds=[30,40,45],tta_threshold_source='prior Full SD all3seeds attained these within20R',
        cuda_verification='14 fixed real batch/rate tests plus online virtual callback mechanical test with unit costs; not a system performance measurement',
        checkpoint=False,tta_improvement_claim=False,convergence_claim=False))
    dump(inputs/'upstream.json',dict(unchanged_base_files=len(old_manifest),meta_profile_files=upstream,unchanged_virtual_engine=str(engine.relative_to(SRC)),virtual_engine_sha256=sha(engine)))
    protected=json.loads((OLD/'previous_before.json').read_text())
    for base in (OLD,SRC/'phase25_selective',SRC/'phase25_mix50_extension'):
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p.relative_to(SRC))]=sha(p)
    dump(root/'previous_before.json',protected)
    manifest={str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()};dump(root/'source_sha256.json',manifest)
    names=('inputs/user_spec.md','inputs/settings_default.json','inputs/stress_entropy_threshold1.json','inputs/policy.json','inputs/upstream.json','previous_before.json','source_sha256.json')
    dump(root/'input_sha256.json',{rel:sha(root/rel) for rel in names})
    result=dict(status='prepared_not_started',source_files=len(manifest),previous_files=len(protected),unchanged_base_files=len(old_manifest),input_files=len(names))
    dump(root/'preparation.json',result);print(json.dumps(result))

if __name__=='__main__':main()
