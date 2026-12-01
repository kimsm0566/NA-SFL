"""Create a NEW bundle: frozen v2 source + this package, per-method system inputs, fixed ETF.
Usage (container): python -m nasfl_align_20261130.prepare YYYYMMDD_nasfl_align_gpu0 [method ...]
Does not train. Refuses to overwrite."""
from pathlib import Path
import json
import shutil
import sys
import torch
from nasfl_align_20261130.config import METHODS,ETF,ALIGNMENT
from phase1_difficulty.train import sha,dump

SRC=Path('/workspace/HSFL/src')
V2=SRC/'results/20261128_nasfl_v2_gpu0'

def main(name,methods):
    assert name.endswith(('_gpu0',)) and all(m in METHODS for m in methods),(name,methods)
    from phase25_selective import runtime
    runtime.configure(42)
    from nasfl_align_20261130.system import method_system
    root=SRC/'results'/name;physical=Path('/mnt/data/sunmin/HSFL_results')/name
    assert not root.exists() and not physical.exists(),'No overwrite, resume or implicit retry'
    assert json.loads((V2/'status.json').read_text())['status']=='completed'
    physical.mkdir();root.symlink_to(physical,target_is_directory=True);source=root/'source';source.mkdir()
    upstream=json.loads((V2/'source_sha256.json').read_text())
    for rel,h in upstream.items():
        p=V2/'source'/rel;assert sha(p)==h,rel
        q=source/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    shutil.copytree(SRC/'nasfl_align_20261130',source/'nasfl_align_20261130',ignore=shutil.ignore_patterns('__pycache__'))
    inputs=root/'inputs';inputs.mkdir()
    for n in ['v2.json','train_partition.json','test_partition.json','initial_model_hashes.json','system.json']:
        shutil.copyfile(V2/'inputs'/n,inputs/n)
    from nasfl_align_20261130.modules import simplex_etf
    etf=simplex_etf(ETF['classes'],ETF['dim'],runtime.seed(ETF['seed_namespace']))
    torch.save(dict(etf=etf,construction='sqrt(K/(K-1)) U (I-11^T/K), U=QR(seeded Gaussian dim x K) float64->float32',**ETF),inputs/'simplex_etf.pt')
    base=json.loads((V2/'inputs/system.json').read_text())
    for m in methods:dump(inputs/f'system_{m}.json',method_system(base,METHODS[m],etf,ETF))
    dump(inputs/'policy.json',dict(methods=methods,seed=42,rounds=100,smoke_rounds=3,gpu=0,
        base='Frozen v2 A0: no Server gradient, full SD, C/D/MKD off. Same partition/trace/augmentation RNG/eval.',
        changes={m:METHODS[m] for m in methods},etf=ETF,alignment=ALIGNMENT,
        time='Aux FedAvg adds Aux state bytes to the one model upload+broadcast and FedAvg FLOPs. Probe metric/Test excluded from virtual time.',
        reproduction='AL-A0 smoke must equal v2 smoke V2-A0 round metrics (except wall/alignment columns).',
        retry=False,resume=False,extra_seed=False,automatic_followup=False))
    protected={}
    for base_dir in [V2/'source',V2/'inputs',V2/'main/seed42/V2-A0',V2/'smoke/seed42/V2-A0']:
        for p in base_dir.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
    dump(root/'protected_sha256.json',protected)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()})
    dump(root/'input_sha256.json',{str(p.relative_to(root)):sha(p) for p in inputs.iterdir()}|
        {n:sha(root/n) for n in ['source_sha256.json','protected_sha256.json']})
    dump(root/'preparation.json',dict(status='prepared',methods=methods,v2_source_files=len(upstream)))
    print(root)

if __name__=='__main__':
    main(sys.argv[1],sys.argv[2:] or list(METHODS))
