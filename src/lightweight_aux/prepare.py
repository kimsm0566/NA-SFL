from pathlib import Path
import ast
import hashlib
import json
import shutil
from lightweight_aux.complexity import complexity

SRC=Path('/workspace/HSFL/src');OLD=SRC/'results/20261125_a2_aux_server_diagnostic'
RESIDUAL=SRC/'results/20261124_early_exit_new_d_attempt02'
NAME='20261125_lightweight_aux_gpu1_attempt03'
GPU='GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def change(p,a,b):
    s=p.read_text();assert s.count(a)==1,(p,a,s.count(a));p.write_text(s.replace(a,b))


def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL_results')/NAME
    assert not root.exists() and not physical.exists()
    physical.mkdir();root.symlink_to(physical,target_is_directory=True);source=root/'source';source.mkdir()
    for rel,h in json.loads((OLD/'source_sha256.json').read_text()).items():
        p=OLD/'source'/rel;assert sha(p)==h
        q=source/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    shutil.copytree(SRC/'lightweight_aux',source/'lightweight_aux',ignore=shutil.ignore_patterns('__pycache__'))
    client=source/'phase25_selective/client.py'
    change(client,'from phase1_difficulty.probe import ResidualAux,cpu_scores',
        'from phase1_difficulty.probe import cpu_scores\nfrom lightweight_aux.architectures import build_auxiliary')
    change(client,'self.observer=ResidualAux().to(self.device)','self.observer=build_auxiliary().to(self.device)')
    virtual=source/'adaptive_sd/virtual.py'
    v=virtual.read_text();assert v.count('from phase1_difficulty.probe import ResidualAux')==2
    v=v.replace('from phase1_difficulty.probe import ResidualAux','from lightweight_aux.architectures import build_auxiliary')
    assert v.count('aux=ResidualAux()')==2
    v=v.replace('aux=ResidualAux()','aux=build_auxiliary()').replace('different Residual B cost profile','different selected Auxiliary cost profile')
    virtual.write_text(v)
    for rel in ['phase25_selective/admission.py','early_exit_d/launch.py']:
        p=source/rel;s=p.read_text();assert 'GPU-7d535c37-129f-638e-71e0-06eeae4751f5' in s
        p.write_text(s.replace('GPU-7d535c37-129f-638e-71e0-06eeae4751f5',GPU).replace('GPU0 A5000','GPU1 Quadro RTX5000').replace('physical GPU0','physical GPU1').replace('GPU0 admission','GPU1 admission'))
    manager=source/'early_exit_d/launch.py'
    text=manager.read_text();assert text.count('cwd=SRC')==2
    manager.write_text(text.replace('cwd=SRC',"cwd=ROOT/'source'"))
    train=source/'adaptive_sd/train.py'
    change(train,"cfg['adaptive_sd']=dict(settings=asdict(settings),variant=args.variant,clock=clock,system=system)",
        "cfg['auxiliary_architecture']=os.environ['HSFL_AUX_ARCH']\n    cfg['adaptive_sd']=dict(settings=asdict(settings),variant=args.variant,clock=clock,system=system)")
    change(train,"        from aux_server_diagnostic.checkpoint import save_final",
        "        from lightweight_aux.complexity import record_memory\n        record_memory(owner,out)\n        from aux_server_diagnostic.checkpoint import save_final")
    change(train,"method_label='New D '+args.variant+' | Early-Exit primary | '+clock",
        "method_label='A2-'+os.environ['HSFL_AUX_ARCH']+' | Early-Exit primary | '+clock")
    checkpoint=source/'aux_server_diagnostic/checkpoint.py'
    change(checkpoint,'    import torch','    import torch\n    import os')
    change(checkpoint,"torch.save(dict(round=args.rounds,variant='A2',seed=42,",
        "torch.save(dict(round=args.rounds,variant='A2',seed=42,auxiliary_architecture=os.environ['HSFL_AUX_ARCH'],")
    inputs=root/'inputs';inputs.mkdir()
    for name in ['settings.json','test_partition.json']:shutil.copyfile(OLD/'inputs'/name,inputs/name)
    shutil.copyfile(SRC/'lightweight_aux/user_spec.md',inputs/'user_spec.md')
    for name in ['MLP128','Linear']:
        c=complexity(name);dump(inputs/f'complexity_{name}.json',c)
        s=json.loads((OLD/'inputs/system.json').read_text());s['auxiliary_params']=c['parameters']
        s['auxiliary_forward_flops_per_sample']=c['forward_flops_per_sample']
        dump(inputs/f'system_{name}.json',s)
    dump(inputs/'policy.json',dict(methods=['MLP128','Linear'],seed=42,rounds=100,gpu=1,gpu_uuid=GPU,
        architecture='Flatten full32768; NO GAP/BN/Dropout/Softmax layer; same optimizer and Client-local initialization RNG namespace',
        learning='A2 controller/EMA/warmup/Top100/Adam/FedAvg and detached full-batch CE unchanged',
        system='Only auxiliary params/FLOPs replaced; same1.5/20TFLOPS, trace, bytes and FCFS policies',
        evaluation='Same Test ownership and all6 metrics plus class/client accuracy and paired predictions; threshold.5 unchanged',
        residual_baseline=str(RESIDUAL/'main/seed42/A2'),
        paired_residual_diagnostic=str(OLD),
        physical_limit='GPU1 differs from GPU0 Residual; virtual time comparisons only',
        retry=False,resume=False,extra_seed=False,automatic_followup=False))
    # Protect only immutable source/input of active GPU0; never hash its mutable output as a frozen input.
    protected={}
    for base in [OLD/'source',OLD/'inputs',RESIDUAL/'source',RESIDUAL/'inputs',RESIDUAL/'main/seed42/A2']:
        for p in base.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
    if json.loads((OLD/'status.json').read_text())['status']=='completed':
        for base in [OLD/'main/seed42/A2/test_predictions',OLD/'main/seed42/A2/paired_analysis']:
            for p in base.rglob('*'):
                if p.is_file():protected[str(p)]=sha(p)
        for p in [OLD/'status.json',OLD/'completion_review.json',OLD/'main/seed42/A2/paired_audit.json']:
            protected[str(p)]=sha(p)
    failed=SRC/'results/20261125_lightweight_aux_gpu1'
    assert json.loads((failed/'status.json').read_text())['status']=='failed'
    for p in failed.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
    failed2=SRC/'results/20261125_lightweight_aux_gpu1_attempt02'
    assert json.loads((failed2/'status.json').read_text())['status']=='failed'
    for p in failed2.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
    unchanged=['early_exit_d/controller.py','max_sd/controller.py','adaptive_sd/controller.py','adaptive_sd/client.py',
        'adaptive_sd/selection.py','utils/na_sfl_train.py','utils/sflv2.py','early_exit_d/evaluation.py']
    assert all(sha(source/p)==sha(OLD/'source'/p) for p in unchanged)
    dump(inputs/'upstream.json',dict(unchanged_learning_helpers={p:sha(source/p) for p in unchanged},
        original_source_manifest_sha256=sha(OLD/'source_sha256.json'),gpu0_active_source_preserved=True))
    dump(root/'protected_sha256.json',protected)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()})
    names=[str(p.relative_to(root)) for p in inputs.iterdir()]+['source_sha256.json','protected_sha256.json']
    dump(root/'input_sha256.json',{n:sha(root/n) for n in names})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),protected_files=len(protected)))
    print(root)


if __name__=='__main__':main()
