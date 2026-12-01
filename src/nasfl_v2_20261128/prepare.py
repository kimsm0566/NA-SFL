from pathlib import Path
import json
import os
import shutil
from nasfl_v2_20261128.config import DEFAULTS,METHODS
from phase1_difficulty.train import sha,dump

SRC=Path('/workspace/HSFL/src')
UPSTREAM=SRC/'results/20261126_mlp128_train005_gpu0'
AUX_REFERENCE=SRC/'results/20261125_lightweight_aux_gpu1_attempt03/recovery_01/main/seed42/MLP128'
NAME='20261128_nasfl_v2_gpu0'

def main():
    os.environ['HSFL_AUX_ARCH']='MLP128'
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL_results')/NAME
    assert not root.exists() and not physical.exists(),'No overwrite, resume or implicit retry'
    physical.mkdir();root.symlink_to(physical,target_is_directory=True);source=root/'source';source.mkdir()
    upstream=json.loads((UPSTREAM/'source_sha256.json').read_text())
    for rel,h in upstream.items():
        p=UPSTREAM/'source'/rel;assert sha(p)==h,rel
        q=source/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    shutil.copytree(SRC/'nasfl_v2_20261128',source/'nasfl_v2_20261128',ignore=shutil.ignore_patterns('__pycache__'))
    from nasfl_v2_20261128.cost import profile_input_gradient_saving
    from simulation.models import build_split_models
    _,client,server,_=build_split_models('resnet18_cifar')
    system=json.loads((UPSTREAM/'inputs/system_MLP128.json').read_text())
    saving=profile_input_gradient_saving();system.update(saved_server_input_gradient_flops_per_sample=saving['saved_server_input_gradient_flops_per_sample'])
    system.update(client_model_state_bytes=sum(t.numel()*t.element_size() for t in client.state_dict().values()),
        client_floating_state_elements=sum(t.numel() for t in client.state_dict().values() if t.is_floating_point()),
        auxiliary_placement='nonblocking_compute_and_communication',metadata_policy='All methods labels int64 + sampleIDs int64 + bool flags + 24B header; MKD response 40B logits + int64 IDs +24B header',
        new_operations='CE12NC; entropy8NC; selection ceil(Nlog2N); KD24NC; monitoring4M; teacher CE8MC. Scalar-operation approximations, not measured GPU throughput.')
    inputs=root/'inputs';inputs.mkdir();dump(inputs/'system.json',system);dump(inputs/'input_gradient_saving.json',saving)
    dump(inputs/'v2.json',DEFAULTS)
    for name in ['partition.json','test_partition.json','initial_model_hashes.json']:
        shutil.copyfile(AUX_REFERENCE/name,inputs/('train_partition.json' if name=='partition.json' else name))
    for method,config in METHODS.items():dump(inputs/(method+'.json'),dict(**DEFAULTS,method=method,mode=config))
    dump(inputs/'policy.json',dict(rounds=100,seed=42,methods=list(METHODS),gpu=0,
        baseline='Fresh SplitFed required: old timing excluded new metadata/CE scalar operations and cannot be directly reused',
        estimator='Only previous observed link rates, initial nominal10/50/100. Future/current actual trace read after plan is fixed.',
        controller_reference='Warmup R2 EMA seeds reference; window R3-7. Trial restoration checked after5 rounds, before reduction; tied eligible joint candidate included.',
        time='Virtual all local/server/required responses drain then model upload+FedAvg+broadcast once. Test excluded. CPU/GPU wall separate.',
        experimental_differences='Full-batch Client backward was already charged by old FLOP model despite selected-only cut gradients. Keep full-batch cost; replace actual gradient path. Remove only initial Conv input-grad terms on Server.',
        extra_features=False,retry=False,resume=False,automatic_followup=False))
    protected=json.loads((UPSTREAM/'protected_sha256.json').read_text())
    for p in UPSTREAM.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
    dump(root/'protected_sha256.json',protected)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()})
    dump(root/'input_sha256.json',{str(p.relative_to(root)):sha(p) for p in inputs.iterdir()}|
        {n:sha(root/n) for n in ['source_sha256.json','protected_sha256.json']})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),
        old_source_files_unchanged=len(upstream),protected_files=len(protected),input_gradient_saving=saving))
    print(root)

if __name__=='__main__':main()
