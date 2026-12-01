"""Create a new immutable experiment without editing any existing run."""
from pathlib import Path
import hashlib
import json
import shutil

SRC = Path('/workspace/HSFL/src')
OLD = SRC/'results/20261121_budget_straggler_mitigation'
NAME = '20261124_early_exit_new_d_attempt02'


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x): p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def change(p,a,b):
    s=p.read_text(); assert s.count(a)==1,(p,a,s.count(a)); p.write_text(s.replace(a,b))


def main():
    root=SRC/'results'/NAME; physical=Path('/mnt/data/sunmin/HSFL_results')/NAME
    assert not root.exists() and not physical.exists()
    physical.mkdir(); root.symlink_to(physical,target_is_directory=True)
    source=root/'source'; source.mkdir()
    for rel,h in json.loads((OLD/'source_sha256.json').read_text()).items():
        p=OLD/'source'/rel; assert sha(p)==h
        q=source/rel; q.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(p,q)
    shutil.copytree(SRC/'early_exit_d',source/'early_exit_d',ignore=shutil.ignore_patterns('__pycache__'))
    train=source/'adaptive_sd/train.py'
    change(train,'from budget_mitigation.controller import Controller','from early_exit_d.controller import Controller')
    change(train,'from budget_mitigation.telemetry import measure','from early_exit_d.telemetry import measure')
    change(train,"dump(out/'partition.json',partition)","dump(out/'partition.json',partition)\n    from early_exit_d.evaluation import partition_test,evaluate\n    test_partition=partition_test(data[1],parts,data[3],runtime.SEED)\n    dump(out/'test_partition.json',test_partition)")
    needle='            class_rows=[dict(round=rid,class_id=i,correct=int(x),total=int(n),accuracy=100.*x/n) for i,(x,n) in enumerate(zip(owner.last_test_class_correct,owner.last_test_class_total))]'
    change(train,needle,"            ee_started=time.perf_counter();ee=evaluate(owner,data[2],data[3],test_partition,rid,out)\n            ee_s=time.perf_counter()-ee_started\n"+needle)
    change(train,'row=dict(seed=runtime.SEED,mode=args.variant,round=rid,clock=clock,server_test_accuracy=test[0],test_loss=test[1],',
        'row=dict(seed=runtime.SEED,mode=args.variant,round=rid,clock=clock,server_test_accuracy=test[0],test_loss=test[1],\n                **ee,actual_early_exit_evaluation_wall_s=ee_s,')
    change(train,'round_metrics.append(dict(round=rid,test_accuracy=test[0],','round_metrics.append(dict(round=rid,test_accuracy=ee["early_exit_accuracy"],')
    change(train,"method_label='Budget mitigation '+args.variant+' | '+clock","method_label='New D '+args.variant+' | Early-Exit primary | '+clock")
    inputs=root/'inputs';inputs.mkdir()
    for name in ['settings.json','system.json']: shutil.copyfile(OLD/'inputs'/name,inputs/name)
    # Snapshot canonical training partition and derive the one shared Test assignment.
    from early_exit_d.evaluation import partition_test
    from data.na_sfl_data import load_local_cifar10
    data=load_local_cifar10('/workspace/HSFL/src/datasets')
    oldpart=json.loads((OLD/'main/seed42/CAP10/partition.json').read_text())
    import numpy as np
    tp=partition_test(data[1],[np.asarray(p) for p in oldpart['ids']],data[3],42)
    dump(inputs/'test_partition.json',tp)
    dump(inputs/'policy.json',dict(seed=42,rounds=100,methods=['A0','A1','A2'],gpu=0,
        A0='User explicitly authorized fresh100R because old checkpoints absent; old Full-Server retained for replay audit',
        A1='D raw=p(Hnorm>.5), EMA=.7*applied_d+.3*raw, delta.1, range[0,1]; Mix80',
        A2='same new D; entropy_only ceil(rB) stable ranking; no H threshold filter',
        C='unchanged TimeBalancer; lower bound.1; MAX; no slow-client cap',
        warmup='R1/R2 Full; D initial1; R2 statistics first used for R3; C updates fromR1',
        system='existing independent ULDL 3/4/3 clients 9-11/45-55/90-110Mbps; round redraw; 1.5/20TFLOPS',
        evaluation='post-FedAvg global Client backbone, latest individual Aux, current Server; no adaptation',
        primary='micro Early-Exit Accuracy; normalized entropy <=.5 local; >.5 server',
        secondary=['Full-Server','Local-Only','offloading ratio','AcceptedLocal','RoutedServer','inference upload bytes'],
        time='virtual training+aggregation/model transfers; exclude all evaluations/reporting',
        disabled=['KD','proxy gradient','replay','AuxFedAvg','checkpoint resume','extra seeds','automatic retry','automatic followup'],
        checkpoint_saved=False))
    protected={}
    failed=SRC/'results/20261124_early_exit_new_d'
    assert json.loads((failed/'status.json').read_text())['status']=='failed'
    for base in [OLD/'source',OLD/'inputs',OLD/'main/seed42/MAX',OLD/'smoke/seed42/MAX',failed]:
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts: protected[str(p)]=sha(p)
    dump(root/'protected_sha256.json',protected)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()})
    names=[str(p.relative_to(root)) for p in inputs.iterdir()]+['source_sha256.json','protected_sha256.json']
    dump(root/'input_sha256.json',{n:sha(root/n) for n in names})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),protected_files=len(protected)))
    print(root)


if __name__=='__main__':main()
