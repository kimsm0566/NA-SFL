from pathlib import Path
import hashlib
import json
import shutil

SRC=Path('/workspace/HSFL/src')
OLD=SRC/'results/20261124_early_exit_new_d_attempt02'
NAME='20261125_a2_aux_server_diagnostic'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def change(p,a,b):
    s=p.read_text();assert s.count(a)==1,(p,a,s.count(a));p.write_text(s.replace(a,b))


def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL_results')/NAME
    assert not root.exists() and not physical.exists()
    assert json.loads((OLD/'status.json').read_text())['status']=='completed'
    physical.mkdir();root.symlink_to(physical,target_is_directory=True);source=root/'source';source.mkdir()
    for rel,h in json.loads((OLD/'source_sha256.json').read_text()).items():
        p=OLD/'source'/rel;assert sha(p)==h
        q=source/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    shutil.copytree(SRC/'aux_server_diagnostic',source/'aux_server_diagnostic',ignore=shutil.ignore_patterns('__pycache__'))
    ev=source/'early_exit_d/evaluation.py'
    change(ev,'    rows = []','    from aux_server_diagnostic.record import Recorder\n    paired=Recorder(output,rid)\n    rows = []')
    change(ev,"                    accepted = h <= .5","                    paired.add(logits,s,h,y,_,cid)\n                    accepted = h <= .5")
    change(ev,"    result = aggregate(rows)","    result = aggregate(rows)\n    paired.finish(result)")
    train=source/'adaptive_sd/train.py'
    change(train,"        status='completed'","        from aux_server_diagnostic.checkpoint import save_final\n        save_final(owner,out,partition,test_partition,args,settings)\n        status='completed'")
    change(train,'checkpoint_saved=False',"checkpoint_saved=(out/'final_inference_checkpoint.pt').exists()")
    inputs=root/'inputs';inputs.mkdir()
    for name in ['settings.json','system.json','test_partition.json']:shutil.copyfile(OLD/'inputs'/name,inputs/name)
    dump(inputs/'policy.json',dict(seed=42,rounds=100,method='A2',gpu=0,threshold=.5,
        authorization='User explicitly authorized fresh A2 100R for experiments A/B; class-frequency analysis added subsequently',
        learning='Exact frozen A2 NewD/Top100/MAX and C.1 floor; KD/proxy/replay disabled',
        paired_test='All10000 same-sample Aux and Server logits/predictions/normalized entropy/true class/client/testID each round',
        final_checkpoint='Inference model states and partitions only; no optimizer resume',
        class_analysis='Ground-truth classes: compare high-H class mix to actual Client train class counts; report prevalence and enrichment',
        training_test_distinct=True,no_threshold_tuning=True,automatic_retry=False,automatic_followup=False))
    protected={}
    for base in [OLD/'source',OLD/'inputs',OLD/'main/seed42/A2',OLD/'smoke/seed42/A2']:
        for p in base.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
    dump(root/'protected_sha256.json',protected)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()})
    names=[str(p.relative_to(root)) for p in inputs.iterdir()]+['source_sha256.json','protected_sha256.json']
    dump(root/'input_sha256.json',{n:sha(root/n) for n in names})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),protected_files=len(protected)))
    print(root)


if __name__=='__main__':main()
