from pathlib import Path
import hashlib
import json
import shutil

SRC=Path('/workspace/HSFL/src')
OLD=SRC/'results/20261125_lightweight_aux_gpu1_attempt03/recovery_01'
NAME='20261126_mlp128_train005'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def change(p,a,b):
    s=p.read_text();assert s.count(a)==1,(p,a,s.count(a));p.write_text(s.replace(a,b))

def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL_results')/NAME
    assert not root.exists() and not physical.exists(),'No overwrite/retry/resume'
    physical.mkdir();root.symlink_to(physical,target_is_directory=True)
    source=root/'source';source.mkdir()
    original=json.loads((OLD/'source_sha256.json').read_text())
    for rel,h in original.items():
        p=OLD/'source'/rel;assert sha(p)==h,rel
        q=source/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    shutil.copytree(SRC/'training_threshold',source/'training_threshold',ignore=shutil.ignore_patterns('__pycache__'))
    # Fixed D1 must actually use its configured threshold; no other D/C update changes.
    p=source/'phase_d/controller.py'
    change(p,"threshold=.5 if self.policy in ('D0','D1')", "threshold=(self.cfg.entropy_threshold if self.policy=='D1' else .5) if self.policy in ('D0','D1')")
    change(p,"threshold_source='fixed_0.5' if self.policy in ('D0','D1')", "threshold_source='fixed_config' if self.policy in ('D0','D1')")
    # Primary = aligned .05, secondary = .5 from exactly the same logits.
    p=source/'early_exit_d/evaluation.py'
    change(p,'accepted = h <= .5','accepted = h <= .05')
    change(p,'threshold=.5, normalized_entropy=True','threshold=.05, normalized_entropy=True')
    p=source/'aux_server_diagnostic/record.py'
    change(p,"accepted=x['entropy']<=.5", "accepted=x['entropy']<=.05")
    change(p,'        np.savez_compressed(path,**x)',
        '        np.savez_compressed(path,**x)\n        from training_threshold.metrics import record_dual\n        record_dual(self.out,self.rid,x)')
    p=source/'lightweight_aux/audit.py'
    change(p,"low=x['entropy']<=.5", "low=x['entropy']<=.05")
    p=source/'adaptive_sd/train.py'
    change(p,"cfg['auxiliary_architecture']=os.environ['HSFL_AUX_ARCH']", "cfg['auxiliary_architecture']=os.environ['HSFL_AUX_ARCH']\n    cfg['threshold_experiment']=dict(training_threshold=.05,primary_evaluation_threshold=.05,secondary_evaluation_threshold=.5)")
    change(p,"method_label='A2-'+os.environ['HSFL_AUX_ARCH']+' | Early-Exit primary | '+clock", "method_label='MLP128 train tau=.05 / eval tau=.05 | Early-Exit | '+clock")
    inputs=root/'inputs';inputs.mkdir()
    for name in ['test_partition.json','system_MLP128.json','complexity_MLP128.json']:
        shutil.copyfile(OLD/'inputs'/name,inputs/name)
    settings=json.loads((OLD/'inputs/settings.json').read_text());settings['entropy_threshold']=.05
    dump(inputs/'settings.json',settings)
    dump(inputs/'policy.json',dict(seed=42,rounds=100,architecture='MLP128',gpu=1,
        training_threshold=.05,evaluation_thresholds=[.05,.5],baseline=str(OLD),
        fresh=True,resume=False,retry=False,extra_seed=False,automatic_followup=False,
        unchanged='C .1 floor/MAX/NewD applied EMA .3/delta .1/[0,1]; R1R2Full; Top100; independent Aux/Adam/FedAvg; same input/trace/FLOPs',
        evaluation='Primary .05 and secondary .5 from identical paired logits, every round; no evaluation training or RNG changes',
        time='Virtual training+aggregation/model transfer, Test excluded; actual CUDA wall separate'))
    changed={r:dict(old=original[r],new=sha(source/r)) for r in original if sha(source/r)!=original[r]}
    assert set(changed)=={'phase_d/controller.py','early_exit_d/evaluation.py','aux_server_diagnostic/record.py','lightweight_aux/audit.py','adaptive_sd/train.py'}
    dump(inputs/'source_changes.json',changed)
    protected=json.loads((OLD/'protected_sha256.json').read_text())
    for p in OLD.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=sha(p)
    dump(root/'protected_sha256.json',protected)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in source.rglob('*') if p.is_file()})
    dump(root/'input_sha256.json',{str(p.relative_to(root)):sha(p) for p in inputs.iterdir()}|
         {n:sha(root/n) for n in ['source_sha256.json','protected_sha256.json']})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),
         protected_files=len(protected),changed_upstream_files=changed))
    print(root)

if __name__=='__main__':main()
