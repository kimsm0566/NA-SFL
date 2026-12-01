"""User-directed fresh GPU0 replacement; preserve interrupted GPU1 run."""
from pathlib import Path
import json
from training_threshold import prepare as base

def main():
    base.NAME='20261126_mlp128_train005_gpu0'
    interrupted=base.SRC/'results/20261126_mlp128_train005'
    assert json.loads((interrupted/'status.json').read_text())['status']=='stopped_by_user'
    base.main()
    root=base.SRC/'results'/base.NAME;source=root/'source'
    old_uuid='GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50'
    new_uuid='GPU-7d535c37-129f-638e-71e0-06eeae4751f5'
    for rel in ['phase25_selective/admission.py','early_exit_d/launch.py']:
        path=source/rel;text=path.read_text();assert old_uuid in text
        path.write_text(text.replace(old_uuid,new_uuid).replace('GPU1 Quadro RTX5000','GPU0 A5000').replace('physical GPU1','physical GPU0').replace('GPU1 admission','GPU0 admission'))
    audit=source/'training_threshold/audit.py'
    base.change(audit,"    for rid in range(1,n+1):", "    cross_gpu_first2_errors={}\n    for rid in range(1,n+1):")
    base.change(audit,"                        assert np.array_equal(x[k],old[k]),(rid,k)",
        "                        if k.endswith('logits') or k=='entropy':\n                            delta=float(np.max(np.abs(x[k]-old[k])))\n                            assert np.isfinite(delta)\n                            cross_gpu_first2_errors[f'{rid}:{k}']=delta\n                        else:assert np.array_equal(x[k],old[k]),(rid,k)")
    base.change(audit,"initial_all_models_exact=True,first_two_round_logits_exact=True,",
        "initial_all_models_exact=True,cross_GPU_first_two_round_max_errors=cross_gpu_first2_errors,\n        first_two_round_logits_exact=all(v==0 for v in cross_gpu_first2_errors.values()),")
    policy=json.loads((root/'inputs/policy.json').read_text())
    policy.update(gpu=0,gpu_uuid=new_uuid,user_gpu_change=True,interrupted_GPU1=str(interrupted),
        physical_limit='Baseline trained on GPU1. Virtual time only; record first2 cross-GPU errors without imposing bitwise equivalence.')
    base.dump(root/'inputs/policy.json',policy)
    original=json.loads((base.OLD/'source_sha256.json').read_text())
    changed={r:dict(old=original[r],new=base.sha(source/r)) for r in original if base.sha(source/r)!=original[r]}
    base.dump(root/'inputs/source_changes.json',changed)
    protected=json.loads((root/'protected_sha256.json').read_text())
    for p in interrupted.rglob('*'):
        if p.is_file() and '__pycache__' not in p.parts:protected[str(p)]=base.sha(p)
    base.dump(root/'protected_sha256.json',protected)
    base.dump(root/'source_sha256.json',{str(p.relative_to(source)):base.sha(p) for p in source.rglob('*') if p.is_file()})
    base.dump(root/'input_sha256.json',{str(p.relative_to(root)):base.sha(p) for p in (root/'inputs').iterdir()}|
        {n:base.sha(root/n) for n in ['source_sha256.json','protected_sha256.json']})
    base.dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),
        protected_files=len(protected),changed_upstream_files=changed,gpu=0,interrupted_GPU1_preserved=True))
    print(root)

if __name__=='__main__':main()
