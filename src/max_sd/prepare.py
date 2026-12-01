"""Freeze a separate max(C,D0..D3) bundle; leave previous runs untouched."""
from pathlib import Path
import json
import shutil
from adaptive_sd.prepare import sha,dump
SRC=Path('/workspace/HSFL/src')
OLD=SRC/'results/20261119_phase_d_budget'
NAME='20261120_max_sd_budget'
def change(path,old,new):
    s=path.read_text();assert s.count(old)==1,(path,old,s.count(old));path.write_text(s.replace(old,new))
def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL_results')/NAME
    assert not root.exists() and not physical.exists()
    assert json.loads((OLD/'status.json').read_text())['status']=='completed'
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True)
    source=root/'source';source.mkdir()
    for rel,h in json.loads((OLD/'source_sha256.json').read_text()).items():
        assert sha(OLD/'source'/rel)==h
        p=source/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(OLD/'source'/rel,p)
    shutil.copytree(SRC/'max_sd',source/'max_sd',ignore=shutil.ignore_patterns('__pycache__'))
    train=source/'adaptive_sd/train.py'
    change(train,'from phase_d.controller import Controller','from max_sd.controller import Controller')
    change(train,".variant('D')",".variant('E')")
    change(train,"method_label='Adaptive SD '+args.variant","method_label='MAX(C, '+args.variant+')'")
    audit=source/'phase_d/audit.py'
    change(audit,'from phase_d.controller import Controller','from max_sd.controller import Controller')
    telemetry=source/'phase_d/telemetry.py'
    change(telemetry,'applied_budget=plan.rates[i]','applied_budget=controller.applied_budgets[i]')
    admission=source/'phase25_selective/admission.py'
    s=admission.read_text().replace('GPU-7d535c37-129f-638e-71e0-06eeae4751f5','GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50').replace('GPU0','GPU1').replace('A5000','Quadro RTX 5000')
    admission.write_text(s)
    report=source/'phase_d/report.py'
    s=report.read_text().replace("'D0':'Global / fixed 0.5'","'D0':'max(C, Global fixed 0.5)'").replace("'D1':'Client / fixed 0.5'","'D1':'max(C, Client fixed 0.5)'").replace("'D2':'Client / dynamic Otsu'","'D2':'max(C, Client dynamic Otsu)'").replace("'D3':'Client / reference Otsu'","'D3':'max(C, Client reference Otsu)'")
    report.write_text(s)
    launch=source/'phase_d/launch.py';s=launch.read_text()
    s=s.replace('Fresh12run CUDA0 pipeline: controls, exact D0 gates, each-seed smokes,20R.','Fresh12run GPU1 max(C,D) pipeline: controls, CUDA, each-seed smokes,20R.')
    s=s.replace("str(ROOT/'source/phase_d/test_controls.py'),","str(ROOT/'source/max_sd/test_controls.py'),str(ROOT/'source/phase_d/test_controls.py'),")
    s=s.replace("        call('d0_cuda',[sys.executable,'-u',str(ROOT/'source/phase_d/run.py'),'verify','--output',str(ROOT/'verification_d0')],True)\n",'')
    s=s.replace("                    if seed==42 and k=='D0':equivalence(group)\n",'')
    s=s.replace("d0_original_exact=read(ROOT/'d0_main_equivalence.json')","combination='max',gpu_index=1,previous_cuda_numerical_gate='upstream 18 exact gradient/model/Adam cases; new 14-case CUDA gate also required'")
    s=s.replace("        report('main')","        report('main')\n        call('baseline_comparison',[sys.executable,'-u',str(ROOT/'source/max_sd/compare.py'),'--root',str(ROOT)])")
    launch.write_text(s)
    inputs=root/'inputs';inputs.mkdir()
    for name in ('settings.json','system.json'):shutil.copyfile(OLD/'inputs'/name,inputs/name)
    dump(inputs/'policy.json',dict(policies=['D0','D1','D2','D3'],combination='max(applied C time factor, applied D learning budget)',seeds=[42,43,44],rounds=20,
        gpu=1,gpu_uuid='GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50',gpu_choice='GPU0 occupied by protected HSFL; idle GPU1 uses same analytical virtual costs',
        selection='unchanged Mix80',warmup='R1/R2 full because D=1; C updates after R1 and R2 even when masked by max',
        bounds='C .1..1, D .2..1; final max is at least .2',time_factor_recovery=False,budget_recovery=True,
        common_conditions='exact Phase D model, data, optimizers, virtual engine, seed42 independent UL/DL 20R trace',
        baseline='reuse finished D-only 12 runs and original seed42 E multiply; cross-physical-GPU floating point may differ',
        no_checkpoint=True,automatic_retry=False,automatic_followup=False))
    dump(inputs/'upstream.json',dict(bundle=str(OLD.relative_to(SRC)),source_manifest_sha256=sha(OLD/'source_sha256.json'),
        unchanged_cuda_numeric_results=str(OLD/'verification_d0/verification.json'),changes=['max controller wrapper','time balancing enabled','true budget telemetry','GPU1 admission guard','max-labelled reports and baseline comparison']))
    previous=json.loads((OLD/'previous_before.json').read_text())
    for p in sorted(OLD.rglob('*')):
        if p.is_file() and '__pycache__' not in p.parts:previous[str(p.relative_to(SRC))]=sha(p)
    dump(root/'previous_before.json',previous)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()})
    names=['inputs/settings.json','inputs/system.json','inputs/policy.json','inputs/upstream.json','previous_before.json','source_sha256.json']
    dump(root/'input_sha256.json',{n:sha(root/n) for n in names})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),protected_previous_files=len(previous)))
    print(root)
if __name__=='__main__':main()
