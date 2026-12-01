"""Freeze unchanged training99 plus a two-run manager and extended report."""
from pathlib import Path
import ast
import hashlib
import json
import shutil

SRC=Path('/workspace/HSFL/src');NAME='20261116_phase25_mix50_seeds'
OLD=SRC/'results/20261115_phase25_entropy_mixing'
MODES=('full','random','entropy','mix80','mix50')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')

def comparison_source():
    text=(OLD/'source/phase25_selective/report.py').read_text()
    replacements={
        'modes=MODES if seed==42 else core':'modes=MODES',
        "for lhs,rhs in [('entropy','random'),(winner,'entropy'),(winner,'random')]:":"for lhs,rhs in [('entropy','random'),('mix80','entropy'),('mix80','random'),('mix50','entropy'),('mix50','random'),('mix50','mix80')]:",
        "agg['mode'].isin(('random','entropy',winner))":"agg['mode'].isin(('random','entropy','mix80','mix50'))",
        'Mean ± sample SD; n=1 policy is seed42 only':'Mean ± sample SD; all five policies have n=3',
        'Only seed42 evaluates both mixing candidates':'All seeds evaluate both mixing policies',
        'main_experiments=13,new_training_runs=10,reused_training_runs=3':'main_experiments=15,new_training_runs=2,reused_training_runs=13',
        "'Winner selected on seed42; separate seed43/44 effect included'":"'Original Step1 chose Mix80 on seed42; this later user-requested extension adds Mix50 seeds43/44'",
        "seed42_reuse='Original Phase2 A/B/C; unchanged raw files; E/F are new independent FCFS runs'":"seed42_reuse='Original thirteen completed Phase2.5 runs reused unchanged; only Mix50 seeds43/44 are new'",
        "reused_from_phase2=(seed==42 and mode in ('full','random','entropy'))":"reused_from_phase2=(seed==42 and mode in ('full','random','entropy')),reused_from_original_phase25=not(seed in (43,44) and mode=='mix50')",
    }
    for before,after in replacements.items():
        assert text.count(before)==1,before
        text=text.replace(before,after)
    text=text.replace('Three-seed comparison, class-bias analysis and a provisional Phase3 policy.',
        'Extended all-five-policy three-seed comparison; only two new Mix50 runs.')
    ast.parse(text)
    return text

def main():
    assert json.loads((OLD/'status.json').read_text())['status']=='completed'
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    if root.exists() or root.is_symlink() or physical.exists():raise RuntimeError('Fresh bundle only')
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True)
    source=root/'source';source.mkdir();old_manifest=json.loads((OLD/'source_sha256.json').read_text())
    for rel,h in old_manifest.items():
        origin=OLD/'source'/rel;assert sha(origin)==h
        target=source/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(origin,target)
    for origin in sorted((SRC/'phase25_mix50_extension').iterdir()):
        if origin.is_file() and origin.suffix in ('.py','.md'):
            target=source/'phase25_mix50_extension'/origin.name;target.parent.mkdir(exist_ok=True);shutil.copyfile(origin,target)
    (source/'phase25_mix50_extension/report.py').write_text(comparison_source())
    inputs=root/'inputs';inputs.mkdir()
    (inputs/'user_request.md').write_text('2026-11-16 사용자: 왜 mix50은 시드 하나에서만 했어? 나머지 시드에서도 해봐바ㅏ\n\nMix50 seeds43/44 각20R를 기존 설정·학습 코드 그대로 추가한다. 기존13조건·명세·결과는 덮어쓰지 않는다.\n')
    dump(inputs/'policy.json',dict(phase='Phase2.5 Mix50 seed completion',new_conditions=[dict(seed=s,mode='mix50',rounds=20) for s in (43,44)],
        reused_main_runs=13,total_main_runs=15,training_source_unchanged_files=len(old_manifest),gpu=0,
        smoke='same code, two batches/client,2R for each new seed; compare all five modes within each seed',
        original_cuda_gate='reuse passed10 fixed-batch CUDA cases including Mix50 B128/B56; no learning changes',
        selection='unchanged ceil(.2B), half-up entropy budget; B128=13entropy+13random, B56=6+6; R1 full warmup',
        seed_scope='unchanged partition/model/Aux/batch/augmentation/selection streams',
        original_step1_winner='historical mix80 preserved; extended comparison evaluates both mixes at all seeds',
        phase3_candidate_rule='highest three-seed last10 among random/entropy/mix80/mix50, then final, then lower TV; provisional',
        network_simulation=False,compute_simulation=False,tta_evaluated=False,checkpoint=False))
    protected=json.loads((OLD/'previous_before.json').read_text())
    for base in (OLD,SRC/'phase25_selective'):
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p.relative_to(SRC))]=sha(p)
    dump(root/'previous_before.json',protected)
    shutil.copyfile(OLD/'step1_selection.json',root/'step1_selection.json')
    for seed in (42,43,44):
        main_group=root/'main'/f'seed{seed}';main_group.mkdir(parents=True)
        for mode in MODES:
            if seed in (43,44) and mode=='mix50':continue
            (main_group/mode).symlink_to((OLD/'main'/f'seed{seed}'/mode).resolve(),target_is_directory=True)
        if seed==42:(main_group/'audit.json').symlink_to((OLD/'main/seed42/audit.json').resolve())
        else:
            smoke=root/'smoke'/f'seed{seed}';smoke.mkdir(parents=True)
            for mode in MODES[:-1]:(smoke/mode).symlink_to((OLD/'smoke'/f'seed{seed}'/mode).resolve(),target_is_directory=True)
    (root/'verification').symlink_to((OLD/'verification').resolve(),target_is_directory=True)
    manifest={str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()}
    dump(root/'source_sha256.json',manifest)
    files=('inputs/user_request.md','inputs/policy.json','previous_before.json','source_sha256.json','step1_selection.json')
    dump(root/'input_sha256.json',{rel:sha(root/rel) for rel in files})
    proof=dict(status='prepared_not_started',source_files=len(manifest),unchanged_training_source_files=len(old_manifest),previous_files=len(protected),input_files=len(files))
    dump(root/'preparation.json',proof);print(json.dumps(proof))

if __name__=='__main__':main()
