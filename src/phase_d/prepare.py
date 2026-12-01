"""Freeze new D-only budget ablation, retaining every prior source and result."""
from pathlib import Path
import json
import shutil
from adaptive_sd.prepare import sha,dump
SRC=Path('/workspace/HSFL/src');OLD=SRC/'results/20261118_adaptive_sd_network';NAME='20261119_phase_d_budget'
def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    assert not root.exists() and not root.is_symlink() and not physical.exists()
    assert json.loads((OLD/'status.json').read_text())['status']=='completed'
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True);source=root/'source';source.mkdir()
    for rel,h in json.loads((OLD/'source_sha256.json').read_text()).items():
        assert sha(OLD/'source'/rel)==h
        p=source/rel;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(OLD/'source'/rel,p)
    shutil.copytree(SRC/'phase_d',source/'phase_d',ignore=shutil.ignore_patterns('__pycache__'))
    train=source/'adaptive_sd/train.py';s=train.read_text()
    replacements={
      'from adaptive_sd.controller import Controller,Settings':'from adaptive_sd.controller import Settings\nfrom phase_d.controller import Controller',
      'from adaptive_sd.telemetry import measure':'from phase_d.telemetry import measure',
      '.variant(args.variant)':".variant('D')",
      'controller=Controller(10,settings,clock)':'controller=Controller(10,settings,clock,policy=args.variant)',
      'measure(out,jobs,plan,settings,clock)':'measure(out,jobs,plan,settings,clock,controller)',
    }
    for old,new in replacements.items():assert s.count(old)==1,(old,s.count(old));s=s.replace(old,new)
    train.write_text(s)
    # Extend the verified raw/timing auditor; all selection/shape/byte/timing checks retained.
    audit=(source/'adaptive_network/audit.py').read_text()
    audit=audit.replace('from adaptive_sd.controller import Controller,Settings,Observation','from adaptive_sd.controller import Settings,Observation\nfrom phase_d.controller import Controller')
    audit=audit.replace("replay=Controller(10,settings,'virtual')","replay=Controller(10,settings,'virtual',policy=name)")
    audit=audit.replace('runtime.configure(42)',"runtime.configure(cfg['seed'])")
    old="                normalized=np.clip(data['entropy'].astype(float)/math.log(10),0,1)"
    new=old+"\n                stats=replay.observe(rid,{i:normalized[data['client_id']==i] for i in range(10)})\n                assert stats==read(root/'entropy'/f'round{rid:02d}.json')['clients']"
    assert audit.count(old)==1;audit=audit.replace(old,new)
    audit=audit.replace("normalized[mask]>settings.entropy_threshold","normalized[mask]>stats[cid]['threshold']")
    audit=audit.replace("default=list('ABCDEFG')","default=['D0','D1','D2','D3']")
    (source/'phase_d/audit.py').write_text(audit)
    inputs=root/'inputs';inputs.mkdir()
    shutil.copyfile(SRC/'phase_d/user_spec.md',inputs/'user_spec.md')
    shutil.copyfile(OLD/'inputs/system.json',inputs/'system.json');shutil.copyfile(OLD/'inputs/settings.json',inputs/'settings.json')
    dump(inputs/'policy.json',dict(policies=['D0','D1','D2','D3'],seeds=[42,43,44],rounds=20,smoke_rounds=3,smoke_batches_per_client=2,
        time_balancing=False,selection='unchanged Mix80 top entropy80+random complement20',learning='unchanged true Server mean-CE gradient and full detached Aux; no scaling',
        network_conflict='Preserve user-confirmed per-client/per-direction independent UL/DL redraw each round. New spec same-direction factor conflicts; existing-setting-priority clause applied.',
        network_trace='exact original20R seed42 network trace shared across all12runs and all3data seeds; data/model/Aux/augmentation/selection use respective42/43/44',
        client_tflops=1.5,server_tflops=20,clock='unchanged online virtual FLOPs/FLOPS and bytes/Mbps; no wall mixing',
        otsu_bins=256,otsu_range=[0,1],otsu_tie='lowest center maximizing between-class variance',otsu_fallback_threshold=.5,
        otsu_fallback='range<=1e-8 or one occupied bin/no valid histogram split; reject NaN/Inf/out-of-range',
        otsu_diagnostics='between/total histogram variance separation; smoothed peak count; weak if peaks<2 or separation<.5 (diagnostic only)',
        warmup='R1/R2 full; R3 budget fromR2; first active EMA equals raw candidate',rho=.2,min_budget=.2,max_budget=1.,ema_alpha=.3,max_change=.1,recovery=True,
        representative_clients=[0,3,7],histogram_rounds=[1,5,10,20],tta_thresholds=[30,40,45],
        controller_cpu_cost='not assigned artificial FLOPs/time; online virtual system accounting unchanged; actual wall separate',
        baseline_fresh=True,checkpoint=False,automatic_followup_after12runs=False))
    dump(inputs/'upstream.json',dict(bundle=str(OLD.relative_to(SRC)),source_manifest_sha256=sha(OLD/'source_sha256.json'),system_sha256=sha(OLD/'inputs/system.json'),
        unchanged='Client/Server/Aux models, optimizers, FCFS, data, Mix80 selection, virtual engine and costs, FedAvg',training_changes='Controller import/scope and full entropy observation adapter only'))
    previous=json.loads((OLD/'previous_before.json').read_text())
    for base in (OLD,SRC/'adaptive_network',SRC/'results/20261119_adaptive_sd_transmission_plots',SRC/'results/20261119_adaptive_sd_cd_diagnostics'):
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:previous[str(p.relative_to(SRC))]=sha(p)
    dump(root/'previous_before.json',previous)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()})
    names=['inputs/user_spec.md','inputs/system.json','inputs/settings.json','inputs/policy.json','inputs/upstream.json','previous_before.json','source_sha256.json']
    dump(root/'input_sha256.json',{n:sha(root/n) for n in names})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),protected_previous_files=len(previous),input_files=len(names)))
    print(root)
if __name__=='__main__':main()
