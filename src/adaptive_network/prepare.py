"""Create a fresh frozen experiment without editing verified earlier bundles."""
from pathlib import Path
import json
import shutil
from adaptive_sd.prepare import sha,dump
from adaptive_network.network import generate
SRC=Path('/workspace/HSFL/src');NAME='20261118_adaptive_sd_network';OLD=SRC/'results/20261118_adaptive_sd_v1/recovery_02'
def main():
    root=SRC/'results'/NAME;physical=Path('/mnt/data/sunmin/HSFL/src/results')/NAME
    assert not root.exists() and not root.is_symlink() and not physical.exists()
    assert json.loads((OLD/'status.json').read_text())['status']=='implementation_and_smoke_verified'
    physical.mkdir(parents=True);root.symlink_to(physical,target_is_directory=True)
    source=root/'source';source.mkdir()
    previous=json.loads((OLD/'previous_before.json').read_text())
    original=SRC/'results/20261118_adaptive_sd_v1'
    for base in (original,SRC/'adaptive_sd'):
        for p in sorted(base.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:previous[str(p.relative_to(SRC))]=sha(p)
    for rel,h in json.loads((OLD/'source_sha256.json').read_text()).items():
        assert sha(OLD/'source'/rel)==h
        target=source/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(OLD/'source'/rel,target)
    shutil.copytree(SRC/'adaptive_network',source/'adaptive_network',ignore=shutil.ignore_patterns('__pycache__'))
    train=source/'adaptive_sd/train.py';text=train.read_text()
    old='        validate_profile(system)';new='        validate_profile(system)\n        from adaptive_network.network import validate_trace\n        validate_trace(system)\n        assert len(system["round_links"]) >= args.rounds'
    assert text.count(old)==1;text=text.replace(old,new)
    old='                from adaptive_sd.virtual import run_virtual_round\n                with sflv2_fp32():jobs,virtual_round=run_virtual_round(owner,data,parts,rid,plan,settings,system)'
    new='                from adaptive_sd.virtual import run_virtual_round\n                from adaptive_network.network import for_round\n                round_system=for_round(system,rid)\n                with sflv2_fp32():jobs,virtual_round=run_virtual_round(owner,data,parts,rid,plan,settings,round_system)'
    assert text.count(old)==1;text=text.replace(old,new)
    text=text.replace("            if virtual_round:dump(raw/'virtual_round.json',virtual_round)","            if virtual_round:\n                dump(raw/'virtual_round.json',virtual_round)\n                dump(raw/'resolved_system.json',round_system)")
    assert text.count('aggregate=aggregation(owner,system)')==1;text=text.replace('aggregate=aggregation(owner,system)','aggregate=aggregation(owner,round_system)')
    train.write_text(text)
    report=source/'adaptive_sd/report.py';text=report.read_text()
    text=text.replace("title='Short functional smoke; not convergence evidence'","title='ResNet18, Dirichlet 0.1, matched virtual network'")
    text=text.replace("title='Wall clock is diagnostic when simulation OFF'","title='Virtual training + FedAvg + model transfers'")
    text=text.replace('functional_smoke_only=True','functional_smoke_only=all(len(a)==3 for a in curves.values())')
    text=text.replace("'Single seed,3R,2batches/client','Default Phase2.5 network/compute OFF','GPU wall clocks not modeled heterogeneity'","'Single seed; limited round horizon','Independent per-client UL/DL, redrawn once per round','Client 1.5 TFLOPS each; Server 20 TFLOPS; analytical FLOPs clock'")
    text=text.replace("'Global budget may remain1 when high_entropy_ratio+rho >=1; stress fixture .9 threshold is marked separately'","'Global budget may remain1 when high_entropy_ratio+rho >=1; no stress fixture in this experiment'")
    text=text.replace('fixed before this smoke','fixed before this experiment')
    report.write_text(text)
    inputs=root/'inputs';inputs.mkdir()
    system=dict(model='resnet18_cifar',cut=2,boundary_shape=[128,16,16],client_tflops=[1.5]*10,server_tflops=20.,
        client_params=675392,server_params=10498570,auxiliary_params=296714,
        client_forward_flops_per_sample=578060288,server_forward_flops_per_sample=537896970,auxiliary_forward_flops_per_sample=151587338,
        backward_multiplier=2.,adam_flops_per_param=14.,propagation_s=0.,auxiliary_placement='serialized_before_upload',
        round_links=generate(),source='User 2026-11-18: independent3/4/3 links, per-round independent UL/DL uniform draws; equal Client compute assumption1.5; retain Server20')
    system['links']=system['round_links']['1'];dump(inputs/'system.json',system)
    shutil.copyfile(OLD/'inputs/settings_default.json',inputs/'settings.json')
    dump(inputs/'policy.json',dict(variants=list('ABCDEFG'),seed=42,rounds=20,smoke_rounds=3,smoke_batches=2,
        dataset='CIFAR10',model='ResNet18 CIFAR stem/cut2',clients=10,images_per_client=3000,batch_size=128,last_batch=56,dirichlet_alpha=.1,
        group_client_ids=[[0,1,2],[3,4,5,6],[7,8,9]],network_ranges_mbps=[[9,11],[45,55],[90,110]],
        independent_client_links=True,ul_dl_independent=True,redraw='once per round; same frozen trace for all variants',
        client_tflops=1.5,server_tflops=20,assumption='equal compute refers to Clients; Server retains earlier20TFLOPS',
        rtt_s=0,loss=0,jitter=0,time_scale=1,clock='virtual FLOPs/FLOPS and bytes/Mbps; actual CUDA wall separate',
        thresholds=[30,40,45],checkpoint=False,followup_experiments=False))
    dump(inputs/'upstream.json',dict(bundle=str(OLD.relative_to(SRC)),source_sha256=sha(OLD/'source_sha256.json'),
        reused_cuda_numerical_cases=str(OLD/'verification/verification.json'),changes=['round-specific rates for both jobs and aggregation','experiment report labels','new manager and independent audits'],
        optimizer_controller_selection_unchanged=True))
    dump(root/'previous_before.json',previous)
    dump(root/'source_sha256.json',{str(p.relative_to(source)):sha(p) for p in sorted(source.rglob('*')) if p.is_file()})
    names=['inputs/system.json','inputs/settings.json','inputs/policy.json','inputs/upstream.json','previous_before.json','source_sha256.json']
    dump(root/'input_sha256.json',{rel:sha(root/rel) for rel in names})
    dump(root/'preparation.json',dict(status='prepared',source_files=len(json.loads((root/'source_sha256.json').read_text())),previous_files=len(previous)))
    print(root)
if __name__=='__main__':main()
