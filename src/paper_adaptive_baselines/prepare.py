"""Create an independent bundle; execute only inside hsfl-keepalive."""
import hashlib
import json
import shutil
from pathlib import Path

S=Path('/workspace/HSFL/src')
B=Path('/mnt/data/sunmin/HSFL_results/20261121_paper_adaptive_baselines_gpu1')
OLD=S/'results/20261121_native_baselines_alpha01_gpu1/recovery_01'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')


def main():
    B.mkdir();(S/'results'/B.name).symlink_to(B,target_is_directory=True)
    shutil.copytree(OLD/'source',B/'source');shutil.copytree(OLD/'inputs',B/'inputs')
    for name in ('tmp','mpl','smoke','main','verification'):(B/name).mkdir()
    control=B/'source/paper_control';control.mkdir();(control/'__init__.py').write_text('')
    previous=S/'results/20261120_mergesfl_hsfl_baselines/source/paired_baselines'
    for name in ('merge_control.py','hsfl_control.py'):shutil.copy2(previous/name,control/name)
    for p in Path(__file__).parent.glob('*.py'):
        if p.name!='prepare.py':shutil.copy2(p,B/'source/runner'/p.name)
    policy=dict(user_approved_explicit_missing_details=True,seed=42,rounds_per_method=200,
        same_environment='CIFAR10/ResNet18-no-stem-maxpool/10x3000/alpha.1/Client1.5TFLOPS/Server20TFLOPS/independent UL DL200R',
        main_time='virtual training plus model exchange and aggregation; actual learning/evaluation/control wall separately',
        cuts={'1':'after stem relu','2':'after layer1','3':'after layer2 = canonical reference cut2',
              '4':'after layer3','5':'after layer4 and avgpool','6':'full local including classifier'},
        MergeSFL=dict(tau=24,sample_budget_B_over_c=1280,ema_alpha=.8,
            search=dict(population=64,generations=50,initial_workers=5,mutation_probability=.1,
                epsilon=.05,max_batch=128,solver_iterations=512,integer_repair_iterations=512,
                eq9_policy='floor_product_min1'),
            missing_settings='GA details/epsilon/tau for common ResNet/B over c explicitly selected, not author values',
            ingress='nonbinding1280 sample-equivalent ceiling: common system has no shared PS ingress bottleneck; no fabricated Mbps conversion',
            refinement='Eq14 nonnegative batch increments, SLSQP primal and bounded integer repair; unpublished dual replaced',
            learning='public merged CE and N/b cut gradient, paper Eq17 batch-proportional bottom averaging and lr=base*b/128',
            sampling='tau full batches, deterministic reshuffle/cycle as needed; algorithm-dependent visits retained'),
        HSFL=dict(batch_candidates=[32,64,96,128],extreme_count=2,max_iteration_ratio=1.99,
            max_iterations=64,relative_tolerance=1e-8,
            missing_settings='batch table/extreme count/tie rules/iteration guard explicitly selected',
            equation_repairs='Alg1 updates t_min; Alg2 bisection follows decreasing Eq23 Psi',
            learning='private-top or full-local Nesterov, sample-weighted float32 full-state average, persistent moments migrate by canonical name',
            approximation='Eq20 n-sample cost excludes optimizer and label bytes; runtime charges them; candidate cuts are common-model residual boundaries',
            sampling='one exact local epoch with tail; batch equality/full-local is allowed by solver'),
        limitations=['common environment comparison, not original paper hardware/model reproduction',
                     'deterministic virtual telemetry, not measured distributed hardware',
                     'actual solver/repartition wall reported separately; no fabricated client CPU solver FLOPs'])
    save(B/'inputs/adaptive_policy.json',policy)
    protected={}
    for root in (OLD,S/'results/20261120_mergesfl_hsfl_baselines'):
        for p in root.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:protected[str(p.resolve())]=sha(p)
    save(B/'protected_sha256.json',protected)
    save(B/'source_sha256.json',{str(p.relative_to(B/'source')):sha(p) for p in (B/'source').rglob('*') if p.is_file() and '__pycache__' not in p.parts})
    save(B/'input_sha256.json',{str(p.relative_to(B)):sha(p) for p in (B/'inputs').rglob('*') if p.is_file()})
    save(B/'status.json',dict(status='prepared',main_started=False,adaptation_enabled=True))
    print(str(B),len(protected))


if __name__=='__main__':main()
