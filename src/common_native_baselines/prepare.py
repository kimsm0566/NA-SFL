"""Copy all dependencies; never edit or import an active GPU0 runner."""
import hashlib
import json
from pathlib import Path
import shutil

SRC = Path('/workspace/HSFL/src')
NAME = '20261121_native_baselines_alpha01_gpu1'
OLD = SRC / 'results/20261120_max_sd_r100'
PUBLIC = SRC / 'results/20261120_code_first_paper_runs'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main():
    logical = SRC / 'results' / NAME
    physical = Path('/mnt/data/sunmin/HSFL_results') / NAME
    assert not logical.exists() and not physical.exists()
    physical.mkdir()
    logical.symlink_to(physical, target_is_directory=True)
    source = logical / 'source'
    source.mkdir()
    shutil.copytree(OLD / 'source', source / 'environment', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(PUBLIC / 'source', source / 'upstream', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(SRC / 'common_native_baselines', source / 'runner', ignore=shutil.ignore_patterns('__pycache__'))
    for scope, old in (('environment', OLD), ('upstream', PUBLIC)):
        original = json.loads((old / 'source_sha256.json').read_text())
        assert all(sha(source / scope / rel) == digest for rel, digest in original.items())
    inputs = logical / 'inputs'
    inputs.mkdir()
    for name in ('system.json', 'settings.json', 'policy.json'):
        shutil.copyfile(OLD / 'inputs' / name, inputs / ('gpu0_' + name))
    shutil.copyfile(OLD / 'main/seed42/D0/config.json', inputs / 'gpu0_config.json')
    shutil.copyfile(OLD / 'main/seed42/D0/partition.json', inputs / 'partition.json')
    shutil.copyfile(OLD / 'main/seed42/D0/initial_model_hashes.json', inputs / 'gpu0_initial_model_hashes.json')
    # The exact generator is independent of global RNG, method and requested length.
    import importlib.util
    spec = importlib.util.spec_from_file_location('copied_trace_generator', source / 'environment/adaptive_network/network.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    system = json.loads((inputs / 'gpu0_system.json').read_text())
    trace = module.generate(200, 42)
    assert all(trace[k] == value for k, value in system['round_links'].items())
    system['round_links'] = trace
    system['links'] = trace['1']
    save(inputs / 'system.json', system)
    save(inputs / 'policy.json', dict(methods=['MergeSFL', 'HSFL'], rounds=200, seed=42,
        clients=10, samples_per_client=3000, batch_size=128, last_batch=56, alpha=.1,
        model='resnet18_cifar', cut=2, local_epochs=1, local_steps=24,
        common_partition_exact=True, common_initial_model_exact=True, common_augmentation_exact=True,
        network='GPU0 exact first100R, same independent per-client/direction/round generator forR101-200',
        GPU='GPU-029a0a4c-92bf-adf8-8c9f-2b082a20dd50',
        run_order=['MergeSFL', 'HSFL'], public_code_first=True,
        MergeSFL=dict(lr=.1, decay=.993, min_lr=.005, momentum=0., weight_decay=0.,
                      optimizer_reset_each_round=True, server='merged barrier', client_average='native uniform',
                      server_optimizer_flops_per_param=2.),
        HSFL=dict(lr=.01, end_lr=.0001, momentum=.9, nesterov=True, weight_decay=.0001,
                  scheduler='native cosine T_max200', optimizer_persistent=True,
                  full_state_average='native float32 accumulation including integer BN buffers',
                  private_server_tflops=2., total_server_tflops=20., server_optimizer_flops_per_param=8.),
        adaptation='common GPU0 model/partition/seed/augmentation/batch/local epoch, original public loss/gradient/aggregation functions',
        absent_public_solvers='no reconstructed GA/KL/cut/batch/resource solver', auxiliary=False,
        simulation='online analytic FLOPs/FLOPS and actual tensor bytes/Mbps, no wall scaling or sleep',
        timing='virtual training + native aggregation + bottom model upload/broadcast; Test/report/checkpoint excluded',
        checkpoint_resume=False, automatic_retry=False, additional_seeds=False,
        smoke_rounds=2, smoke_batches=2))
    protected = {}
    for old in (OLD, PUBLIC):
        for folder in ('source', 'inputs'):
            for p in (old / folder).rglob('*'):
                if p.is_file() and '__pycache__' not in p.parts:
                    protected[str(p)] = sha(p)
    for name in ('main_merge_iid_attempt01', 'main_merge_dirichlet_attempt01', 'main_hsfl_iid_attempt01', 'main_hsfl_dirichlet_attempt02'):
        for f in ('rounds.json', 'summary.json', 'status.json'):
            p = PUBLIC / 'runs' / name / f
            if p.exists(): protected[str(p)] = sha(p)
    save(logical / 'protected_sha256.json', protected)
    save(logical / 'status.json', dict(status='prepared', scope='two common-environment 200R runs; no training yet'))
    print(logical)


if __name__ == '__main__':
    main()
