"""Configuration and pure artifact contracts before GPU0 learning starts."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_four_methods_share_resolved_compute_network_and_fresh_input_defaults():
    from utils.four_methods_experiment import build_settings, na_input, METHODS, GPU0
    s = build_settings()
    assert METHODS == ('splitfedv2', 'v6_sd100', 'fedoptima', 'pipar')
    assert s['gpu_uuid'] == GPU0
    assert s['rounds'] == 100
    assert s['network']['round_rate_variation'] == .1
    a = na_input(s, 'splitfedv2', rounds=100, result_path='results/unused')
    b = na_input(s, 'v6_sd100', rounds=100, result_path='results/unused')
    assert a['compute_model'] == b['compute_model'] == s['compute_model']
    for c in [a,b]:
        assert c['n_clients'] == 10 and c['samples_per_client'] == 3000
        assert c['seed'] == 42 and c['device'] == 0
        assert all(v == 0 for v in c['client_compute_seconds'].values())
    assert b['method'] == 'na_sfl_pipeline_sd_only'
    assert b['random_sd']['sample_ratio'] == 1.
    assert b['prototype']['fast_proto_weight'] == b['prototype']['alignment_weight_beta'] == 0.
    assert b['pipeline']['max_inflight_per_client'] == 2


def test_prepare_rejects_existing_output_and_preserves_worker_order(tmp_path):
    from utils.four_methods_experiment import prepare, build_settings
    dest = tmp_path / 'fresh'
    prepare(dest, build_settings())
    assert (dest / 'settings.json').exists()
    assert (dest / 'inputs/v6_sd100_main.yaml').exists()
    with pytest.raises(FileExistsError):
        prepare(dest, build_settings())


def test_accuracy_adapts_official_test_counts_without_inventing_missing_idle():
    from utils.four_methods_experiment import accuracy_summary
    rows=[{'round':i,'accuracy':str(50+i),'elapsed_s':i*10} for i in range(1,13)]
    r=accuracy_summary(rows)
    assert r['last10_accuracy'] == 57.5
    assert r['final_accuracy'] == 62
    assert r['first_ge70_s'] is None
    assert 'idle_percent' not in r


def test_strict_external_adapters_receive_only_shared_runtime_settings():
    from utils.four_methods_experiment import build_settings, runtime_settings
    from utils.pipar_runtime import validate_settings
    s = runtime_settings(build_settings())
    assert set(s) == {'gpu_uuid', 'rounds', 'compute_model', 'network'}
    assert validate_settings(s)['rounds'] == 100


@pytest.mark.parametrize('method,smoke,count,valid', [
    ('fedoptima', True, 3, True), ('fedoptima', True, 1, False),
    ('fedoptima', False, 100, True), ('fedoptima', False, 101, False),
    ('v6_sd100', True, 3, False), ('pipar', True, 2, True),
])
def test_async_smoke_can_need_more_evaluations_to_cover_all_client_partials(method, smoke, count, valid):
    from utils.four_methods_experiment import validate_round_count
    if valid:
        validate_round_count(method, smoke, count, 100)
    else:
        with pytest.raises(RuntimeError):
            validate_round_count(method, smoke, count, 100)


def test_normalized_timing_retains_raw_wall_and_subtracts_only_native_initial_eval():
    from utils.four_methods_experiment import accuracy_summary
    rows=[{'round':1,'test_accuracy':71.,'elapsed_wall_s':100.}]
    result=accuracy_summary(rows, excluded_initial_evaluation_s=3.)
    assert result['training_through_evaluation_s'] == 97.
    assert result['raw_training_through_evaluation_s'] == 100.
    assert result['first_ge70_s'] == 97.


def test_owned_child_cleanup_requests_cooperative_interrupt_and_waits(tmp_path):
    import subprocess, time
    from utils.four_methods_experiment import stop_owned_child
    ready=tmp_path/'ready'
    code='import signal,time;from pathlib import Path;signal.signal(signal.SIGINT,lambda *a:exit(0));Path('+repr(str(ready))+').write_text("ready");time.sleep(30)'
    child=subprocess.Popen([sys.executable,'-c',code])
    try:
        deadline=time.monotonic()+3
        while not ready.exists() and time.monotonic()<deadline:
            time.sleep(.01)
        assert ready.exists()
        stop_owned_child(child)
        assert child.poll()==0
    finally:
        if child.poll() is None:
            child.kill();child.wait()
