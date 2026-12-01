"""Read-only completion audit, separate from frozen training and reporting."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

SRC=Path('/workspace/HSFL/src')
ROOT=SRC/'results/20261115_phase25_entropy_mixing'
sys.path.insert(0,str(ROOT/'source'))
from phase25_selective.launch import preserve
from phase1_difficulty.train import sha,dump

def read(p):return json.loads(Path(p).read_text())

def main():
    assert read(ROOT/'status.json')['status']=='completed'
    assert read(ROOT/'completion_review.json')['status']=='passed'
    out=ROOT/'review_20261116';out.mkdir(exist_ok=False)
    comparison=ROOT/'comparison';table=pd.read_csv(comparison/'seed_accuracy_summary.csv')
    policy=pd.read_csv(comparison/'policy_accuracy_summary.csv').set_index('mode')
    totals=dict(rounds=0,jobs=0,original_visits=0,server_samples=0)
    initial={};evaluation={};partition={};figures=0
    for _,r in table.iterrows():
        seed=int(r.seed);mode=r['mode'];folder=ROOT/'main'/f'seed{seed}'/mode
        state=read(folder/'status.json');assert state['status']=='completed' and state['completed_rounds']==20
        assert read(folder.parent/'audit.json')['status']=='passed'
        a=pd.read_csv(folder/'training_accuracy.csv');assert len(a)==20
        for col,value in [('final_accuracy',a.server_test_accuracy.iloc[-1]),('best_accuracy',a.server_test_accuracy.max()),
            ('last5_accuracy',a.server_test_accuracy.tail(5).mean()),('last10_accuracy',a.server_test_accuracy.tail(10).mean())]:
            assert np.isclose(r[col],value,atol=1e-10,rtol=0)
        sm=pd.read_csv(folder/'sampling_metrics.csv');c=pd.read_csv(folder/'selected_class_distribution.csv')
        tv=sm[sm['round']>=2].selection_class_total_variation.mean()
        assert np.isclose(r.tv_distance,tv,atol=1e-12,rtol=0)
        # Recompute TV from independent recorded per-class counts.
        for (rid,cid),g in c[c['round']>=2].groupby(['round','client_id']):
            expected=.5*np.abs(g.selected_count/g.selected_count.sum()-g.full_count/g.full_count.sum()).sum()
            actual=sm[(sm['round']==rid)&(sm.client_id==cid)].selection_class_total_variation.iloc[0]
            assert np.isclose(expected,actual,atol=1e-12,rtol=0)
        t=pd.read_csv(folder/'sd_transmission_per_round.csv')
        assert t.original_samples.sum()==600000
        assert t.selected_samples.sum()==(600000 if mode=='full' else 145900)
        assert t.sd_upload_bytes.sum()==t.gradient_download_bytes.sum()==t.selected_samples.sum()*131072
        totals['rounds']+=20;totals['jobs']+=int(t.server_jobs.sum());totals['original_visits']+=int(t.original_samples.sum());totals['server_samples']+=int(t.selected_samples.sum())
        initial.setdefault(seed,[]).append(sha(folder/'initial_model_hashes.json'))
        evaluation.setdefault(seed,[]).append(read(folder/'initial_evaluation.json'))
        partition.setdefault(seed,[]).append(sha(folder/'partition.json'))
        for group in read(folder/'standard_plots/four_plot_manifest.json')['artifacts'].values():
            for item in group.values():assert sha(folder/item['path'])==item['sha256'];figures+=1
    for seed in (42,43,44):
        assert len(set(initial[seed]))==len(set(partition[seed]))==1
        assert all(v==evaluation[seed][0] for v in evaluation[seed])
    assert len({v[0] for v in initial.values()})==len({v[0] for v in partition.values()})==3
    for mode,g in table.groupby('mode'):
        assert policy.loc[mode,'n_seeds']==len(g)
        for col in ('final_accuracy','best_accuracy','last5_accuracy','last10_accuracy','tv_distance'):
            assert np.isclose(policy.loc[mode,col+'_mean'],g[col].mean(),atol=1e-10,rtol=0)
            assert np.isclose(policy.loc[mode,col+'_std'],g[col].std(ddof=1),atol=1e-10,rtol=0,equal_nan=True)
    meta=read(comparison/'comparison.json')
    for group in meta['artifacts'].values():
        for item in group.values():assert sha(comparison/item['path'])==item['sha256'];figures+=1
    hashes=read(comparison/'raw_results_sha256.json')
    for rel,h in hashes.items():assert sha(ROOT/rel)==h,rel
    proof=dict(status='passed',all_runs_completed_20rounds=True,independent_accuracy_and_tv_recomputation=True,
        tensor_bytes_and_counts_verified=True,means_and_sample_std_verified=True,all_within_seed_initial_models_and_evaluations_equal=True,
        main_runs=len(table),totals=totals,raw_files_hashed=len(hashes),figure_files_hashed=figures,preservation=preserve(),
        no_gpu_model_execution=True,source_sha256=sha(__file__),source_path=str(Path(__file__).relative_to(SRC)))
    assert figures==meta['main_figure_files']==122
    dump(out/'verification.json',proof);print(json.dumps(proof),flush=True)

if __name__=='__main__':main()
