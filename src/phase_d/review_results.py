"""Read-only completion review: raw logs, mean/sampleSD, entropy trends and SHA."""
import sys
from pathlib import Path
SRC=Path('/workspace/HSFL/src');ROOT=SRC/'results/20261119_phase_d_budget'
sys.path.insert(0,str(ROOT/'source'))
import hashlib
import json
import numpy as np
import pandas as pd
from phase25_selective.launch import preserve
from phase1_difficulty.train import dump

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    assert read(ROOT/'status.json')['status']=='completed'
    proof=preserve();rawproof={};figures=0;trend=[];independent=[]
    summary=pd.read_csv(ROOT/'main/comparison/summary_by_seed.csv',float_precision='round_trip')
    agg=pd.read_csv(ROOT/'main/comparison/summary_mean_std.csv',float_precision='round_trip').set_index('policy')
    for seed in (42,43,44):
        audit=read(ROOT/f'main/seed{seed}/audit_D0D1D2D3.json');assert audit['status']=='passed'
        for k in ('D0','D1','D2','D3'):
            p=ROOT/f'main/seed{seed}'/k;state=read(p/'status.json');assert state['status']=='completed' and state['completed_rounds']==20
            a=pd.read_csv(p/'training_accuracy.csv',float_precision='round_trip');t=pd.read_csv(p/'sd_transmission_per_round.csv',float_precision='round_trip')
            s=summary[(summary.seed==seed)&(summary.policy==k)].iloc[0]
            assert s.final_accuracy==a.server_test_accuracy.iloc[-1] and s.best_accuracy==a.server_test_accuracy.max()
            assert np.isclose(s.last10_accuracy,a.server_test_accuracy.tail(10).mean()) and np.isclose(s.last5_accuracy,a.server_test_accuracy.tail(5).mean())
            assert s.server_samples==t.selected_samples.sum() and np.isclose(s.total_sd_GB,t.sd_upload_bytes.sum()/1e9)
            assert np.isclose(s.virtual_s,a.cumulative_training_fedavg_s.iloc[-1],rtol=1e-12,atol=1e-9)
            independent.append(dict(seed=seed,policy=k,original_visits=int(t.original_samples.sum()),server_samples=int(t.selected_samples.sum()),jobs=int(t.server_jobs.sum())))
            e=pd.read_csv(p/'entropy_rounds.csv',float_precision='round_trip');c=pd.read_csv(p/'controller_rounds.csv',float_precision='round_trip')
            for rid in (1,5,10,20):
                g=e[e['round']==rid];cg=c[c['round']==rid]
                trend.append(dict(seed=seed,policy=k,round=rid,threshold_mean=float(g.threshold.mean()),threshold_min=float(g.threshold.min()),threshold_max=float(g.threshold.max()),
                    high_entropy_mean=float(g.high_entropy_ratio.mean()),mean_entropy=float(g.entropy_mean.mean()),mean_applied_budget=float(cg.applied_budget.mean()),
                    weak_or_unimodal_count=int(g.weak_or_unimodal.sum()),min_separation=float(g.separation.min()),mean_separation=float(g.separation.mean())))
            for pp in (p/'standard_plots/four_plot_manifest.json',):
                manifest=read(pp)
                for group in manifest['artifacts'].values():
                    for item in group.values():assert sha(p/item['path'])==item['sha256'];figures+=1
            for q in (p/'rounds').glob('*/jobs.json'):rawproof[str(q.relative_to(ROOT))]=sha(q)
        for group in ('smoke','main'):
            folder=ROOT/group/f'seed{seed}';comp=read(folder/'comparison/comparison.json')
            for artifacts in comp['artifacts'].values():
                for item in artifacts.values():assert sha(folder/'comparison'/item['path'])==item['sha256'];figures+=1
            if group=='smoke':
                for k in ('D0','D1','D2','D3'):
                    p=folder/k
                    for artifacts in read(p/'standard_plots/four_plot_manifest.json')['artifacts'].values():
                        for item in artifacts.values():assert sha(p/item['path'])==item['sha256'];figures+=1
    for artifacts in read(ROOT/'main/comparison/comparison.json')['artifacts'].values():
        for item in artifacts.values():assert sha(ROOT/'main/comparison'/item['path'])==item['sha256'];figures+=1
    for k,g in summary.groupby('policy'):
        for field in ('final_accuracy','best_accuracy','last5_accuracy','last10_accuracy','total_sd_GB','virtual_s'):
            assert np.isclose(agg.loc[k,field+'_mean'],g[field].mean()) and np.isclose(agg.loc[k,field+'_std'],g[field].std(ddof=1))
    assert read(ROOT/'d0_main_equivalence.json')['status']=='passed'
    trend=pd.DataFrame(trend);trend.to_csv(ROOT/'entropy_trends_review_20261119.csv',index=False)
    paired={}
    for k in ('D1','D2','D3'):
        a=summary[summary.policy==k].set_index('seed');b=summary[summary.policy=='D0'].set_index('seed')
        diff=a.last10_accuracy-b.last10_accuracy
        paired[k]=dict(last10_minus_d0_mean_pp=float(diff.mean()),last10_minus_d0_sample_sd_pp=float(diff.std(ddof=1)),positive_seeds=int((diff>0).sum()),
            sd_GB_relative_change_percent=float(100*(a.total_sd_GB.mean()/b.total_sd_GB.mean()-1)),virtual_s_relative_change_percent=float(100*(a.virtual_s.mean()/b.virtual_s.mean()-1)))
    output=dict(status='passed',preservation=proof,main_runs=12,figure_files=figures,all_figures_sha256_verified=True,
        raw_job_files=rawproof,independent_summary=independent,paired_last10=paired,entropy_trends=trend.to_dict('records'),
        mean_sampleSD_recalculated=True,d0_exact_oldD20R=True,no_new_training_evaluation_or_resume=True)
    dump(ROOT/'result_review_20261119.json',output)
    print(json.dumps(dict(status='passed',figures=figures,paired=paired,entropy_means=trend.groupby(['policy','round'])[['threshold_mean','high_entropy_mean','mean_entropy','mean_applied_budget']].mean().reset_index().to_dict('records')),indent=2))
if __name__=='__main__':main()
