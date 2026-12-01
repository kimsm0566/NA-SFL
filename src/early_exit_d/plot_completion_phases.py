"""Client final-update completion and barrier waits at R3/R50/R100."""
from pathlib import Path
import json
import hashlib
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def main():
    root=Path('/workspace/HSFL/src/results/20261124_early_exit_new_d_attempt02')
    assert json.loads((root/'status.json').read_text())['status']=='completed'
    out=root/'main/comparison/client_completion_phases';out.mkdir(exist_ok=False)
    methods={'A0':'Original D + Mix80','A1':'New D + Mix80','A2':'New D + Top100'}
    rounds=[3,50,100];phase_names=['Early: R3','Middle: R50','Final: R100']
    colors={'slow':'#d55e00','medium':'#0072b2','fast':'#009e73'}
    data={};rows=[];summary=[];hashes={}
    for method in methods:
        run=root/'main/seed42'/method
        path=run/'controller_rounds.csv'
        hashes[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
        df=pd.read_csv(path,float_precision='round_trip')
        for rid in rounds:
            g=df[df['round']==rid].sort_values('client_id').copy()
            assert g.client_id.tolist()==list(range(10))
            raw=run/'rounds'/f'{rid:02d}'/'jobs.json'
            jobs=json.loads(raw.read_text())
            hashes[str(raw.relative_to(root))]=hashlib.sha256(raw.read_bytes()).hexdigest()
            h=max(j['client_complete_s'] for j in jobs)
            for r in g.itertuples():
                own=max(j['client_complete_s'] for j in jobs if j['client_id']==r.client_id)
                assert math.isclose(own,r.client_completion_time,rel_tol=1e-12)
                assert math.isclose(h-own,r.round_end_sync_wait,abs_tol=1e-9)
                rows.append(dict(method=method,round=rid,client_id=r.client_id,tier=r.network_tier,
                    completion_s=own,sync_wait_s=h-own,training_round_end_s=h,
                    applied_ratio=r.final_applied_budget,effective_ratio=r.effective_ratio))
            data[method,rid]=g
            summary.append(dict(method=method,round=rid,first_client_s=g.client_completion_time.min(),
                last_client_s=h,completion_gap_s=h-g.client_completion_time.min(),
                mean_sync_wait_s=g.round_end_sync_wait.mean(),slowest_client_id=int(g.loc[g.client_completion_time.idxmax(),'client_id'])))
    maxima={rid:max(data[m,rid].client_completion_time.max() for m in methods)*1.13 for rid in rounds}
    def draw(ax,method,rid):
        g=data[method,rid];h=g.client_completion_time.max();y=g.client_id.to_numpy()
        ax.barh(y,g.client_completion_time,color=[colors[t] for t in g.network_tier],height=.66)
        ax.barh(y,g.round_end_sync_wait,left=g.client_completion_time,color='#dddddd',height=.66,
            hatch='///',edgecolor='#aaaaaa',linewidth=.25)
        ax.axvline(h,color='#444444',ls='--',lw=.9)
        for r in g.itertuples():
            ax.text(r.client_completion_time+maxima[rid]*.012,r.client_id,f'{r.client_completion_time:.1f}',va='center',fontsize=8)
        ax.set(xlim=(0,maxima[rid]),ylim=(9.6,-.6),yticks=range(10),
            yticklabels=[f'C{i}' for i in range(10)],xlabel='Virtual seconds from round start')
        ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
        ax.set_title(f'{method} | R{rid} | last update: {h:.1f}s',fontsize=10)
    legend=[Patch(facecolor=colors[t],label=label) for t,label in
        [('slow','Slow: C0-C2'),('medium','Medium: C3-C6'),('fast','Fast: C7-C9')]]
    legend.append(Patch(facecolor='#dddddd',edgecolor='#aaaaaa',hatch='///',label='Sync wait until last Client'))
    def save(fig,name):
        for ext in ['png','pdf']:fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,axs=plt.subplots(3,3,figsize=(16,10.5))
    for row,method in enumerate(methods):
        for col,rid in enumerate(rounds):
            draw(axs[row,col],method,rid)
            if row==0:axs[row,col].set_title(phase_names[col]+'\n'+axs[row,col].get_title())
            if col==0:axs[row,col].set_ylabel(method+'\n'+methods[method])
    fig.suptitle('Client final-update completion | R3 after 2R full-SD warm-up | column scales shared across methods',fontsize=12,y=.995)
    fig.legend(handles=legend,loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.005))
    fig.tight_layout(rect=[0,.045,1,.97]);save(fig,'all_methods_early_middle_final')
    for method in methods:
        fig,axs=plt.subplots(1,3,figsize=(15,4.6))
        for ax,rid in zip(axs,rounds):draw(ax,method,rid)
        fig.suptitle(f'{method}: {methods[method]} | elapsed completion includes compute, communication and queue waits',fontsize=11)
        fig.legend(handles=legend,loc='lower center',ncol=4,frameon=False)
        fig.tight_layout(rect=[0,.07,1,.94]);save(fig,f'{method}_early_middle_final')
    pd.DataFrame(rows).to_csv(out/'client_completion.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'phase_summary.csv',index=False)
    review=dict(status='passed',raw_job_verified_clients=90,rounds=rounds,source_sha256=hashes,
        definition='From modeled round origin to each Client final job client_complete_s; includes compute/network/server queue/returned gradient; excludes FedAvg/model transfers/Test.',
        gray='Sync wait from own final update to last Client final update; not own GPU compute.',
        scaling='Same x-axis within each phase column across methods; early column has a different scale from R50/R100.',
        artifacts_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()})
    (out/'review.json').write_text(json.dumps(review,indent=2))
    print(pd.DataFrame(summary).to_string(index=False))
    print(out)


if __name__=='__main__':main()
