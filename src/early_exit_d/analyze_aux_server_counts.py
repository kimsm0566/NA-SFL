"""Existing Test marginals: exact path accuracy/net effects and joint bounds."""
from pathlib import Path
import hashlib
import json
import math
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def subgroup(r,group):
    if group=='low':
        n=r['accepted'];a=r['accepted_correct'];s=r['server_correct']-r['routed_correct']
    else:
        n=r['routed'];a=r['local_correct']-r['accepted_correct'];s=r['routed_correct']
    assert 0<=a<=n and 0<=s<=n
    lo=max(0,a+s-n);hi=min(a,s)
    return dict(total=n,aux_correct=a,server_correct=s,aux_accuracy=100*a/n if n else None,
        server_accuracy=100*s/n if n else None,server_net_correct=s-a,
        both_correct_min=lo,both_correct_max=hi,
        aux_wrong_server_correct_min=s-hi,aux_wrong_server_correct_max=s-lo,
        aux_correct_server_wrong_min=a-hi,aux_correct_server_wrong_max=a-lo,
        both_wrong_min=n-a-s+lo,both_wrong_max=n-a-s+hi)


def main():
    run=Path('/workspace/HSFL/src/results/20261124_early_exit_new_d_attempt02/main/seed42/A2')
    out=run.parents[1]/'comparison/aux_server_analysis'
    if out.exists(): assert not any(out.iterdir()),'Never overwrite existing outputs'
    else: out.mkdir()
    summary=[];bounds=[];hashes={}
    for rid in range(1,101):
        path=run/'rounds'/f'{rid:02d}'/'early_exit.json'
        data=json.loads(path.read_text());r=data['system']
        hashes[str(path.relative_to(run))]=hashlib.sha256(path.read_bytes()).hexdigest()
        for key in ['total','accepted','accepted_correct','local_correct','routed','routed_correct','server_correct']:
            assert r[key]==sum(x[key] for x in data['clients'])
        for group in ['low','high']:
            x=subgroup(r,group)
            # Known client marginals can tighten the pooled contingency bounds.
            sub=[subgroup(c,group) for c in data['clients']]
            tight={key:sum(c[key] for c in sub) for key in x if key.endswith(('_min','_max'))}
            for key,value in tight.items():
                assert value>=x[key] if key.endswith('_min') else value<=x[key]
            summary.append(dict(round=rid,group=group,**{k:v for k,v in x.items() if not k.endswith(('_min','_max'))}))
            if rid==100:
                bounds.append(dict(group=group,**tight))
        assert math.isclose(r['accepted_correct']+r['routed_correct'],r['early_exit_accuracy']*100,abs_tol=1e-9)
    df=pd.DataFrame(summary);df.to_csv(out/'path_accuracy_by_round.csv',index=False)
    pd.DataFrame(bounds).to_csv(out/'R100_joint_count_bounds.csv',index=False)
    last=df[df['round']==100]
    fig,axs=plt.subplots(1,2,figsize=(9,4.3),sharey=True)
    for ax,group,title in zip(axs,['low','high'],['Low entropy: H <= 0.5','High entropy: H > 0.5']):
        r=last[last.group==group].iloc[0]
        bars=ax.bar(['Auxiliary','Server'],[r.aux_accuracy,r.server_accuracy],color=['#0072b2','#d55e00'])
        for bar in bars:ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+1,f'{bar.get_height():.2f}%',ha='center')
        ax.set(title=f'{title}\nSame subset, N={int(r.total)}',ylim=(0,100),ylabel='Test accuracy (%)')
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    fig.suptitle('A2 R100 | exact saved marginal counts; joint predictions unavailable',fontsize=11)
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'R100_path_accuracy.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    report=dict(status='passed',scope='Existing logged Test counts only; no new model evaluation or training.',
        R100=last.to_dict('records'),joint_bounds=bounds,
        missing='Per-sample Test predictions/entropy/checkpoints absent. Four joint cells cannot be determined exactly. Bounds are NOT measured joint counts.',
        interpretation='Sending every low-H sample to Server loses 2612 correct predictions net. This does not establish harm for every narrower entropy interval.',
        source_sha256=hashes)
    report['artifacts_sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    (out/'review.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(last.to_string(index=False));print(pd.DataFrame(bounds).to_string(index=False));print(out)


if __name__=='__main__':main()
