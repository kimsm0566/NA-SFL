from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from aux_server_diagnostic.class_analysis import association,plot_class_mix


def report(run,rounds):
    out=run/'paired_analysis';out.mkdir(exist_ok=False)
    part=json.loads((run/'partition.json').read_text())
    counts=np.asarray([x['class_counts'] for x in part['metadata']['clients']])
    rows=[];tables=[];summaries=[]
    for rid in range(1,rounds+1):
        with np.load(run/'test_predictions'/f'round{rid:03d}.npz') as x:
            ac=x['auxiliary_prediction']==x['label'];sc=x['server_prediction']==x['label']
            for group,mask in [('all',np.ones(len(ac),dtype=bool)),('low',x['entropy']<=.5),('high',x['entropy']>.5)]:
                n=int(mask.sum())
                cells=dict(both_correct=int((mask&ac&sc).sum()),aux_only_correct=int((mask&ac&~sc).sum()),
                    server_only_correct=int((mask&~ac&sc).sum()),both_wrong=int((mask&~ac&~sc).sum()))
                assert sum(cells.values())==n
                rows.append(dict(round=rid,group=group,total=n,**cells,
                    auxiliary_accuracy=100*int((mask&ac).sum())/n if n else None,
                    server_accuracy=100*int((mask&sc).sum())/n if n else None,
                    server_net_correct=cells['server_only_correct']-cells['aux_only_correct']))
            table,s=association(x['label'],x['client_id'],x['entropy'],counts,rid,'Test')
            tables.append(table);summaries.append(s)
    joint=pd.DataFrame(rows);joint.to_csv(out/'joint_correctness_by_round.csv',index=False)
    table=pd.concat(tables,ignore_index=True);table.to_csv(out/'high_entropy_client_class_by_round.csv',index=False)
    pd.concat(summaries,ignore_index=True).to_csv(out/'dominant_class_by_round.csv',index=False)
    if rounds==100:plot_class_mix(table[table['round']==100],out,'Test')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(12,4))
    for ax,group in zip(axs,['all','low','high']):
        r=joint[(joint['round']==rounds)&(joint.group==group)].iloc[0]
        matrix=np.array([[r.both_correct,r.aux_only_correct],[r.server_only_correct,r.both_wrong]],dtype=int)
        ax.imshow(matrix,cmap='Blues')
        for (i,j),value in np.ndenumerate(matrix):ax.text(j,i,str(value),ha='center',va='center',color='white' if value>matrix.max()/2 else 'black',fontsize=12)
        ax.set(title=f'{group}: N={r.total}',xticks=[0,1],xticklabels=['Server correct','Server wrong'],
            yticks=[0,1],yticklabels=['Aux correct','Aux wrong'])
    fig.suptitle(f'A2 R{rounds}: exact SAME-SAMPLE joint correctness | threshold 0.5')
    fig.tight_layout()
    for ext in ['png','pdf']:fig.savefig(out/f'R{rounds}_joint_correctness.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)
    review=dict(status='passed',rounds=rounds,paired_samples=rounds*10000,threshold=.5,
        Rfinal=joint[joint['round']==rounds].astype(object).where(pd.notna(joint[joint['round']==rounds]),None).to_dict('records'),
        caveat='Test class ownership follows train counts. High-H class share must be compared to each Client train prior, not counts alone.',
        artifacts_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()})
    (out/'review.json').write_text(json.dumps(review,indent=2,allow_nan=False));print(joint[joint['round']==rounds].to_string(index=False))


if __name__=='__main__':
    import sys
    report(Path(sys.argv[1]),int(sys.argv[2]))
