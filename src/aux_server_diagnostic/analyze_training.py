from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from aux_server_diagnostic.class_analysis import association,plot_class_mix


def main():
    run=Path('/workspace/HSFL/src/results/20261124_early_exit_new_d_attempt02/main/seed42/A2')
    out=run.parents[1]/'comparison/high_entropy_class_analysis';out.mkdir(exist_ok=False)
    partition=json.loads((run/'partition.json').read_text())
    counts=np.asarray([x['class_counts'] for x in partition['metadata']['clients']])
    tables=[];summaries=[]
    for rid in range(1,101):
        with np.load(run/'auxiliary_samples'/f'round{rid:02d}.npz') as x:
            for cid in range(10):assert np.array_equal(np.bincount(x['label'][x['client_id']==cid],minlength=10),counts[cid])
            table,summary=association(x['label'],x['client_id'],np.clip(x['entropy'].astype(float)/math.log(10),0,1),counts,rid,'training')
        tables.append(table);summaries.append(summary)
    table=pd.concat(tables,ignore_index=True);summary=pd.concat(summaries,ignore_index=True)
    table.to_csv(out/'client_class_round.csv',index=False);summary.to_csv(out/'dominant_class_by_round.csv',index=False)
    last=table[table['round']==100];plot_class_mix(last,out,'training')
    s=summary[summary['round']==100]
    total=int(s.high_entropy_total.sum())
    result=dict(scope='existing A2 training visits, not Test',round=100,high_entropy_samples=total,
        dominant_class_high_count=int(s.dominant_high_count.sum()),
        observed_dominant_fraction=float(s.dominant_high_count.sum()/total),
        expected_dominant_fraction_given_client_high_counts=float((s.high_entropy_total*s.dominant_train_fraction).sum()/total),
        clients=s.astype(object).where(pd.notna(s),None).to_dict('records'))
    (out/'review.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(s.to_string(index=False));print(json.dumps({k:v for k,v in result.items() if k!='clients'},indent=2));print(out)


if __name__=='__main__':main()
