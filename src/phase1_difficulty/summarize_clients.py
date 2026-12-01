"""Descriptive client/class summaries of the completed Phase1 CSVs only."""
import argparse
import hashlib
import json
from pathlib import Path
import pandas as pd

def main(root):
    root=Path(root);out=root/'post_analysis'
    assert json.loads((out/'verification.json').read_text())['status']=='passed'
    clients=pd.read_csv(root/'main/auxiliary_metrics_per_client.csv')
    classes=pd.read_csv(root/'main/overconfidence_per_client_class.csv')
    result=dict(scope='Single seed, repeated visits; class-share grouping is descriptive and does not isolate the causal effect of Non-IID.',
                client_metrics=clients.to_dict('records'),class_share_groups=[])
    for aux in ('A','B'):
        own=classes[classes.auxiliary_type==aux]
        for name,g in (('local_share_below_5_percent',own[own.local_class_fraction<.05]),
                       ('local_share_at_least_20_percent',own[own.local_class_fraction>=.2])):
            total=int(g.visits.sum());high=int(g.high_confidence_visits.sum());low=int(g.low_entropy_visits.sum())
            result['class_share_groups'].append(dict(auxiliary_type=aux,group=name,observed_client_class_pairs=len(g),visits=total,
                local_accuracy=float((g.local_accuracy*g.visits).sum()/total),
                high_confidence_visits=high,
                high_confidence_error_rate=float((g.high_confidence_error_rate.fillna(0)*g.high_confidence_visits).sum()/high) if high else None,
                high_confidence_wrong_fraction=float((g.high_confidence_wrong_fraction*g.visits).sum()/total),
                low_entropy_visits=low,
                low_entropy_error_rate=float((g.low_entropy_error_rate.fillna(0)*g.low_entropy_visits).sum()/low) if low else None))
    # No observed client has a missing value in the primary comparison. Nulls in
    # confidence metrics mean no qualifying confidence>=.9 visits, not zero error.
    result=json.loads(json.dumps(result,default=float),parse_constant=lambda _:None)
    target=out/'client_class_summary.json'
    target.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')
    (out/'summarize_clients.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(dict(class_share_groups=result['class_share_groups'],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True)
    main(p.parse_args().root)
