"""Paired routing counters with no model calls or random-state changes."""
import csv
import numpy as np

def rows(x,rid):
    a=x['auxiliary_logits'].argmax(1)==x['label']
    s=x['server_logits'].argmax(1)==x['label']
    h=x['entropy'];clients=x['client_id']
    result=[]
    for tau in [.05,.5]:
        for cid in [-1,*range(10)]:
            mask=np.ones(len(a),dtype=bool) if cid==-1 else clients==cid
            n=int(mask.sum());local=mask&(h<=tau);route=mask&(h>tau)
            gain=int((route&~a&s).sum());loss=int((route&a&~s).sum())
            accepted=int(local.sum());routed=int(route.sum())
            ac=int((local&a).sum());sc=int((route&s).sum())
            lc=int((mask&a).sum());fs=int((mask&s).sum())
            assert ac+sc==lc+gain-loss
            result.append(dict(round=rid,client_id=cid,evaluation_threshold=tau,total=n,
                ee_correct=ac+sc,early_exit_accuracy=100*(ac+sc)/n if n else None,
                local_correct=lc,local_only_accuracy=100*lc/n if n else None,
                server_correct=fs,full_server_accuracy=100*fs/n if n else None,
                accepted=accepted,accepted_correct=ac,routed=routed,routed_correct=sc,
                server_offloading_ratio=routed/n if n else None,
                accepted_local_accuracy=100*ac/accepted if accepted else None,
                routed_server_accuracy=100*sc/routed if routed else None,
                server_corrects_aux_errors=gain,server_breaks_aux_correct=loss,
                server_net_correct=gain-loss,server_net_accuracy_pp=100*(gain-loss)/n if n else None,
                inference_upload_bytes=routed*131072))
    return result

def record_dual(out,rid,x):
    records=rows(x,rid);path=out/'dual_evaluation.csv';new=not path.exists()
    with path.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        if new:writer.writeheader()
        writer.writerows(records)
