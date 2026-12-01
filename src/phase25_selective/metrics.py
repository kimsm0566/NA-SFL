"""Round-level CPU artifacts from actual transmitted tensors and detached scores."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np
from phase25_selective import runtime

def append(path,rows):
    if not rows:return
    path=Path(path);new=not path.exists()
    with path.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        if new:writer.writeheader()
        writer.writerows(rows)

def mean(values):return float(np.mean(values)) if len(values) else None

def record_round(out,mode,rid,nodes,jobs,partition):
    out=Path(out);lookup={tuple(j['job_id']):j for j in jobs};arrays=defaultdict(list);batches=[]
    for node in nodes:
        for identity,r in sorted(node.records.items()):
            job=lookup[identity];labels=r['labels'];scores=r['scores'];selected=r['selected'];n=len(labels)
            assert labels.tolist()==job['labels'] and selected.tolist()==job['selected_indices']
            assert job['server_samples']==len(selected) and job['transmitted_labels']==labels[selected].tolist()
            mask=np.zeros(n,dtype=bool);mask[selected]=True
            full_hist=np.bincount(labels,minlength=10);chosen_hist=np.bincount(labels[selected],minlength=10)
            full_classes=int((full_hist>0).sum());selected_classes=int((chosen_hist>0).sum())
            row=dict(seed=runtime.SEED,mode=mode,round=rid,client_id=node.client_id,local_batch_index=identity[2],
                original_samples=n,selected_samples=len(selected),actual_sd_ratio=len(selected)/n,
                sd_upload_bytes=job['activation_bytes'],gradient_download_bytes=job['gradient_bytes'],
                selected_ce=mean(scores['ce'][mask]),unselected_ce=mean(scores['ce'][~mask]),
                selected_entropy=mean(scores['entropy'][mask]),unselected_entropy=mean(scores['entropy'][~mask]),
                full_classes=full_classes,selected_classes=selected_classes,class_coverage=selected_classes/full_classes,
                auxiliary_forward_cuda_s=r['forward_cuda_s'],auxiliary_backward_step_cuda_s=r['backward_step_cuda_s'])
            batches.append(row)
            for name,val in dict(round=np.full(n,rid),client_id=np.full(n,node.client_id),local_batch_index=np.full(n,identity[2]),
                sample_id=np.asarray(job['sample_ids']),label=labels,selected=mask,logits=scores['logits'],
                ce=scores['ce'],entropy=scores['entropy'],confidence=scores['confidence'],prediction=scores['pred']).items():arrays[name].append(val)
        node.records.clear()
    arrays={k:np.concatenate(v) for k,v in arrays.items()}
    directory=out/'auxiliary_samples';directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/f'round{rid:02d}.npz',**arrays)
    append(out/'sampling_batches.csv',batches)
    aux=[];sampling=[];transmission=[];classes=[]
    for cid in range(10):
        mask=arrays['client_id']==cid;chosen=arrays['selected'][mask];y=arrays['label'][mask];p=arrays['prediction'][mask]
        ce,ent,conf=(arrays[key][mask] for key in ('ce','entropy','confidence'));high=conf>=.9
        original=len(y);m=int(chosen.sum());own=[b for b in batches if b['client_id']==cid]
        full_hist=np.bincount(y,minlength=10);hist=np.bincount(y[chosen],minlength=10)
        common=dict(seed=runtime.SEED,mode=mode,round=rid,client_id=cid)
        aux.append(dict(**common,samples=original,local_accuracy=float((p==y).mean()*100),local_ce=mean(ce),entropy=mean(ent),
            high_confidence_visits=int(high.sum()),high_confidence_wrong_visits=int((high&(p!=y)).sum()),
            high_confidence_error_rate=mean((p[high]!=y[high]).astype(float)),high_confidence_wrong_fraction=float((high&(p!=y)).mean())))
        sampling.append(dict(**common,original_samples=original,selected_samples=m,selected_ce=mean(ce[chosen]),
            unselected_ce=mean(ce[~chosen]),selected_entropy=mean(ent[chosen]),unselected_entropy=mean(ent[~chosen]),
            mean_batch_class_coverage=mean([b['class_coverage'] for b in own]),selected_class_count=int((hist>0).sum()),
            present_classes_not_selected=int(((full_hist>0)&(hist==0)).sum()),
            selection_class_total_variation=float(.5*np.abs(hist/m-full_hist/original).sum()),
            selected_class_hhi=float(np.square(hist/m).sum())))
        transmission.append(dict(**common,original_samples=original,selected_samples=m,actual_sd_ratio=m/original,
            sd_upload_bytes=sum(b['sd_upload_bytes'] for b in own),gradient_download_bytes=sum(b['gradient_download_bytes'] for b in own),
            server_jobs=len(own),client_steps=len(own)))
        for label in range(10):
            classes.append(dict(**common,label=label,full_count=int(full_hist[label]),selected_count=int(hist[label]),
                local_train_class_fraction=partition['metadata']['clients'][cid]['class_counts'][label]/3000,
                selected_fraction_within_class=float(hist[label]/full_hist[label]) if full_hist[label] else None))
    append(out/'auxiliary_accuracy.csv',aux);append(out/'sampling_metrics.csv',sampling)
    append(out/'sd_transmission_client_round.csv',transmission);append(out/'selected_class_distribution.csv',classes)
    return dict(original_samples=len(arrays['label']),selected_samples=int(arrays['selected'].sum()),
        sd_upload_bytes=sum(b['sd_upload_bytes'] for b in batches),gradient_download_bytes=sum(b['gradient_download_bytes'] for b in batches),
        auxiliary_accuracy=float((arrays['prediction']==arrays['label']).mean()*100),
        auxiliary_ce=float(arrays['ce'].mean()),auxiliary_entropy=float(arrays['entropy'].mean()))
