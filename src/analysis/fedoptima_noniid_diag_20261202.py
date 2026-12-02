"""Read-only non-IID diagnosis of FedOptima from saved logs (no model, no training)."""
import csv,json
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parents[2];S=A/'hsfl_results_store';E=S/'20261202_fedoptima_vt_gpu0/extend_vt7524'
part=json.loads((E/'partition.json').read_text())
import sys;sys.path.insert(0,str(A/'src'))
from data.na_sfl_data import load_local_cifar10
y=np.asarray(load_local_cifar10(Path(A/'src/datasets'))[1])
H=np.array([np.bincount(y[np.array(i)],minlength=10) for i in part['ids']])
print('class histogram per client');[print(c,h.tolist()) for c,h in enumerate(H)];P=H/H.sum(1,keepdims=True)
rows=list(csv.DictReader((E/'round_metrics.csv').open()));V=lambda k:np.array([json.loads(r[k]) for r in rows]).sum(0)
for k in ['visits_per_client','sd_consumed_per_client','aggregations_per_client']:print(k,V(k).tolist(),(V(k)/V(k).sum()).round(3).tolist())
print('server steps',sum(int(r['server_steps']) for r in rows),'samples',sum(int(r['server_samples']) for r in rows))
print('expected class mix of server SD',(V('sd_consumed_per_client')@P/V('sd_consumed_per_client').sum()).round(3).tolist(),'| local data mix',(H.sum(0)/H.sum()).round(3).tolist())
log=json.loads((E/'aggregation_log.json').read_text())
c=np.array([x['client'] for x in log]);al=np.array([x['alpha'] for x in log]);d=np.array([x['difference'] for x in log])
print('aggs',len(log),'alpha==.9:',(d<=4).sum(),'by client mean alpha',[round(al[c==i].mean(),4) for i in range(10)],'n(.9)',[int(((c==i)&(d<=4)).sum()) for i in range(10)])
print('mean difference',[round(d[c==i].mean(),1) for i in range(10)])
w=np.zeros(10);tops=[]
for a,i in zip(al,c):
    w*=1-a;w[i]+=a;tops.append(w.max())
print('effective weight of most recent-dominant client in the global client model: mean',np.mean(tops),'median',np.median(tops))
def cls(p):
    acc={}
    for r in csv.DictReader(p.open()):
        a=acc.setdefault(int(r['round']),np.zeros((2,10)));a[0,int(r['class_id'])]+=int(r['server_correct']);a[1,int(r['class_id'])]+=int(r['total'])
    return {k:100*v[0]/v[1] for k,v in acc.items()}
runs={'SplitFed':A/'src/results/20261128_nasfl_v2_gpu0/main/seed42/SplitFed','DT-Rand':S/'20261201_dynamic_deadline_gpu0/main/seed42/DT-Rand-F25','FedOptima-ext':E}
for n,p in runs.items():
    q=cls(p/'test_class_accuracy.csv');ks=sorted(q)[-10:];m=np.array([q[k] for k in ks])
    print(n,'last10 evals class acc mean',m.mean(0).round(0).tolist(),'overall',m.mean().round(1),'std across evals of overall',m.mean(1).std().round(1),'mean per-class std over evals',m.std(0).mean().round(1),'classes<10%/eval',(m<10).sum(1).mean())
