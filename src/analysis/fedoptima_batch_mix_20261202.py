"""Read-only: FedOptima server-batch composition (GPU-free replay, checked against the logged run) vs DT-Rand; HASFL summary."""
import csv,json,sys
from pathlib import Path
import numpy as np, torch
A=Path(__file__).resolve().parents[2];sys.path.insert(0,str(A/'src'));S=A/'hsfl_results_store'
from fedoptima_vt_20261202.config import V2_INPUTS,SETTINGS
from fedoptima_vt_20261202.cost import Costs,profile_auxiliary
from fedoptima_vt_20261202.events import Simulator,NullExecutor
from fedoptima_vt_20261202.modules import _seed
from data.na_sfl_data import load_local_cifar10
from data.data import build_loader
D=load_local_cifar10(A/'src/datasets');y=np.asarray(D[1]);E=S/'20261202_fedoptima_vt_gpu0/extend_vt7524'
DT=S/'20261201_dynamic_deadline_gpu0/main/seed42/DT-Rand-F25';SF=A/'src/results/20261128_nasfl_v2_gpu0/main/seed42/SplitFed'
ref=json.loads((V2_INPUTS/'train_partition.json').read_text())
for p in [E,E.parent/'main',DT,SF]:print('partition equal to v2 input:',p.parent.name,p.name,json.loads((p/'partition.json').read_text())==ref)
parts=[np.array(i) for i in ref['ids']];H=np.array([np.bincount(y[p],minlength=10) for p in parts]);print('classes >5% share per client',((H/3000)>.05).sum(1).tolist(),'top-class share',(H.max(1)/3000).round(2).tolist())
cache={}
def order(c,e):
    if (c,e) not in cache:
        g=torch.Generator().manual_seed(_seed(42,'shuffle',e,c,0))
        dl=torch.utils.data.DataLoader(torch.arange(3000),batch_size=128,shuffle=True,generator=g)
        cache[c,e]=np.concatenate([b.numpy() for b in dl])
    return cache[c,e]
g=torch.Generator().manual_seed(_seed(42,'shuffle',3,4,0))   # check the order shortcut against the real loader
real=np.concatenate([b[2].numpy() for b in build_loader(D[0][parts[4]],y[parts[4]],parts[4],128,True,0,g)])
print('shuffle replay matches real loader:',np.array_equal(real,parts[4][order(4,3)]))
def ent(l):
    q=np.bincount(l,minlength=10)/len(l);q=q[q>0];return -(q*np.log2(q)).sum()
rec=[]
class X(NullExecutor):
    def server_step(self,ps):
        l=np.concatenate([y[parts[c][order(c,h[2])[h[3]*128+o:h[3]*128+o+n]]] for c,h,o,n in ps])
        rec.append((len({c for c,_,_,_ in ps}),len(set(l)),ent(l),len(l)));return {}
s=json.loads((V2_INPUTS/'system.json').read_text());sim=Simulator(Costs(s,profile_auxiliary()),X(),sizes=SETTINGS['sizes'],rounds=361,max_round_link=100);sim.trace=None;h=sim.run()
R=list(csv.DictReader((E/'round_metrics.csv').open()))
print('replay == logged run:',all(float(r['virtual_cumulative_time'])==q['virtual_cumulative_time'] and json.loads(r['sd_consumed_per_client'])==q['sd_consumed'] for r,q in zip(R,h)))
r=np.array(rec);print('FedOptima server step: n',len(r),'mean clients %.2f classes %.2f entropy %.2f bits batch %.0f'%tuple(r.mean(0)),'share of steps with 1 client',(r[:,0]==1).mean().round(3))
T=h[-1]['virtual_cumulative_time'];it=sum(sum(q['iterations']) for q in h);print('FedOptima: client steps/s %.2f server steps/s %.2f SD samples/s %.0f visits/s %.0f'%(it/T,len(r)/T,r[:,3].sum()/T,h[-1]['cumulative_visits']/T))
cs=np.array([q['sd_consumed'] for q in h]).sum(0);print('SD share slow/med/fast',[round(cs[a:b].sum()/cs.sum(),3) for a,b in [(0,3),(3,7),(7,10)]])
d=[];M=list(csv.DictReader((DT/'round_metrics.csv').open()));t=np.array([float(x['virtual_cumulative_time']) for x in M]);g3=np.zeros(3)
K=int((t<=T).sum())
for k in range(1,101):
    z=np.load(DT/f'rounds/{k:03d}/selection.npz');sel=z['selected'].astype(bool)
    for c in range(10):
        for b in range(24):
            l=z['label'][sel&(z['client_id']==c)&(z['batch_id']==b)]
            if len(l):d.append((1,len(set(l)),ent(l),len(l),k));g3[0 if c<3 else 1 if c<7 else 2]+=len(l)
d=np.array(d)
for lab,q,TT,n in [('all 100R',d,t[-1],100),(f'first {K}R (t<=FedOptima end)',d[d[:,4]<=K],t[K-1],K)]:
    print('DT-Rand',lab,'steps',len(q),'classes %.2f entropy %.2f mean batch %.0f'%tuple(q[:,1:4].mean(0)),'| client steps/s %.2f server steps/s %.2f SD samples/s %.0f visits/s %.0f'%(240*n/TT,len(q)/TT,q[:,3].sum()/TT,30000*n/TT))
print('DT-Rand SD share slow/med/fast',(g3/g3.sum()).round(3).tolist())
def L(p):
    q=[x for x in csv.DictReader(p.open()) if x['server_only_accuracy']];return [np.array([float(x[k]) for x in q]) for k in ['round','virtual_cumulative_time','server_only_accuracy']]
runs={'SplitFed':SF/'round_metrics.csv','DT-Rand':DT/'round_metrics.csv','FedOptima-ext':E/'round_metrics_corrected.csv','HASFL':S/'20261202_hasfl_vt_gpu0/main/round_metrics.csv'}
for n,p in runs.items():
    rr,tt,a=L(p);m=np.convolve(a,np.ones(5)/5,'valid');f=lambda x:next((round(float(tt[i+4]),0) for i in range(len(m)) if m[i]>=x),None);raw=lambda x:next((round(float(tt[i]),0) for i in range(len(a)) if a[i]>=x),None)
    w=lambda lo,hi:(lambda v:(round(v.mean(),1),round(v.std(),1),len(v)) if len(v) else None)(a[(tt>lo)&(tt<=hi)])
    print(n,'evals',len(a),'end t %.0f'%tt[-1],'final',a[-1],'best',a.max(),'last10 %.2f'%a[-10:].mean(),'raw60/65',raw(60),raw(65),'full-window MA5 60/65',f(60),f(65),'| mean,std,n evals in (600,800],(1800,2532],(6800,7524]:',w(600,800),w(1800,2533),w(6800,7524))
rr=list(csv.DictReader((S/'20261202_hasfl_vt_gpu0/main/round_metrics.csv').open()));print('HASFL final row',{k:rr[-1][k] for k in ['round','cumulative_visits','aggregations','b_per_client','cut_per_client','actual_wall_clock_time']})
