"""Full-Server primary; fixed client-owned micro diagnostics; no Test feedback."""
import math
import numpy as np
import torch
from data.data import build_loader
from utils.na_sfl_train import model_digest

def evaluate(owner,data,partition,coupled,out,rid):
    client=owner.clients[0].model;server=owner.server.model
    assert all(model_digest(n.model)==model_digest(client) for n in owner.clients)
    modules=[client,server]+([] if coupled else [n.observer for n in owner.clients])
    hashes=[model_digest(m) for m in modules];states=[m.training for m in modules]
    cpu=torch.random.get_rng_state().clone();cuda=torch.cuda.get_rng_state(owner.device).clone()
    rows=[];classes=[];parts=[]
    try:
        for m in modules:m.eval()
        with torch.inference_mode():
            for cid,ids in enumerate(partition['ids']):
                ids=np.asarray(ids,dtype=np.int64);total=0;sc=lc=ee=offload=0
                ct=np.zeros(10,int);cs=np.zeros(10,int);cl=np.zeros(10,int);ce=np.zeros(10,int)
                loader=build_loader(np.asarray(data[2])[ids],np.asarray(data[3])[ids],ids,128,False,0,
                    torch.Generator().manual_seed(owner._seed('early_exit_eval',cid)))
                for x,y,sample in loader:
                    z=client(x.to(owner.device));y=y.to(owner.device);s=server(z);sp=s.argmax(1)
                    if coupled:
                        aux=s.new_empty((len(y),0));h=s.new_zeros(len(y));lp=sp;pred=sp;route=torch.ones(len(y),device=y.device,dtype=torch.bool)
                    else:
                        aux=owner.clients[cid].observer(z);p=aux.softmax(1)
                        h=-(p*p.clamp_min(1e-12).log()).sum(1)/math.log(10);lp=aux.argmax(1);route=h>.5
                        pred=torch.where(route,sp,lp)
                    assert torch.isfinite(s).all() and torch.isfinite(aux).all()
                    total+=len(y);sc+=int((sp==y).sum());lc+=int((lp==y).sum());ee+=int((pred==y).sum());offload+=int(route.sum())
                    for k in range(10):
                        mask=y==k;ct[k]+=int(mask.sum());cs[k]+=int(((sp==y)&mask).sum())
                        cl[k]+=int(((lp==y)&mask).sum());ce[k]+=int(((pred==y)&mask).sum())
                    parts.append(dict(sample_id=np.asarray(sample),client_id=np.full(len(y),cid),label=y.cpu().numpy(),
                        server_logits=s.cpu().numpy(),auxiliary_logits=aux.cpu().numpy(),entropy=h.cpu().numpy()))
                rows.append(dict(round=rid,client_id=cid,total=total,server_correct=sc,local_correct=lc if not coupled else None,
                    early_exit_correct=ee if not coupled else None,offload=offload if not coupled else None,
                    server_only_accuracy=100*sc/total if total else None,local_only_accuracy=100*lc/total if total and not coupled else None,
                    early_exit_accuracy=100*ee/total if total and not coupled else None))
                classes.extend(dict(round=rid,client_id=cid,class_id=k,total=int(ct[k]),server_correct=int(cs[k]),
                    local_correct=int(cl[k]) if not coupled else None,early_exit_correct=int(ce[k]) if not coupled else None) for k in range(10))
    finally:
        for m,s in zip(modules,states):m.train(s)
    assert hashes==[model_digest(m) for m in modules]
    assert torch.equal(cpu,torch.random.get_rng_state()) and torch.equal(cuda,torch.cuda.get_rng_state(owner.device))
    n=sum(r['total'] for r in rows);assert n==10000
    values={key:np.concatenate([p[key] for p in parts]) for key in parts[0]}
    assert np.unique(values['sample_id']).size==10000
    dest=out/'test_predictions';dest.mkdir(exist_ok=True);np.savez_compressed(dest/f'round{rid:03d}.npz',**values)
    result=dict(server_only_accuracy=100*sum(r['server_correct'] for r in rows)/n,
        local_only_accuracy=100*sum(r['local_correct'] for r in rows)/n if not coupled else None,
        early_exit_accuracy=100*sum(r['early_exit_correct'] for r in rows)/n if not coupled else None,
        early_exit_offload_ratio=sum(r['offload'] for r in rows)/n if not coupled else None)
    return result,rows,classes
