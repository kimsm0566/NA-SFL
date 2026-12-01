import hashlib
import math
import numpy as np

def allocate(total,weights):
    """Exact largest remainder; ties by batch index; zero allocations allowed."""
    weights=np.asarray(weights,dtype=np.int64)
    assert len(weights) and (weights>=0).all() and 0<=total<=int(weights.sum())
    if total==0:return [0]*len(weights)
    quota=total*weights/weights.sum();counts=np.floor(quota).astype(int)
    for i in np.argsort(-(quota-counts),kind='stable')[:total-int(counts.sum())]:counts[i]+=1
    assert counts.sum()==total and (counts<=weights).all()
    return counts.tolist()

def budgets(ratio,sizes):
    n=sum(sizes);floor=min(30,n)
    # Python round, ties-to-even, matching the specification's round(...).
    count=min(n,max(floor,round(float(ratio)*n)))
    m=min(count,max(floor,math.ceil(.1*count)))
    selected=allocate(count,sizes);monitor=allocate(m,selected)
    return selected,monitor

def choose(entropy,count,monitor_count,method,identity):
    """Independent Torch generator; monitoring always precedes entropy ranking."""
    import torch
    h=entropy.detach();n=len(h);assert 0<=monitor_count<=count<=n
    key=hashlib.sha256((':'.join(map(str,(42,'nasfl_v2_selection',*identity)))).encode()).digest()
    generator=torch.Generator(device=h.device).manual_seed(int.from_bytes(key[:8],'little')%(2**63-1))
    monitoring=torch.randperm(n,device=h.device,generator=generator)[:monitor_count]
    available=torch.ones(n,dtype=torch.bool,device=h.device);available[monitoring]=False
    remaining=count-monitor_count
    if method=='random':
        pool=torch.where(available)[0]
        easy=pool[torch.randperm(len(pool),device=h.device,generator=generator)[:remaining]]
        hard=torch.empty(0,dtype=torch.long,device=h.device)
    else:
        pool=torch.where(available & (h>.5))[0]
        hard=pool[torch.argsort(h[pool],descending=True,stable=True)[:remaining]]
        available[hard]=False;remaining-=len(hard)
        pool=torch.where(available & (h<=.5))[0]
        easy=pool[torch.randperm(len(pool),device=h.device,generator=generator)[:remaining]]
    selected=torch.cat([monitoring,hard,easy]);assert len(selected)==count and len(torch.unique(selected))==count
    monitor_mask=torch.arange(count,device=h.device)<len(monitoring)
    return selected,monitor_mask,dict(monitoring=len(monitoring),hard=len(hard),random_easy=len(easy))
