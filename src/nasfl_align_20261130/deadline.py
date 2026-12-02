"""Dynamic deadline (DT) budgets and ETF-distance SD selection (user-approved 2026-12-01, server 4).

A. Deadline (server): bandwidth EMA b_i <- .7 b_i + .3 observed; t_fast = S / max b; T = rho * t_fast.
   rho_0 = max b / median b (~ medium-tier 100% time / fast 100% time). Rounds 1-2 are full-SD warmup.
   Every 5-round window (from round 3) the mean server CE on Random monitoring SD is compared with the
   previous window (rounds 1-2 for the first): improvement < 1% -> rho *= .8 (>= floor);
   worsening > 5% -> rho /= .8 (<= max b / min b, i.e. everyone at 100%).
B. Client budget: c_i = clip(T * b_i / S, .05, 1); 10% of it stays Random monitoring (v2 budgets()).
C. ETF selection: s = 1 - cos(Aux embedding, own-class ETF anchor) from this round's (single) local epoch
   forward; per-class quota proportional to the batch's available class counts; inside a class 80% top-s,
   20% Random from the rest. Monitoring is drawn first, exactly as v2 choose().
Training-loss signals only; Test never feeds the controller.
"""
import hashlib
import statistics
import torch
import torch.nn.functional as F
from nasfl_v2_20261128.cost import wire
from nasfl_v2_20261128.selection import allocate

WINDOW=5;STALL=.01;WORSEN=.05;SHRINK=.8;MIN_BUDGET=.05;EMA=.3;TOP_FRACTION=.8


class Deadline:
    def __init__(self,floor,sizes,links):
        self.floor=float(floor);self.bits=8*sum(wire(b,False)['upload_bytes'] for b in sizes)
        self.b=[float(x['ul_mbps']) for x in links]
        self.rho0=max(self.b)/statistics.median(self.b);self.rho=self.rho0;self.rho_max=max(self.b)/min(self.b)
        self.window=[];self.reference=None;self.warmup=[];self.last=None

    def times(self):return [self.bits/(b*1e6) for b in self.b]

    def budgets(self):
        t=self.times();t_fast=min(t);T=self.rho*t_fast
        c=[min(1.,max(MIN_BUDGET,T/ti)) for ti in t]
        self.last=dict(rho=self.rho,t_fast_s=t_fast,deadline_s=T,budgets=c,bandwidth_estimate_mbps=list(self.b))
        return c

    def update(self,rid,observed_links,stats):
        n=sum(s['count'] for s in stats);loss=sum(s['server_ce_sum'] for s in stats)/n if n else None
        old=self.rho;decision='hold';reason='window_incomplete';change=None
        if rid<=2:
            if loss is not None:self.warmup.append(loss)
            reason='warmup'
            if rid==2 and self.warmup:self.reference=sum(self.warmup)/len(self.warmup)
        else:
            if loss is not None:self.window.append(loss)
            if (rid-2)%WINDOW==0:
                current=sum(self.window)/len(self.window) if self.window else None
                if current is None or self.reference is None:reason='no_monitoring'
                else:
                    change=(self.reference-current)/max(self.reference,1e-12)
                    if change<-WORSEN:self.rho=min(self.rho_max,self.rho/SHRINK);decision,reason='recover','server_loss_worsened'
                    elif change<STALL:self.rho=max(self.floor,self.rho*SHRINK);decision,reason='shrink','server_loss_stalled'
                    else:reason='server_loss_improving'
                    self.reference=current
                self.window=[]
        self.b=[(1-EMA)*b+EMA*float(x['ul_mbps']) for b,x in zip(self.b,observed_links)]
        return dict(round=rid,monitor_server_ce=loss,window_change=change,decision=decision,reason=reason,
            rho_before=old,rho_after=self.rho,floor=self.floor,bandwidth_estimate_after=list(self.b))


# ---- C. ETF-distance selection, installed into nasfl_v2 learning.choose ----
CONTEXT={}

def install(learning_module):
    original=learning_module.choose
    def dispatch(h,count,monitor_count,method,identity):
        if method!='etf_dist':return original(h,count,monitor_count,method,identity)
        score_from_context(h.device)
        assert len(CONTEXT['score'])==len(h)
        return choose_etf(CONTEXT['score'],CONTEXT['labels'],count,monitor_count,identity)
    learning_module.choose=dispatch
    return original

def hook_observer(observer):
    """Captures the Aux 512-d embedding (proj output) and the ETF anchors on every forward."""
    etf=observer.head.etf
    def capture(module,inputs,output):CONTEXT['embedding']=output.detach();CONTEXT['etf']=etf
    return observer.proj.register_forward_hook(capture)

def etf_distance(embedding,etf,labels):
    return 1.-F.cosine_similarity(embedding,etf[:,labels].T,dim=1)

class LabelPeek:
    """Wraps Executor.client so the batch labels are known before choose() runs."""
    def __init__(self,executor):
        self.executor=executor;self.inner=executor.client
    def __call__(self,r):
        x,y,ids=self.executor.batches[r['client_id'],r['batch_id']]
        CONTEXT['labels_cpu']=y
        return self.inner(r)

def score_from_context(device):
    y=CONTEXT['labels_cpu'].to(device)
    CONTEXT['labels']=y;CONTEXT['score']=etf_distance(CONTEXT['embedding'],CONTEXT['etf'],y)

def choose_etf(score,labels,count,monitor_count,identity):
    s=score.detach();y=labels;n=len(s);assert 0<=monitor_count<=count<=n
    key=hashlib.sha256((':'.join(map(str,(42,'nasfl_v2_selection',*identity)))).encode()).digest()
    g=torch.Generator(device=s.device).manual_seed(int.from_bytes(key[:8],'little')%(2**63-1))
    monitoring=torch.randperm(n,device=s.device,generator=g)[:monitor_count]
    available=torch.ones(n,dtype=torch.bool,device=s.device);available[monitoring]=False
    remaining=count-monitor_count;classes=sorted(set(y[available].tolist()))
    sizes=[int((available&(y==c)).sum()) for c in classes]
    quota=allocate(remaining,sizes) if remaining else [0]*len(classes)
    top_parts=[];random_parts=[]
    for c,q in zip(classes,quota):
        if not q:continue
        pool=torch.where(available&(y==c))[0]
        k=int(round(TOP_FRACTION*q))
        top=pool[torch.argsort(s[pool],descending=True,stable=True)[:k]]
        rest_mask=torch.ones(len(pool),dtype=torch.bool,device=s.device)
        rest_mask[torch.argsort(s[pool],descending=True,stable=True)[:k]]=False
        rest=pool[rest_mask];rnd=rest[torch.randperm(len(rest),device=s.device,generator=g)[:q-k]]
        top_parts.append(top);random_parts.append(rnd)
    empty=torch.empty(0,dtype=torch.long,device=s.device)
    hard=torch.cat(top_parts) if top_parts else empty;easy=torch.cat(random_parts) if random_parts else empty
    selected=torch.cat([monitoring,hard,easy]);assert len(selected)==count and len(torch.unique(selected))==count
    monitor_mask=torch.arange(count,device=s.device)<len(monitoring)
    return selected,monitor_mask,dict(monitoring=len(monitoring),hard=len(hard),random_easy=len(easy))
