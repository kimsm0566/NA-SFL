"""HASFL learning executor: per-client [w_c,i ; h_m,i] copies, common h_s, forging/aggregation (Eqs.4-7),
estimation of beta, sigma_j^2, G_j^2 (Wang et al. JSAC'19 style), and Full-Server test evaluation."""
import copy
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from hasfl_vt_20261202.config import SETTINGS

UNIT_PREFIXES=(('features.conv1','features.bn1','features.layer1'),('features.layer2',),('features.layer3',),
               ('features.layer4','classifier'))
MEAN=torch.tensor((0.4914,0.4822,0.4465)).view(1,3,1,1);STD=torch.tensor((0.2023,0.1994,0.2010)).view(1,3,1,1)


def seed_of(*parts,seed=42):
    text=':'.join(map(str,(seed,*parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8],'little')%(2**63-1)


def unit_of(name):
    for u,ps in enumerate(UNIT_PREFIXES):
        if any(name==p or name.startswith(p+'.') for p in ps):return u
    raise KeyError(name)


def initial_full_state():
    """Same initialisation as NASFLTrainer: CPU RNG seeded with 42, FullModel, canonical state."""
    from models.model import FullModel,canonical_state
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SETTINGS['seed'])
        full=FullModel('resnet18_cifar')
    return canonical_state(full)


def _adam(params):
    S=SETTINGS;return torch.optim.Adam(params,lr=S['lr'],betas=S['betas'],eps=S['eps'],weight_decay=S['weight_decay'])


class Executor:
    def __init__(self,data,parts,device,Lc):
        from models.model import ClientModel,ServerModel,FullModel,load_matching_state
        self.CM,self.SM,self.load=ClientModel,ServerModel,load_matching_state
        self.device=device;self.N=len(parts)
        tr_x=torch.as_tensor(np.asarray(data[0]));tr_y=torch.as_tensor(np.asarray(data[1]))
        self.cx=[tr_x[torch.as_tensor(p)].to(device) for p in parts];self.cy=[tr_y[torch.as_tensor(p)].to(device) for p in parts]
        self.test_x=torch.as_tensor(np.asarray(data[2])).to(device);self.test_y=torch.as_tensor(np.asarray(data[3])).to(device)
        self.mean=MEAN.to(device);self.std=STD.to(device)
        self.stream=[dict(epoch=0,pos=0,perm=self._perm(c,0)) for c in range(self.N)]
        self.full=FullModel('resnet18_cifar').to(device)   # scratch model for probes/evaluation
        self.global_state={k:v.to(device) for k,v in initial_full_state().items()}
        self.Lc=None;self.P=[];self.S=None;self.popt=[];self.sopt=None
        self.resplit(Lc)
        self.metrics=dict(loss_sum=0.,correct=0,samples=0)

    # ------------------------------------------------------------ data
    def _perm(self,cid,epoch):
        g=torch.Generator().manual_seed(seed_of('hasfl_shuffle',cid,epoch));return torch.randperm(len(self.cy[cid]),generator=g)

    def next_ids(self,cid,b):
        st=self.stream[cid];out=[]
        while b>0:
            take=min(b,len(st['perm'])-st['pos']);out.append(st['perm'][st['pos']:st['pos']+take]);st['pos']+=take;b-=take
            if st['pos']==len(st['perm']):st['epoch']+=1;st['pos']=0;st['perm']=self._perm(cid,st['epoch'])
        return torch.cat(out)

    def augment(self,x_u8,gen):
        """RandomCrop(32, padding=4, zero fill) + RandomHorizontalFlip + Normalize (as v2 build_loader), on device."""
        n=len(x_u8);x=x_u8.permute(0,3,1,2).float().div(255.)
        x=F.pad(x,(4,4,4,4));ox=torch.randint(0,9,(n,),generator=gen);oy=torch.randint(0,9,(n,),generator=gen)
        flip=torch.rand(n,generator=gen)<.5
        out=torch.stack([x[k,:,oy[k]:oy[k]+32,ox[k]:ox[k]+32] for k in range(n)])
        if flip.any():out[flip.to(out.device)]=out[flip.to(out.device)].flip(3)
        return (out-self.mean)/self.std

    def batch(self,cid,ids,gen):
        idx=ids.to(self.device);return self.augment(self.cx[cid][idx],gen),self.cy[cid][idx]

    # ------------------------------------------------------------ model placement
    def resplit(self,Lc):
        """(Re)build per-client [w_c,i; h_m,i] = ClientModel(Lc) and common h_s = ServerModel(Lc) from the
        current global state (only called right after forging, when all client-specific parts are equal).
        Adam moments are carried over by parameter name (moved h_s->h_m: copied; h_m->h_s: averaged)."""
        old_P,old_S,old_popt,old_sopt=self.P,self.S,self.popt,self.sopt
        if old_P:
            self.global_state.update(self.client_global_state())
            self.global_state.update({k:v.detach().clone() for k,v in old_S.state_dict().items()})
        self.Lc=Lc
        self.P=[self.CM('resnet18_cifar',Lc).to(self.device) for _ in range(self.N)]
        for m in self.P:self.load(m,self.global_state)
        self.S=self.SM('resnet18_cifar',Lc).to(self.device);self.load(self.S,self.global_state)
        self.popt=[_adam(m.parameters()) for m in self.P];self.sopt=_adam(self.S.parameters())
        if old_P:
            old_c=[_named_state(m,o) for m,o in zip(old_P,old_popt)];old_s=_named_state(old_S,old_sopt)
            for i,(m,o) in enumerate(zip(self.P,self.popt)):
                _load_named_state(m,o,{**{k:v for k,v in old_s.items()},**old_c[i]})
            avg={}
            for k in old_c[0]:
                avg[k]={'step':max(c[k]['step'] for c in old_c),'exp_avg':sum(c[k]['exp_avg'] for c in old_c)/self.N,
                        'exp_avg_sq':sum(c[k]['exp_avg_sq'] for c in old_c)/self.N}
            _load_named_state(self.S,self.sopt,{**avg,**old_s})

    def client_global_state(self):
        """Eq.(7): uniform average of the forged client-specific models h_c,i (depth L_c)."""
        states=[m.state_dict() for m in self.P];out={}
        for k,v in states[0].items():
            out[k]=(torch.stack([s[k] for s in states]).mean(0) if v.is_floating_point() else torch.stack([s[k] for s in states]).max(0).values).detach().clone()
        return out

    def full_state(self,client_state=None):
        s=dict(self.client_global_state() if client_state is None else client_state)
        s.update({k:v.detach().clone() for k,v in self.S.state_dict().items()});return s

    def aggregate(self):
        g=self.client_global_state()
        for m in self.P:m.load_state_dict(g)                 # optimizer states kept
        self.global_state.update(g);return g

    # ------------------------------------------------------------ one HASFL round (Eqs.2-6)
    def train_round(self,tau,b):
        S=self.S;S.train();N=self.N
        bufs={k:v for k,v in S.named_buffers()};b0={k:v.detach().clone() for k,v in bufs.items()};after=[]
        self.sopt.zero_grad(set_to_none=True)
        for i in range(N):
            m=self.P[i];m.train();self.popt[i].zero_grad(set_to_none=True)
            gen=torch.Generator().manual_seed(seed_of('hasfl_augment',tau,i))
            x,y=self.batch(i,self.next_ids(i,int(b[i])),gen)
            for k,v in bufs.items():v.copy_(b0[k])               # each h_s,i starts from h_s^{t-1}
            logits=S(m(x));loss=F.cross_entropy(logits,y);assert torch.isfinite(loss)
            loss.backward()
            after.append({k:v.detach().clone() for k,v in bufs.items()})
            self.metrics['loss_sum']+=float(loss.detach())*len(y);self.metrics['correct']+=int((logits.argmax(1)==y).sum());self.metrics['samples']+=len(y)
        with torch.no_grad():
            for p in S.parameters():
                if p.grad is not None:p.grad.div_(N)              # Alg.1 line 13: (1/N) sum_i grad
            for k,v in bufs.items():                              # Eq.(4) for BN buffers
                v.copy_(torch.stack([a[k] for a in after]).float().mean(0).to(v.dtype) if v.is_floating_point() else after[0][k])
        self.sopt.step()
        for o in self.popt:o.step()                               # Eqs.(5),(6)

    # ------------------------------------------------------------ estimation of beta, sigma_j^2, G_j^2
    def _unit_grads(self,state,x,y):
        m=self.full;m.load_state_dict(state);m.train();m.zero_grad(set_to_none=True)
        F.cross_entropy(m(x),y).backward()
        g=[torch.zeros((),device=self.device) for _ in UNIT_PREFIXES];flat={}
        for n,p in m.named_parameters():flat[n]=p.grad.detach().clone()
        return flat

    @staticmethod
    def _unit_sq(flat):
        out=[0.]*len(UNIT_PREFIXES)
        for n,g in flat.items():out[unit_of(n)]+=float((g.double()**2).sum())
        return out

    def estimate(self,tau,local_states=None):
        """sigma_j^2: per-sample gradient variance of unit j  = bp * E||g1_j - g2_j||^2 / 2 (two independent
        probe minibatches of size bp per client); G_j^2 = E||g_j||^2 (probe minibatch); beta (Wang et al. [24]):
        mean_i ||grad F_i(w_i) - grad F_i(w)|| / ||w_i - w||, w = forged global, w_i = client i's own forged model
        [h_c,i; h_s]; at tau=0 (no local models) w_i = w - gamma * grad F_i(w) (one probe SGD step)."""
        bp=SETTINGS['probe_batch'];w=self.full_state();sig=np.zeros(4);G=np.zeros(4);betas=[]
        names=[n for n,_ in self.full.named_parameters()]
        for i in range(self.N):
            gen=torch.Generator().manual_seed(seed_of('hasfl_probe',tau,i))
            ids=torch.randperm(len(self.cy[i]),generator=gen)[:2*bp]
            x,y=self.batch(i,ids,gen)
            g1=self._unit_grads(w,x[:bp],y[:bp]);g2=self._unit_grads(w,x[bp:],y[bp:])
            d=self._unit_sq({n:g1[n]-g2[n] for n in g1});sig+=bp*np.array(d)/2
            G+=(np.array(self._unit_sq(g1))+np.array(self._unit_sq(g2)))/2
            if local_states is None:
                wi=dict(w);wi.update({n:w[n]-SETTINGS['lr']*g1[n] for n in names})
            else:wi=self.full_state(local_states[i])
            gi=self._unit_grads(wi,x[:bp],y[:bp])
            dw=sum(float(((wi[n]-w[n]).double()**2).sum()) for n in names)**.5
            dg=sum(float(((gi[n]-g1[n]).double()**2).sum()) for n in names)**.5
            if dw>0:betas.append(dg/dw)
        self.full.load_state_dict(w)
        return dict(beta=float(np.mean(betas)),beta_per_client=betas,sigma2=(sig/self.N).tolist(),G2=(G/self.N).tolist(),probe_batch=bp,
            beta_source='tau0_probe_step' if local_states is None else 'local_vs_forged_global')

    # ------------------------------------------------------------ evaluation (Full-Server, 10,000 Test)
    @torch.inference_mode()
    def evaluate(self,state):
        m=self.full;m.load_state_dict(state);m.eval();correct=0
        for s in range(0,len(self.test_y),500):
            x=(self.test_x[s:s+500].permute(0,3,1,2).float().div(255.)-self.mean)/self.std
            correct+=int((m(x).argmax(1)==self.test_y[s:s+500]).sum())
        m.train();return 100*correct/len(self.test_y)


def _named_state(model,opt):
    pid={id(p):n for n,p in model.named_parameters()};out={}
    for p,st in opt.state.items():
        if st:out[pid[id(p)]]={k:(v.detach().clone() if torch.is_tensor(v) else v) for k,v in st.items()}
    return out


def _load_named_state(model,opt,named):
    for n,p in model.named_parameters():
        if n in named:
            st=named[n];opt.state[p]={'step':st['step'].clone() if torch.is_tensor(st['step']) else torch.tensor(float(st['step'])),
                'exp_avg':st['exp_avg'].clone(),'exp_avg_sq':st['exp_avg_sq'].clone()}
