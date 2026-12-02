"""GPU callbacks for the FedOptima event model (invoked strictly in event order)."""
import copy
import torch
from torch.nn import functional as F
from fedoptima_vt_20261202.modules import initial_auxiliary


def _clone(module):return {k:v.detach().clone() for k,v in module.state_dict().items()}


def fedasync_merge(global_state,local_state,alpha):
    """util.get_average_model([global, local], [1-alpha, alpha]) over every key.
    Integer buffers (BN num_batches_tracked) are averaged and rounded back to int."""
    out={}
    for k,g in global_state.items():
        v=(1-alpha)*g.double()+alpha*local_state[k].double() if not g.is_floating_point() else (1-alpha)*g+alpha*local_state[k]
        out[k]=v.round().to(g.dtype) if not g.is_floating_point() else v
    return out


class Executor:
    def __init__(self,owner,data,parts,sizes,optimizer_config):
        from utils.sflv2 import _optimizer
        self.owner=owner;self.data=data;self.parts=parts;self.sizes=sizes;self.device=owner.device
        self.clients=[n.model for n in owner.clients]
        aux0=initial_auxiliary(42).to(self.device)
        self.aux=[copy.deepcopy(aux0) for _ in self.clients]  # server sends the same initial Aux to all
        self.copt=[_optimizer(m,optimizer_config) for m in self.clients]
        self.aopt=[_optimizer(a,optimizer_config) for a in self.aux]
        self.server=owner.server.model;self.sopt=_optimizer(self.server,optimizer_config)
        self.global_client=_clone(self.clients[0]);self.global_aux=_clone(aux0)
        self.iterators=[None]*len(self.clients);self.round_end_hook=None;self.after_round_hook=None
        self.position=[(1,0)]*len(self.clients)  # (epoch, next batch index) to draw
        self.client_metrics=[dict(loss_sum=0.,correct=0,samples=0) for _ in self.clients]
        self.aggregation_log=[]

    # client ---------------------------------------------------------------
    def client_step(self,cid,epoch,idx,size):
        if idx==0:
            # Each client epoch e reuses v2's (round=e, client, local_epoch 0) shuffle/augmentation seeds.
            self.iterators[cid]=self.owner._client_batches(self.data[0],self.data[1],self.parts[cid],epoch,cid)
        bid,(x,y,ids)=next(self.iterators[cid]);assert bid==idx and len(y)==size,(bid,idx,len(y),size)
        self.position[cid]=(epoch,idx+1) if idx<len(self.sizes)-1 else (epoch+1,0)
        if idx==len(self.sizes)-1:
            assert next(self.iterators[cid],None) is None;self.iterators[cid]=None
        x=x.to(self.device);y=y.to(self.device);model=self.clients[cid];aux=self.aux[cid]
        model.train();aux.train()
        z=model(x)
        sd=z.detach().clone();labels=y.detach().clone()   # pre-step snapshot (what is uploaded)
        logits=aux(z);loss=F.cross_entropy(logits,y);assert torch.isfinite(loss)
        loss.backward()
        self.aopt[cid].step();self.aopt[cid].zero_grad()   # author order: Aux step, then Client step
        self.copt[cid].step();self.copt[cid].zero_grad()
        m=self.client_metrics[cid];m['loss_sum']+=float(loss.detach())*size;m['correct']+=int((logits.argmax(1)==y).sum());m['samples']+=size
        return (sd,labels)

    def drop_sd(self,handle):pass

    def snapshot_model(self,cid):return (_clone(self.clients[cid]),_clone(self.aux[cid]))

    def load_global(self,cid,handle):
        c,a=handle;self.clients[cid].load_state_dict(c);self.aux[cid].load_state_dict(a)  # optimizer state kept

    # server ---------------------------------------------------------------
    def aggregate(self,cid,handle,info):
        c,a=handle;alpha=info['alpha']
        self.global_client=fedasync_merge(self.global_client,c,alpha)
        self.global_aux=fedasync_merge(self.global_aux,a,alpha)
        self.aggregation_log.append(dict(client=cid,**info))
        return ({k:v.clone() for k,v in self.global_client.items()},{k:v.clone() for k,v in self.global_aux.items()})

    def server_step(self,parts):
        sd=torch.cat([h[0][o:o+n] for _,h,o,n in parts]);y=torch.cat([h[1][o:o+n] for _,h,o,n in parts])
        assert len(y)==128 and not sd.requires_grad
        self.server.train();self.sopt.zero_grad(set_to_none=True)
        logits=self.server(sd);loss=F.cross_entropy(logits,y);assert torch.isfinite(loss)
        loss.backward();self.sopt.step()
        return dict(loss=float(loss.detach()),correct=int((logits.argmax(1)==y).sum()))

    def round_end(self,rid,t,stats):
        if self.round_end_hook:self.round_end_hook(rid,t,stats)

    def after_round(self,sim):
        if self.after_round_hook:self.after_round_hook(sim)

    def state(self):
        return dict(clients=[m.state_dict() for m in self.clients],aux=[m.state_dict() for m in self.aux],
            copt=[o.state_dict() for o in self.copt],aopt=[o.state_dict() for o in self.aopt],
            server=self.server.state_dict(),sopt=self.sopt.state_dict(),global_client=self.global_client,global_aux=self.global_aux,
            position=self.position,client_metrics=self.client_metrics,aggregation_log=self.aggregation_log)

    def load_state(self,s):
        for k in ('clients','aux','copt','aopt'):
            for m,v in zip(getattr(self,k),s[k]):m.load_state_dict(v)
        self.server.load_state_dict(s['server']);self.sopt.load_state_dict(s['sopt'])
        for k in ('global_client','global_aux','position','client_metrics','aggregation_log'):setattr(self,k,s[k])
        for c,(epoch,idx) in enumerate(self.position):
            if idx:   # batches are a pure function of (epoch, client, index): replay the consumed ones
                self.iterators[c]=self.owner._client_batches(self.data[0],self.data[1],self.parts[c],epoch,c)
                for _ in range(idx):next(self.iterators[c])

    def global_model(self):
        m=copy.deepcopy(self.clients[0]);m.load_state_dict(self.global_client);return m
