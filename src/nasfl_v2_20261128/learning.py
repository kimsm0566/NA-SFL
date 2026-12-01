"""GPU callbacks invoked by the modeled event order, never by client ID loops."""
import hashlib
import math
import numpy as np
import torch
from torch.nn import functional as F
from nasfl_v2_20261128.kd import Cache,distill
from nasfl_v2_20261128.selection import choose

class Executor:
    def __init__(self,owner,batches,rid,method,caches):
        self.owner=owner;self.batches=batches;self.rid=rid;self.method=method;self.caches=caches
        self.packets={};self.responses={};self.records={};self.server_sequence=[];self.arrays=[]
        self.monitor=[dict(count=0,gap_sum=0.,server_ce_sum=0.,aux_ce_sum=0.,local_samples=0) for _ in owner.clients]

    def client(self,r):
        cid,bid=r['client_id'],r['batch_id'];job=(self.rid,cid,bid)
        x,y,ids=self.batches.pop((cid,bid));node=self.owner.clients[cid]
        digest=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()
        ids=ids.tolist();x=x.to(self.owner.device);y=y.to(self.owner.device)
        base=dict(round=self.rid,client_id=cid,batch_id=bid,input_sha256=digest,sample_ids=ids,labels=y.cpu().tolist(),
            samples=len(y),client_ce=0.,kd_s2a_loss=0.,kd_s2a_count=0,cache_hits=0,
            server_ce=0.,kd_a2s_loss=0.,kd_a2s_count=0,server_gradient_bytes=0,
            monitor_aux_ce=[],monitor_server_ce=[],monitor_ids=[])
        if self.method['coupled']:
            begun=node.begin(job,x)
            sd=node.pending.activation.detach().clone();selected=torch.arange(len(y),device=y.device)
            packet=dict(sd=sd,labels=y.detach().clone(),ids=ids,aux_logits=None,aux_ce=None,
                monitor=torch.zeros(len(y),device=y.device,dtype=torch.bool))
            base.update(selected_samples=len(y),monitoring_samples=0,hard_samples=0,random_easy_samples=len(y),
                auxiliary_entropy_sum=0.,high_entropy_count=0,client_ce_correct=0)
        else:
            node.optimizer.zero_grad(set_to_none=True);node.observer_optimizer.zero_grad(set_to_none=True)
            sd=node.model(x);logits=node.observer(sd)
            ce=F.cross_entropy(logits,y);p=logits.detach().softmax(1)
            h=-(p*p.clamp_min(1e-12).log()).sum(1)/math.log(10)
            selection='all' if self.rid<=2 else self.method['selection']
            selected,monitor,composition=choose(h,r['server_samples'],r['monitoring_budget'],selection,job)
            # All packet tensors are independent pre-step snapshots.
            packet=dict(sd=sd[selected].detach().clone(),labels=y[selected].detach().clone(),
                ids=[ids[int(i)] for i in selected.cpu()],monitor=monitor.detach().clone(),
                aux_logits=logits[selected].detach().clone() if self.method['mkd'] else None,
                aux_ce=F.cross_entropy(logits[selected].detach(),y[selected],reduction='none').clone() if len(selected) else logits.new_empty(0))
            kd=logits.sum()*0.;hits=0;used=0
            if self.method['mkd'] and self.rid>=3:
                idx,teacher=self.caches[cid].targets(ids,self.owner.device);hits=len(idx)
                if hits:kd,used=distill(logits[idx],teacher,y[idx],enabled=True)
            loss=ce+.3*kd
            assert torch.isfinite(loss)
            loss.backward()
            assert any(p.grad is not None and bool((p.grad!=0).any()) for p in node.model.parameters())
            node.optimizer.step();node.observer_optimizer.step();node.observer_steps+=1;node.version+=1
            base.update(client_ce=float(ce.detach()),kd_s2a_loss=float(kd.detach()),kd_s2a_count=used,cache_hits=hits,
                selected_samples=len(selected),monitoring_samples=composition['monitoring'],hard_samples=composition['hard'],
                random_easy_samples=composition['random_easy'],auxiliary_entropy_sum=float(h.sum()),
                high_entropy_count=int((h>.5).sum()),client_ce_correct=int((logits.argmax(1)==y).sum()))
            kind=np.zeros(len(y),dtype=np.int8);a=composition['monitoring'];b=a+composition['hard']
            pos=selected.cpu().numpy();kind[pos[:a]]=1;kind[pos[a:b]]=2;kind[pos[b:]]=3
            self.arrays.append(dict(client_id=np.full(len(y),cid),batch_id=np.full(len(y),bid),sample_id=np.asarray(ids),
                label=y.cpu().numpy(),entropy=h.cpu().numpy(),selection_kind=kind,selected=kind>0))
            assert not packet['sd'].requires_grad and packet['sd'].grad_fn is None
            if packet['aux_logits'] is not None:assert packet['aux_logits'].grad_fn is None
        self.monitor[cid]['local_samples']+=len(y)
        self.records[cid,bid]=base
        if len(packet['ids']):self.packets[cid,bid]=packet
        return dict(kd_s2a_count=base['kd_s2a_count'])

    def server(self,r):
        cid,bid=r['client_id'],r['batch_id'];packet=self.packets.pop((cid,bid));o=self.owner
        row=self.records[cid,bid];m=len(packet['ids']);assert m==r['server_samples']
        if self.method['coupled']:
            value=o.server.process((self.rid,cid,bid),packet['sd'],packet['labels'])
            self.responses[cid,bid]=value['cut_gradient']
            row.update(server_ce=value['loss'],server_correct=value['correct'],server_gradient_bytes=value['cut_gradient'].numel()*4)
        else:
            assert not packet['sd'].requires_grad
            o.server.optimizer.zero_grad(set_to_none=True)
            logits=o.server.model(packet['sd']);ce_per=F.cross_entropy(logits,packet['labels'],reduction='none');ce=ce_per.mean()
            kd=logits.sum()*0.;used=0
            if self.method['mkd'] and self.rid>=3:
                kd,used=distill(logits,packet['aux_logits'],packet['labels'])
            teacher=logits.detach().clone() if self.method['mkd'] else None
            auxiliary_ce=F.cross_entropy(packet['aux_logits'],packet['labels'],reduction='none') if self.method['mkd'] else packet['aux_ce']
            mask=packet['monitor'];stat=self.monitor[cid]
            stat['count']+=int(mask.sum());stat['gap_sum']+=float(torch.relu(ce_per.detach()[mask]-auxiliary_ce[mask]).sum())
            stat['server_ce_sum']+=float(ce_per.detach()[mask].sum());stat['aux_ce_sum']+=float(auxiliary_ce[mask].sum())
            row.update(monitor_aux_ce=auxiliary_ce[mask].detach().cpu().tolist(),
                monitor_server_ce=ce_per[mask].detach().cpu().tolist(),
                monitor_ids=[sid for sid,keep in zip(packet['ids'],mask.cpu().tolist()) if keep])
            loss=ce+.5*kd;assert torch.isfinite(loss);loss.backward()
            assert packet['sd'].grad is None
            assert all(p.grad is not None for p in o.server.model.parameters())
            o.server.optimizer.step();o.server.version+=1
            row.update(server_ce=float(ce.detach()),server_correct=int((logits.argmax(1)==packet['labels']).sum()),
                kd_a2s_loss=float(kd.detach()),kd_a2s_count=used)
            if self.method['mkd']:self.responses[cid,bid]=(packet['ids'],teacher.cpu())
        self.server_sequence.append([cid,bid])
        return dict(kd_a2s_count=row['kd_a2s_count'])

    def response(self,r):
        cid,bid=r['client_id'],r['batch_id'];response=self.responses.pop((cid,bid))
        if self.method['coupled']:self.owner.clients[cid].complete((self.rid,cid,bid),response)
        else:self.caches[cid].put(response[0],response[1],self.rid)

    def statistics(self):
        result=[]
        for stat in self.monitor:
            n=stat['count'];result.append(dict(**stat,gap=stat['gap_sum']/n if n else None,
                server_ce=stat['server_ce_sum']/n if n else None,auxiliary_ce=stat['aux_ce_sum']/n if n else None))
        return result
