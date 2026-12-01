"""Observe the original Server forward once; detached local heads only."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock

from utils.sflv2 import SFLV2Server, _optimizer, _timed, sflv2_fp32

GRAD_ROUNDS=(1,5,10,15,20)


class LinearAux(nn.Module):
    def __init__(self):
        super().__init__();self.pool=nn.AdaptiveAvgPool2d(1);self.fc=nn.Linear(128,10)
    def forward(self,z):return self.fc(self.pool(z).flatten(1))


class ResidualAux(LinearAux):
    def __init__(self):
        super().__init__();self.block=BasicBlock(128,128,stride=1)
    def forward(self,z):return super().forward(self.block(z))


def seed(*parts):
    return int.from_bytes(hashlib.sha256(':'.join(map(str,(42,*parts))).encode()).digest()[:8],'little')%(2**63-1)


def cpu_scores(logits,labels):
    x=logits.detach();logp=x.log_softmax(1);p=logp.exp()
    return dict(pred=x.argmax(1).cpu().numpy(),ce=F.cross_entropy(x,labels,reduction='none').cpu().numpy(),
        entropy=(-(p*logp).sum(1)).cpu().numpy(),confidence=p.max(1).values.cpu().numpy(),
        logits=x.cpu().numpy())


def alignment(local,server):
    a,b=local.detach().flatten(1),server.detach().flatten(1)
    an,bn=a.norm(dim=1),b.norm(dim=1)
    valid=(an>0)&(bn>0)
    cos=torch.full_like(an,float('nan'));ratio=torch.full_like(an,float('nan'))
    cos[valid]=(a[valid]*b[valid]).sum(1)/(an[valid]*bn[valid])
    ratio[bn>0]=an[bn>0]/bn[bn>0]
    flat_a,flat_b=a.flatten(),b.flatten();na,nb=flat_a.norm(),flat_b.norm()
    whole_cos=float(torch.dot(flat_a,flat_b)/(na*nb)) if na>0 and nb>0 else None
    whole_ratio=float(na/nb) if nb>0 else None
    return cos.cpu().numpy(),ratio.cpu().numpy(),whole_cos,whole_ratio


class AuxiliaryBank:
    """One A/B pair and two persistent, independent Adam states per client."""
    def __init__(self,config,device,out):
        self.config=config;self.device=device;self.out=Path(out)
        self.heads={};self.optimizers={}
        before=torch.random.get_rng_state().clone();cuda_before=torch.cuda.get_rng_state(device).clone()
        for cid in range(config['n_clients']):
            for name,kind in (('A',LinearAux),('B',ResidualAux)):
                with torch.random.fork_rng(devices=[device.index]):
                    torch.manual_seed(seed('aux_initialization',cid,name));torch.cuda.manual_seed(seed('aux_initialization',cid,name))
                    head=kind().to(device)
                self.heads[cid,name]=head;self.optimizers[cid,name]=_optimizer(head,config)
        assert torch.equal(before,torch.random.get_rng_state())
        assert torch.equal(cuda_before,torch.cuda.get_rng_state(device))
        parameters=[p for h in self.heads.values() for p in h.parameters()]
        assert len({p.data_ptr() for p in parameters})==len(parameters)
        assert all(p.is_cuda for p in parameters)
        self.blocks=[];self.gradient_rows=[];self.current=None
        self.timing=defaultdict(lambda:dict(forward_cuda_s=0.,backward_step_cuda_s=0.,gradient_probe_cuda_s=0.,steps=0))
        self.parameter_counts={name:sum(p.numel() for p in self.heads[0,name].parameters()) for name in ('A','B')}
        self.update_counts=defaultdict(int)

    def begin_round(self,rid):
        assert self.current is None;self.blocks=[];self.gradient_rows=[];self.round=rid
        for h in self.heads.values():h.train()

    def begin(self,job_id,z,y):
        assert self.current is None and not z.requires_grad
        rid,cid,bid=job_id
        assert tuple(z.shape[1:])==(128,16,16) and len(z)==len(y)
        diagnose=rid in GRAD_ROUNDS and bid==0
        ctx=dict(job_id=tuple(job_id),label=y.detach().cpu().numpy(),scores={},heads={},diagnose=diagnose)
        for name in ('A','B'):
            head=self.heads[cid,name];opt=self.optimizers[cid,name];opt.zero_grad(set_to_none=True)
            leaf=z.detach().requires_grad_(diagnose)
            def forward():
                logits=head(leaf);return logits,F.cross_entropy(logits,y,reduction='mean')
            (logits,loss),elapsed=_timed(self.device,forward)
            if not bool(torch.isfinite(loss)):raise RuntimeError('nonfinite local auxiliary loss')
            ctx['scores'][name]=cpu_scores(logits,y)
            gradient=None;probe_elapsed=0.
            if diagnose:
                gradient,probe_elapsed=_timed(self.device,lambda:torch.autograd.grad(loss,leaf,retain_graph=True)[0].detach())
            ctx['heads'][name]=(loss,gradient)
            self.timing[cid,name]['forward_cuda_s']+=elapsed
            self.timing[cid,name]['gradient_probe_cuda_s']+=probe_elapsed
        self.current=ctx

    def observe_server(self,module,args,logits):
        if self.current is not None:
            assert 'S' not in self.current['scores'],'extra Server forward during a job'
            self.current['scores']['S']=cpu_scores(logits,self.current['server_labels'])

    def finish(self,result):
        ctx=self.current;rid,cid,bid=ctx['job_id'];assert result['samples']==len(ctx['label'])
        assert result['version_after']==result['version_before']+1 and 'S' in ctx['scores']
        block=dict(round=rid,client_id=cid,local_batch_index=bid,label=ctx['label'],scores=ctx['scores'],
            server_version_before=result['version_before'])
        self.blocks.append(block)
        for name in ('A','B'):
            loss,grad=ctx['heads'][name]
            if ctx['diagnose']:
                cos,ratio,wcos,wratio=alignment(grad,result['cut_gradient'])
                for position,(c,n) in enumerate(zip(cos,ratio)):
                    self.gradient_rows.append(dict(seed=42,round=rid,client_id=cid,local_batch_index=bid,
                        auxiliary_type=name,sample_position=position,scope='mean_CE_cut_gradient_slice_BN_coupled',
                        cosine=float(c) if np.isfinite(c) else None,norm_ratio=float(n) if np.isfinite(n) else None))
                self.gradient_rows.append(dict(seed=42,round=rid,client_id=cid,local_batch_index=bid,
                    auxiliary_type=name,sample_position=-1,scope='whole_batch_mean_CE_cut_gradient',cosine=wcos,norm_ratio=wratio))
            def backward():
                loss.backward();self.optimizers[cid,name].step()
            _,elapsed=_timed(self.device,backward)
            self.optimizers[cid,name].zero_grad(set_to_none=True)
            self.timing[cid,name]['backward_step_cuda_s']+=elapsed
            self.timing[cid,name]['steps']+=1;self.update_counts[cid,name]+=1
        self.current=None
        return result

    def write_round(self,jobs):
        import csv
        rid=self.round;lookup={tuple(j['job_id']):j for j in jobs}
        arrays=defaultdict(list)
        path=self.out/'sample_difficulty_probe.csv'
        new=not path.exists()
        names=['seed','round','client_id','local_batch_index','sample_id','label','server_version_before']
        names += [f'{m}_{field}' for m in ('aux_a','aux_b','server') for field in ('prediction','ce','entropy','confidence')]
        with path.open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=names)
            if new:writer.writeheader()
            for block in sorted(self.blocks,key=lambda b:(b['client_id'],b['local_batch_index'])):
                cid,bid=block['client_id'],block['local_batch_index'];job=lookup[rid,cid,bid]
                assert job['labels']==block['label'].tolist()
                ids=job['sample_ids'];n=len(ids)
                arrays['sample_id'].append(np.asarray(ids,dtype=np.int64));arrays['label'].append(block['label'])
                for key in ('round','client_id','local_batch_index'):arrays[key].append(np.full(n,block[key],dtype=np.int64))
                for m in ('A','B','S'):arrays[m+'_logits'].append(block['scores'][m]['logits'])
                for i,sample_id in enumerate(ids):
                    row=dict(seed=42,round=rid,client_id=cid,local_batch_index=bid,sample_id=sample_id,
                        label=int(block['label'][i]),server_version_before=block['server_version_before'])
                    for label,m in (('aux_a','A'),('aux_b','B'),('server','S')):
                        score=block['scores'][m]
                        for field,source in (('prediction','pred'),('ce','ce'),('entropy','entropy'),('confidence','confidence')):
                            row[label+'_'+field]=int(score[source][i]) if field=='prediction' else float(score[source][i])
                    writer.writerow(row)
        directory=self.out/'logits';directory.mkdir(exist_ok=True)
        np.savez_compressed(directory/f'round{rid:02d}.npz',**{k:np.concatenate(v) for k,v in arrays.items()})
        if self.gradient_rows:
            p=self.out/'gradient_alignment.csv';new=not p.exists()
            with p.open('a',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=[*self.gradient_rows[0],'sample_id'])
                if new:writer.writeheader()
                for row in self.gradient_rows:
                    sample_id=lookup[rid,row['client_id'],row['local_batch_index']]['sample_ids'][row['sample_position']] if row['sample_position']>=0 else None
                    writer.writerow(dict(row,sample_id=sample_id))
        stats={f'{cid}_{name}':dict(v,parameters=self.parameter_counts[name]) for (cid,name),v in self.timing.items()}
        (self.out/'auxiliary_execution.json').write_text(json.dumps(dict(heads=stats,
            parameters=self.parameter_counts,optimizer_lifetime='persistent per-client A/B across all rounds',
            timing_scope='CUDA event spans in shared GPU; not isolated throughput; gradient probe timed separately'),indent=2)+'\n')
        self.blocks=[];self.gradient_rows=[]


class ProbeServer(SFLV2Server):
    """Original Server process and FCFS dispatcher remain the training path."""
    def __init__(self,model,config,bank):
        super().__init__(model,config);self.bank=bank
        self.hook=model.register_forward_hook(bank.observe_server)

    def process(self,job_id,activation,labels,*,return_cut_gradient=True):
        assert return_cut_gradient and activation.shape[0]==labels.shape[0]
        with sflv2_fp32():
            self.bank.begin(job_id,activation.detach(),labels)
            self.bank.current['server_labels']=labels
            result=super().process(job_id,activation,labels,return_cut_gradient=True)
            return self.bank.finish(result)
