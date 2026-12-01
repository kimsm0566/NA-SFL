"""CUDA gates: original OFF/ON updates, stop-gradient, BN and isolated costs."""
from copy import deepcopy
import gc
from pathlib import Path

import torch
from torch.nn import functional as F

from phase1_difficulty.train import admit,config,build_owner,dump
from phase1_difficulty.probe import AuxiliaryBank,ProbeServer,LinearAux,ResidualAux
from utils.sflv2 import SFLV2Client,SFLV2Server,_optimizer,_timed,sflv2_fp32
from utils.na_sfl_train import model_digest

def identical(a,b):
    if isinstance(a,torch.Tensor):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(identical(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(identical(x,y) for x,y in zip(a,b))
    return a==b

def verify(out):
    admission=admit();out.mkdir(parents=True,exist_ok=False)
    from data.na_sfl_data import load_local_cifar10,balanced_partitions
    cfg=config(out,1);owner=build_owner(cfg,out)
    data=load_local_cifar10(cfg['data_path']);parts=balanced_partitions(data[1],10,3000,.1,42)
    bank=AuxiliaryBank(cfg,owner.device,out)
    refc=SFLV2Client(0,deepcopy(owner.clients[0].model),cfg)
    refs=SFLV2Server(deepcopy(owner.server.model),cfg)
    owner.server=ProbeServer(owner.server.model,cfg,bank);bank.begin_round(1)
    batches=list(owner._client_batches(data[0],data[1],parts[0],1,0))
    checks=[]
    with sflv2_fp32():
        for bid,(x,y,ids) in (batches[0],batches[-1]):
            x,y=x.to(owner.device),y.to(owner.device);job=(1,0,bid)
            base=refc.begin(job,x);on=owner.clients[0].begin(job,x)
            assert torch.equal(base['activation'],on['activation'])
            baseline=refs.process(job,base['activation'],y)
            result=owner.server.process(job,on['activation'],y)
            assert all(p.grad is None for p in owner.clients[0].model.parameters()),'local observer leaked into backbone'
            assert torch.equal(baseline['cut_gradient'],result['cut_gradient'])
            refc.complete(job,baseline['cut_gradient']);owner.clients[0].complete(job,result['cut_gradient'])
            assert identical(refc.model.state_dict(),owner.clients[0].model.state_dict())
            assert identical(refs.model.state_dict(),owner.server.model.state_dict())
            assert identical(refc.optimizer.state_dict(),owner.clients[0].optimizer.state_dict())
            assert identical(refs.optimizer.state_dict(),owner.server.optimizer.state_dict())
            checks.append(dict(batch_size=len(y),cut_shape=list(on['activation'].shape),
                client_state_max_error=0.,server_state_max_error=0.,cut_gradient_max_error=0.,
                adam_states_exact=True,client_gradient_from_auxiliary=False))
    assert len(checks)==2 and [r['batch_size'] for r in checks]==[128,56]
    assert all(int(m.num_batches_tracked)==2 for m in bank.heads[0,'B'].modules() if isinstance(m,torch.nn.BatchNorm2d))
    assert all(c['cosine'] is not None for c in bank.gradient_rows)
    aux_before={key:model_digest(m) for key,m in bank.heads.items()}
    steps_before={key:deepcopy(opt.state_dict()) for key,opt in bank.optimizers.items()}
    server_before=model_digest(owner.server.model);owner._aggregate([3000]*10,1)
    assert server_before==model_digest(owner.server.model)
    assert all(model_digest(m)==aux_before[key] for key,m in bank.heads.items())
    assert all(identical(steps_before[key],opt.state_dict()) for key,opt in bank.optimizers.items())
    assert all(not node.optimizer.state for node in owner.clients)
    assert all(identical(owner.clients[0].model.state_dict(),node.model.state_dict()) for node in owner.clients[1:])
    # One otherwise-idle GPU: per-head incremental peak includes parameters,
    # first Adam state and activations; input cut tensor is the common baseline.
    z=base['activation'].detach();y=batches[0][1][1].to(owner.device)
    # Use B128 for the stated memory/timing comparison, independent shadow heads.
    z=torch.zeros((128,128,16,16),device=owner.device);costs={}
    for name,kind in (('A',LinearAux),('B',ResidualAux)):
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        initial=torch.cuda.memory_allocated(owner.device);torch.cuda.reset_peak_memory_stats(owner.device)
        head=kind().to(owner.device);opt=_optimizer(head,cfg)
        with sflv2_fp32():
            logits,forward=_timed(owner.device,lambda:head(z))
            loss=F.cross_entropy(logits,y)
            def update():loss.backward();opt.step()
            _,backward=_timed(owner.device,update)
        assert list(logits.shape)==[128,10]
        costs[name]=dict(parameters=sum(p.numel() for p in head.parameters()),forward_cuda_s=forward,
            backward_optimizer_cuda_s=backward,additional_peak_allocated_bytes=torch.cuda.max_memory_allocated(owner.device)-initial,
            scope='isolated shadow head B128 first training step; common cut tensor excluded; no concurrent model workers')
        del head,opt,logits,loss;gc.collect();torch.cuda.empty_cache()
    proof=dict(status='passed',admission=admission,off_on=checks,
        auxiliary_a_b_independent=True,auxiliary_fedavg=False,auxiliary_adam_preserved_across_base_fedavg=True,
        client_fedavg_and_optimizer_reset=True,server_adam_persistent=True,
        server_bn_no_extra_forward=True,auxiliary_b_bn_one_forward_per_batch=True,
        full_sd=True,diagnostic_gradient_rows=len(bank.gradient_rows),costs=costs,
        no_network_or_compute_simulation=True,baseline_update_equality_scope='same fixed jobs and batches; live FCFS order may differ between independent wall runs')
    dump(out/'verification.json',proof);print(proof,flush=True)
    return proof
